"""Persistent Background Research Job Queue & Worker Pool.

Features:
- Bounded ThreadPoolExecutor (zero unbounded thread creation)
- Persistent job lifecycle stored per-tenant via database storage router (SQLite WAL / PostgreSQL RLS)
- Bridges seamlessly into StreamEventBus (in-memory ring buffer + optional Redis Pub/Sub)
- Supports decoupled background execution even if the client disconnects mid-research
- Integrates Semantic Vector RAG excerpts when user papers are indexed in ChromaDB
"""

import json
import time
import uuid
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional

from agents.stream_bus import stream_bus
from agents.stream_orchestrator import stream_multi_agent_pipeline
from database.storage import get_storage_backend
from rag import retrieve_relevant_passages, ensure_paper_indexed


class ResearchJobManager:
    """Manages queued, running, and completed background research jobs."""

    def __init__(self, max_workers: int = 4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="epistemic_worker")
        self._lock = threading.RLock()
        self._active_jobs: Dict[str, str] = {}  # job_id -> stream_id

    @property
    def storage(self):
        return get_storage_backend()

    def _build_paper_context(
        self,
        user_id: str,
        prompt: str,
        paper_ids: Optional[List[str]] = None,
    ) -> str:
        """Assemble grounded paper context prioritizing ChromaDB Semantic RAG passages."""
        if not paper_ids:
            # Check if user has uploaded papers; if explicit list empty, skip unless RAG hits on all papers
            papers_meta = self.storage.get_all_uploaded_papers(user_id=user_id)
            if not papers_meta:
                return ""
            selected_ids = [p["id"] for p in papers_meta]
        else:
            selected_ids = paper_ids

        # Ensure selected papers have vectors backfilled in ChromaDB
        papers_data = self.storage.get_uploaded_paper_texts(selected_ids, user_id=user_id)
        for p in papers_data:
            ensure_paper_indexed(
                user_id=user_id,
                paper_id=p["id"],
                filename=p["filename"],
                full_text=p.get("text", ""),
            )

        # Query Semantic Vector RAG
        passages = retrieve_relevant_passages(
            user_id=user_id,
            query=prompt,
            paper_ids=selected_ids,
            top_k=6,
        )

        if passages:
            formatted = []
            for idx, hit in enumerate(passages, 1):
                formatted.append(
                    f"[RAG Excerpt {idx} | File: {hit['filename']} | Page {hit['page']} | Similarity: {hit['score']:.2f}]\n"
                    f"{hit['text']}"
                )
            return "=== SEMANTIC VECTOR RAG EXCERPTS (ChromaDB Top-K) ===\n\n" + "\n\n---\n\n".join(formatted)

        # Fallback if PDF had empty text stream
        fallback_parts = []
        for p in papers_data:
            fallback_parts.append(f"=== UPLOADED PAPER: {p['filename']} ===\n{p['text'][:3500]}")
        return "\n\n".join(fallback_parts)

    def _build_prior_context(self, user_id: str, session_id: Optional[str]) -> tuple:
        prior_context = ""
        prior_sources: List[Dict[str, Any]] = []
        if not session_id:
            return prior_context, prior_sources

        history_list = self.storage.get_session_history(session_id, limit=6, user_id=user_id)
        if not history_list:
            return prior_context, prior_sources

        last_t = history_list[-1]
        prior_context = last_t.get("research", "")
        prior_sources = last_t.get("sources", [])
        if len(history_list) > 1:
            history_blocks = []
            for h in history_list[-3:]:
                history_blocks.append(
                    f"Turn Query: {h.get('prompt', '')}\n"
                    f"Findings Summary:\n{h.get('research', '')[:2000]}"
                )
            prior_context = (
                "=== PRIOR CONVERSATION HISTORY ===\n\n"
                + "\n\n---\n\n".join(history_blocks)
                + "\n\n=== LATEST RESEARCH REPORT ===\n\n"
                + last_t.get("research", "")
            )
        return prior_context, prior_sources

    def enqueue_job(
        self,
        prompt: str,
        user_id: str = "guest",
        client_name: Optional[str] = None,
        mode: str = "auto",
        engine: str = "gemini",
        session_id: Optional[str] = None,
        stream_id: Optional[str] = None,
        paper_ids: Optional[List[str]] = None,
        gemini_api_key: Optional[str] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> Dict[str, Any]:
        """Create a persistent job record, attach a StreamChannel, and schedule execution on worker pool."""
        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        target_stream_id = stream_id or f"stream_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        channel = stream_bus.create_channel(target_stream_id, session_id=session_id)

        job_record = self.storage.create_research_job(
            job_id=job_id,
            prompt=prompt,
            session_id=session_id,
            stream_id=target_stream_id,
            mode=mode,
            engine=engine,
            status="queued",
            current_stage="Queued in worker pool",
            user_id=user_id,
        )

        with self._lock:
            self._active_jobs[job_id] = target_stream_id

        self._executor.submit(
            self._execute_job,
            job_id=job_id,
            target_stream_id=target_stream_id,
            user_id=user_id,
            prompt=prompt,
            client_name=client_name,
            mode=mode,
            engine=engine,
            session_id=session_id,
            paper_ids=paper_ids,
            gemini_api_key=gemini_api_key,
            loop=loop,
        )

        return {
            "job": job_record,
            "job_id": job_id,
            "stream_id": target_stream_id,
            "channel": channel,
        }

    def _execute_job(
        self,
        job_id: str,
        target_stream_id: str,
        user_id: str,
        prompt: str,
        client_name: Optional[str],
        mode: str,
        engine: str,
        session_id: Optional[str],
        paper_ids: Optional[List[str]],
        gemini_api_key: Optional[str],
        loop: Optional[asyncio.AbstractEventLoop],
    ) -> None:
        accumulated_research = ""
        accumulated_sources: List[Dict[str, Any]] = []
        plot_path = ""
        deliverables_dict: Dict[str, Any] = {}
        last_progress_sent = 0

        try:
            self.storage.update_research_job(
                job_id=job_id,
                status="running",
                progress=5,
                current_stage="Retrieving session memory & Semantic Vector RAG context",
                user_id=user_id,
            )

            prior_context, prior_sources = self._build_prior_context(user_id, session_id)
            uploaded_papers_text = self._build_paper_context(user_id, prompt, paper_ids=paper_ids)

            self.storage.update_research_job(
                job_id=job_id,
                progress=12,
                current_stage="Executing autonomous research pipeline",
                user_id=user_id,
            )

            for sse_event in stream_multi_agent_pipeline(
                user_prompt=prompt,
                client_name=client_name,
                mode=mode,
                engine=engine,
                prior_context=prior_context,
                prior_sources=prior_sources,
                uploaded_papers_text=uploaded_papers_text,
                gemini_api_key=gemini_api_key,
            ):
                if not stream_bus.is_channel_running(target_stream_id):
                    self.storage.update_research_job(
                        job_id=job_id,
                        status="cancelled",
                        current_stage="Cancelled by user",
                        completed=True,
                        user_id=user_id,
                    )
                    break

                # Parse progress markers without slowing stream chunks
                if '"agent_start"' in sse_event:
                    try:
                        parsed = json.loads(sse_event.split("data: ", 1)[1].strip())
                        step = int(parsed.get("step", 1))
                        prog = min(85, 15 + step * 14)
                        if prog > last_progress_sent:
                            last_progress_sent = prog
                            self.storage.update_research_job(
                                job_id=job_id,
                                progress=prog,
                                current_stage=parsed.get("agent", f"Stage {step}"),
                                user_id=user_id,
                            )
                    except Exception:
                        pass
                elif "tool_call_result" in sse_event:
                    try:
                        parsed = json.loads(sse_event.split("data: ", 1)[1].strip())
                        if parsed.get("sources"):
                            accumulated_sources = parsed["sources"]
                    except Exception:
                        pass
                elif "pipeline_finished" in sse_event:
                    try:
                        parsed = json.loads(sse_event.split("data: ", 1)[1].strip())
                        if parsed.get("research"):
                            accumulated_research = parsed["research"]
                        if parsed.get("sources"):
                            accumulated_sources = parsed["sources"]
                        plot_path = parsed.get("plot_path", "")
                        deliverables_dict = {
                            "email_subject": parsed.get("email_subject"),
                            "email_body": parsed.get("email_body"),
                            "calendar": parsed.get("calendar"),
                            "peer_review": parsed.get("peer_review"),
                            "draft_v1": parsed.get("draft_v1", ""),
                            "draft_v2": parsed.get("draft_v2", ""),
                        }
                    except Exception as parse_err:
                        print(f"[JobQueue Parse Error]: {parse_err}")

                stream_bus.publish(target_stream_id, sse_event, loop=loop)

            # Finalize turn & job status cleanly
            if stream_bus.is_channel_running(target_stream_id):
                if session_id and accumulated_research:
                    turn_uid = f"turn_{int(time.time())}_{uuid.uuid4().hex[:6]}"
                    try:
                        self.storage.save_turn(
                            session_id=session_id,
                            turn_id=turn_uid,
                            prompt=prompt,
                            research=accumulated_research,
                            sources=accumulated_sources,
                            deliverables=deliverables_dict,
                            plot_path=plot_path,
                            user_id=user_id,
                        )
                    except Exception as db_err:
                        print(f"[JobQueue Turn Persist Error]: {db_err}")

                self.storage.update_research_job(
                    job_id=job_id,
                    status="completed",
                    progress=100,
                    current_stage="Completed & verified",
                    result_summary=accumulated_research[:600],
                    completed=True,
                    user_id=user_id,
                )

        except Exception as exc:
            print(f"[JobQueue Worker Error]: {exc}")
            err_event = f"data: {json.dumps({'type': 'pipeline_error', 'error': str(exc)})}\n\n"
            stream_bus.publish(target_stream_id, err_event, loop=loop)
            self.storage.update_research_job(
                job_id=job_id,
                status="failed",
                current_stage="Execution failed",
                error=str(exc),
                completed=True,
                user_id=user_id,
            )
        finally:
            stream_bus.finish_stream(target_stream_id, loop=loop)
            with self._lock:
                self._active_jobs.pop(job_id, None)

    def cancel_job(self, job_id: str, user_id: str = "guest") -> bool:
        """Cancel a running/queued job and signal its SSE StreamChannel to halt."""
        job = self.storage.get_research_job(job_id, user_id=user_id)
        if not job:
            return False
        stream_id = job.get("stream_id")
        if stream_id:
            stream_bus.cancel_stream(stream_id)
        self.storage.update_research_job(
            job_id=job_id,
            status="cancelled",
            current_stage="Cancelled by user",
            completed=True,
            user_id=user_id,
        )
        return True


job_manager = ResearchJobManager(max_workers=4)
