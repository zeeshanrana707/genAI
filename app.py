"""Modern Web Application for Autonomous Multi-Agent Deep Research & Enterprise System.

Provides a Perplexity-style UI for real-time web research on any topic,
interactive citation badges, dynamic agent reasoning, and optional outreach staging.
"""

import sys
import os
import io
import time
import json
import uuid
import smtplib
import base64
import re
import subprocess
import tempfile
import asyncio
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from urllib.parse import quote
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

# Ensure utf-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse, RedirectResponse
from pydantic import BaseModel
import uvicorn
import pdfplumber

from fastapi.staticfiles import StaticFiles
from config.settings import (
    RESEARCHER_MODEL,
    EMAIL_MODEL,
    SCHEDULER_MODEL,
    OUTPUT_DIR,
    PAPERS_DIR,
    is_live_key_configured,
)
from agents.crew_factory import run_pipeline
from agents.failover import SafeHandAgentRunner, call_free_ai_api
from agents.stream_orchestrator import stream_multi_agent_pipeline
from agents.stream_bus import stream_bus
from tools.secure_sandbox import SecureSandboxRunner
import database
from auth import (
    create_access_token,
    decode_access_token,
    extract_token_from_request,
    set_auth_cookie,
    clear_auth_cookie,
    get_oauth_providers_status,
    create_oauth_state_token,
    verify_oauth_state_token,
    build_google_auth_url,
    build_github_auth_url,
    exchange_google_code,
    exchange_github_code,
)
from rag import (
    index_paper_pages,
    retrieve_relevant_passages,
    delete_paper_vectors,
    get_user_vector_stats,
)
from jobs import job_manager

PLOTS_DIR = Path(__file__).resolve().parent / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Perplexity Deep Research & Multi-Agent Enterprise Canvas")
app.mount("/output/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_authenticated_claims(request: Request) -> Optional[Dict[str, Any]]:
    """Extract and cryptographically verify JWT session claims from cookie or Bearer header."""
    token = extract_token_from_request(request)
    if not token:
        return None
    return decode_access_token(token)


def resolve_user_id(request: Request, explicit_user_id: Optional[str] = None) -> str:
    """Resolve active tenant strictly from verified JWT claims, falling back to isolated guest."""
    claims = get_authenticated_claims(request)
    if claims and claims.get("sub"):
        return str(claims["sub"])
    return "guest"



class CanvasRefineRequest(BaseModel):
    selection: str
    instruction: str
    context: str = ""
    gemini_api_key: Optional[str] = None


@app.post("/api/canvas/refine")
async def canvas_refine(req: CanvasRefineRequest):
    """OpenAI Canvas-style inline section refinement and mathematical fortification."""
    selection = req.selection.strip()
    instruction = req.instruction.strip()
    if not selection:
        return JSONResponse(status_code=400, content={"success": False, "error": "No text selection provided."})

    safe_hand = SafeHandAgentRunner(preferred_gemini_model=RESEARCHER_MODEL, api_key=req.gemini_api_key)
    prompt = (
        f"You are Dr. Marcus Vance, Senior Academic Editor at an elite theoretical research institute.\n"
        f"The user selected the following specific section of an academic research paper to refine:\n\n"
        f"=== SELECTED SECTION ===\n{selection}\n\n"
        f"=== SURROUNDING PAPER CONTEXT ===\n{req.context[:2500]}\n\n"
        f"=== USER REFINEMENT INSTRUCTION ===\n{instruction}\n\n"
        f"Task:\n"
        f"1. Refactor and rewrite the selected section addressing the user instruction with complete mathematical rigor, explicit derivations, and LaTeX equations ($...$ and $$...$$).\n"
        f"2. Preserve any existing citation badges [1], [2] where appropriate.\n"
        f"3. Return ONLY the drop-in replacement text for the selected section. Do not include conversational preambles or repeating text outside the selection."
    )

    refined_text, provider = safe_hand.generate(
        prompt,
        system_instruction="You are an elite academic editor specializing in localized section refactoring and mathematical proof fortification."
    )

    return {
        "success": True,
        "original": selection,
        "refined": refined_text.strip(),
        "provider": provider
    }


@app.get("/api/stream")
async def stream_agents(
    request: Request,
    prompt: str = "",
    client: Optional[str] = None,
    mode: str = "auto",
    engine: str = "gemini",
    session_id: Optional[str] = None,
    stream_id: Optional[str] = None,
    job_id: Optional[str] = None,
    paper_ids: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    user_id: Optional[str] = None
):
    """Server-Sent Events streaming endpoint backed by persistent JobQueue, StreamEventBus, Semantic RAG, and tenant DB."""
    active_user_id = resolve_user_id(request, user_id)
    storage = database.get_storage_backend()

    # 1. Detect Last-Event-ID for reconnection from either HTTP header or query param
    last_event_id: Optional[int] = None
    header_val = request.headers.get("last-event-id")
    if header_val and header_val.strip().isdigit():
        last_event_id = int(header_val.strip())
    elif request.query_params.get("last_event_id") and request.query_params.get("last_event_id").strip().isdigit():
        last_event_id = int(request.query_params.get("last_event_id").strip())

    # 2. Reconnection check: resolve channel by job_id, stream_id, or session_id
    existing_channel = None
    if job_id and not stream_id:
        job_rec = storage.get_research_job(job_id, user_id=active_user_id)
        if job_rec and job_rec.get("stream_id"):
            stream_id = job_rec["stream_id"]

    if stream_id:
        existing_channel = stream_bus.get_channel(stream_id)
    elif session_id and (last_event_id is not None or not prompt.strip()):
        active_sid = stream_bus.get_active_stream_for_session(session_id)
        if active_sid:
            existing_channel = stream_bus.get_channel(active_sid)
            if existing_channel:
                stream_id = active_sid

    # 2a. Handle reconnection without re-running agent computation
    if existing_channel:
        target_stream_id = existing_channel.stream_id

        async def reconnect_stream_generator():
            q = asyncio.Queue()
            existing_channel.subscribe(q)
            latest_seen = last_event_id if last_event_id is not None else 0
            try:
                missed = existing_channel.get_events_since(latest_seen)
                for ev in missed:
                    if ev.event_id > latest_seen:
                        latest_seen = ev.event_id
                        yield ev.raw

                if existing_channel.is_completed:
                    return

                while True:
                    event_obj = await q.get()
                    if event_obj is None:
                        break
                    if event_obj.event_id > latest_seen:
                        latest_seen = event_obj.event_id
                        yield event_obj.raw
            finally:
                existing_channel.unsubscribe(q)

        return StreamingResponse(
            reconnect_stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Stream-ID": target_stream_id,
            }
        )

    # 3. Enqueue a new persistent background research job on the worker pool
    if not prompt.strip():
        return JSONResponse(status_code=400, content={"error": "Prompt query parameter is required for a new research run."})

    loop = asyncio.get_running_loop()
    selected_pids = [pid.strip() for pid in paper_ids.split(",") if pid.strip()] if paper_ids else None
    enqueued = job_manager.enqueue_job(
        prompt=prompt,
        user_id=active_user_id,
        client_name=client,
        mode=mode,
        engine=engine,
        session_id=session_id,
        stream_id=stream_id,
        paper_ids=selected_pids,
        gemini_api_key=gemini_api_key,
        loop=loop,
    )
    new_stream_id = enqueued["stream_id"]
    new_job_id = enqueued["job_id"]
    channel = enqueued["channel"]

    # 4. Async HTTP Streaming Generator subscribed to channel
    async def event_stream_wrapper():
        q = asyncio.Queue()
        channel.subscribe(q)
        latest_seen = 0
        try:
            missed = channel.get_events_since(0)
            for ev in missed:
                if ev.event_id > latest_seen:
                    latest_seen = ev.event_id
                    yield ev.raw

            while True:
                event_obj = await q.get()
                if event_obj is None:
                    break
                if event_obj.event_id > latest_seen:
                    latest_seen = event_obj.event_id
                    yield event_obj.raw
        finally:
            channel.unsubscribe(q)

    return StreamingResponse(
        event_stream_wrapper(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Stream-ID": new_stream_id,
            "X-Job-ID": new_job_id,
        }
    )


@app.post("/api/stream/cancel")
async def cancel_stream_endpoint(request: Request):
    """Cancel an active agent research stream and mark any persistent job cancelled."""
    try:
        active_user_id = resolve_user_id(request)
        data = await request.json()
        target_sid = data.get("stream_id")
        target_job_id = data.get("job_id")
        target_sess = data.get("session_id")
        if target_job_id:
            job_manager.cancel_job(target_job_id, user_id=active_user_id)
            return {"success": True, "message": f"Job {target_job_id} cancelled."}
        if not target_sid and target_sess:
            target_sid = stream_bus.get_active_stream_for_session(target_sess)
        if target_sid:
            stream_bus.cancel_stream(target_sid)
            return {"success": True, "message": f"Stream {target_sid} cancelled."}
        return {"success": False, "message": "No active stream found."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


# =====================================================================
# Persistent Background Job Queue Endpoints
# =====================================================================

class JobSubmitRequest(BaseModel):
    prompt: str
    client: Optional[str] = None
    mode: str = "auto"
    engine: str = "gemini"
    session_id: Optional[str] = None
    paper_ids: Optional[List[str]] = None
    gemini_api_key: Optional[str] = None


@app.post("/api/jobs/submit")
async def submit_research_job(request: Request, req: JobSubmitRequest):
    """Enqueue a decoupled background research job and return immediately."""
    active_user_id = resolve_user_id(request)
    if not req.prompt.strip():
        return JSONResponse(status_code=400, content={"success": False, "error": "Prompt is required."})

    loop = asyncio.get_running_loop()
    res = job_manager.enqueue_job(
        prompt=req.prompt,
        user_id=active_user_id,
        client_name=req.client,
        mode=req.mode,
        engine=req.engine,
        session_id=req.session_id,
        paper_ids=req.paper_ids,
        gemini_api_key=req.gemini_api_key,
        loop=loop,
    )
    return {
        "success": True,
        "job_id": res["job_id"],
        "stream_id": res["stream_id"],
        "job": res["job"],
    }


@app.get("/api/jobs")
async def list_jobs_endpoint(request: Request, limit: int = 20):
    """List active & recent background research jobs for the authenticated user."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    jobs_list = storage.list_research_jobs(limit=limit, user_id=active_user_id)
    return {"jobs": jobs_list, "user_id": active_user_id}


@app.get("/api/jobs/{job_id}")
async def get_job_endpoint(request: Request, job_id: str):
    """Fetch status, progress percentage, and stage for a specific job."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    job = storage.get_research_job(job_id, user_id=active_user_id)
    if not job:
        return JSONResponse(status_code=404, content={"success": False, "error": "Job not found."})
    return {"success": True, "job": job}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job_endpoint(request: Request, job_id: str):
    """Cancel a queued or running background research job."""
    active_user_id = resolve_user_id(request)
    cancelled = job_manager.cancel_job(job_id, user_id=active_user_id)
    if not cancelled:
        return JSONResponse(status_code=404, content={"success": False, "error": "Job not found."})
    return {"success": True, "job_id": job_id, "status": "cancelled"}


@app.post("/api/upload-paper")
async def upload_paper(request: Request, file: UploadFile = File(...)):
    """Upload PDF paper, save text to tenant DB, and index page-level chunks into ChromaDB Vector RAG."""
    try:
        active_user_id = resolve_user_id(request)
        storage = database.get_storage_backend()
        if not file.filename.lower().endswith(".pdf"):
            return JSONResponse(status_code=400, content={"success": False, "error": "Only PDF files are supported."})

        file_bytes = await file.read()
        paper_id = str(uuid.uuid4())[:8]
        save_path = PAPERS_DIR / f"{paper_id}_{file.filename}"
        save_path.write_bytes(file_bytes)

        # Extract text page-by-page using pdfplumber (up to 100 pages)
        extracted_sections = []
        pages_for_rag = []
        page_count = 0
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            for idx, page in enumerate(pdf.pages[:100], 1):
                text = page.extract_text()
                if text and text.strip():
                    extracted_sections.append(f"--- Page {idx} ---\n{text.strip()}")
                    pages_for_rag.append((idx, text.strip()))

        full_text = "\n\n".join(extracted_sections)
        if not full_text.strip():
            full_text = f"[PDF loaded: {file.filename} ({page_count} pages). No extractable text stream detected.]"

        storage.save_uploaded_paper(
            paper_id=paper_id,
            filename=file.filename,
            page_count=page_count,
            text=full_text,
            user_id=active_user_id
        )

        # Index chunks into per-user ChromaDB vector store
        chunks_indexed = 0
        if pages_for_rag:
            chunks_indexed = index_paper_pages(
                user_id=active_user_id,
                paper_id=paper_id,
                filename=file.filename,
                pages=pages_for_rag,
            )

        return {
            "success": True,
            "paper": {
                "id": paper_id,
                "filename": file.filename,
                "page_count": page_count,
                "char_count": len(full_text),
                "chunks_indexed": chunks_indexed,
                "rag_indexed": chunks_indexed > 0,
                "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "user_id": active_user_id
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


class PaperSearchRequest(BaseModel):
    query: str
    paper_ids: Optional[List[str]] = None
    top_k: int = 6


@app.post("/api/papers/search")
async def search_papers_rag(request: Request, req: PaperSearchRequest):
    """Run semantic similarity search across the authenticated user's uploaded PDFs via ChromaDB."""
    active_user_id = resolve_user_id(request)
    if not req.query.strip():
        return JSONResponse(status_code=400, content={"success": False, "error": "Search query is required."})

    passages = retrieve_relevant_passages(
        user_id=active_user_id,
        query=req.query,
        paper_ids=req.paper_ids,
        top_k=min(max(1, req.top_k), 20),
    )
    return {
        "success": True,
        "query": req.query,
        "results": passages,
        "vector_stats": get_user_vector_stats(active_user_id),
    }


@app.get("/api/papers")
async def list_papers(request: Request):
    """List all uploaded reference research papers & vector store telemetry for the active user."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    papers_summary = storage.get_all_uploaded_papers(user_id=active_user_id)
    return {
        "papers": papers_summary,
        "vector_stats": get_user_vector_stats(active_user_id),
        "user_id": active_user_id,
    }


@app.delete("/api/papers/{paper_id}")
async def delete_paper(request: Request, paper_id: str):
    """Delete an uploaded reference paper and its ChromaDB vectors from user's isolated store."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    success = storage.delete_uploaded_paper(paper_id, user_id=active_user_id)
    delete_paper_vectors(active_user_id, paper_id)
    if success:
        return {"success": True, "message": "Paper and semantic vectors removed."}
    return JSONResponse(status_code=404, content={"success": False, "error": "Paper not found."})


@app.get("/api/sessions")
async def list_sessions(request: Request):
    """Retrieve persistent research sessions from user's isolated database."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    sessions_list = storage.get_all_sessions(limit=25, user_id=active_user_id)
    return {"sessions": sessions_list, "user_id": active_user_id}


@app.get("/api/session/{session_id}")
async def get_session(request: Request, session_id: str):
    """Retrieve prior research history and all turns for active session from user's isolated database."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    history = storage.get_session_history(session_id, limit=30, user_id=active_user_id)
    if not history:
        return {"exists": False, "turns": [], "last_research": "", "history_count": 0, "user_id": active_user_id}
    last_t = history[-1]
    return {
        "exists": True,
        "turns": history,
        "last_research": last_t.get("research", ""),
        "history_count": len(history),
        "user_id": active_user_id
    }


@app.delete("/api/session/{session_id}")
async def reset_session(request: Request, session_id: str):
    """Reset research session memory in user's isolated database."""
    active_user_id = resolve_user_id(request)
    storage = database.get_storage_backend()
    storage.reset_session(session_id, user_id=active_user_id)
    return {"success": True, "message": "Session research memory reset.", "user_id": active_user_id}


# =====================================================================
# Identity & Authentication Routes (bcrypt + Signed HttpOnly JWT + OAuth2)
# =====================================================================

class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/api/auth/signup")
async def auth_signup(req: SignupRequest):
    """Register a new user with bcrypt password hashing and issue signed HttpOnly JWT cookie."""
    try:
        storage = database.get_storage_backend()
        user = storage.create_user(req.name, req.email, req.password)
        token = create_access_token(user)
        resp = JSONResponse(
            content={
                "success": True,
                "user": user,
                "auth_mode": "jwt_httponly_cookie",
                "access_token": token,
            }
        )
        set_auth_cookie(resp, token)
        return resp
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"success": False, "error": str(ve)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": f"Registration error: {str(e)}"})


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest):
    """Authenticate credentials against bcrypt/upgraded hash and issue signed HttpOnly JWT cookie."""
    try:
        storage = database.get_storage_backend()
        user = storage.authenticate_user(req.email, req.password)
        token = create_access_token(user)
        resp = JSONResponse(
            content={
                "success": True,
                "user": user,
                "auth_mode": "jwt_httponly_cookie",
                "access_token": token,
            }
        )
        set_auth_cookie(resp, token)
        return resp
    except ValueError as ve:
        return JSONResponse(status_code=401, content={"success": False, "error": str(ve)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": f"Authentication error: {str(e)}"})


@app.post("/api/auth/logout")
async def auth_logout():
    """Terminate session cleanly by clearing the HttpOnly JWT cookie."""
    resp = JSONResponse(content={"success": True, "message": "Signed out cleanly."})
    clear_auth_cookie(resp)
    return resp


@app.get("/api/auth/me")
async def auth_me(request: Request):
    """Return cryptographically authenticated current user from JWT cookie / Bearer token."""
    claims = get_authenticated_claims(request)
    if not claims or not claims.get("sub"):
        return {"authenticated": False, "user": None, "auth_mode": "guest"}

    storage = database.get_storage_backend()
    user = storage.get_user_by_id(str(claims["sub"]))
    if not user:
        return {"authenticated": False, "user": None, "auth_mode": "guest"}

    return {
        "authenticated": True,
        "auth_mode": "jwt_httponly_cookie",
        "user": {
            "user_id": user["user_id"],
            "name": user["name"],
            "email": user["email"],
            "plan": user["plan"],
            "db_file": user.get("db_file") or f"{user['user_id']}.db",
        },
    }


@app.get("/api/auth/providers")
async def auth_providers():
    """Report supported OAuth2 and local cryptographic authentication providers."""
    return get_oauth_providers_status()


@app.get("/api/auth/oauth/{provider}/login")
async def oauth_login(request: Request, provider: str):
    """Redirect user to configured Google or GitHub OAuth2 consent screen."""
    provider_clean = provider.strip().lower()
    callback_url = str(request.base_url).rstrip("/") + f"/api/auth/oauth/{provider_clean}/callback"
    state = create_oauth_state_token(provider_clean)

    if provider_clean == "google":
        url = build_google_auth_url(callback_url, state)
    elif provider_clean == "github":
        url = build_github_auth_url(callback_url, state)
    else:
        return JSONResponse(status_code=400, content={"success": False, "error": "Unsupported OAuth provider."})

    if not url:
        return JSONResponse(
            status_code=501,
            content={
                "success": False,
                "error": f"{provider_clean.title()} OAuth2 is not configured yet. Set "
                         f"{provider_clean.upper()}_OAUTH_CLIENT_ID and {provider_clean.upper()}_OAUTH_CLIENT_SECRET in .env.",
            },
        )
    return RedirectResponse(url=url)


@app.get("/api/auth/oauth/{provider}/callback")
async def oauth_callback(request: Request, provider: str, code: str = "", state: str = ""):
    """Handle Google/GitHub OAuth2 callback, verify state, mint JWT cookie, and redirect home."""
    provider_clean = provider.strip().lower()
    if not code or not state or not verify_oauth_state_token(state, provider_clean):
        return JSONResponse(status_code=400, content={"success": False, "error": "Invalid or expired OAuth state."})

    callback_url = str(request.base_url).rstrip("/") + f"/api/auth/oauth/{provider_clean}/callback"
    try:
        if provider_clean == "google":
            profile = exchange_google_code(code, callback_url)
        elif provider_clean == "github":
            profile = exchange_github_code(code, callback_url)
        else:
            return JSONResponse(status_code=400, content={"success": False, "error": "Unsupported OAuth provider."})

        storage = database.get_storage_backend()
        user = storage.create_or_login_oauth_user(
            name=profile["name"],
            email=profile["email"],
            provider=provider_clean,
        )
        token = create_access_token(user)
        resp = RedirectResponse(url="/?oauth=success")
        set_auth_cookie(resp, token)
        return resp
    except Exception as exc:
        return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})


class PipelineRequest(BaseModel):
    prompt: str
    client_name: Optional[str] = None
    mode: Optional[str] = "auto"
    duration_minutes: Optional[int] = 30
    preferred_model: Optional[str] = None


class SendBriefRequest(BaseModel):
    recipient_email: str
    recipient_name: Optional[str] = "Colleague"
    topic: str
    research_content: str
    custom_note: Optional[str] = ""


@app.post("/api/send-brief")
async def send_brief(req: SendBriefRequest):
    """Synthesize a short, descriptive executive summary and main theme, then dispatch to receiver."""
    try:
        clean_email = req.recipient_email.strip()
        if not clean_email or "@" not in clean_email:
            return JSONResponse(status_code=400, content={"success": False, "error": "Invalid email address format."})

        recipient_name = req.recipient_name.strip() if req.recipient_name else "Colleague"
        topic = req.topic.strip() or "Research Brief"
        note_text = f"\nNote from Sender: {req.custom_note.strip()}\n" if req.custom_note and req.custom_note.strip() else ""

        # Safe-Hand LLM synthesis for a short, descriptive theme and summary
        safe_hand = SafeHandAgentRunner(preferred_gemini_model=EMAIL_MODEL)
        synth_prompt = (
            f"You are an Executive Briefing Specialist.\n"
            f"Topic: '{topic}'\n"
            f"Research Findings Content:\n{req.research_content[:2500]}\n\n"
            f"Receiver Name: {recipient_name}\n"
            f"Receiver Email: {clean_email}\n"
            f"{note_text}\n"
            f"TASK:\n"
            f"Write a SHORT but DESCRIPTIVE executive email summary capturing the CORE THEME and KEY TAKEAWAYS of this research.\n\n"
            f"FORMAT GUIDELINES:\n"
            f"- Line 1 MUST start with: 'SUBJECT: Executive Brief: [Core Theme in 4-8 words]'\n"
            f"- Greeting: 'Dear {recipient_name},' (or 'Hi {recipient_name},')\n"
            f"- Section 1: Main Theme & Context (2-3 crisp sentences summarizing the big picture and state of play)\n"
            f"- Section 2: Key Takeaways (3 distinct bullet points with data, features, or benchmarks)\n"
            f"- Section 3: Bottom Line / Strategic Next Step (1 punchy closing sentence)\n"
            f"- Sign-off: 'Best regards,\nEnterprise Research Intelligence'"
        )

        generated_raw, provider = safe_hand.generate(
            synth_prompt,
            system_instruction="You are an Executive Briefing Specialist. Create a concise, high-impact research brief email."
        )

        # Parse Subject and Body
        subject = f"Executive Brief: Strategic Insights on {topic[:40]}"
        body = generated_raw.strip()

        if "SUBJECT:" in body:
            parts = body.split("\n", 1)
            first_line = parts[0].strip()
            subject = first_line.replace("SUBJECT:", "").strip()
            body = parts[1].strip() if len(parts) > 1 else body

        # Stage to disk
        email_path = OUTPUT_DIR / "draft_email.txt"
        staged_content = (
            f"TO: {recipient_name} <{clean_email}>\n"
            f"SUBJECT: {subject}\n"
            f"{'='*60}\n\n"
            f"{body}\n\n"
            f"{'='*60}\n"
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Provider: {provider}\n"
        )
        email_path.write_text(staged_content, encoding="utf-8")

        # Append to historical dispatched briefs
        briefs_file = OUTPUT_DIR / "dispatched_briefs.json"
        dispatched_list = []
        if briefs_file.exists():
            try:
                dispatched_list = json.loads(briefs_file.read_text(encoding="utf-8"))
            except Exception:
                dispatched_list = []

        dispatched_record = {
            "recipient_email": clean_email,
            "recipient_name": recipient_name,
            "topic": topic,
            "subject": subject,
            "body": body,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "provider": provider
        }
        dispatched_list.insert(0, dispatched_record)
        briefs_file.write_text(json.dumps(dispatched_list[:30], indent=2), encoding="utf-8")

        # SMTP Live Sending check
        smtp_host = os.getenv("SMTP_HOST")
        smtp_port = int(os.getenv("SMTP_PORT", 587))
        smtp_user = os.getenv("SMTP_USER")
        smtp_pass = os.getenv("SMTP_PASSWORD") or os.getenv("SMTP_PASS")
        sent_live = False
        smtp_notice = "Brief synthesized and staged for review."

        if smtp_host and smtp_user and smtp_pass:
            try:
                msg = MIMEMultipart()
                msg["From"] = smtp_user
                msg["To"] = clean_email
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "plain", "utf-8"))

                with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
                sent_live = True
                smtp_notice = f"Successfully transmitted live email via SMTP to {clean_email}."
            except Exception as e:
                smtp_notice = f"SMTP notice ({e}); saved to staged queue."

        # Generate pre-filled mailto link for seamless local/client dispatch
        mailto_url = f"mailto:{clean_email}?subject={quote(subject)}&body={quote(body)}"

        return {
            "success": True,
            "recipient_email": clean_email,
            "recipient_name": recipient_name,
            "subject": subject,
            "brief": body,
            "provider": provider,
            "sent_live": sent_live,
            "notice": smtp_notice,
            "mailto_url": mailto_url,
            "timestamp": datetime.now().strftime("%I:%M %p")
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.get("/api/status")
async def get_status(request: Request):
    """System health, model configuration, storage, RAG, auth, and job queue telemetry."""
    active_user_id = resolve_user_id(request)
    return {
        "status": "online",
        "gemini_key_configured": is_live_key_configured(),
        "models": {
            "researcher": RESEARCHER_MODEL,
            "email": EMAIL_MODEL,
            "scheduler": SCHEDULER_MODEL,
        },
        "storage": database.get_storage_info(),
        "auth": get_oauth_providers_status(),
        "rag": get_user_vector_stats(active_user_id),
        "job_queue": {
            "engine": "Persistent ThreadPoolExecutor + Redis/SSE Bus",
            "max_workers": 4,
            "redis_configured": bool(os.getenv("REDIS_URL")),
        },
        "safe_hand_failover": {
            "enabled": True,
            "primary": f"Google Gemini ({RESEARCHER_MODEL})",
            "tier2_fallback": "Free Serverless AI (Zero-Cost OpenAI/Llama)",
            "tier3_fallback": "Dynamic Context-Aware Synthesis Engine",
            "status": "Operational & Active"
        }
    }


@app.get("/api/artifacts")
async def get_artifacts():
    """Retrieve staged email and calendar invite artifacts."""
    email_path = OUTPUT_DIR / "draft_email.txt"
    calendar_path = OUTPUT_DIR / "calendar_invite.json"

    email_content = email_path.read_text(encoding="utf-8") if email_path.exists() else ""
    calendar_data = json.loads(calendar_path.read_text(encoding="utf-8")) if calendar_path.exists() else {}

    return {
        "email": email_content,
        "calendar": calendar_data,
    }


@app.post("/api/export/markdown")
async def export_markdown(request: Request):
    """Export current research report as a formatted Markdown (.md) download."""
    data = await request.json()
    content = data.get("content", "# Research Intelligence Report\nNo content available.")
    title = data.get("title", "research_report")
    clean_title = "".join(c for c in title if c.isalnum() or c in ("-", "_")).strip() or "research_report"

    return Response(
        content=content,
        media_type="text/markdown",
        headers={"Content-Disposition": f"attachment; filename={clean_title[:30]}.md"}
    )


class SimulationRerunRequest(BaseModel):
    d_noise: float = 0.5
    gamma_curvature: float = 1.0
    tau_relax: float = 1.0
    t_max: float = 5.0
    topic: Optional[str] = "Thermodynamic Attractor Simulation"


@app.post("/api/simulation/rerun")
async def rerun_simulation(req: SimulationRerunRequest):
    """Re-execute numerical differential equations with adjusted parameter regimes in real time."""
    try:
        plot_id = f"sim_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        plot_file = PLOTS_DIR / f"{plot_id}.png"

        script = f"""import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import odeint

D = {req.d_noise}
gamma = {req.gamma_curvature}
tau = {req.tau_relax}
t_max = {req.t_max}

def model(x, t):
    return -gamma * x * (x**2 - 1.0) / tau

t = np.linspace(0, t_max, 300)
trajectories = []
for x0 in [-1.6, -0.9, -0.2, 0.2, 0.9, 1.6]:
    sol = odeint(model, x0, t)
    trajectories.append((x0, sol))

plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=150, facecolor='#090c12')
ax1.set_facecolor('#090c12')
ax2.set_facecolor('#090c12')

colors = ['#f43f5e', '#fb923c', '#eab308', '#22d3ee', '#38bdf8', '#818cf8']
for idx, (x0, sol) in enumerate(trajectories):
    ax1.plot(t, sol, label=f"x0={{x0}}", color=colors[idx % len(colors)], linewidth=1.8, alpha=0.9)
ax1.set_title(f"Attractor Relaxation (gamma={{gamma}}, tau={{tau}})", fontsize=9.5, color='#22d3ee', fontweight='bold')
ax1.set_xlabel("Time t (arb. units)", fontsize=8, color='#94a3b8')
ax1.set_ylabel("State Variable x(t)", fontsize=8, color='#94a3b8')
ax1.grid(True, alpha=0.15, color='#334155')

j_curr = np.linspace(0.1, 3.0, 100)
sigma_bound = (j_curr**2) / (2.0 * max(0.01, D))
ax2.plot(j_curr, sigma_bound, color='#34d399', linewidth=2.0, label="TUR: Sigma >= J^2 / 2D")
ax2.fill_between(j_curr, sigma_bound, sigma_bound * 1.5, color='#34d399', alpha=0.15)
ax2.set_title(f"TUR Bound: Precision vs Dissipation (D={{D}})", fontsize=9.5, color='#34d399', fontweight='bold')
ax2.set_xlabel("Dynamical Current J", fontsize=8, color='#94a3b8')
ax2.set_ylabel("Entropy Dissipation Rate Sigma", fontsize=8, color='#94a3b8')
ax2.grid(True, alpha=0.15, color='#334155')

plt.tight_layout()
plt.savefig(r"{str(plot_file)}", dpi=150, bbox_inches='tight', facecolor='#090c12')
plt.close()
"""
        sandbox_res = SecureSandboxRunner.execute(script, plot_destination=plot_file)

        if not sandbox_res["success"]:
            err_msg = sandbox_res.get("error") or sandbox_res.get("stderr") or "Simulation execution failed."
            status_code = 403 if sandbox_res.get("returncode") == 403 else 500
            return JSONResponse(status_code=status_code, content={"success": False, "error": f"Sandbox security rejection: {err_msg}"})

        if plot_file.exists():
            img_bytes = plot_file.read_bytes()
            b64_str = f"data:image/png;base64,{base64.b64encode(img_bytes).decode('utf-8')}"
            min_entropy = round(1.0 / (2.0 * max(0.01, req.d_noise)), 3)
            return {
                "success": True,
                "plot_path": f"output/plots/{plot_id}.png",
                "plot_base64": b64_str,
                "caption": f"Adjusted Langevin Trajectory: D={req.d_noise}, gamma={req.gamma_curvature}, tau={req.tau_relax}",
                "metrics": [
                    f"Thermal Noise D: {req.d_noise}",
                    f"Curvature gamma: {req.gamma_curvature}",
                    f"Min Entropy Dissipation: {min_entropy} k_B/s",
                    f"Relaxation Time: {req.tau_relax}s"
                ]
            }
        else:
            return JSONResponse(status_code=500, content={"success": False, "error": f"Plot generation error: {sandbox_res.get('stderr')}"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.post("/api/export/latex")
async def export_latex(request: Request):
    """Export academic paper as a publication-grade LaTeX .tex document with amsmath & bibtex citations."""
    data = await request.json()
    markdown_text = data.get("content", "")
    title = data.get("title", "Epistemic Research Synthesis")
    clean_title = "".join(c for c in title if c.isalnum() or c in ("-", "_")).strip() or "paper"

    latex_body = markdown_text
    latex_body = re.sub(r'^# (.*?)$', r'\\section{\1}', latex_body, flags=re.MULTILINE)
    latex_body = re.sub(r'^## (.*?)$', r'\\subsection{\1}', latex_body, flags=re.MULTILINE)
    latex_body = re.sub(r'^### (.*?)$', r'\\subsubsection{\1}', latex_body, flags=re.MULTILINE)
    latex_body = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', latex_body)
    latex_body = re.sub(r'\*(.*?)\*', r'\\textit{\1}', latex_body)
    latex_body = re.sub(r'\[(\d+)\]', r'\\cite{ref\1}', latex_body)

    full_tex = (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage{amsmath,amssymb,amsfonts,bm}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{hyperref}\n"
        "\\usepackage{geometry}\n"
        "\\geometry{margin=1in}\n\n"
        f"\\title{{{title}}}\n"
        "\\author{Autonomous Deep Research Multi-Agent Engine \\and Dr. Marcus Vance \\and Prof. Elena Rostova}\n"
        "\\date{\\today}\n\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        f"{latex_body}\n\n"
        "\\end{document}\n"
    )

    return Response(
        content=full_tex,
        media_type="application/x-tex",
        headers={"Content-Disposition": f"attachment; filename={clean_title[:30]}.tex"}
    )


@app.post("/api/export/bibtex")
async def export_bibtex(request: Request):
    """Export bibliography citations in standard BibTeX format."""
    data = await request.json()
    sources = data.get("sources", [])
    bib_entries = []
    for idx, s in enumerate(sources, 1):
        src_id = s.get("id", idx)
        title = s.get("title", "Scientific Literature").replace("{", "").replace("}", "")
        url = s.get("url", "")
        domain = s.get("domain", "arxiv.org")
        authors = s.get("authors", "Deep Research Consortium")
        entry = (
            f"@article{{ref{src_id},\n"
            f"  title = {{{{{title}}}}},\n"
            f"  author = {{{authors}}},\n"
            f"  journal = {{{domain}}},\n"
            f"  url = {{{url}}},\n"
            f"  year = {{2024}}\n"
            f"}}"
        )
        bib_entries.append(entry)

    bib_content = "\n\n".join(bib_entries) if bib_entries else "@misc{epistemic_sources,\n  title={Deep Research Catalog}\n}"
    return Response(
        content=bib_content,
        media_type="text/plain",
        headers={"Content-Disposition": "attachment; filename=references.bib"}
    )


@app.get("/api/download/ics")
async def download_ics():
    """Generate and download a standard RFC 5545 .ics iCalendar file."""
    calendar_path = OUTPUT_DIR / "calendar_invite.json"
    title = "Strategic Review Session"
    client_name = "Client Stakeholder"
    
    if calendar_path.exists():
        try:
            data = json.loads(calendar_path.read_text(encoding="utf-8"))
            title = data.get("title", title)
            attendees = data.get("attendees", [])
            if attendees and isinstance(attendees, list):
                client_name = attendees[0].get("name", client_name)
        except Exception:
            pass

    ics_content = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Enterprise AI Multi-Agent//EN\r\n"
        "CALSCALE:GREGORIAN\r\n"
        "METHOD:REQUEST\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:meeting-research-review-001@enterprise.ai\r\n"
        "DTSTAMP:20261020T120000Z\r\n"
        "DTSTART:20261027T150000Z\r\n"
        "DTEND:20261027T153000Z\r\n"
        f"SUMMARY:{title}\r\n"
        f"DESCRIPTION:Executive briefing with {client_name}.\\nGenerated autonomously by Perplexity Deep Research Engine.\\n\r\n"
        "STATUS:CONFIRMED\r\n"
        "LOCATION:Google Meet / Zoom Virtual Conference\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )

    return Response(
        content=ics_content,
        media_type="text/calendar",
        headers={"Content-Disposition": "attachment; filename=meeting_invite.ics"}
    )


@app.post("/api/run")
async def run_agents(req: PipelineRequest):
    """Execute the multi-agent pipeline and return deliverables."""
    try:
        context = run_pipeline(req.prompt)
        email_path = OUTPUT_DIR / "draft_email.txt"
        calendar_path = OUTPUT_DIR / "calendar_invite.json"

        email_content = email_path.read_text(encoding="utf-8") if email_path.exists() else context.get("email_output", "")
        calendar_data = {}
        if calendar_path.exists():
            try:
                calendar_data = json.loads(calendar_path.read_text(encoding="utf-8"))
            except Exception:
                calendar_data = {"raw": calendar_path.read_text(encoding="utf-8")}

        return {
            "success": True,
            "prompt": req.prompt,
            "active_provider": context.get("active_provider", "Google Gemini & Free Safe-Hand"),
            "research": context.get("research_output", ""),
            "email": email_content,
            "email_subject": context.get("email_subject", "Strategic Review: Deep Research Analysis"),
            "calendar": calendar_data,
            "hooks": {
                "audio_agent": context.get("audio_briefing_available", True),
                "video_agent": context.get("video_presentation_available", True)
            }
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the modern Perplexity-style deep research UI."""
    html_path = Path(__file__).parent / "templates" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>UI template loading...</h1>"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"[*] Starting Perplexity Deep Research UI on http://{host}:{port}")
    uvicorn.run("app:app", host=host, port=port, reload=True)
