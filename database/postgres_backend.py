"""PostgreSQL + Row-Level Security (RLS) Storage Adapter.

Enforces tenant isolation inside PostgreSQL by binding `SET LOCAL app.current_user_id`
inside every database transaction before running queries against RLS-protected tables.
Activates automatically when DATABASE_URL=postgresql://... is configured.
"""

import os
import json
import secrets
import uuid
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Any, List, Optional

from database.db import hash_password, verify_password


class PostgresRLSBackend:
    """Repository implementation backed by PostgreSQL with Row-Level Security (RLS)."""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self._psycopg = self._import_driver()
        self.init_schema()

    @staticmethod
    def _import_driver():
        try:
            import psycopg
            from psycopg.rows import dict_row
            return psycopg, dict_row
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is configured for PostgreSQL, but 'psycopg' is not installed. "
                "Install it with: pip install 'psycopg[binary]'"
            ) from exc

    @contextmanager
    def tenant_tx(self, user_id: Optional[str]):
        """Open a PostgreSQL transaction scoped strictly to user_id via SET LOCAL RLS."""
        psycopg, dict_row = self._psycopg
        tenant = (user_id or "guest").strip() or "guest"
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT set_config('app.current_user_id', %s, true)", (tenant,))
                yield cur
            conn.commit()

    def init_schema(self) -> None:
        """Apply DDL and RLS policies from database/postgres_rls.sql idempotently."""
        sql_path = Path(__file__).resolve().parent / "postgres_rls.sql"
        ddl = sql_path.read_text(encoding="utf-8")
        psycopg, dict_row = self._psycopg
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    # -----------------------------------------------------------------
    # Sessions & Turns
    # -----------------------------------------------------------------
    def save_turn(
        self,
        session_id: str,
        turn_id: str,
        prompt: str,
        research: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        deliverables: Optional[Dict[str, Any]] = None,
        plot_path: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        tenant = user_id or "guest"
        with self.tenant_tx(tenant) as cur:
            cur.execute(
                """
                INSERT INTO sessions (user_id, session_id, created_at, updated_at)
                VALUES (%s, %s, NOW(), NOW())
                ON CONFLICT (user_id, session_id) DO UPDATE SET updated_at = NOW()
                """,
                (tenant, session_id),
            )
            cur.execute(
                """
                INSERT INTO turns
                    (turn_id, user_id, session_id, prompt, research, sources_json, deliverables_json, plot_path, created_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, NOW())
                ON CONFLICT (turn_id) DO UPDATE SET
                    research = EXCLUDED.research,
                    sources_json = EXCLUDED.sources_json,
                    deliverables_json = EXCLUDED.deliverables_json,
                    plot_path = EXCLUDED.plot_path
                """,
                (
                    turn_id,
                    tenant,
                    session_id,
                    prompt,
                    research,
                    json.dumps(sources or []),
                    json.dumps(deliverables or {}),
                    plot_path,
                ),
            )

    def get_session_history(
        self, session_id: str, limit: int = 10, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self.tenant_tx(user_id) as cur:
            cur.execute(
                """
                SELECT turn_id, prompt, research, sources_json, deliverables_json, plot_path, created_at
                FROM turns
                WHERE session_id = %s
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (session_id, limit),
            )
            rows = cur.fetchall()
            return [
                {
                    "turn_id": r["turn_id"],
                    "prompt": r["prompt"],
                    "research": r["research"] or "",
                    "sources": r["sources_json"] or [],
                    "deliverables": r["deliverables_json"] or {},
                    "plot_path": r["plot_path"],
                    "timestamp": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
                }
                for r in rows
            ]

    def get_all_sessions(self, limit: int = 25, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.tenant_tx(user_id) as cur:
            cur.execute(
                """
                SELECT s.session_id, s.created_at, s.updated_at,
                       COUNT(t.turn_id) as turn_count,
                       (SELECT prompt FROM turns t2 WHERE t2.session_id = s.session_id ORDER BY t2.created_at ASC LIMIT 1) as first_prompt
                FROM sessions s
                JOIN turns t ON s.session_id = t.session_id
                GROUP BY s.user_id, s.session_id, s.created_at, s.updated_at
                ORDER BY s.updated_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            return [
                {
                    "session_id": r["session_id"],
                    "first_prompt": r["first_prompt"] or "Research Thread",
                    "turn_count": r["turn_count"],
                    "updated_at": r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"]),
                }
                for r in cur.fetchall()
            ]

    def reset_session(self, session_id: str, user_id: Optional[str] = None) -> None:
        with self.tenant_tx(user_id) as cur:
            cur.execute("DELETE FROM turns WHERE session_id = %s", (session_id,))
            cur.execute("DELETE FROM sessions WHERE session_id = %s", (session_id,))

    # -----------------------------------------------------------------
    # Papers
    # -----------------------------------------------------------------
    def save_uploaded_paper(
        self, paper_id: str, filename: str, page_count: int, text: str, user_id: Optional[str] = None
    ) -> None:
        tenant = user_id or "guest"
        with self.tenant_tx(tenant) as cur:
            cur.execute(
                """
                INSERT INTO uploaded_papers (paper_id, user_id, filename, page_count, text, uploaded_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                ON CONFLICT (paper_id) DO UPDATE SET
                    filename = EXCLUDED.filename,
                    page_count = EXCLUDED.page_count,
                    text = EXCLUDED.text
                """,
                (paper_id, tenant, filename, page_count, text),
            )

    def get_all_uploaded_papers(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.tenant_tx(user_id) as cur:
            cur.execute(
                """
                SELECT paper_id, filename, page_count, uploaded_at, LENGTH(text) as char_count
                FROM uploaded_papers
                ORDER BY uploaded_at DESC
                """
            )
            return [
                {
                    "id": r["paper_id"],
                    "filename": r["filename"],
                    "page_count": r["page_count"],
                    "uploaded_at": r["uploaded_at"].isoformat() if hasattr(r["uploaded_at"], "isoformat") else str(r["uploaded_at"]),
                    "char_count": r["char_count"],
                }
                for r in cur.fetchall()
            ]

    def get_uploaded_paper_texts(self, paper_ids: List[str], user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not paper_ids:
            return []
        with self.tenant_tx(user_id) as cur:
            cur.execute(
                """
                SELECT paper_id, filename, page_count, text
                FROM uploaded_papers
                WHERE paper_id = ANY(%s)
                """,
                (paper_ids,),
            )
            return [
                {
                    "id": r["paper_id"],
                    "filename": r["filename"],
                    "page_count": r["page_count"],
                    "text": r["text"],
                }
                for r in cur.fetchall()
            ]

    def delete_uploaded_paper(self, paper_id: str, user_id: Optional[str] = None) -> bool:
        with self.tenant_tx(user_id) as cur:
            cur.execute("DELETE FROM uploaded_papers WHERE paper_id = %s", (paper_id,))
            return cur.rowcount > 0

    # -----------------------------------------------------------------
    # Persistent Background Research Jobs
    # -----------------------------------------------------------------
    def create_research_job(
        self,
        job_id: str,
        prompt: str,
        session_id: Optional[str] = None,
        stream_id: Optional[str] = None,
        mode: str = "auto",
        engine: str = "gemini",
        status: str = "queued",
        current_stage: str = "Queued for worker execution",
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        tenant = user_id or "guest"
        with self.tenant_tx(tenant) as cur:
            cur.execute(
                """
                INSERT INTO research_jobs
                    (job_id, user_id, stream_id, session_id, prompt, mode, engine, status, progress, current_stage, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 0, %s, NOW(), NOW())
                """,
                (job_id, tenant, stream_id, session_id, prompt, mode, engine, status, current_stage),
            )
        return self.get_research_job(job_id, user_id=tenant) or {}

    def update_research_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        current_stage: Optional[str] = None,
        stream_id: Optional[str] = None,
        error: Optional[str] = None,
        result_summary: Optional[str] = None,
        completed: bool = False,
        user_id: Optional[str] = None,
    ) -> None:
        sets = ["updated_at = NOW()"]
        params: List[Any] = []
        if status is not None:
            sets.append("status = %s")
            params.append(status)
        if progress is not None:
            sets.append("progress = %s")
            params.append(max(0, min(100, int(progress))))
        if current_stage is not None:
            sets.append("current_stage = %s")
            params.append(current_stage)
        if stream_id is not None:
            sets.append("stream_id = %s")
            params.append(stream_id)
        if error is not None:
            sets.append("error = %s")
            params.append(error)
        if result_summary is not None:
            sets.append("result_summary = %s")
            params.append(result_summary[:1500])
        if completed:
            sets.append("completed_at = NOW()")

        params.append(job_id)
        with self.tenant_tx(user_id) as cur:
            cur.execute(f"UPDATE research_jobs SET {', '.join(sets)} WHERE job_id = %s", params)

    def get_research_job(self, job_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.tenant_tx(user_id) as cur:
            cur.execute("SELECT * FROM research_jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            return self._serialize_row(row) if row else None

    def list_research_jobs(self, limit: int = 20, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.tenant_tx(user_id) as cur:
            cur.execute("SELECT * FROM research_jobs ORDER BY created_at DESC LIMIT %s", (limit,))
            return [self._serialize_row(r) for r in cur.fetchall()]

    @staticmethod
    def _serialize_row(row: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in dict(row).items():
            out[k] = v.isoformat() if hasattr(v, "isoformat") else v
        return out

    # -----------------------------------------------------------------
    # Users
    # -----------------------------------------------------------------
    def create_user(self, name: str, email: str, password: str, plan: str = "Pro") -> Dict[str, Any]:
        name_clean = name.strip()
        email_clean = email.strip().lower()
        if not name_clean:
            raise ValueError("Full name is required.")
        if not email_clean or "@" not in email_clean:
            raise ValueError("A valid email address is required.")
        if not password or len(password) < 4:
            raise ValueError("Password must be at least 4 characters long.")

        user_id = str(uuid.uuid4())
        pwd_hash = hash_password(password)
        with self.tenant_tx(user_id) as cur:
            cur.execute("SELECT user_id FROM users WHERE LOWER(email) = %s", (email_clean,))
            if cur.fetchone():
                raise ValueError("An account with this email address already exists.")
            cur.execute(
                """
                INSERT INTO users (user_id, name, email, password_hash, plan, db_file, created_at, last_login)
                VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
                """,
                (user_id, name_clean, email_clean, pwd_hash, plan, "postgresql_rls"),
            )
        return {
            "user_id": user_id,
            "name": name_clean,
            "email": email_clean,
            "plan": plan,
            "db_file": "postgresql_rls",
        }

    def authenticate_user(self, email: str, password: str) -> Dict[str, Any]:
        email_clean = email.strip().lower()
        if not email_clean or not password:
            raise ValueError("Email and password are required.")

        with self.tenant_tx("system") as cur:
            cur.execute("SELECT * FROM users WHERE LOWER(email) = %s", (email_clean,))
            row = cur.fetchone()
            if not row:
                raise ValueError("Account not found. Please check your email or sign up first.")
            if not verify_password(password, row["password_hash"]):
                raise ValueError("Incorrect password. Please try again.")
            cur.execute("UPDATE users SET last_login = NOW() WHERE user_id = %s", (row["user_id"],))
            return {
                "user_id": row["user_id"],
                "name": row["name"],
                "email": row["email"],
                "plan": row["plan"],
                "db_file": "postgresql_rls",
            }

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.tenant_tx("system") as cur:
            cur.execute(
                "SELECT user_id, name, email, plan, db_file, created_at, last_login FROM users WHERE user_id = %s",
                (user_id,),
            )
            row = cur.fetchone()
            return self._serialize_row(row) if row else None

    def create_or_login_oauth_user(self, name: str, email: str, provider: str = "oauth", plan: str = "Pro") -> Dict[str, Any]:
        email_clean = email.strip().lower()
        name_clean = (name or email_clean.split("@")[0]).strip()
        with self.tenant_tx("system") as cur:
            cur.execute("SELECT * FROM users WHERE LOWER(email) = %s", (email_clean,))
            row = cur.fetchone()
            if row:
                cur.execute("UPDATE users SET last_login = NOW() WHERE user_id = %s", (row["user_id"],))
                return {
                    "user_id": row["user_id"],
                    "name": row["name"],
                    "email": row["email"],
                    "plan": row["plan"],
                    "db_file": "postgresql_rls",
                    "oauth_provider": provider,
                }
            user_id = str(uuid.uuid4())
            pwd_hash = hash_password(secrets.token_urlsafe(32))
            cur.execute(
                """
                INSERT INTO users (user_id, name, email, password_hash, plan, db_file, created_at, last_login)
                VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
                """,
                (user_id, name_clean, email_clean, pwd_hash, plan, "postgresql_rls"),
            )
            return {
                "user_id": user_id,
                "name": name_clean,
                "email": email_clean,
                "plan": plan,
                "db_file": "postgresql_rls",
                "oauth_provider": provider,
            }
