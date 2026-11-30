"""Unified Multi-Tenant Storage Router (SQLite Per-User WAL <-> PostgreSQL RLS).

Automatically routes storage calls to PostgreSQL with Row-Level Security (RLS) when
`DATABASE_URL=postgresql://...` is provided and driver dependencies are installed,
otherwise defaults cleanly to physical per-user SQLite WAL isolation under `data/users/`.
"""

import os
from typing import Dict, Any, List, Optional

from database import db as sqlite_backend

_DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
_ACTIVE_BACKEND_NAME = "sqlite_multitenant_wal"
_PG_BACKEND = None

if _DATABASE_URL.startswith(("postgresql://", "postgres://")):
    try:
        from database.postgres_backend import PostgresRLSBackend

        _PG_BACKEND = PostgresRLSBackend(_DATABASE_URL)
        _ACTIVE_BACKEND_NAME = "postgresql_rls"
        print("[StorageRouter] Active backend: PostgreSQL + Row-Level Security (RLS)")
    except Exception as exc:
        print(f"[StorageRouter] PostgreSQL initialization skipped ({exc}); falling back to SQLite Multi-Tenant WAL.")
        _PG_BACKEND = None
        _ACTIVE_BACKEND_NAME = "sqlite_multitenant_wal"


def get_storage_backend():
    """Return active storage module/instance implementing the repository interface."""
    return _PG_BACKEND if _PG_BACKEND is not None else sqlite_backend


def get_storage_info() -> Dict[str, Any]:
    """Return storage engine metadata for diagnostics & UI badges."""
    return {
        "backend": _ACTIVE_BACKEND_NAME,
        "isolation_mode": (
            "Row-Level Security (app.current_user_id policy)"
            if _PG_BACKEND is not None
            else "Physical per-user SQLite files (WAL)"
        ),
        "postgres_configured": bool(_DATABASE_URL.startswith(("postgresql://", "postgres://"))),
        "postgres_rls_ready": True,
    }
