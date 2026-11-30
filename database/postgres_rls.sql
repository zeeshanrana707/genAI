-- ============================================================================
-- Antigravity Epistemic Engine — PostgreSQL + Row-Level Security (RLS) Schema
-- Activate by setting DATABASE_URL=postgresql://user:pass@host:5432/epistemic
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Master User Identity Registry (Shared)
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    plan TEXT NOT NULL DEFAULT 'Pro',
    db_file TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_pg_users_email ON users (LOWER(email));

-- Tenant-Isolated Sessions
CREATE TABLE IF NOT EXISTS sessions (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, session_id)
);

-- Tenant-Isolated Conversational Turns
CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    research TEXT,
    sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    deliverables_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    plot_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (user_id, session_id) REFERENCES sessions(user_id, session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pg_turns_tenant_session ON turns (user_id, session_id, created_at);

-- Tenant-Isolated Uploaded Papers
CREATE TABLE IF NOT EXISTS uploaded_papers (
    paper_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    text TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pg_papers_tenant ON uploaded_papers (user_id, uploaded_at DESC);

-- Tenant-Isolated Persistent Background Research Jobs
CREATE TABLE IF NOT EXISTS research_jobs (
    job_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    stream_id TEXT,
    session_id TEXT,
    prompt TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'auto',
    engine TEXT NOT NULL DEFAULT 'gemini',
    status TEXT NOT NULL DEFAULT 'queued',
    progress INTEGER NOT NULL DEFAULT 0,
    current_stage TEXT,
    error TEXT,
    result_summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_pg_jobs_tenant ON research_jobs (user_id, created_at DESC);

-- ============================================================================
-- Enforce Strict Row-Level Security (RLS) per Authenticated Tenant
-- Transaction Context Set via: SET LOCAL app.current_user_id = '<user_id>';
-- ============================================================================

ALTER TABLE sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE sessions FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_sessions ON sessions;
CREATE POLICY tenant_isolation_sessions ON sessions
    USING (user_id = current_setting('app.current_user_id', true))
    WITH CHECK (user_id = current_setting('app.current_user_id', true));

ALTER TABLE turns ENABLE ROW LEVEL SECURITY;
ALTER TABLE turns FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_turns ON turns;
CREATE POLICY tenant_isolation_turns ON turns
    USING (user_id = current_setting('app.current_user_id', true))
    WITH CHECK (user_id = current_setting('app.current_user_id', true));

ALTER TABLE uploaded_papers ENABLE ROW LEVEL SECURITY;
ALTER TABLE uploaded_papers FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_papers ON uploaded_papers;
CREATE POLICY tenant_isolation_papers ON uploaded_papers
    USING (user_id = current_setting('app.current_user_id', true))
    WITH CHECK (user_id = current_setting('app.current_user_id', true));

ALTER TABLE research_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE research_jobs FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_jobs ON research_jobs;
CREATE POLICY tenant_isolation_jobs ON research_jobs
    USING (user_id = current_setting('app.current_user_id', true))
    WITH CHECK (user_id = current_setting('app.current_user_id', true));
