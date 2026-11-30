"""JWT Session Tokens, HTTP-Only Cookie Helpers, and OAuth2 Integration.

Replaces raw client-supplied user_id headers with cryptographically signed HS256 JWTs
stored in HttpOnly cookies, plus configurable Google/GitHub OAuth2 providers.
"""

import os
import secrets
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional
from urllib.parse import urlencode

import jwt
import requests
from fastapi import Request, Response


ACCESS_TOKEN_COOKIE = "antigravity_access_token"
JWT_ALGORITHM = "HS256"
TOKEN_TTL_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "168"))  # 7 days
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SECRET_FILE = DATA_DIR / ".jwt_secret"


def _load_or_create_jwt_secret() -> str:
    """Resolve JWT signing secret from environment or persist a local secret key."""
    env_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if env_secret and len(env_secret) >= 32:
        return env_secret

    if SECRET_FILE.exists():
        stored = SECRET_FILE.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored

    generated = secrets.token_urlsafe(48)
    SECRET_FILE.write_text(generated, encoding="utf-8")
    return generated


JWT_SECRET_KEY = _load_or_create_jwt_secret()


def create_access_token(user: Dict[str, Any], expires_hours: int = TOKEN_TTL_HOURS) -> str:
    """Sign an HS256 JWT containing verified user identity claims."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user["user_id"]),
        "email": str(user.get("email", "")),
        "name": str(user.get("name", "")),
        "plan": str(user.get("plan", "Pro")),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=expires_hours)).timestamp()),
        "iss": "antigravity-epistemic-engine",
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verify and decode a JWT session token. Returns None if invalid or expired."""
    if not token or not isinstance(token, str):
        return None
    try:
        payload = jwt.decode(
            token.strip(),
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            issuer="antigravity-epistemic-engine",
        )
        if not payload.get("sub"):
            return None
        return payload
    except jwt.PyJWTError:
        return None


def extract_token_from_request(request: Request) -> Optional[str]:
    """Extract bearer token or HttpOnly cookie token from an incoming request."""
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
        if candidate:
            return candidate

    cookie_token = request.cookies.get(ACCESS_TOKEN_COOKIE)
    if cookie_token and cookie_token.strip():
        return cookie_token.strip()

    return None


def set_auth_cookie(response: Response, token: str) -> None:
    """Attach JWT session token as an HttpOnly SameSite=Lax cookie."""
    response.set_cookie(
        key=ACCESS_TOKEN_COOKIE,
        value=token,
        max_age=TOKEN_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    """Remove the HttpOnly JWT session cookie on logout."""
    response.delete_cookie(
        key=ACCESS_TOKEN_COOKIE,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        path="/",
    )


# =====================================================================
# OAuth2 Integration (Google & GitHub)
# =====================================================================

def get_oauth_providers_status() -> Dict[str, Any]:
    """Inspect configured OAuth2 providers from environment variables."""
    google_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    google_secret = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
    github_id = os.getenv("GITHUB_OAUTH_CLIENT_ID", "").strip()
    github_secret = os.getenv("GITHUB_OAUTH_CLIENT_SECRET", "").strip()

    return {
        "google": {
            "configured": bool(google_id and google_secret),
            "label": "Google OAuth2",
        },
        "github": {
            "configured": bool(github_id and github_secret),
            "label": "GitHub OAuth2",
        },
        "auth_mode": "jwt_httponly_cookie",
        "password_hashing": "bcrypt",
    }


def create_oauth_state_token(provider: str) -> str:
    """Generate signed short-lived OAuth2 CSRF state parameter."""
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "purpose": "oauth_state",
            "provider": provider,
            "nonce": secrets.token_hex(12),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


def verify_oauth_state_token(state: str, expected_provider: str) -> bool:
    """Verify OAuth2 callback state parameter against CSRF tampering."""
    try:
        payload = jwt.decode(state, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return (
            payload.get("purpose") == "oauth_state"
            and payload.get("provider") == expected_provider
        )
    except jwt.PyJWTError:
        return False


def build_google_auth_url(redirect_uri: str, state: str) -> Optional[str]:
    """Build Google OAuth2 authorization consent URL if configured."""
    client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    if not client_id:
        return None
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def build_github_auth_url(redirect_uri: str, state: str) -> Optional[str]:
    """Build GitHub OAuth2 authorization URL if configured."""
    client_id = os.getenv("GITHUB_OAUTH_CLIENT_ID", "").strip()
    if not client_id:
        return None
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": "read:user user:email",
        "state": state,
    }
    return f"https://github.com/login/oauth/authorize?{urlencode(params)}"


def exchange_google_code(code: str, redirect_uri: str) -> Dict[str, str]:
    """Exchange Google authorization code for verified user email and name."""
    client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("Google OAuth2 credentials are not configured on the server.")

    token_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=15,
    )
    token_data = token_resp.json()
    access_token = token_data.get("access_token")
    if not access_token:
        raise ValueError(f"Google token exchange failed: {token_data.get('error_description', token_data)}")

    profile_resp = requests.get(
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    profile = profile_resp.json()
    email = (profile.get("email") or "").strip().lower()
    if not email:
        raise ValueError("Google account did not provide a verified email address.")

    return {
        "email": email,
        "name": (profile.get("name") or email.split("@")[0]).strip(),
    }


def exchange_github_code(code: str, redirect_uri: str) -> Dict[str, str]:
    """Exchange GitHub authorization code for verified primary user email and name."""
    client_id = os.getenv("GITHUB_OAUTH_CLIENT_ID", "").strip()
    client_secret = os.getenv("GITHUB_OAUTH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("GitHub OAuth2 credentials are not configured on the server.")

    token_resp = requests.post(
        "https://github.com/login/oauth/access_token",
        headers={"Accept": "application/json"},
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
        },
        timeout=15,
    )
    token_data = token_resp.json()
    access_token = token_data.get("access_token")
    if not access_token:
        raise ValueError(f"GitHub token exchange failed: {token_data.get('error_description', token_data)}")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/vnd.github+json",
    }
    user_resp = requests.get("https://api.github.com/user", headers=headers, timeout=15).json()
    email = (user_resp.get("email") or "").strip().lower()

    if not email:
        emails_resp = requests.get("https://api.github.com/user/emails", headers=headers, timeout=15).json()
        if isinstance(emails_resp, list):
            primary = next((e for e in emails_resp if e.get("primary") and e.get("verified")), None)
            any_verified = next((e for e in emails_resp if e.get("verified")), None)
            chosen = primary or any_verified
            if chosen:
                email = (chosen.get("email") or "").strip().lower()

    if not email:
        raise ValueError("GitHub account did not expose a verified email address.")

    name = (user_resp.get("name") or user_resp.get("login") or email.split("@")[0]).strip()
    return {"email": email, "name": name}
