"""Cryptographic Authentication, HTTP-Only JWT Cookies, and OAuth2 Package."""

from auth.security import (
    ACCESS_TOKEN_COOKIE,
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

__all__ = [
    "ACCESS_TOKEN_COOKIE",
    "create_access_token",
    "decode_access_token",
    "extract_token_from_request",
    "set_auth_cookie",
    "clear_auth_cookie",
    "get_oauth_providers_status",
    "create_oauth_state_token",
    "verify_oauth_state_token",
    "build_google_auth_url",
    "build_github_auth_url",
    "exchange_google_code",
    "exchange_github_code",
]
