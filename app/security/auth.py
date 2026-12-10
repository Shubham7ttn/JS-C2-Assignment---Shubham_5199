from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, status


def authenticate_api_key(api_key: str | None) -> str:
    """Return the team bound to a configured API key; never accept a client-supplied team."""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Compare against both configured keys without logging or returning either secret.
    matches: list[str] = []
    for env_name, team in (("HR_API_KEY", "hr"), ("FINANCE_API_KEY", "finance")):
        expected = os.getenv(env_name, "")
        if expected and hmac.compare_digest(api_key, expected):
            matches.append(team)

    if len(matches) != 1:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return matches[0]
