"""Signed customer tokens: your site vouches for who is signed in, so a visitor cannot pick an account.

  python -m support_agent.auth cust_002     # prints a token valid for one hour (needs LOGIN_SECRET)
"""
from __future__ import annotations

import hashlib
import hmac
import sys
import time


def _sign(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_token(secret: str, customer_id: str, ttl: int = 3600) -> str:
    payload = f"{customer_id}.{int(time.time()) + ttl}"
    return f"{payload}.{_sign(secret, payload)}"


def read_token(secret: str, token: str) -> str | None:
    """The customer id, or None if the token is forged, malformed or expired."""
    payload, _, signature = token.rpartition(".")
    customer_id, _, expires = payload.rpartition(".")
    if not secret or not customer_id or not hmac.compare_digest(
            _sign(secret, payload).encode(), signature.encode()):
        return None
    return customer_id if int(expires) > time.time() else None


if __name__ == "__main__":
    from .config import Settings

    key = Settings.load().login_secret
    if not key or len(sys.argv) != 2:
        sys.exit("Set LOGIN_SECRET, then run: python -m support_agent.auth CUSTOMER_ID")
    print(make_token(key, sys.argv[1]))
