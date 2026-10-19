import hashlib
import hmac
import time
from datetime import timedelta

import bcrypt
import jwt

from .config import get_settings
from .db import now


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt(rounds=10)).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except ValueError:
        return False


def create_token(user_id: str) -> str:
    s = get_settings()
    payload = {"sub": user_id, "exp": now() + timedelta(minutes=s.token_ttl_minutes), "iat": now()}
    return jwt.encode(payload, s.secret, algorithm="HS256")


def decode_token(token: str):
    try:
        return jwt.decode(token, get_settings().secret, algorithms=["HS256"])["sub"]
    except jwt.PyJWTError:
        return None


def sign_storage_key(key: str, ttl: int | None = None) -> str:
    """Return `expires.signature` for a storage key (short-lived download credential)."""
    s = get_settings()
    exp = int(time.time()) + (ttl or s.signed_url_ttl_seconds)
    sig = hmac.new(s.secret.encode(), f"{key}|{exp}".encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def verify_storage_signature(key: str, token: str) -> bool:
    try:
        exp_s, sig = token.split(".", 1)
        exp = int(exp_s)
    except ValueError:
        return False
    if exp < time.time():
        return False
    expected = hmac.new(get_settings().secret.encode(), f"{key}|{exp}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig)
