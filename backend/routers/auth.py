import re

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from ..config import get_settings
from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, ser
from ..security import create_token, hash_password, verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Credentials(BaseModel):
    email: str
    password: str = Field(min_length=8, max_length=256)
    name: str | None = None


@router.post("/register", status_code=201)
def register(body: Credentials, request: Request):
    db = get_db()
    if not get_settings().allow_register and db.users.estimated_document_count() > 0:
        raise HTTPException(403, "Registration is disabled")
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Invalid email")
    user = {"_id": new_id(), "email": email, "name": body.name or email.split("@")[0],
            "password_hash": hash_password(body.password), "created_at": now(), "disabled": False}
    try:
        db.users.insert_one(user)
    except DuplicateKeyError:
        raise HTTPException(409, "Email already registered")
    audit(user, "user.register", request=request)
    return {"user": ser(user), "token": create_token(user["_id"])}


@router.post("/login")
def login(body: Credentials, request: Request):
    user = get_db().users.find_one({"email": body.email.strip().lower()})
    if not user or user.get("disabled") or not verify_password(body.password, user["password_hash"]):
        audit(None, "user.login_failed", detail={"email": body.email}, request=request)
        raise HTTPException(401, "Invalid credentials")
    audit(user, "user.login", request=request)
    return {"user": ser(user), "token": create_token(user["_id"])}


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return ser(user)
