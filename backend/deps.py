"""Shared FastAPI dependencies: authentication, project RBAC, audit logging, serialization helpers."""
from typing import Any

from fastapi import Depends, Header, HTTPException, Request

from .db import get_db, new_id, now
from .security import decode_token

ROLES = {"viewer": 1, "ml_engineer": 2, "admin": 3, "owner": 4}


def ser(doc: Any):
    """Mongo doc -> API dict (`_id` -> `id`, secrets stripped, recursive)."""
    if isinstance(doc, list):
        return [ser(d) for d in doc]
    if isinstance(doc, dict):
        out = {}
        for k, v in doc.items():
            if k in ("password_hash", "storage_key_internal"):
                continue
            out["id" if k == "_id" else k] = ser(v)
        return out
    return doc


def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Not authenticated")
    uid = decode_token(authorization[7:].strip())
    if not uid:
        raise HTTPException(401, "Invalid or expired token")
    user = get_db().users.find_one({"_id": uid, "disabled": {"$ne": True}})
    if not user:
        raise HTTPException(401, "Unknown user")
    return user


def get_member(project_id: str, user: dict, min_role: str = "viewer") -> dict:
    """Return the membership doc or raise. Non-members get 404 so project ids reveal nothing."""
    m = get_db().project_members.find_one({"project_id": project_id, "user_id": user["_id"]})
    if not m:
        raise HTTPException(404, "Project not found")
    if ROLES[m["role"]] < ROLES[min_role]:
        raise HTTPException(403, f"Requires role {min_role} or higher")
    return m


def require_project(project_id: str, user: dict, min_role: str = "viewer") -> dict:
    get_member(project_id, user, min_role)
    p = get_db().projects.find_one({"_id": project_id})
    if not p:
        raise HTTPException(404, "Project not found")
    return p


def load_owned(collection: str, doc_id: str, user: dict, min_role: str = "viewer") -> dict:
    """Load a project-owned doc and enforce membership of its project."""
    doc = get_db()[collection].find_one({"_id": doc_id})
    if not doc:
        raise HTTPException(404, f"{collection[:-1].replace('_', ' ')} not found")
    get_member(doc["project_id"], user, min_role)
    return doc


def audit(user: dict | None, action: str, project_id: str | None = None, target: str | None = None,
          detail: dict | None = None, request: Request | None = None):
    get_db().audit_logs.insert_one({
        "_id": new_id(), "ts": now(), "user_id": user["_id"] if user else None,
        "user_email": user["email"] if user else None, "project_id": project_id, "action": action,
        "target": target, "detail": detail or {}, "ip": request.client.host if request and request.client else None,
    })


def user_dep():
    return Depends(get_current_user)
