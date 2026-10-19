"""AutoMLOps FastAPI application."""
import importlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import storage
from .config import REPO_ROOT, get_settings
from .db import ensure_indexes, get_db
from .security import verify_storage_signature

ROUTERS = ["auth", "projects", "models", "datasets", "evaluations", "comparisons", "analytics",
           "reports", "automation", "admin"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_indexes()
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="AutoMLOps", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
        allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
    )
    for name in ROUTERS:
        try:
            mod = importlib.import_module(f"backend.routers.{name}")
        except ModuleNotFoundError as e:  # router not built yet
            if e.name != f"backend.routers.{name}":
                raise
            continue
        app.include_router(mod.router)

    @app.get("/api/v1/health")
    def health():
        get_db().command("ping")
        return {"status": "ok"}

    @app.get("/api/v1/storage/{key:path}")
    def download(key: str, sig: str):
        """Serve a private object only with a valid, unexpired HMAC signature."""
        if not verify_storage_signature(key, sig):
            raise HTTPException(403, "Invalid or expired signature")
        try:
            path = storage.resolve_key(key)
        except storage.StorageError:
            raise HTTPException(400, "Invalid key")
        if not path.is_file():
            raise HTTPException(404, "Object not found")
        return FileResponse(path, filename=path.name)

    dist = REPO_ROOT / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            f = (dist / path).resolve()
            if path and dist.resolve() in f.parents and f.is_file():
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
