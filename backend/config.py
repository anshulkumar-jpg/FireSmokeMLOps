"""Runtime settings, driven by environment variables (AUTOMLOPS_*)."""
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env(name, default):
    return os.environ.get(f"AUTOMLOPS_{name}", default)


def _secret(data_dir: Path) -> str:
    env = os.environ.get("AUTOMLOPS_SECRET")
    if env:
        return env
    f = data_dir / ".secret"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


@dataclass
class Settings:
    mongo_uri: str = field(default_factory=lambda: _env("MONGO_URI", "mongodb://127.0.0.1:27017"))
    mongo_db: str = field(default_factory=lambda: _env("MONGO_DB", "automlops"))
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(REPO_ROOT / "data"))))
    storage_root: Path = field(default_factory=lambda: Path(_env("STORAGE_ROOT", str(REPO_ROOT / "storage"))))
    models_root: Path = field(default_factory=lambda: Path(_env("MODELS_ROOT", str(REPO_ROOT / "models"))))
    cache_root: Path = field(default_factory=lambda: Path(_env("CACHE_ROOT", str(REPO_ROOT / ".runtime" / "cache"))))
    jobs_root: Path = field(default_factory=lambda: Path(_env("JOBS_ROOT", str(REPO_ROOT / ".runtime" / "jobs"))))
    allow_register: bool = field(default_factory=lambda: _env("ALLOW_REGISTER", "true") == "true")
    token_ttl_minutes: int = field(default_factory=lambda: int(_env("TOKEN_TTL_MINUTES", "720")))
    signed_url_ttl_seconds: int = field(default_factory=lambda: int(_env("SIGNED_URL_TTL", "300")))
    # upload / archive limits
    max_model_bytes: int = field(default_factory=lambda: int(_env("MAX_MODEL_BYTES", str(1024**3))))
    max_zip_bytes: int = field(default_factory=lambda: int(_env("MAX_ZIP_BYTES", str(4 * 1024**3))))
    max_extracted_bytes: int = field(default_factory=lambda: int(_env("MAX_EXTRACTED_BYTES", str(16 * 1024**3))))
    max_zip_files: int = field(default_factory=lambda: int(_env("MAX_ZIP_FILES", "200000")))
    max_compression_ratio: float = field(default_factory=lambda: float(_env("MAX_COMPRESSION_RATIO", "200")))
    max_image_pixels: int = field(default_factory=lambda: int(_env("MAX_IMAGE_PIXELS", str(100_000_000))))
    # worker
    heartbeat_seconds: int = 5
    stale_job_seconds: int = field(default_factory=lambda: int(_env("STALE_JOB_SECONDS", "60")))
    max_attempts: int = field(default_factory=lambda: int(_env("MAX_ATTEMPTS", "3")))
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"))

    @property
    def secret(self) -> str:
        return _secret(self.data_dir)


_settings = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings():
    global _settings
    _settings = None
