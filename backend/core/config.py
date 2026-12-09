"""Application settings.

`get_settings()` is cached but re-resolvable: tests point `COFFEE_*` env vars at a
temporary directory and call `get_settings.cache_clear()`, never a module reload.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import BENCHMARK_REPORT_PATH, MODEL_BUNDLE_PATH, SAMPLES_DIR

BACKEND_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Coffee Bean CV API"

    db_path: Path = BACKEND_DIR / "coffee.db"
    storage_dir: Path = BACKEND_DIR / "storage"

    # Artefacts owned by the ML tracks; read-only from the backend.
    samples_dir: Path = SAMPLES_DIR
    benchmark_report_path: Path = BENCHMARK_REPORT_PATH
    model_bundle_path: Path = MODEL_BUNDLE_PATH

    max_upload_bytes: int = 15 * 1024 * 1024

    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173"
    )

    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR.parent / ".env", ".env"),
        env_prefix="COFFEE_",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
