"""Dependency wiring for the inspection module.

The only place where a request-scoped `sqlite3.Connection` is turned into a
service. API tests override this factory instead of touching the database.
"""

from __future__ import annotations

import sqlite3

from fastapi import Depends

from ....core.config import get_settings
from ....core.database import get_connection
from ..application.services import InspectionService
from ..infrastructure.repository import SqliteInspectionRepository
from ..infrastructure.storage import LocalVisualStorage


def get_inspection_service(
    connection: sqlite3.Connection = Depends(get_connection),
) -> InspectionService:
    settings = get_settings()
    return InspectionService(
        repository=SqliteInspectionRepository(connection),
        storage=LocalVisualStorage(settings.storage_dir),
        samples_dir=settings.samples_dir,
        max_upload_bytes=settings.max_upload_bytes,
    )


__all__ = ["get_inspection_service"]
