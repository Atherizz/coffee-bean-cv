"""SQLite connection handling and schema bootstrap.

The reference stack is PostgreSQL + SQLAlchemy async + Alembic. This project has
two tables and no concurrent writers, so the adaptation is stdlib `sqlite3` with
an idempotent `init_db()` and no migration tool. Transactions are still owned by
the repository layer, not by this module.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

from .config import get_settings


def _connect(db_path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_connection() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency yielding a request-scoped connection.

    The repository commits; closing without a commit rolls back implicitly.
    """
    settings = get_settings()
    conn = _connect(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create every module table and normalize legacy rows. Safe to call on each startup."""
    from ..modules.inspection.infrastructure.models import SCHEMA_SQL

    settings = get_settings()
    conn = _connect(settings.db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        # Rows written while `auto` and `batch` modes still existed cannot satisfy
        # the narrowed CHECK constraint, so collapse them onto the only mode left.
        conn.execute(
            """
            UPDATE inspections
               SET mode_requested = 'single', mode_used = 'single'
             WHERE mode_requested <> 'single' OR mode_used <> 'single'
            """
        )
        conn.commit()
    finally:
        conn.close()
