"""SQLite DDL for the inspection module.

Constraint names are explicit (`ck_`, `uq_`, `fk_`, `ix_`) so a violation reports
which rule broke instead of an anonymous "constraint failed".
"""

from __future__ import annotations

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inspections (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT    NOT NULL,
    filename       TEXT    NOT NULL,
    mode_requested TEXT    NOT NULL,
    mode_used      TEXT    NOT NULL,
    total_beans    INTEGER NOT NULL,
    defect_count   INTEGER NOT NULL DEFAULT 0,
    peaberry_count INTEGER NOT NULL DEFAULT 0,
    premium_count  INTEGER NOT NULL DEFAULT 0,
    model_name     TEXT    NOT NULL,
    is_mock        INTEGER NOT NULL DEFAULT 1,
    inference_ms   REAL    NOT NULL,
    original_path  TEXT    NOT NULL DEFAULT '',
    lab_path       TEXT    NOT NULL DEFAULT '',
    mask_path      TEXT    NOT NULL DEFAULT '',
    overlay_path   TEXT    NOT NULL DEFAULT '',
    CONSTRAINT ck_inspections_mode_requested
        CHECK (mode_requested IN ('single', 'batch')),
    CONSTRAINT ck_inspections_mode_used
        CHECK (mode_used IN ('single', 'batch')),
    CONSTRAINT ck_inspections_total_beans
        CHECK (total_beans > 0),
    CONSTRAINT ck_inspections_is_mock
        CHECK (is_mock IN (0, 1))
);

CREATE TABLE IF NOT EXISTS bean_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id    INTEGER NOT NULL,
    bean_index       INTEGER NOT NULL,
    bbox_json        TEXT    NOT NULL,
    predicted_class  TEXT    NOT NULL,
    confidence       REAL    NOT NULL,
    probabilities_json TEXT  NOT NULL,
    features_json    TEXT    NOT NULL,
    CONSTRAINT fk_bean_results_inspection_id
        FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE,
    CONSTRAINT uq_bean_results_inspection_bean
        UNIQUE (inspection_id, bean_index),
    CONSTRAINT ck_bean_results_predicted_class
        CHECK (predicted_class IN ('Defect', 'Peaberry', 'Premium')),
    CONSTRAINT ck_bean_results_confidence
        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    CONSTRAINT ck_bean_results_bean_index
        CHECK (bean_index > 0)
);

CREATE INDEX IF NOT EXISTS ix_bean_results_inspection_id
    ON bean_results(inspection_id);

CREATE INDEX IF NOT EXISTS ix_inspections_created_at
    ON inspections(created_at DESC);
"""

__all__ = ["SCHEMA_SQL"]
