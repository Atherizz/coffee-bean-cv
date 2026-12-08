"""The only place that runs SQL for the inspection module.

Filtering, ordering, and pagination happen in SQLite, not in a Python loop. One
commit per use case, at the end of the operation.
"""

from __future__ import annotations

import json
import sqlite3

from ..domain.entities import (
    BeanPrediction,
    FeatureGroups,
    InspectionOutcome,
    InspectionRecord,
    InspectionSummary,
    VisualPaths,
    tally_beans,
)

# Dominant class, mirroring `getDominantClass` in the Svelte frontend so the
# server-side `label` filter and the client-side badge never disagree.
_DOMINANT_CLASS_SQL = """
CASE
    WHEN defect_count   >= peaberry_count AND defect_count   >= premium_count THEN 'Defect'
    WHEN peaberry_count >= premium_count                                     THEN 'Peaberry'
    ELSE 'Premium'
END
"""


class SqliteInspectionRepository:
    """Persistence for inspections and their per-bean results."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create(
        self,
        *,
        created_at: str,
        filename: str,
        mode_requested: str,
        outcome: InspectionOutcome,
    ) -> int:
        """Insert one inspection and all of its beans in a single transaction."""
        tally = tally_beans(outcome.beans)
        cursor = self.connection.execute(
            """
            INSERT INTO inspections (
                created_at, filename, mode_requested, mode_used, total_beans,
                defect_count, peaberry_count, premium_count, model_name, is_mock,
                inference_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                filename,
                mode_requested,
                outcome.mode_used,
                tally.total,
                tally.counts["Defect"],
                tally.counts["Peaberry"],
                tally.counts["Premium"],
                outcome.model_name,
                1 if outcome.is_mock else 0,
                outcome.inference_ms,
            ),
        )
        inspection_id = int(cursor.lastrowid)

        self.connection.executemany(
            """
            INSERT INTO bean_results (
                inspection_id, bean_index, bbox_json, predicted_class,
                confidence, probabilities_json, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    inspection_id,
                    bean.bean_index,
                    json.dumps(list(bean.bbox)),
                    bean.predicted_class,
                    bean.confidence,
                    json.dumps(bean.probabilities),
                    json.dumps(
                        {
                            "color": bean.features.color,
                            "texture": bean.features.texture,
                            "shape": bean.features.shape,
                        }
                    ),
                )
                for bean in outcome.beans
            ],
        )
        self.connection.commit()
        return inspection_id

    def attach_visuals(self, inspection_id: int, visuals: VisualPaths) -> None:
        """Record the storage-relative paths of the four stage images."""
        self.connection.execute(
            """
            UPDATE inspections
               SET original_path = ?, lab_path = ?, mask_path = ?, overlay_path = ?
             WHERE id = ?
            """,
            (
                visuals.original_path,
                visuals.lab_path,
                visuals.mask_path,
                visuals.overlay_path,
                inspection_id,
            ),
        )
        self.connection.commit()

    def get(self, inspection_id: int) -> InspectionRecord | None:
        """Load one inspection with its beans, or `None` when the id is unknown."""
        head = self.connection.execute(
            "SELECT * FROM inspections WHERE id = ?", (inspection_id,)
        ).fetchone()
        if head is None:
            return None

        rows = self.connection.execute(
            """
            SELECT * FROM bean_results
             WHERE inspection_id = ?
             ORDER BY bean_index
            """,
            (inspection_id,),
        ).fetchall()

        return InspectionRecord(
            id=int(head["id"]),
            created_at=head["created_at"],
            filename=head["filename"],
            mode_requested=head["mode_requested"],
            mode_used=head["mode_used"],
            model_name=head["model_name"],
            is_mock=bool(head["is_mock"]),
            inference_ms=float(head["inference_ms"]),
            beans=[_to_bean(row) for row in rows],
            visuals=VisualPaths(
                original_path=head["original_path"],
                lab_path=head["lab_path"],
                mask_path=head["mask_path"],
                overlay_path=head["overlay_path"],
            ),
        )

    def list_summaries(
        self,
        *,
        mode: str | None = None,
        label: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[InspectionSummary]:
        """Return history rows newest-first with optional mode/dominant-class filters."""
        query = f"""
            SELECT id, created_at, filename, mode_requested, mode_used, total_beans,
                   defect_count, peaberry_count, premium_count, model_name,
                   inference_ms, overlay_path
              FROM inspections
             WHERE (:mode IS NULL OR mode_used = :mode)
               AND (:label IS NULL OR {_DOMINANT_CLASS_SQL} = :label)
          ORDER BY created_at DESC, id DESC
             LIMIT :limit OFFSET :offset
        """
        rows = self.connection.execute(
            query, {"mode": mode, "label": label, "limit": limit, "offset": offset}
        ).fetchall()
        return [_to_summary(row) for row in rows]

    def delete(self, inspection_id: int) -> bool:
        """Delete one inspection; `bean_results` cascades. Reports whether a row went."""
        cursor = self.connection.execute(
            "DELETE FROM inspections WHERE id = ?", (inspection_id,)
        )
        self.connection.commit()
        return cursor.rowcount > 0


def _to_bean(row: sqlite3.Row) -> BeanPrediction:
    features = json.loads(row["features_json"]) or {}
    return BeanPrediction(
        bean_index=int(row["bean_index"]),
        bbox=tuple(json.loads(row["bbox_json"])),  # type: ignore[arg-type]
        predicted_class=row["predicted_class"],
        confidence=float(row["confidence"]),
        probabilities=json.loads(row["probabilities_json"]),
        features=FeatureGroups(
            color=features.get("color", {}),
            texture=features.get("texture", {}),
            shape=features.get("shape", {}),
        ),
    )


def _to_summary(row: sqlite3.Row) -> InspectionSummary:
    return InspectionSummary(
        id=int(row["id"]),
        created_at=row["created_at"],
        filename=row["filename"],
        mode_requested=row["mode_requested"],
        mode_used=row["mode_used"],
        total_beans=int(row["total_beans"]),
        defect_count=int(row["defect_count"]),
        peaberry_count=int(row["peaberry_count"]),
        premium_count=int(row["premium_count"]),
        model_name=row["model_name"],
        inference_ms=float(row["inference_ms"]),
        overlay_path=row["overlay_path"] or None,
    )


__all__ = ["SqliteInspectionRepository"]
