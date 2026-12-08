"""Benchmark use case: hand out the validated report, real or placeholder."""

from __future__ import annotations

from pathlib import Path

from ..domain.entities import BenchmarkReport
from ..infrastructure.report_reader import placeholder_report, read_report


class BenchmarkService:
    """Serves the benchmark document produced by Track 3."""

    def __init__(self, report_path: Path) -> None:
        self.report_path = Path(report_path)

    def get_report(self) -> BenchmarkReport:
        return read_report(self.report_path) or placeholder_report()


__all__ = ["BenchmarkService"]
