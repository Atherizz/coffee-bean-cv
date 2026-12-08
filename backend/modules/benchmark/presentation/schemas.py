"""Response schema for the benchmark endpoint.

`BenchmarkReportResponse` extends the domain value object with the `source` marker
the Svelte client uses to tell a live API answer from its local preview.
"""

from __future__ import annotations

from typing import Literal

from ..domain.entities import BenchmarkReport


class BenchmarkReportResponse(BenchmarkReport):
    source: Literal["api"] = "api"

    @classmethod
    def from_report(cls, report: BenchmarkReport) -> "BenchmarkReportResponse":
        return cls(**report.model_dump(), source="api")


__all__ = ["BenchmarkReportResponse"]
