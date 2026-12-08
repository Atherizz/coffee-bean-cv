"""Dependency wiring for the benchmark module."""

from __future__ import annotations

from fastapi import Depends

from ....core.config import Settings, get_settings
from ..application.services import BenchmarkService


def get_benchmark_service(
    settings: Settings = Depends(get_settings),
) -> BenchmarkService:
    return BenchmarkService(settings.benchmark_report_path)


__all__ = ["get_benchmark_service"]
