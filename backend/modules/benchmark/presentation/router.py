"""Router for the benchmark report."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..application.services import BenchmarkService
from .dependencies import get_benchmark_service
from .schemas import BenchmarkReportResponse

router = APIRouter(tags=["benchmark"])


@router.get(
    "/benchmark",
    response_model=BenchmarkReportResponse,
    summary="Benchmark of the four classical classifiers",
    description=(
        "Serves `ml/artifacts/benchmark_report.json` produced by Track 3. While that file "
        "does not exist the endpoint answers with a placeholder report flagged `is_mock: true`."
    ),
)
def get_benchmark(
    service: BenchmarkService = Depends(get_benchmark_service),
) -> BenchmarkReportResponse:
    return BenchmarkReportResponse.from_report(service.get_report())


__all__ = ["router"]
