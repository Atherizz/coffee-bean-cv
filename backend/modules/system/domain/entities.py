"""System domain value objects."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HealthStatus:
    """What `/api/health` reports about the running service."""

    status: str
    model_loaded: bool
    is_mock: bool
    model_name: str
    classes: list[str]


__all__ = ["HealthStatus"]
