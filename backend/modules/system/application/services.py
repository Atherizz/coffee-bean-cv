"""Health use case.

Takes the model probe as an injected callable so the module stays independent of
`inspection` and the probe can be faked in tests.
"""

from __future__ import annotations

from collections.abc import Callable

from ml.config import CLASS_NAMES

from ....core.model_state import ModelInfo
from ..domain.entities import HealthStatus


class SystemService:
    """Reports service and model availability."""

    def __init__(self, model_info_provider: Callable[[], ModelInfo]) -> None:
        self.model_info_provider = model_info_provider

    def get_health(self) -> HealthStatus:
        info = self.model_info_provider()
        return HealthStatus(
            status="ok" if info.loaded else "provisional",
            model_loaded=info.loaded,
            is_mock=info.is_mock,
            model_name=info.model_name,
            classes=list(CLASS_NAMES),
        )


__all__ = ["SystemService"]
