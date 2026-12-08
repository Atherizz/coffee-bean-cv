"""Dependency wiring for the system module.

`get_model_info` lives in `core/` because both `inspection` and `system` need it,
so this module imports no other module's infrastructure.
"""

from __future__ import annotations

from ....core.model_state import get_model_info
from ..application.services import SystemService


def get_system_service() -> SystemService:
    return SystemService(model_info_provider=get_model_info)


__all__ = ["get_system_service"]
