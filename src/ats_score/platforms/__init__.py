from ats_score.platforms.registry import get_platform_scorer, list_platforms, register

# Import platform modules to trigger self-registration at import time
import ats_score.platforms.taleo  # noqa: F401
import ats_score.platforms.workday  # noqa: F401
import ats_score.platforms.greenhouse  # noqa: F401

__all__ = ["get_platform_scorer", "list_platforms", "register"]
