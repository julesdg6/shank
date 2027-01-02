"""Small shared helpers for the audio-analysis modules.

Extracted from ``worker/analyze.py`` without behaviour changes.
"""

import os



def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'on'}
