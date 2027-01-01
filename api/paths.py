"""Data-directory helpers shared across SHANK API modules.

Paths are resolved from the environment at call time so behaviour stays
consistent with ``api.main`` when the test harness re-points ``DATA_DIR``
and reloads the module between tests.
"""

import os
from pathlib import Path


def data_dir() -> Path:
    """Return the current data directory (``DATA_DIR`` env, with default)."""
    return Path(os.getenv('DATA_DIR', '/srv/shank/data'))


def results_dir() -> Path:
    """Return the results directory (``DATA_DIR/results``)."""
    return data_dir() / 'results'


def resolve_data_path(path_value: str) -> Path | None:
    """Resolve *path_value* under the data directory.

    Returns ``None`` when the path escapes ``DATA_DIR`` (directory traversal
    guard) or does not exist as a regular file.
    """
    base = data_dir().resolve()
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = data_dir() / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        return None
    if not resolved.is_file():
        return None
    return resolved
