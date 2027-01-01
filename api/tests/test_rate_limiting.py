"""Tests for the public-API rate limiter (abuse prevention)."""

import importlib
import sys
from pathlib import Path

# Make the repo root importable when running this file directly with the
# pytest entrypoint (same convention as worker/tests/conftest.py).
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi.testclient import TestClient  # noqa: E402


def _reload_main(monkeypatch, tmp_path, **env: str):
    """Reload ``api.main`` with a temp DATA_DIR and the given env overrides."""
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import api.main as main_module  # noqa: PLC0415
    importlib.reload(main_module)
    return main_module


def test_requests_over_limit_get_429_with_retry_after(monkeypatch, tmp_path):
    main_module = _reload_main(
        monkeypatch,
        tmp_path,
        RATE_LIMIT_ENABLED='true',
        RATE_LIMIT_MAX_REQUESTS='3',
        RATE_LIMIT_WINDOW_SECONDS='60',
    )
    client = TestClient(main_module.app)

    statuses = [client.get('/tasks/completed').status_code for _ in range(4)]

    assert statuses[:3] == [200, 200, 200]
    assert statuses[3] == 429

    limited = client.get('/tasks/completed')
    assert limited.status_code == 429
    assert limited.headers['Retry-After'].isdigit()
    assert int(limited.headers['Retry-After']) >= 1


def test_exempt_status_paths_are_not_limited(monkeypatch, tmp_path):
    main_module = _reload_main(
        monkeypatch,
        tmp_path,
        RATE_LIMIT_ENABLED='true',
        RATE_LIMIT_MAX_REQUESTS='1',
        RATE_LIMIT_WINDOW_SECONDS='60',
    )
    client = TestClient(main_module.app)

    for _ in range(5):
        assert client.get('/worker/status').status_code == 200
    assert client.get('/openapi.json').status_code == 200


def test_rate_limit_disabled_allows_unlimited_requests(monkeypatch, tmp_path):
    main_module = _reload_main(
        monkeypatch,
        tmp_path,
        RATE_LIMIT_ENABLED='false',
        RATE_LIMIT_MAX_REQUESTS='1',
        RATE_LIMIT_WINDOW_SECONDS='60',
    )
    client = TestClient(main_module.app)

    for _ in range(5):
        assert client.get('/tasks/completed').status_code == 200


def test_separate_clients_have_separate_buckets(monkeypatch, tmp_path):
    main_module = _reload_main(
        monkeypatch,
        tmp_path,
        RATE_LIMIT_ENABLED='true',
        RATE_LIMIT_MAX_REQUESTS='2',
        RATE_LIMIT_WINDOW_SECONDS='60',
    )
    client_a = TestClient(main_module.app, client=('10.0.0.1', 1234))
    client_b = TestClient(main_module.app, client=('10.0.0.2', 1234))

    assert client_a.get('/tasks/completed').status_code == 200
    assert client_a.get('/tasks/completed').status_code == 200
    assert client_a.get('/tasks/completed').status_code == 429
    assert client_b.get('/tasks/completed').status_code == 200
