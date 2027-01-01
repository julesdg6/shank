"""Separator model download management for the SHANK API.

Owns the model-download state machine (lock + shared state dict), model
file inspection helpers, and disk/writability probes. Extracted from
``api/main.py`` without behaviour changes. ``api.main`` re-exports the
state and helpers it uses; the state dict is a single shared object.
"""

import logging
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

log = logging.getLogger(__name__)


def _default_separator_model_dir() -> Path:
    """Return the configured separator model directory (env read at call time)."""
    return Path(os.getenv('AUDIO_SEPARATOR_MODEL_DIR', '/srv/shank/models/separator'))


_MODEL_DOWNLOAD_LOCK = threading.Lock()


def _initial_model_download_state() -> dict[str, Any]:
    """Build a fresh copy of the download state dict (env read at call time)."""
    return {
        'is_downloading': False,
        'status': 'idle',
        'status_message': '',
        'progress_percent': 0,
        'six_stems': False,
        'model_dir': str(_default_separator_model_dir()),
        'started_at': None,
        'completed_at': None,
        'return_code': None,
        'error': None,
        'output_tail': [],
        'pid': None,
        'process': None,
    }


_MODEL_DOWNLOAD_STATE: dict[str, Any] = _initial_model_download_state()


def reset_model_download_state() -> None:
    """Re-initialise the shared state dict in place.

    ``api.main`` calls this at import time so that
    ``importlib.reload(api.main)`` (used by the test harness) observes
    fresh state, matching the pre-split behaviour where the dict was
    re-created on every reload.
    """
    with _MODEL_DOWNLOAD_LOCK:
        _MODEL_DOWNLOAD_STATE.clear()
        _MODEL_DOWNLOAD_STATE.update(_initial_model_download_state())


_MODEL_SPECS = {
    'htdemucs_ft.yaml': 400,
    'htdemucs_6s.yaml': 530,
}
_MODEL_CONFIG_MIN_BYTES = 1024
_MODEL_WEIGHT_MIN_BYTES = 5 * 1024 * 1024
_MODEL_WEIGHT_EXTENSIONS = ('.ckpt', '.pt', '.pth', '.bin', '.safetensors')
_MODEL_CONFIG_EXTENSIONS = ('.yaml', '.yml')


def _models_payload(model_dir: Path) -> dict[str, dict[str, Any]]:
    has_weight_files = any(
        path.is_file()
        and path.suffix.lower() in _MODEL_WEIGHT_EXTENSIONS
        and path.stat().st_size >= _MODEL_WEIGHT_MIN_BYTES
        for path in model_dir.iterdir()
    ) if model_dir.is_dir() else False
    payload: dict[str, dict[str, Any]] = {}
    for model_name in _MODEL_SPECS:
        path = model_dir / model_name
        exists = path.is_file()
        size_bytes = path.stat().st_size if exists else 0
        looks_like_config_only = (
            exists
            and path.suffix.lower() in _MODEL_CONFIG_EXTENSIONS
            and size_bytes < _MODEL_CONFIG_MIN_BYTES
        )
        ready = exists and (not looks_like_config_only or has_weight_files)
        payload[model_name] = {
            'exists': exists,
            'size_bytes': size_bytes,
            'ready': ready,
            'config_only': bool(looks_like_config_only and not has_weight_files),
        }
    return payload


def _disk_free_gb(path: Path) -> float | None:
    candidate = path if path.exists() else path.parent
    try:
        usage = shutil.disk_usage(candidate)
    except FileNotFoundError:
        return None
    return round(usage.free / (1024 ** 3), 2)


def _is_dir_writable(path: Path) -> bool:
    """Return whether the target directory is writable, creating it if needed."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f'.write-test-{uuid.uuid4().hex}'
        probe.write_text('ok')
        probe.unlink()
        return True
    except OSError:
        return False


def _snapshot_model_download_status() -> dict[str, Any]:
    with _MODEL_DOWNLOAD_LOCK:
        state = dict(_MODEL_DOWNLOAD_STATE)
    model_dir = Path(state.get('model_dir') or _default_separator_model_dir())
    models = _models_payload(model_dir)
    four_stem_ready = bool(models['htdemucs_ft.yaml']['ready'])
    six_stem_ready = bool(models['htdemucs_6s.yaml']['ready'])
    wants_six_stems = bool(state.get('six_stems')) or six_stem_ready
    estimated_total_mb = 530 if wants_six_stems else 400
    progress = int(state.get('progress_percent') or 0)
    if four_stem_ready and not state.get('is_downloading') and state.get('status') != 'failed':
        progress = 100
    downloaded_mb = int(round((progress / 100) * estimated_total_mb))
    status = state.get('status') or 'idle'
    if status == 'idle':
        status = 'ready' if four_stem_ready else 'not_found'
    warning = None
    free_gb = _disk_free_gb(model_dir)
    if free_gb is not None and free_gb < 1.0:
        warning = f'Low disk space: only {free_gb} GB available.'

    return {
        'status': status,
        'models_ready': four_stem_ready,
        'six_stem_ready': six_stem_ready,
        'is_downloading': bool(state.get('is_downloading')),
        'progress_percent': max(0, min(100, progress)),
        'downloaded_mb': downloaded_mb,
        'estimated_total_mb': estimated_total_mb,
        'status_message': state.get('status_message') or '',
        'error': state.get('error'),
        'model_dir': str(model_dir),
        'models': models,
        'available_disk_gb': free_gb,
        'warning': warning,
        'output_tail': list(state.get('output_tail') or []),
        'started_at': state.get('started_at'),
        'completed_at': state.get('completed_at'),
        'return_code': state.get('return_code'),
        'pid': state.get('pid'),
    }


def _run_model_download(cmd: list[str], cwd: Path, total_steps: int) -> None:
    process: subprocess.Popen[str] | None = None
    completed_steps = 0
    try:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        with _MODEL_DOWNLOAD_LOCK:
            _MODEL_DOWNLOAD_STATE['process'] = process
            _MODEL_DOWNLOAD_STATE['pid'] = process.pid
        if process.stdout is not None:
            for raw_line in process.stdout:
                line = raw_line.strip()
                if line:
                    with _MODEL_DOWNLOAD_LOCK:
                        tail = list(_MODEL_DOWNLOAD_STATE.get('output_tail') or [])
                        tail.append(line)
                        _MODEL_DOWNLOAD_STATE['output_tail'] = tail[-30:]
                        _MODEL_DOWNLOAD_STATE['status_message'] = line
                if 'ready.' in line:
                    completed_steps += 1
                    progress = int((completed_steps / max(total_steps, 1)) * 100)
                    with _MODEL_DOWNLOAD_LOCK:
                        _MODEL_DOWNLOAD_STATE['progress_percent'] = min(99, progress)
        return_code = process.wait()
        with _MODEL_DOWNLOAD_LOCK:
            _MODEL_DOWNLOAD_STATE['return_code'] = return_code
            _MODEL_DOWNLOAD_STATE['is_downloading'] = False
            _MODEL_DOWNLOAD_STATE['process'] = None
            _MODEL_DOWNLOAD_STATE['pid'] = None
            _MODEL_DOWNLOAD_STATE['completed_at'] = datetime.now(timezone.utc).isoformat()
            if return_code == 0:
                _MODEL_DOWNLOAD_STATE['status'] = 'completed'
                _MODEL_DOWNLOAD_STATE['status_message'] = 'Models downloaded successfully.'
                _MODEL_DOWNLOAD_STATE['progress_percent'] = 100
                _MODEL_DOWNLOAD_STATE['error'] = None
            elif _MODEL_DOWNLOAD_STATE.get('status') == 'cancelling':
                _MODEL_DOWNLOAD_STATE['status'] = 'cancelled'
                _MODEL_DOWNLOAD_STATE['status_message'] = 'Download cancelled.'
            else:
                _MODEL_DOWNLOAD_STATE['status'] = 'failed'
                _MODEL_DOWNLOAD_STATE['error'] = f'Model download failed with exit code {return_code}.'
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - defensive fallback
        with _MODEL_DOWNLOAD_LOCK:
            _MODEL_DOWNLOAD_STATE['is_downloading'] = False
            _MODEL_DOWNLOAD_STATE['process'] = None
            _MODEL_DOWNLOAD_STATE['pid'] = None
            _MODEL_DOWNLOAD_STATE['status'] = 'failed'
            _MODEL_DOWNLOAD_STATE['status_message'] = 'Model download failed.'
            _MODEL_DOWNLOAD_STATE['error'] = str(exc)
            _MODEL_DOWNLOAD_STATE['completed_at'] = datetime.now(timezone.utc).isoformat()
        log.exception('Model download failed: %s', exc)


def _start_model_download(six_stems: bool, model_dir: str | None) -> dict[str, Any]:
    runtime_dir = Path('/srv/shank')
    if not runtime_dir.is_dir():
        runtime_dir = Path(__file__).resolve().parents[1]

    if model_dir:
        raise HTTPException(status_code=400, detail='Custom model_dir is not supported by this endpoint')
    resolved_model_dir = _default_separator_model_dir().resolve()

    with _MODEL_DOWNLOAD_LOCK:
        already_downloading = bool(_MODEL_DOWNLOAD_STATE.get('is_downloading'))
    if already_downloading:
        return {
            'started': False,
            'message': 'A model download is already in progress.',
            **_snapshot_model_download_status(),
        }
    script_path = Path(__file__).resolve().parents[1] / 'scripts' / 'download_stem_models.py'
    if not script_path.is_file():
        raise HTTPException(
            status_code=500,
            detail='Stem model download script is missing from the Docker image.',
        )

    with _MODEL_DOWNLOAD_LOCK:
        _MODEL_DOWNLOAD_STATE.update({
            'is_downloading': True,
            'status': 'downloading',
            'status_message': 'Starting model download...',
            'progress_percent': 0,
            'six_stems': bool(six_stems),
            'model_dir': str(resolved_model_dir),
            'started_at': datetime.now(timezone.utc).isoformat(),
            'completed_at': None,
            'return_code': None,
            'error': None,
            'output_tail': [],
            'pid': None,
            'process': None,
        })

    cmd = ['python3', str(script_path), '--model-dir', str(resolved_model_dir)]
    if six_stems:
        cmd.append('--6stems')
    total_steps = 2 if six_stems else 1
    threading.Thread(
        target=_run_model_download,
        args=(cmd, runtime_dir, total_steps),
        daemon=True,
    ).start()

    return {'started': True, **_snapshot_model_download_status()}
