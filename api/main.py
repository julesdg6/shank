import json
import importlib.util
import math
import logging
import os
import subprocess
import shutil
import threading
import time
import urllib.request
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator


from api.analysis_settings import (
    _analysis_defaults,
    _cuda_available,
    _infer_stem_mode_from_model,
    _normalize_reprocess_setting,
    _normalize_stem_backend,
    _normalize_stem_device,
    _normalize_stem_mode,
    _resolve_reprocess_settings,
    _task_analysis_inputs,
)
from api.fingerprint_similarity import _compare_fingerprints, _load_task_fingerprint
from api.model_downloads import (  # noqa: F401 - _MODEL_* constants re-exported; tests read them via api.main
    _MODEL_CONFIG_MIN_BYTES,
    _MODEL_DOWNLOAD_LOCK,
    _MODEL_DOWNLOAD_STATE,
    _MODEL_WEIGHT_MIN_BYTES,
    _disk_free_gb,
    _is_dir_writable,
    _models_payload,
    _snapshot_model_download_status,
    _start_model_download,
    reset_model_download_state,
)
from api.loop_exports import (
    _cue_points_mixxx_xml,
    _cue_points_rekordbox_xml,
    _cue_points_traktor_nml,
    _prepare_loop_exports,
    _task_cue_points,
    _validated_task_id,
)
from api.paths import resolve_data_path as _resolve_data_path
from api.task_artifacts import _midi_stems_from_task, _mt3_track, _task_artifacts

# Re-initialise the shared download state so importlib.reload(api.main)
# (used by the test harness) observes fresh state, as before the split.
reset_model_download_state()

app = FastAPI(title='SHANK API')

log = logging.getLogger(__name__)

DATA_DIR = Path(os.getenv('DATA_DIR', '/srv/shank/data'))
UPLOADS_DIR = DATA_DIR / 'uploads'
TASKS_DIR = DATA_DIR / 'tasks'
RESULTS_DIR = DATA_DIR / 'results'
DEFAULT_SEPARATOR_MODEL_DIR = Path(os.getenv('AUDIO_SEPARATOR_MODEL_DIR', '/srv/shank/models/separator'))

ALLOWED_AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac'}
ALLOWED_REQUESTED_TYPES = {'melody'}
MAX_UPLOAD_SIZE = 200 * 1024 * 1024  # 200 MB



# ---------------------------------------------------------------------------
# Rate limiting (abuse prevention — authentication is intentionally not used)
# ---------------------------------------------------------------------------

RATE_LIMIT_ENABLED = os.getenv('RATE_LIMIT_ENABLED', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
RATE_LIMIT_MAX_REQUESTS = int(os.getenv('RATE_LIMIT_MAX_REQUESTS', '600'))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv('RATE_LIMIT_WINDOW_SECONDS', '60'))
# Lightweight status/health and OpenAPI surfaces stay exempt so monitoring and
# docker healthchecks are never throttled.
_RATE_LIMIT_EXEMPT_PATHS = frozenset({
    '/openapi.json',
    '/docs',
    '/docs/oauth2-redirect',
    '/redoc',
    '/worker/status',
    '/favicon.ico',
})

_rate_limit_lock = threading.Lock()
_rate_limit_hits: dict[str, deque[float]] = {}


def _rate_limit_client_key(request: Request) -> str:
    """Return the per-client bucket key (direct peer IP, or 'unknown')."""
    client = request.client
    return client.host if client is not None else 'unknown'


@app.middleware('http')
async def rate_limit_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Sliding-window per-client rate limiter returning 429 + Retry-After.

    Counts requests per direct client IP within ``RATE_LIMIT_WINDOW_SECONDS``
    and rejects with HTTP 429 once ``RATE_LIMIT_MAX_REQUESTS`` is exceeded.
    Disabled entirely when ``RATE_LIMIT_ENABLED`` is false. Note: behind a
    reverse proxy the peer address is the proxy's, so deployments that proxy
    should tune the limits accordingly (forwarded-header parsing is out of
    scope for this abuse-prevention layer).
    """
    if not RATE_LIMIT_ENABLED or request.url.path in _RATE_LIMIT_EXEMPT_PATHS:
        return await call_next(request)
    now = time.monotonic()
    key = _rate_limit_client_key(request)
    with _rate_limit_lock:
        hits = _rate_limit_hits.setdefault(key, deque())
        while hits and now - hits[0] > RATE_LIMIT_WINDOW_SECONDS:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(1, int(math.ceil(RATE_LIMIT_WINDOW_SECONDS - (now - hits[0]))))
            response = JSONResponse(
                status_code=429,
                content={'detail': 'Rate limit exceeded. Try again later.'},
            )
            response.headers['Retry-After'] = str(retry_after)
            return response
        hits.append(now)
    return await call_next(request)


def _get_media_type_quality(accept_header: str, media_type: str) -> float:
    """Return the highest q-value that makes ``media_type`` acceptable.

    The parser handles exact media types plus ``type/*`` and ``*/*`` wildcards.
    Invalid entries are ignored. When no matching entry exists, this returns 0.0.
    """
    wanted_type, sep, wanted_subtype = media_type.lower().partition('/')
    if sep != '/' or not wanted_type or not wanted_subtype:
        return 0.0
    best_q = 0.0
    for raw_part in accept_header.split(','):
        part = raw_part.strip()
        if not part:
            continue
        media_range, *params = [item.strip() for item in part.split(';') if item.strip()]
        range_type, sep, range_subtype = media_range.lower().partition('/')
        if sep != '/' or not range_type or not range_subtype:
            continue
        if range_type not in (wanted_type, '*'):
            continue
        if range_subtype not in (wanted_subtype, '*'):
            continue

        q_value = 1.0
        for param in params:
            key, sep, value = param.partition('=')
            if key.strip().lower() != 'q' or sep != '=':
                continue
            try:
                q_value = float(value.strip())
            except ValueError:
                q_value = 0.0
            break
        best_q = max(best_q, q_value)
    return best_q


def _ensure_dirs() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)


def _write_task(task: dict) -> None:
    _ensure_dirs()
    # Parse through uuid.UUID to guarantee a safe, canonical filename.
    safe_task_id = str(uuid.UUID(task['task_id']))
    task_file = TASKS_DIR / f'{safe_task_id}.json'
    task_file.write_text(json.dumps(task, indent=2))


def _safe_task_file(task_id: str) -> Path:
    try:
        safe_task_id = str(uuid.UUID(task_id))
    except ValueError:
        raise HTTPException(status_code=404, detail='Task not found')
    _ensure_dirs()
    return TASKS_DIR / f'{safe_task_id}.json'


def _load_task(task_id: str) -> dict:
    task_file = _safe_task_file(task_id)
    if not task_file.exists():
        raise HTTPException(status_code=404, detail='Task not found')
    try:
        return json.loads(task_file.read_text())
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail='Task file is unreadable')


def _build_analysis_config(
    *,
    enable_mt3: bool | None = None,
    stem_backend: str | None = None,
    stem_model: str | None = None,
    stem_device: str | None = None,
    stem_mode: str | None = None,
    reprocess_mode: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    defaults = _analysis_defaults()
    backend_status = get_stem_backend_status()
    models_status = _snapshot_model_download_status()
    models = models_status.get('models', {})

    resolved_backend = _normalize_stem_backend(stem_backend) or defaults['stem_backend']
    if resolved_backend == 'auto':
        resolved_backend = backend_status.get('active_backend') or 'disabled'
    resolved_mode = _normalize_stem_mode(stem_mode)
    resolved_model = stem_model.strip() if isinstance(stem_model, str) and stem_model.strip() else defaults['stem_model']
    if resolved_mode is None:
        resolved_mode = _infer_stem_mode_from_model(resolved_model)
    elif not stem_model:
        candidate = 'htdemucs_6s.yaml' if resolved_mode == '6_stem' else 'htdemucs_ft.yaml'
        if candidate in models:
            resolved_model = candidate
    resolved_device = _normalize_stem_device(stem_device)
    if resolved_device in (None, 'auto'):
        if resolved_backend == 'demucs':
            resolved_device = _normalize_stem_device(os.getenv('DEMUCS_DEVICE', 'cpu')) or 'cpu'
        else:
            resolved_device = defaults['stem_device']
    reprocess_settings = _resolve_reprocess_settings(reprocess_mode)
    midi_enabled = defaults['midi_enabled'] if enable_mt3 is None else enable_mt3

    warnings: list[str] = []
    if resolved_backend == 'audio_separator':
        model_state = models.get(resolved_model)
        if not isinstance(model_state, dict):
            warnings.append(f'Audio Separator model {resolved_model} is not present in the model directory.')
        elif not model_state.get('ready'):
            warnings.append(f'Audio Separator model {resolved_model} is not ready yet.')
    if resolved_backend == 'demucs' and not backend_status.get('demucs', {}).get('available'):
        warnings.append('Demucs is not currently available.')
    if resolved_backend == 'acestep' and not backend_status.get('acestep', {}).get('configured'):
        warnings.append('Ace-Step is not configured.')
    if resolved_backend in ('disabled', 'none'):
        warnings.append('Stem separation is disabled.')
        resolved_backend = 'disabled'

    analysis_config: dict[str, Any] = {
        'midi': {
            'enabled': bool(midi_enabled),
            'backend': defaults['midi_backend'],
        },
        'stems': {
            'enabled': resolved_backend != 'disabled',
            'backend': resolved_backend,
            'model': resolved_model if resolved_backend == 'audio_separator' else None,
            'device': resolved_device,
            'mode': resolved_mode,
        },
        'reprocess': reprocess_settings,
    }
    if warnings:
        analysis_config['warnings'] = warnings

    task_fields = {
        'enable_mt3': bool(midi_enabled),
        'stem_backend': resolved_backend,
        'stem_model': resolved_model,
        'stem_device': resolved_device,
        'stem_mode': resolved_mode,
        'reprocess_mode': _normalize_reprocess_setting(reprocess_mode),
        'analysis_config': analysis_config,
    }
    return analysis_config, task_fields


def _analysis_settings_payload() -> dict[str, Any]:
    defaults = _analysis_defaults()
    stem_status = get_stem_backend_status()
    midi_status = get_mt3_status()
    models_status = _snapshot_model_download_status()
    warnings: list[str] = []
    if isinstance(models_status.get('warning'), str) and models_status.get('warning'):
        warnings.append(models_status['warning'])
    output_tail = models_status.get('output_tail')
    warnings.extend(output_tail[-3:] if isinstance(output_tail, list) else [])

    model_entries = []
    for name, details in models_status.get('models', {}).items():
        if not isinstance(details, dict):
            continue
        model_entries.append({
            'name': name,
            'mode': _infer_stem_mode_from_model(name),
            'available': bool(details.get('exists')),
            'ready': bool(details.get('ready')),
            'config_only': bool(details.get('config_only')),
        })

    return {
        'defaults': {
            'midi': {
                'selection': 'auto',
                'enabled': defaults['midi_enabled'],
                'backend': defaults['midi_backend'],
            },
            'stems': {
                'backend': defaults['stem_backend'],
                'model': defaults['stem_model'],
                'device': 'auto',
                'mode': defaults['stem_mode'],
                'active_backend': stem_status.get('active_backend'),
            },
            'reprocess': {
                'mode': 'use_current_replace',
                'replace_existing': True,
                'archive_previous': False,
                'use_current_settings': True,
            },
        },
        'midi': midi_status,
        'stem_backends': {
            'configured_backend': stem_status.get('configured_backend'),
            'active_backend': stem_status.get('active_backend'),
            'audio_separator': {
                **stem_status.get('audio_separator', {}),
                'status': (
                    'available, model ready'
                    if stem_status.get('audio_separator', {}).get('available')
                    and stem_status.get('audio_separator', {}).get('model_ready')
                    else 'available, model missing'
                    if stem_status.get('audio_separator', {}).get('available')
                    else 'unavailable'
                ),
            },
            'demucs': {
                **stem_status.get('demucs', {}),
                'status': 'available' if stem_status.get('demucs', {}).get('available') else 'unavailable',
            },
            'acestep': {
                **stem_status.get('acestep', {}),
                'status': (
                    'available'
                    if stem_status.get('acestep', {}).get('healthy')
                    else 'not configured'
                    if not stem_status.get('acestep', {}).get('configured')
                    else 'configured but unhealthy'
                ),
            },
        },
        'available_models': model_entries,
        'devices': {
            'default': 'auto',
            'available': ['auto', 'cpu', *(['cuda'] if _cuda_available() else [])],
            'cuda_available': _cuda_available(),
        },
        'warnings': warnings,
    }


def _archive_task_snapshot(task: dict[str, Any]) -> str | None:
    task_id = task.get('task_id')
    if not isinstance(task_id, str) or not task_id:
        return None
    archive_dir = DATA_DIR / 'results_archives' / task_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    archive_path = archive_dir / archive_name
    archive_path.write_text(json.dumps(task, indent=2))
    return str(archive_path)


async def _queue_audio_task(
    file: UploadFile,
    *,
    requested_type: str | None = None,
    enable_mt3: bool | None = None,
    stem_backend: str | None = None,
    stem_model: str | None = None,
    stem_device: str | None = None,
    stem_mode: str | None = None,
    reprocess_mode: str | None = None,
) -> dict:
    if requested_type is not None and requested_type not in ALLOWED_REQUESTED_TYPES:
        raise HTTPException(status_code=400, detail='Unsupported requested_type')

    suffix = Path(file.filename).suffix.lower() if file.filename else ''
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    task_id = str(uuid.uuid4())
    _ensure_dirs()

    # Enforce size limit before loading into memory
    if file.size is not None and file.size > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f'File exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB',
        )
    # Read at most MAX_UPLOAD_SIZE + 1 bytes so we can detect oversize content
    content = await file.read(MAX_UPLOAD_SIZE + 1)
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f'File exceeds maximum allowed size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB',
        )

    # Save the uploaded file using the internally generated task_id as the filename
    upload_path = UPLOADS_DIR / f"{task_id}{suffix}"
    upload_path.write_bytes(content)

    _, analysis_fields = _build_analysis_config(
        enable_mt3=enable_mt3,
        stem_backend=stem_backend,
        stem_model=stem_model,
        stem_device=stem_device,
        stem_mode=stem_mode,
        reprocess_mode=reprocess_mode,
    )

    task: dict[str, Any] = {
        'task_id': task_id,
        'type': 'upload',
        'source': file.filename,
        'file_path': str(upload_path),
        'status': 'pending',
        'created_at': datetime.now(timezone.utc).isoformat(),
        **analysis_fields,
    }
    if requested_type is not None:
        task['requested_type'] = requested_type
    _write_task(task)

    return {'task_id': task_id, 'status': 'pending'}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

_UI_DIR = Path(__file__).parent / 'ui'


@app.get('/', response_model=None)
def read_root(request: Request) -> FileResponse | dict[str, Any]:
    """Serve the dashboard for browser-style requests and JSON for API clients.

    When HTML and JSON are equally acceptable, prefer HTML so the bare root path
    behaves as the product landing page in browsers. If the Accept header is
    missing or does not express a preference for either HTML or JSON, default to
    the dashboard for the same reason.
    """
    accept_header = request.headers.get('accept', '')
    if accept_header.strip():
        html_quality = _get_media_type_quality(accept_header, 'text/html')
        json_quality = _get_media_type_quality(accept_header, 'application/json')
    else:
        html_quality = 1.0
        json_quality = 0.0
    if html_quality == 0 and json_quality == 0:
        html_quality = 1.0
    accepts_html = html_quality > 0 and html_quality >= json_quality
    index_file = _UI_DIR / 'index.html'
    if accepts_html:
        if index_file.is_file():
            return FileResponse(index_file, media_type='text/html')
        log.warning('Dashboard HTML requested at / but %s is missing', index_file)
    return {'status': 'online', 'service': 'SHANK API'}


# ---------------------------------------------------------------------------
# Upload audio file
# ---------------------------------------------------------------------------

@app.post('/tasks/upload', status_code=202)
async def upload_audio(
    file: UploadFile = File(...),
    enable_mt3: bool | None = Form(default=None),
    stem_backend: str | None = Form(default=None),
    stem_model: str | None = Form(default=None),
    stem_device: str | None = Form(default=None),
    stem_mode: str | None = Form(default=None),
) -> JSONResponse:
    """Accept an audio file (MP3, WAV, FLAC) and queue it for analysis."""
    return JSONResponse(
        status_code=202,
        content=await _queue_audio_task(
            file,
            enable_mt3=enable_mt3,
            stem_backend=stem_backend,
            stem_model=stem_model,
            stem_device=stem_device,
            stem_mode=stem_mode,
        ),
    )


@app.post('/tasks/melody', status_code=202)
async def submit_melody(
    file: UploadFile = File(...),
    enable_mt3: bool = Form(True),
    stem_backend: str | None = Form(default=None),
    stem_model: str | None = Form(default=None),
    stem_device: str | None = Form(default=None),
    stem_mode: str | None = Form(default=None),
) -> JSONResponse:
    """Accept an audio file and queue a melody-focused analysis task."""
    return JSONResponse(
        status_code=202,
        content=await _queue_audio_task(
            file,
            requested_type='melody',
            enable_mt3=enable_mt3,
            stem_backend=stem_backend,
            stem_model=stem_model,
            stem_device=stem_device,
            stem_mode=stem_mode,
        ),
    )


# ---------------------------------------------------------------------------
# Submit YouTube URL
# ---------------------------------------------------------------------------

class URLRequest(BaseModel):
    url: str
    enable_mt3: bool | None = None
    stem_backend: str | None = None
    stem_model: str | None = None
    stem_device: str | None = None
    stem_mode: str | None = None

    @field_validator('url')
    @classmethod
    def must_be_youtube(cls, v: str) -> str:
        """Reject non-YouTube or non-HTTPS URLs."""
        if not (
            v.startswith('https://www.youtube.com/')
            or v.startswith('https://youtu.be/')
        ):
            raise ValueError('url must be a YouTube HTTPS URL')
        return v


@app.post('/tasks/url', status_code=202)
def submit_url(body: URLRequest) -> JSONResponse:
    """Accept a YouTube URL and queue it for analysis."""
    task_id = str(uuid.uuid4())
    _, analysis_fields = _build_analysis_config(
        enable_mt3=body.enable_mt3,
        stem_backend=body.stem_backend,
        stem_model=body.stem_model,
        stem_device=body.stem_device,
        stem_mode=body.stem_mode,
    )

    task: dict[str, Any] = {
        'task_id': task_id,
        'type': 'url',
        'source': body.url,
        'status': 'pending',
        'created_at': datetime.now(timezone.utc).isoformat(),
        **analysis_fields,
    }
    _write_task(task)

    return JSONResponse(status_code=202, content={'task_id': task_id, 'status': 'pending'})


@app.get('/tasks/completed')
def list_completed_tasks() -> dict[str, Any]:
    """Return all tasks with status='done', sorted by completion time desc."""
    _ensure_dirs()
    completed_tasks = []
    for task_file in TASKS_DIR.glob('*.json'):
        try:
            task = json.loads(task_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if task.get('status') == 'done':
            completed_tasks.append(task)

    completed_tasks.sort(key=lambda task: task.get('completed_at') or '', reverse=True)
    return {'tasks': completed_tasks}


@app.get('/tasks/fingerprints')
def list_task_fingerprints() -> dict[str, Any]:
    """Return Audio DNA fingerprints for all completed tasks.

    The response maps each ``task_id`` to its fingerprint dict.  Fingerprints
    are loaded from the on-disk ``fingerprint.json`` artifact written by the
    worker when a task completes.  Tasks that have no fingerprint yet (e.g.
    still processing, or processed before this feature was added) are omitted.

    Callers can use the returned fingerprints for:

    * **Duplicate detection** – find tasks sharing the same ``fingerprint_hash``.
    * **Collection organisation** – group by ``key`` or ``bpm`` range.
    * **Similarity search** – compare ``energy_profile``/``spectral_profile``
      vectors using cosine similarity or nearest-neighbour algorithms.
    """
    _ensure_dirs()
    fingerprints: dict[str, Any] = {}
    for task_file in TASKS_DIR.glob('*.json'):
        try:
            task = json.loads(task_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if task.get('status') != 'done':
            continue
        task_id = task.get('task_id')
        if not isinstance(task_id, str):
            continue
        structured_results = task.get('results')
        if not isinstance(structured_results, dict):
            continue
        fp_path = structured_results.get('fingerprint_json')
        if not isinstance(fp_path, str) or not fp_path:
            continue
        resolved = _resolve_data_path(fp_path)
        if resolved is None:
            continue
        try:
            fingerprint = json.loads(resolved.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(fingerprint, dict) and fingerprint:
            fingerprints[task_id] = fingerprint
    return {'fingerprints': fingerprints}


# ---------------------------------------------------------------------------
# Reprocess task
# ---------------------------------------------------------------------------

_VALID_REPROCESS_MODES = frozenset({
    'all',
    'audio_analysis',
    'stems',
    'midi',
    'metadata',
    'ai_prompts',
})


class ReprocessRequest(BaseModel):
    mode: str = 'all'
    preserve_existing: bool | None = None
    enable_mt3: bool | None = None
    stem_backend: str | None = None
    stem_model: str | None = None
    stem_device: str | None = None
    stem_mode: str | None = None
    reprocess_mode: str | None = None


@app.post('/tasks/{task_id}/reprocess', status_code=202)
def reprocess_task(task_id: str, body: ReprocessRequest) -> JSONResponse:
    """Requeue a task using either current settings or the original task snapshot."""
    if body.mode not in _VALID_REPROCESS_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{body.mode}'. Valid modes: {sorted(_VALID_REPROCESS_MODES)}",
        )

    original = _load_task(task_id)
    task_type = original.get('type')
    source = original.get('source')

    if not source:
        raise HTTPException(status_code=400, detail='Original task has no source to reprocess')
    if task_type not in ('url', 'upload'):
        raise HTTPException(status_code=400, detail=f"Cannot reprocess task of type '{task_type}'")

    reprocess_settings = _resolve_reprocess_settings(
        body.reprocess_mode,
        preserve_existing=body.preserve_existing,
    )
    normalized_reprocess_mode = (
        _normalize_reprocess_setting(body.reprocess_mode)
        if body.reprocess_mode is not None
        else 'use_current_archive'
        if body.preserve_existing is True
        else 'use_current_replace'
    )
    original_inputs = _task_analysis_inputs(original)
    current_analysis_inputs = {
        'enable_mt3': body.enable_mt3,
        'stem_backend': body.stem_backend,
        'stem_model': body.stem_model,
        'stem_device': body.stem_device,
        'stem_mode': body.stem_mode,
        'reprocess_mode': body.reprocess_mode,
    }
    selected_inputs = current_analysis_inputs if reprocess_settings['use_current_settings'] else original_inputs
    selected_enable_mt3 = selected_inputs.get('enable_mt3')
    selected_stem_backend = selected_inputs.get('stem_backend')
    selected_stem_model = selected_inputs.get('stem_model')
    selected_stem_device = selected_inputs.get('stem_device')
    selected_stem_mode = selected_inputs.get('stem_mode')
    _, analysis_fields = _build_analysis_config(
        enable_mt3=selected_enable_mt3 if isinstance(selected_enable_mt3, bool) else None,
        stem_backend=selected_stem_backend if isinstance(selected_stem_backend, str) else None,
        stem_model=selected_stem_model if isinstance(selected_stem_model, str) else None,
        stem_device=selected_stem_device if isinstance(selected_stem_device, str) else None,
        stem_mode=selected_stem_mode if isinstance(selected_stem_mode, str) else None,
        reprocess_mode=normalized_reprocess_mode,
    )
    analysis_fields['analysis_config']['reprocess'] = reprocess_settings
    analysis_fields['reprocess_mode'] = normalized_reprocess_mode

    archive_path = _archive_task_snapshot(original) if reprocess_settings['archive_previous'] else None

    reset_task: dict[str, Any] = {
        'task_id': task_id,
        'type': task_type,
        'source': source,
        'status': 'pending',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'reprocess_target': body.mode,
        'reprocess_count': int(original.get('reprocess_count') or 0) + 1,
        **analysis_fields,
    }
    if archive_path:
        reset_task['archived_analysis'] = archive_path

    if task_type == 'upload':
        file_path = original.get('file_path')
        if file_path:
            reset_task['file_path'] = file_path
        requested_type = original.get('requested_type')
        if requested_type:
            reset_task['requested_type'] = requested_type

    if task_type == 'url' and isinstance(original.get('youtube'), dict):
        reset_task['youtube'] = original['youtube']
        reset_task['source_type'] = original.get('source_type')

    _write_task(reset_task)

    return JSONResponse(
        status_code=202,
        content={
            'task_id': task_id,
            'source_task_id': task_id,
            'status': 'pending',
            'archived_analysis': archive_path,
        },
    )


# ---------------------------------------------------------------------------
# Get task status
# ---------------------------------------------------------------------------

@app.get('/tasks/{task_id}')
def get_task(task_id: str) -> dict[str, Any]:
    """Return the current status of a queued task."""
    return _load_task(task_id)


@app.get('/tasks/{task_id}/report', response_model=None)
def get_task_report(task_id: str, format: str = 'json', request: Request = None) -> Response | dict[str, Any]:  # type: ignore[assignment]
    """Return a complete song-breakdown report for a completed task.

    Supported formats (via ``?format=`` query parameter or ``Accept`` header):

    * ``json``  – structured JSON (default)
    * ``html``  – self-contained HTML page with inline SVG charts
    * ``pdf``   – multi-page PDF (requires matplotlib)

    The ``Accept`` header is checked when no ``format`` parameter is supplied:
    ``text/html`` → HTML, ``application/pdf`` → PDF, everything else → JSON.
    """
    from api.report import build_report_json, build_report_html, build_report_pdf

    task = _load_task(task_id)

    # Resolve format from query param or Accept header.
    fmt = format.lower().strip()
    if fmt == 'json' and request is not None:
        accept = request.headers.get('accept', '')
        if _get_media_type_quality(accept, 'text/html') > _get_media_type_quality(accept, 'application/json'):
            fmt = 'html'
        elif _get_media_type_quality(accept, 'application/pdf') > _get_media_type_quality(accept, 'application/json'):
            fmt = 'pdf'

    if fmt == 'html':
        html_content = build_report_html(task)
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content=html_content)

    if fmt == 'pdf':
        try:
            pdf_bytes = build_report_pdf(task)
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail=f'PDF generation requires matplotlib: {exc}',
            )
        from fastapi.responses import Response
        safe_task_id = _validated_task_id(task_id)
        return Response(
            content=pdf_bytes,
            media_type='application/pdf',
            headers={'Content-Disposition': f'attachment; filename="shank-report-{safe_task_id}.pdf"'},
        )

    # Default: JSON
    return build_report_json(task)


@app.get('/tasks/{task_id}/artifacts')
def list_task_artifacts(task_id: str) -> dict[str, Any]:
    """List the artifact names available for a task.

    Args:
        task_id: Identifier of the task.

    Returns:
        ``{'artifacts': [...]}`` with sorted artifact names, or 404 if the
        task does not exist.
    """
    task = _load_task(task_id)
    artifacts = _task_artifacts(task)
    return {'artifacts': sorted(artifacts.keys())}


@app.get('/tasks/{task_id}/artifacts/{artifact_name}')
def download_task_artifact(task_id: str, artifact_name: str) -> FileResponse:
    """Download one artifact file produced for a task.

    Args:
        task_id: Identifier of the task.
        artifact_name: Artifact name as listed by ``/tasks/{task_id}/artifacts``.

    Returns:
        The artifact as a file download, or 404 if unknown.
    """
    task = _load_task(task_id)
    artifacts = _task_artifacts(task)
    artifact = artifacts.get(artifact_name)
    if artifact is None:
        raise HTTPException(status_code=404, detail='Artifact not found')
    return FileResponse(path=artifact, filename=artifact.name)


@app.get('/tasks/{task_id}/mt3/midi/{track_name}')
def download_mt3_midi(task_id: str, track_name: str) -> FileResponse:
    """Download a MIDI transcription artifact for full mix or a specific stem."""
    task = _load_task(task_id)
    track = _mt3_track(task, track_name)
    midi_path = track.get('midi_path') if isinstance(track, dict) else None
    if not isinstance(midi_path, str) or not midi_path:
        raise HTTPException(status_code=404, detail='MIDI not found')
    resolved = _resolve_data_path(midi_path)
    if resolved is None:
        raise HTTPException(status_code=404, detail='MIDI not found')
    return FileResponse(path=resolved, media_type='audio/midi', filename=resolved.name)


@app.get('/tasks/{task_id}/mt3/notes/{track_name}')
def get_mt3_notes(task_id: str, track_name: str) -> Any:
    """Return MIDI note metadata JSON for full mix or a specific stem."""
    task = _load_task(task_id)
    track = _mt3_track(task, track_name)
    notes_path = track.get('notes_path') if isinstance(track, dict) else None
    if not isinstance(notes_path, str) or not notes_path:
        raise HTTPException(status_code=404, detail='MIDI note metadata not found')
    resolved = _resolve_data_path(notes_path)
    if resolved is None:
        raise HTTPException(status_code=404, detail='MIDI note metadata not found')
    try:
        return json.loads(resolved.read_text())
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail='MIDI note metadata is unreadable')


# ---------------------------------------------------------------------------
# MIDI stem extraction endpoints
# ---------------------------------------------------------------------------

@app.get('/tasks/{task_id}/midi-stems')
def list_midi_stems(task_id: str) -> dict[str, Any]:
    """List available MIDI stem roles for a task.

    Returns ``{"roles": [...], "status": "...", "backend": "..."}`` where
    ``roles`` is a list of available role names (e.g. ``drums``, ``bass``,
    ``melody``, ``chords``).
    """
    task = _load_task(task_id)
    midi_stems_data = task.get('midi_stems')
    if not isinstance(midi_stems_data, dict):
        return {'roles': [], 'status': 'unavailable', 'backend': None}
    stems = _midi_stems_from_task(task)
    available_roles = [
        role for role, info in stems.items()
        if isinstance(info, dict) and isinstance(info.get('midi_path'), str)
        and _resolve_data_path(info['midi_path']) is not None
    ]
    return {
        'roles': sorted(available_roles),
        'status': midi_stems_data.get('status', 'unknown'),
        'backend': midi_stems_data.get('backend'),
        'warnings': midi_stems_data.get('warnings') or [],
        'errors': midi_stems_data.get('errors') or [],
    }


@app.get('/tasks/{task_id}/midi-stems/{role}')
def download_midi_stem(task_id: str, role: str) -> FileResponse:
    """Download the MIDI file for a specific stem role (drums, bass, melody, chords)."""
    task = _load_task(task_id)
    stems = _midi_stems_from_task(task)
    stem_info = stems.get(role)
    if not isinstance(stem_info, dict):
        raise HTTPException(status_code=404, detail=f'MIDI stem {role!r} not found')
    midi_path = stem_info.get('midi_path')
    if not isinstance(midi_path, str) or not midi_path:
        raise HTTPException(status_code=404, detail=f'MIDI stem {role!r} has no MIDI file')
    resolved = _resolve_data_path(midi_path)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f'MIDI stem {role!r} file not found on disk')
    return FileResponse(path=resolved, media_type='audio/midi', filename=f'{role}.mid')


@app.get('/tasks/{task_id}/chords')
def get_task_chords(task_id: str) -> dict[str, Any]:
    """Return the chord detection results for a completed task.

    The response mirrors the ``chords`` field of the task JSON and includes
    ``segments`` (each with ``symbol``, ``root``, ``quality``, ``confidence``,
    ``start_seconds``, ``end_seconds``) and a flat ``progression`` list.
    """
    task = _load_task(task_id)
    chords = task.get('chords')
    if not isinstance(chords, dict):
        raise HTTPException(status_code=404, detail='Chord data not available for this task')
    return chords


@app.get('/tasks/{task_id}/harmonic')
def get_task_harmonic(task_id: str) -> dict[str, Any]:
    """Return the harmonic analysis for a completed task.

    The response contains:

    * ``key`` – the globally detected key string (e.g. ``'C major'``).
    * ``key_changes`` – list of key-change events, each with
      ``time_seconds``, ``timestamp`` (``MM:SS``), ``key``, and
      ``confidence``.
    * ``segments`` – chord segments enriched with ``roman_numeral``
      (e.g. ``'I'``, ``'vi'``, ``'bVII'``) and ``is_borrowed`` (bool).
    * ``borrowed_chords`` – filtered list of segments where ``is_borrowed``
      is ``true``.
    """
    task = _load_task(task_id)
    harmonic = task.get('harmonic')
    if not isinstance(harmonic, dict):
        raise HTTPException(status_code=404, detail='Harmonic analysis not available for this task')
    return harmonic


@app.get('/tasks/{task_id}/beatgrid')
def get_task_beatgrid(task_id: str) -> dict[str, Any]:
    """Return the beat grid and beat detection metadata for a completed task.

    The response contains:

    * ``beatgrid`` – beat grid with ``bpm``, ``first_beat_seconds``, and a
      ``beats`` list.  Each beat entry has an ``index`` and ``time``
      (seconds).  Variable-tempo grids additionally carry a ``local_bpm``
      per beat and a top-level ``mode`` of ``'variable_tempo'``.
    * ``beat_detection`` – detection metadata including the ``engine`` used
      (``'librosa'``, ``'madmom'``, or ``'mixxx'``), ``mode``,
      ``first_beat_seconds``, ``beat_count``, and ``confidence`` (0–1 or
      ``null`` when unavailable).
    """
    task = _load_task(task_id)
    beatgrid = task.get('beatgrid')
    if not isinstance(beatgrid, dict):
        raise HTTPException(status_code=404, detail='Beatgrid data not available for this task')
    result: dict[str, Any] = {'beatgrid': beatgrid}
    beat_detection = task.get('beat_detection')
    if isinstance(beat_detection, dict):
        result['beat_detection'] = beat_detection
    return result


@app.get('/tasks/{task_id}/fingerprint')
def get_task_fingerprint(task_id: str) -> dict[str, Any]:
    """Return the Audio DNA fingerprint for a completed task.

    The fingerprint encodes key musical characteristics for duplicate detection,
    similarity search, collection organisation, and recommendation.

    Fields:

    * ``version``          – fingerprint schema version.
    * ``bpm``              – raw BPM float.
    * ``bpm_normalized``   – BPM normalised to [0, 1] on a 0–200 BPM scale.
    * ``key``              – musical key, e.g. ``'A minor'``.
    * ``key_index``        – integer 0–23 encoding tonic + mode.
    * ``chord_profile``    – duration-weighted chord frequency map.
    * ``energy_profile``   – 32-bin normalised energy curve.
    * ``spectral_profile`` – 8-bin normalised mel-spectral summary.
    * ``duration_seconds`` – track length in seconds.
    * ``fingerprint_hash`` – SHA-256 hex digest for quick duplicate lookup.
    """
    task = _load_task(task_id)
    structured_results = task.get('results')
    if isinstance(structured_results, dict):
        fp_path = structured_results.get('fingerprint_json')
        if isinstance(fp_path, str) and fp_path:
            resolved = _resolve_data_path(fp_path)
            if resolved is not None:
                try:
                    fingerprint = json.loads(resolved.read_text())
                    if isinstance(fingerprint, dict) and fingerprint:
                        return fingerprint
                except (OSError, json.JSONDecodeError):
                    pass
    raise HTTPException(status_code=404, detail='Fingerprint not available for this task')


@app.get('/tasks/{task_id}/similar')
def get_similar_tasks(task_id: str, limit: int = 10) -> dict[str, Any]:
    """Find completed tasks with audio fingerprints similar to *task_id*.

    Similarity is computed across four weighted dimensions:

    * **BPM** – ratio of the lower to higher BPM (weight 25%).
    * **Key** – exact key match scores 100 %; same tonic in different mode
      scores 50 % (weight 25%).
    * **Chord progression** – Jaccard index over the de-duplicated chord sets
      (weight 25%).
    * **Energy curve** – cosine similarity of the coarsened energy profiles
      (weight 25%).

    Returns a list of matches sorted by descending similarity, each with
    ``task_id``, ``similarity`` (0–100), ``reasons``, and ``details``.
    """
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail='limit must be between 1 and 100')
    safe_task_id = _validated_task_id(task_id)
    target_task = _load_task(task_id)
    target_fp = _load_task_fingerprint(target_task)
    if target_fp is None:
        raise HTTPException(status_code=404, detail='Fingerprint not available for this task')

    _ensure_dirs()
    matches: list[dict[str, Any]] = []
    for task_file in TASKS_DIR.glob('*.json'):
        try:
            candidate = json.loads(task_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if candidate.get('status') != 'done':
            continue
        candidate_id = str(candidate.get('task_id') or task_file.stem)
        if candidate_id == safe_task_id:
            continue
        candidate_fp = _load_task_fingerprint(candidate)
        if candidate_fp is None:
            continue
        comparison = _compare_fingerprints(target_fp, candidate_fp)
        matches.append({
            'task_id': candidate_id,
            'similarity': comparison['similarity'],
            'reasons': comparison['reasons'],
            'details': comparison['details'],
        })

    matches.sort(key=lambda m: m['similarity'], reverse=True)
    return {
        'task_id': safe_task_id,
        'matches': matches[:limit],
    }


# ---------------------------------------------------------------------------
# Cue points
# ---------------------------------------------------------------------------


@app.get('/tasks/{task_id}/cue-points')
def get_task_cue_points(task_id: str) -> dict[str, Any]:
    """Return the DJ cue points for a completed task.

    Each entry contains:

    * ``name`` – display label (e.g. ``'Intro'``, ``'Verse'``, ``'Chorus'``).
    * ``time_seconds`` – cue position in seconds.
    * ``hot_cue`` – zero-based hot cue index (0 = A, 1 = B, …, 7 = H).
    * ``color`` – recommended hex colour string (e.g. ``'#28E614'``).
    """
    task = _load_task(task_id)
    cue_points = _task_cue_points(task)
    if not cue_points:
        raise HTTPException(status_code=404, detail='Cue point data not available for this task')
    return {'cue_points': cue_points}


@app.get('/tasks/{task_id}/cue-points/export/rekordbox')
def export_cue_points_rekordbox(task_id: str) -> Response:
    """Export cue points as a Rekordbox-compatible XML library file.

    The response is a ``application/xml`` download named
    ``<task_id>_cue_points_rekordbox.xml``.  Import this file into Rekordbox
    via *File → Import → rekordbox xml*.
    """
    task = _load_task(task_id)
    cue_points = _task_cue_points(task)
    if not cue_points:
        raise HTTPException(status_code=404, detail='Cue point data not available for this task')

    analysis_raw = task.get('analysis')
    full_mix: dict[str, Any] = {}
    if isinstance(analysis_raw, dict):
        fm = analysis_raw.get('full_mix')
        if isinstance(fm, dict):
            full_mix = fm

    xml_content = _cue_points_rekordbox_xml(
        cue_points,
        title=str(task.get('title') or task.get('source') or ''),
        artist=str(task.get('artist') or ''),
        bpm=full_mix.get('bpm'),
        key=full_mix.get('key'),
        duration_seconds=full_mix.get('duration_seconds'),
        file_location=str(task.get('normalized_path') or ''),
    )
    filename = f'{task_id}_cue_points_rekordbox.xml'
    return Response(
        content=xml_content,
        media_type='application/xml',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/tasks/{task_id}/cue-points/export/traktor')
def export_cue_points_traktor(task_id: str) -> Response:
    """Export cue points as a Traktor-compatible NML file.

    The response is a ``application/xml`` download named
    ``<task_id>_cue_points_traktor.nml``.  Import into Traktor Pro via
    *Preferences → File Management → Import* or by dropping the NML onto the
    Traktor collection.
    """
    task = _load_task(task_id)
    cue_points = _task_cue_points(task)
    if not cue_points:
        raise HTTPException(status_code=404, detail='Cue point data not available for this task')

    analysis_raw = task.get('analysis')
    full_mix: dict[str, Any] = {}
    if isinstance(analysis_raw, dict):
        fm = analysis_raw.get('full_mix')
        if isinstance(fm, dict):
            full_mix = fm

    nml_content = _cue_points_traktor_nml(
        cue_points,
        title=str(task.get('title') or task.get('source') or ''),
        artist=str(task.get('artist') or ''),
        bpm=full_mix.get('bpm'),
        file_location=str(task.get('normalized_path') or ''),
    )
    filename = f'{task_id}_cue_points_traktor.nml'
    return Response(
        content=nml_content,
        media_type='application/xml',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/tasks/{task_id}/cue-points/export/mixxx')
def export_cue_points_mixxx(task_id: str) -> Response:
    """Export cue points as a Mixxx library XML file.

    The response is a ``application/xml`` download named
    ``<task_id>_cue_points_mixxx.xml``.  Import into Mixxx via
    *Library → Import Library Backup* or by copying into the Mixxx library
    directory.
    """
    task = _load_task(task_id)
    cue_points = _task_cue_points(task)
    if not cue_points:
        raise HTTPException(status_code=404, detail='Cue point data not available for this task')

    xml_content = _cue_points_mixxx_xml(
        cue_points,
        title=str(task.get('title') or task.get('source') or ''),
        artist=str(task.get('artist') or ''),
        file_location=str(task.get('normalized_path') or ''),
    )
    filename = f'{task_id}_cue_points_mixxx.xml'
    return Response(
        content=xml_content,
        media_type='application/xml',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/tasks/{task_id}/loops')
def list_task_loop_exports(task_id: str, start_bar: int = 1, bars: int = 4) -> dict[str, Any]:
    """List rendered loop clips for a bar range of a task.

    Args:
        task_id: Identifier of the task.
        start_bar: First bar of the loop window (1-based).
        bars: Number of bars to render.

    Returns:
        Window metadata plus a ``clips`` list with per-format download URLs
        and a ``zip_url`` for the full archive.
    """
    safe_task_id = _validated_task_id(task_id)
    task = _load_task(task_id)
    exports = _prepare_loop_exports(task, task_id, start_bar=start_bar, bars=bars)
    clips: list[dict[str, Any]] = []
    for clip in exports['clips']:
        clips.append({
            'clip_id': clip['clip_id'],
            'label': clip['label'],
            'format': clip['format'],
            'filename': clip['filename'],
            'download_url': (
                f'/tasks/{safe_task_id}/loops/{clip["clip_id"]}'
                f'?start_bar={start_bar}&bars={bars}'
            ),
            'media_type': clip['media_type'],
        })
    return {
        'start_bar': exports['start_bar'],
        'bars': exports['bars'],
        'bar_count': exports['bar_count'],
        'start_seconds': exports['start_seconds'],
        'end_seconds': exports['end_seconds'],
        'clips': clips,
        'zip_url': f'/tasks/{safe_task_id}/loops/zip?start_bar={start_bar}&bars={bars}',
    }


@app.get('/tasks/{task_id}/loops/zip')
def download_task_loop_zip(task_id: str, start_bar: int = 1, bars: int = 4) -> FileResponse:
    """Download all loop clips for a bar range as a ZIP archive.

    Args:
        task_id: Identifier of the task.
        start_bar: First bar of the loop window (1-based).
        bars: Number of bars to render.

    Returns:
        ZIP archive of the rendered clips, or 404 if not available.
    """
    task = _load_task(task_id)
    exports = _prepare_loop_exports(task, task_id, start_bar=start_bar, bars=bars)
    zip_path = exports['zip_path']
    resolved_zip = _resolve_data_path(str(zip_path))
    if resolved_zip is None:
        raise HTTPException(status_code=404, detail='Loop ZIP not available')
    return FileResponse(path=resolved_zip, filename=resolved_zip.name, media_type='application/zip')


@app.get('/tasks/{task_id}/loops/{clip_id}')
def download_task_loop_clip(task_id: str, clip_id: str, start_bar: int = 1, bars: int = 4) -> FileResponse:
    """Download a single rendered loop clip.

    Args:
        task_id: Identifier of the task.
        clip_id: Clip identifier as listed by ``/tasks/{task_id}/loops``.
        start_bar: First bar of the loop window (1-based).
        bars: Number of bars to render.

    Returns:
        The clip audio file, or 404 if not available.
    """
    task = _load_task(task_id)
    exports = _prepare_loop_exports(task, task_id, start_bar=start_bar, bars=bars)
    clip = next((entry for entry in exports['clips'] if entry['clip_id'] == clip_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail='Loop clip not available')
    resolved_clip = _resolve_data_path(str(clip['path']))
    if resolved_clip is None:
        raise HTTPException(status_code=404, detail='Loop clip not available')
    return FileResponse(path=resolved_clip, filename=clip['filename'], media_type=clip['media_type'])


# ---------------------------------------------------------------------------
# Worker status
# ---------------------------------------------------------------------------


@app.get('/worker/status')
def get_worker_status() -> dict[str, Any]:
    """Return the current health status of the background worker process.

    The worker writes a heartbeat timestamp to *DATA_DIR/.worker_heartbeat*
    at the start of every poll cycle.  This endpoint reads that file and
    reports whether the heartbeat is recent enough to consider the worker
    alive.
    """
    heartbeat_file = DATA_DIR / '.worker_heartbeat'
    stale_threshold = int(os.getenv('POLL_INTERVAL', '10')) * 3 + 30

    try:
        raw = heartbeat_file.read_text().strip()
        last_beat = datetime.fromisoformat(raw)
        # Ensure timezone-aware for comparison: assume UTC if naive
        if last_beat.tzinfo is None:
            last_beat = last_beat.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age_seconds = (now - last_beat).total_seconds()
        online = age_seconds <= stale_threshold
        return {
            'status': 'online' if online else 'offline',
            'last_heartbeat': raw,
            'age_seconds': round(age_seconds, 1),
            'stale_threshold_seconds': stale_threshold,
        }
    except FileNotFoundError:
        return {
            'status': 'offline',
            'last_heartbeat': None,
            'age_seconds': None,
            'stale_threshold_seconds': stale_threshold,
        }
    except Exception as exc:
        log.warning('Failed to read worker heartbeat: %s', exc)
        return {
            'status': 'unknown',
            'last_heartbeat': None,
            'age_seconds': None,
            'stale_threshold_seconds': stale_threshold,
        }


@app.get('/doctor')
def get_doctor_status() -> dict[str, Any]:
    """Return a consolidated deployment health snapshot."""
    worker_status = get_worker_status()
    stem_backend_status = get_stem_backend_status()
    transcription_status = get_transcription_status()
    models_status = _snapshot_model_download_status()

    ffmpeg_path = shutil.which('ffmpeg')
    yt_dlp_path = shutil.which('yt-dlp')
    model_entries = models_status.get('models', {})
    found_models = [name for name, details in model_entries.items() if details.get('exists')]
    missing_models = [name for name, details in model_entries.items() if not details.get('exists')]
    free_disk_gb = _disk_free_gb(DATA_DIR)

    return {
        'api': {'ok': True, 'service': 'SHANK API'},
        'worker': worker_status,
        'ffmpeg': {'available': ffmpeg_path is not None, 'path': ffmpeg_path},
        'yt_dlp': {'available': yt_dlp_path is not None, 'path': yt_dlp_path},
        'stem_backend': stem_backend_status,
        'models': {
            'model_dir': models_status.get('model_dir'),
            'models_ready': bool(models_status.get('models_ready')),
            'found': found_models,
            'missing': missing_models,
        },
        'transcription': transcription_status,
        'data_dir': {
            'path': str(DATA_DIR),
            'writable': _is_dir_writable(DATA_DIR),
        },
        'disk': {'free_gb': free_disk_gb},
    }


@app.get('/analysis/settings')
def get_analysis_settings() -> dict[str, Any]:
    """Return page-level analysis defaults, availability, and warnings."""
    return _analysis_settings_payload()


@app.get('/transcription/status')
def get_transcription_status() -> dict[str, Any]:
    """Return MIDI transcription availability and current backend configuration."""
    backend = os.getenv('TRANSCRIPTION_BACKEND', 'basic_pitch').strip() or 'basic_pitch'
    mt3_enabled = os.getenv('MT3_ENABLED', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
    service_url = os.getenv('MT3_SERVICE_URL', '').strip().rstrip('/')
    # MT3 requires a service URL; other backends (e.g. basic_pitch) run in-process
    service_required = backend == 'mt3'
    return {
        'backend': backend,
        'mt3_enabled': mt3_enabled,
        'service_configured': bool(service_url),
        'service_url': service_url or None,
        'available': mt3_enabled and (not service_required or bool(service_url)),
    }
# ---------------------------------------------------------------------------
# Stem backend status
# ---------------------------------------------------------------------------

@app.get('/stem-backend/status')
def get_stem_backend_status() -> dict[str, Any]:
    """Return the configured stem separation backend and its health status."""
    configured_backend = os.getenv('STEM_BACKEND', 'auto').strip().lower()
    ace_step_url = os.getenv('ACE_STEP_API_URL', '').strip().rstrip('/')
    ace_step_key = os.getenv('ACE_STEP_API_KEY', '').strip()
    audio_separator_model = os.getenv('AUDIO_SEPARATOR_MODEL', 'htdemucs_ft.yaml').strip() or 'htdemucs_ft.yaml'
    audio_separator_model_dir = Path(os.getenv('AUDIO_SEPARATOR_MODEL_DIR', '/srv/shank/models/separator'))
    demucs_model = os.getenv('DEMUCS_MODEL', 'htdemucs').strip() or 'htdemucs'
    demucs_device = os.getenv('DEMUCS_DEVICE', 'cpu').strip() or 'cpu'

    # Check Ace-Step reachability with a short timeout.
    ace_step_healthy = False
    if ace_step_url:
        try:
            req = urllib.request.Request(ace_step_url)
            if ace_step_key:
                req.add_header('Authorization', f'Bearer {ace_step_key}')
            with urllib.request.urlopen(req, timeout=3):
                ace_step_healthy = True
        except Exception as exc:
            log.debug('Ace-Step health check failed: %s', exc)
            ace_step_healthy = False

    audio_separator_available = importlib.util.find_spec('audio_separator') is not None
    audio_separator_models = _models_payload(audio_separator_model_dir)
    audio_separator_model_status = audio_separator_models.get(
        audio_separator_model,
        {'exists': False, 'size_bytes': 0, 'ready': False, 'config_only': False},
    )
    audio_separator_ready = bool(audio_separator_model_status['ready'])
    demucs_available = shutil.which('demucs') is not None

    # Determine the effective active backend.
    if configured_backend == 'none':
        active_backend = 'none'
    elif configured_backend == 'acestep':
        active_backend = 'acestep' if (ace_step_url and ace_step_healthy) else 'none'
    elif configured_backend == 'audio_separator':
        active_backend = 'audio_separator' if audio_separator_available and audio_separator_ready else 'none'
    elif configured_backend == 'demucs':
        active_backend = 'demucs' if demucs_available else 'none'
    else:  # auto
        if ace_step_url and ace_step_healthy:
            active_backend = 'acestep'
        elif audio_separator_available and audio_separator_ready:
            active_backend = 'audio_separator'
        elif demucs_available:
            active_backend = 'demucs'
        else:
            active_backend = 'none'

    return {
        'configured_backend': configured_backend,
        'active_backend': active_backend,
        'acestep': {
            'configured': bool(ace_step_url),
            'url': ace_step_url or None,
            'healthy': ace_step_healthy,
        },
        'audio_separator': {
            'available': audio_separator_available,
            'model': audio_separator_model,
            'model_dir': str(audio_separator_model_dir),
            'model_exists': bool(audio_separator_model_status['exists']),
            'model_ready': audio_separator_ready,
            'config_only': bool(audio_separator_model_status['config_only']),
        },
        'demucs': {
            'available': demucs_available,
            'model': demucs_model,
            'device': demucs_device,
        },
    }


@app.get('/mt3/status')
def get_mt3_status() -> dict[str, Any]:
    """Report MIDI transcription availability and backend configuration.

    Returns:
        Status payload with ``available``, ``state``, ``reason``,
        ``backend``/``backend_display``, ``service_url`` and a human
        ``message``.
    """
    enabled = os.getenv('MT3_ENABLED', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
    backend = os.getenv('TRANSCRIPTION_BACKEND', 'basic_pitch').strip().lower() or 'basic_pitch'
    service_url = os.getenv('MT3_SERVICE_URL', '').strip()
    state = 'available'
    reason = 'ok'
    
    # Map backend names for display
    backend_display = {
        'basic_pitch': 'Basic Pitch',
        'mt3': 'MT3',
        'omnizart': 'Omnizart',
        'disabled': 'disabled'
    }.get(backend, backend)
    
    # Generic transcription wording unless backend is specifically MT3
    if backend == 'mt3':
        reason_detail = 'MT3 is available.'
    else:
        reason_detail = f'MIDI transcription is available (backend: {backend_display}).'
    
    if not enabled:
        state = 'unavailable'
        reason = 'transcription_disabled'
        reason_detail = 'MIDI transcription is disabled by configuration (MT3_ENABLED=false).'
    elif backend == 'disabled':
        state = 'unavailable'
        reason = 'backend_disabled'
        reason_detail = 'MIDI transcription backend is disabled.'
    elif backend == 'mt3' and not service_url:
        # MT3 requires a remote service; other backends (e.g. basic_pitch) run in-process
        state = 'unavailable'
        reason = 'service_unconfigured'
        reason_detail = 'MT3 service URL is not configured.'
    available = state == 'available'

    return {
        'available': available,
        'state': state,
        'reason': reason,
        'reason_detail': reason_detail,
        'enabled': enabled,
        'backend': backend,
        'backend_display': backend_display,
        'service_url': service_url or None,
        'message': reason_detail,
    }


@app.get('/api/models/status')
def get_models_status() -> dict[str, Any]:
    """Return separator model availability and download status."""
    return _snapshot_model_download_status()


@app.post('/api/models/download')
def download_models_endpoint(six_stems: bool = False, model_dir: str | None = None) -> dict[str, Any]:
    """Start downloading audio-separator models in the background."""
    return _start_model_download(six_stems=six_stems, model_dir=model_dir)


@app.post('/api/models/cancel')
def cancel_models_download_endpoint() -> dict[str, Any]:
    """Cancel a currently running model download process."""
    process_to_cancel: subprocess.Popen[str] | None = None
    no_active_download = False
    with _MODEL_DOWNLOAD_LOCK:
        if not _MODEL_DOWNLOAD_STATE.get('is_downloading'):
            no_active_download = True
        else:
            process_to_cancel = _MODEL_DOWNLOAD_STATE.get('process')
            _MODEL_DOWNLOAD_STATE['status'] = 'cancelling'
            _MODEL_DOWNLOAD_STATE['status_message'] = 'Cancelling download...'
    if no_active_download:
        return {'cancelled': False, 'message': 'No active download.', **_snapshot_model_download_status()}
    if process_to_cancel is not None:
        process_to_cancel.terminate()
    return {'cancelled': True, **_snapshot_model_download_status()}


# ---------------------------------------------------------------------------
# Static UI — mount last so API routes take precedence
# ---------------------------------------------------------------------------

if _UI_DIR.is_dir():
    app.mount('/ui', StaticFiles(directory=str(_UI_DIR), html=True), name='ui')
