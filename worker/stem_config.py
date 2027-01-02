"""Stem-backend and analysis-config resolution for the SHANK worker.

Extracted from ``worker/worker_loop.py`` without behaviour changes.
"""

import os
from typing import Any


def _infer_stem_mode(model_name: str | None, stem_tracks: dict[str, str] | None = None) -> str:
    if isinstance(stem_tracks, dict) and {'guitar', 'piano'}.intersection(stem_tracks):
        return '6_stem'
    if isinstance(model_name, str) and '6s' in model_name.lower():
        return '6_stem'
    return '4_stem'


def _task_stem_backend(task: dict[str, Any]) -> str:
    raw_value = task.get('stem_backend')
    if isinstance(raw_value, str) and raw_value.strip():
        normalized = raw_value.strip().lower().replace('-', '_')
    else:
        # Call-time read keeps worker_loop's reload semantics.
        from worker_loop import STEM_BACKEND

        normalized = STEM_BACKEND
    return 'disabled' if normalized in ('none', 'disabled') else normalized


def _task_stem_model(task: dict[str, Any]) -> str:
    raw_value = task.get('stem_model')
    if isinstance(raw_value, str) and raw_value.strip():
        return raw_value.strip()
    return os.getenv('AUDIO_SEPARATOR_MODEL', 'htdemucs_ft.yaml').strip() or 'htdemucs_ft.yaml'


def _task_stem_device(task: dict[str, Any], backend: str) -> str:
    raw_value = task.get('stem_device')
    if isinstance(raw_value, str) and raw_value.strip() and raw_value.strip().lower() != 'auto':
        return raw_value.strip().lower()
    if backend == 'demucs':
        return os.getenv('DEMUCS_DEVICE', 'cpu').strip().lower() or 'cpu'
    return os.getenv('AUDIO_SEPARATOR_DEVICE', 'cpu').strip().lower() or 'cpu'


def _task_stem_mode(task: dict[str, Any], stem_model: str, stem_tracks: dict[str, str] | None = None) -> str:
    raw_value = task.get('stem_mode')
    if isinstance(raw_value, str) and raw_value.strip():
        return raw_value.strip().lower().replace('-', '_')
    return _infer_stem_mode(stem_model, stem_tracks)


def _resolved_analysis_config(
    *,
    task: dict[str, Any],
    effective_backend: str,
    stem_model: str,
    stem_device: str,
    stem_tracks: dict[str, str] | None,
    midi_enabled: bool,
    midi_reason: str | None = None,
    stem_reason: str | None = None,
) -> dict[str, Any]:
    backend_value = 'disabled' if effective_backend in ('none', 'disabled') else effective_backend
    # Call-time read keeps worker_loop's reload semantics (env-derived constant).
    from worker_loop import TRANSCRIPTION_BACKEND

    config = {
        'midi': {
            'enabled': bool(midi_enabled),
            'backend': TRANSCRIPTION_BACKEND,
        },
        'stems': {
            'enabled': backend_value != 'disabled',
            'backend': backend_value,
            'model': stem_model if backend_value == 'audio_separator' else None,
            'device': stem_device,
            'mode': _task_stem_mode(task, stem_model, stem_tracks),
        },
        'reprocess': (
            task.get('analysis_config', {}).get('reprocess')
            if isinstance(task.get('analysis_config'), dict)
            and isinstance(task['analysis_config'].get('reprocess'), dict)
            else {
                'replace_existing': True,
                'archive_previous': False,
                'use_current_settings': True,
            }
        ),
    }
    warnings = []
    existing_warnings = task.get('analysis_config', {}).get('warnings') if isinstance(task.get('analysis_config'), dict) else None
    if isinstance(existing_warnings, list):
        warnings.extend(str(item) for item in existing_warnings if isinstance(item, str))
    if stem_reason:
        warnings.append(stem_reason)
    if midi_reason:
        warnings.append(midi_reason)
    if warnings:
        config['warnings'] = warnings
    return config
