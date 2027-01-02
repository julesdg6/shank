"""Analysis-settings normalisation helpers for the SHANK API.

Environment-driven defaults and request validation for stem backend,
device, mode, and reprocess settings. Extracted from ``api/main.py``
without behaviour changes.
"""

import os
import shutil
from typing import Any

from fastapi import HTTPException

VALID_STEM_BACKENDS = frozenset({'auto', 'disabled', 'audio_separator', 'demucs', 'acestep'})
VALID_STEM_DEVICES = frozenset({'auto', 'cpu', 'cuda'})
VALID_STEM_MODES = frozenset({'4_stem', '6_stem'})
VALID_REPROCESS_SETTINGS = frozenset({
    'use_current_replace',
    'use_current_archive',
    'reuse_original_replace',
    'reuse_original_archive',
})


def _env_flag(name: str, default: str = 'false') -> bool:
    return os.getenv(name, default).strip().lower() in ('1', 'true', 'yes', 'on')


def _normalize_stem_backend(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower().replace('-', '_')
    if normalized == 'none':
        normalized = 'disabled'
    if normalized not in VALID_STEM_BACKENDS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid stem_backend '{value}'. Valid values: {sorted(VALID_STEM_BACKENDS)}",
        )
    return normalized


def _normalize_stem_device(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ('gpu', 'cuda/gpu'):
        normalized = 'cuda'
    if normalized not in VALID_STEM_DEVICES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid stem_device '{value}'. Valid values: {sorted(VALID_STEM_DEVICES)}",
        )
    return normalized


def _normalize_stem_mode(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower().replace('-', '_')
    if normalized in ('4stem', 'four_stem'):
        normalized = '4_stem'
    if normalized in ('6stem', 'six_stem'):
        normalized = '6_stem'
    if normalized not in VALID_STEM_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid stem_mode '{value}'. Valid values: {sorted(VALID_STEM_MODES)}",
        )
    return normalized


def _normalize_reprocess_setting(value: str | None) -> str:
    if value is None:
        return 'use_current_replace'
    normalized = value.strip().lower().replace('-', '_')
    if normalized not in VALID_REPROCESS_SETTINGS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid reprocess_mode '{value}'. Valid values: {sorted(VALID_REPROCESS_SETTINGS)}",
        )
    return normalized


def _infer_stem_mode_from_model(model_name: str | None) -> str:
    if isinstance(model_name, str) and '6s' in model_name.lower():
        return '6_stem'
    return '4_stem'


def _cuda_available() -> bool:
    nvidia_visible = os.getenv('NVIDIA_VISIBLE_DEVICES', '').strip().lower()
    if nvidia_visible and nvidia_visible != 'none':
        return True
    cuda_visible = os.getenv('CUDA_VISIBLE_DEVICES', '').strip()
    if cuda_visible and cuda_visible != '-1':
        return True
    return shutil.which('nvidia-smi') is not None


def _analysis_defaults() -> dict[str, Any]:
    configured_backend = _normalize_stem_backend(os.getenv('STEM_BACKEND', 'auto')) or 'auto'
    default_model = os.getenv('AUDIO_SEPARATOR_MODEL', 'htdemucs_ft.yaml').strip() or 'htdemucs_ft.yaml'
    default_mode = _infer_stem_mode_from_model(default_model)
    return {
        'midi_enabled': _env_flag('MT3_ENABLED', 'false'),
        'midi_backend': os.getenv('TRANSCRIPTION_BACKEND', 'basic_pitch').strip().lower() or 'basic_pitch',
        'stem_backend': configured_backend,
        'stem_model': default_model,
        'stem_device': _normalize_stem_device(os.getenv('AUDIO_SEPARATOR_DEVICE', 'cpu')) or 'cpu',
        'stem_mode': default_mode,
    }


def _resolve_reprocess_settings(
    reprocess_mode: str | None,
    *,
    preserve_existing: bool | None = None,
) -> dict[str, bool]:
    if reprocess_mode is None and preserve_existing is not None:
        normalized = 'use_current_archive' if preserve_existing else 'use_current_replace'
    else:
        normalized = _normalize_reprocess_setting(reprocess_mode)
    return {
        'use_current_settings': normalized.startswith('use_current_'),
        'replace_existing': normalized.endswith('replace'),
        'archive_previous': normalized.endswith('archive'),
    }


def _task_analysis_inputs(task: dict[str, Any]) -> dict[str, Any]:
    analysis_config = task.get('analysis_config')
    midi_config = analysis_config.get('midi') if isinstance(analysis_config, dict) else None
    stems_config = analysis_config.get('stems') if isinstance(analysis_config, dict) else None
    reprocess_config = analysis_config.get('reprocess') if isinstance(analysis_config, dict) else None
    return {
        'enable_mt3': (
            task.get('enable_mt3')
            if isinstance(task.get('enable_mt3'), bool)
            else (midi_config.get('enabled') if isinstance(midi_config, dict) else None)
        ),
        'stem_backend': task.get('stem_backend') or (stems_config.get('backend') if isinstance(stems_config, dict) else None),
        'stem_model': task.get('stem_model') or (stems_config.get('model') if isinstance(stems_config, dict) else None),
        'stem_device': task.get('stem_device') or (stems_config.get('device') if isinstance(stems_config, dict) else None),
        'stem_mode': task.get('stem_mode') or (stems_config.get('mode') if isinstance(stems_config, dict) else None),
        'reprocess_mode': (
            task.get('reprocess_mode')
            or (
                'reuse_original_archive'
                if isinstance(reprocess_config, dict)
                and not reprocess_config.get('use_current_settings', True)
                and reprocess_config.get('archive_previous')
                else 'reuse_original_replace'
                if isinstance(reprocess_config, dict)
                and not reprocess_config.get('use_current_settings', True)
                else 'use_current_archive'
                if isinstance(reprocess_config, dict) and reprocess_config.get('archive_previous')
                else 'use_current_replace'
            )
        ),
    }
