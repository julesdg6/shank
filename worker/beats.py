"""Beat and downbeat detection engines (librosa, Mixxx, madmom, BeatNet).

Extracted from ``worker/analyze.py`` without behaviour changes.
"""

import json
import logging
import os
import subprocess

import librosa
import numpy as np

from analysis_utils import _clamp, _env_bool

log = logging.getLogger(__name__)



_HIGH_BEAT_CONFIDENCE = 0.9

_LOW_BEAT_CONFIDENCE = 0.2

_SINGLE_BEAT_CONFIDENCE = 0.4

_TEMPO_WINDOW_BEATS = 4

_TEMPO_CHANGE_THRESHOLD_BPM = 6.0

_TEMPO_CHANGE_MIN_GAP_SECONDS = 1.0

_BEAT_MODES = {'constant_tempo', 'variable_tempo'}


def _librosa_beats(y: np.ndarray, sr: int) -> tuple[float, list[float], float]:
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.atleast_1d(tempo)[0]), 2)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    beats = [round(float(value), 3) for value in beat_times.tolist()]
    confidence = _HIGH_BEAT_CONFIDENCE if len(beats) >= 2 else _LOW_BEAT_CONFIDENCE
    return bpm, beats, confidence


def _madmom_beats(file_path: str) -> tuple[float | None, list[float], float] | None:
    try:
        from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor
    except ImportError:  # pragma: no cover - optional dependency
        return None

    try:
        activations = RNNBeatProcessor()(file_path)
        tracked = DBNBeatTrackingProcessor(fps=100)(activations)
        if tracked is None:
            return None
        beat_times = np.atleast_1d(tracked).astype(float).tolist()
        beats = [round(float(value), 3) for value in beat_times if float(value) >= 0.0]
        if not beats:
            return None
        if len(beats) > 1:
            beat_intervals = np.diff(np.array(beats))
            bpm = round(float(60.0 / np.mean(beat_intervals)), 2)
            # Lower interval variation means steadier beat timing, so confidence increases.
            coefficient_of_variation = np.std(beat_intervals) / np.mean(beat_intervals)
            confidence = _clamp(float(1.0 / (1.0 + coefficient_of_variation)), 0.0, 1.0)
        else:
            bpm = None
            confidence = _SINGLE_BEAT_CONFIDENCE
        return bpm, beats, round(confidence, 3)
    except Exception as exc:  # pragma: no cover - optional dependency
        log.debug('madmom beat analysis unavailable: %s', exc)
        return None


def _normalize_mixxx_beats(payload: dict) -> dict | None:
    beats_raw = payload.get('beats')
    if not isinstance(beats_raw, list):
        return None

    beat_entries: list[dict] = []
    for item in beats_raw:
        local_bpm: float | None = None
        if isinstance(item, (int, float)):
            time_value = float(item)
        elif isinstance(item, dict):
            time_raw = item.get('time', item.get('seconds'))
            if not isinstance(time_raw, (int, float)):
                continue
            time_value = float(time_raw)
            local_bpm_raw = item.get('local_bpm')
            if isinstance(local_bpm_raw, (int, float)):
                local_bpm = round(float(local_bpm_raw), 2)
        else:
            continue
        if time_value < 0:
            continue
        entry = {'time': round(time_value, 3)}
        if local_bpm is not None:
            entry['local_bpm'] = local_bpm
        beat_entries.append(entry)

    if not beat_entries:
        return None

    bpm_raw = payload.get('bpm')
    bpm = round(float(bpm_raw), 2) if isinstance(bpm_raw, (int, float)) else None
    if bpm is None and len(beat_entries) > 1:
        intervals = np.diff(np.array([entry['time'] for entry in beat_entries]))
        if intervals.size:
            mean_interval = float(np.mean(intervals))
            if mean_interval > 0:
                bpm = round(float(60.0 / mean_interval), 2)

    mode_raw = payload.get('mode')
    if isinstance(mode_raw, str) and mode_raw in _BEAT_MODES:
        mode = mode_raw
    elif any(entry.get('local_bpm') is not None for entry in beat_entries):
        mode = 'variable_tempo'
    else:
        mode = 'constant_tempo'

    first_beat_raw = payload.get('first_beat_seconds')
    first_beat_seconds = (
        round(float(first_beat_raw), 3)
        if isinstance(first_beat_raw, (int, float))
        else beat_entries[0]['time']
    )

    confidence_raw = payload.get('confidence')
    confidence = round(float(confidence_raw), 3) if isinstance(confidence_raw, (int, float)) else None

    return {
        'bpm': bpm,
        'mode': mode,
        'first_beat_seconds': first_beat_seconds,
        'confidence': confidence,
        'beats': beat_entries,
    }


def _mixxx_beats(file_path: str) -> dict | None:
    beat_cli = os.getenv('MIXXX_BEAT_CLI', '').strip()
    if not beat_cli:
        return None

    cmd = [beat_cli, '--input', file_path, '--output-format', 'json']
    if _env_bool('MIXXX_FAST_ANALYSIS', False):
        cmd.append('--fast-analysis')
    if _env_bool('MIXXX_ASSUME_CONSTANT_TEMPO', True):
        cmd.append('--assume-constant-tempo')
    if _env_bool('MIXXX_OFFSET_CORRECTION', True):
        cmd.append('--offset-correction')
    if _env_bool('MIXXX_REANALYSE_IF_OUTDATED', True):
        cmd.append('--reanalyse-if-outdated')

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        log.debug('Mixxx beat analysis command unavailable: %s', exc)
        return None

    if result.returncode != 0:
        log.debug('Mixxx beat analysis failed (exit=%s): %s', result.returncode, result.stderr.strip())
        return None

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        log.debug('Mixxx beat analysis returned invalid JSON: %s', exc)
        return None

    if not isinstance(payload, dict):
        return None
    return _normalize_mixxx_beats(payload)


def _build_beatgrid(beats: list[float], bpm: float, mode: str, local_bpms: list[float | None] | None = None) -> dict:
    beat_rows: list[dict] = []
    for index, time_value in enumerate(beats, start=1):
        row = {
            'index': index,
            'time': round(float(time_value), 3),
        }
        if mode == 'variable_tempo' and local_bpms is not None and index - 1 < len(local_bpms):
            local_bpm = local_bpms[index - 1]
            if local_bpm is not None:
                row['local_bpm'] = round(float(local_bpm), 2)
        beat_rows.append(row)

    beatgrid = {
        'bpm': round(float(bpm), 2),
        'first_beat_seconds': beat_rows[0]['time'] if beat_rows else 0.0,
        'beats': beat_rows,
    }
    if mode == 'variable_tempo':
        beatgrid['mode'] = mode
    return beatgrid


def _beatnet_downbeats(file_path: str) -> list[float] | None:
    try:
        from BeatNet.BeatNet import BeatNet
    except ImportError:  # pragma: no cover - optional dependency
        return None

    try:
        detector = BeatNet(1, mode='offline', inference_model='DBN')
        prediction = detector.process(file_path)
        downbeats: list[float] = []
        for row in np.atleast_2d(prediction):
            if len(row) < 2:
                continue
            timestamp = float(row[0])
            beat_index = int(round(float(row[1])))
            if beat_index == 1:
                downbeats.append(round(timestamp, 3))
        return downbeats or None
    except Exception as exc:  # pragma: no cover - optional dependency
        log.debug('BeatNet downbeat analysis unavailable: %s', exc)
        return None


def _fallback_downbeats(beats: list[float]) -> list[float]:
    return [value for index, value in enumerate(beats) if index % 4 == 0]


def _detect_tempo_changes(beats: list[float]) -> list[dict]:
    if len(beats) < 8:
        return []

    intervals = np.diff(np.array(beats))
    if intervals.size == 0:
        return []

    reference_bpm = 60.0 / np.mean(intervals)
    tempo_changes: list[dict] = []
    window = _TEMPO_WINDOW_BEATS
    for index in range(0, len(intervals) - window + 1):
        local_interval = float(np.mean(intervals[index:index + window]))
        if local_interval <= 0:
            continue
        local_bpm = 60.0 / local_interval
        if abs(local_bpm - reference_bpm) >= _TEMPO_CHANGE_THRESHOLD_BPM:
            change_point = beats[index + 1]
            # Keep a minimum gap so we do not emit near-duplicate tempo change points.
            if tempo_changes and abs(tempo_changes[-1]['start_seconds'] - change_point) < _TEMPO_CHANGE_MIN_GAP_SECONDS:
                continue
            tempo_changes.append({
                'start_seconds': round(change_point, 3),
                'bpm': round(float(local_bpm), 2),
            })
    return tempo_changes
