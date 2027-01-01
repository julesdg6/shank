"""Audio DNA fingerprints: construction and similarity comparison.

Extracted from ``worker/analyze.py`` without behaviour changes. The API
container mirrors the similarity thresholds in
``api/fingerprint_similarity.py`` (pure-Python, no numpy dependency).
"""

import hashlib
import json

import numpy as np

from analysis_utils import _clamp
from harmonic import _build_chord_profile, _key_to_index



_FINGERPRINT_VERSION = '1'

_BPM_NORM_SCALE = 200.0   # BPM normalization ceiling (BPM / scale → [0, 1])

_FINGERPRINT_ENERGY_BINS = 32

_FINGERPRINT_SPECTRAL_BINS = 8

_BPM_SIMILARITY_THRESHOLD = 0.95  # ~5% tolerance

_CHORD_SIMILARITY_THRESHOLD = 0.5

_ENERGY_SIMILARITY_THRESHOLD = 0.8


def compare_fingerprints(fp_a: dict, fp_b: dict) -> dict:
    """Compare two fingerprints and return a similarity report.

    Parameters
    ----------
    fp_a, fp_b:
        Fingerprint dicts produced by :func:`build_fingerprint`.

    Returns
    -------
    dict with:
        ``similarity``  – integer 0–100 percentage.
        ``reasons``     – list of human-readable reason strings.
        ``details``     – per-dimension raw similarity scores.
    """
    reasons: list[str] = []
    details: dict = {}
    score = 0.0
    total_weight = 0.0

    # 1. BPM similarity (weight 0.25) – ratio of lower/higher BPM.
    bpm_a = float(fp_a.get('bpm') or 0.0)
    bpm_b = float(fp_b.get('bpm') or 0.0)
    if bpm_a > 0 and bpm_b > 0:
        bpm_ratio = min(bpm_a, bpm_b) / max(bpm_a, bpm_b)
        if bpm_ratio >= _BPM_SIMILARITY_THRESHOLD:
            reasons.append('Same BPM range')
        details['bpm_similarity'] = round(bpm_ratio, 3)
        score += bpm_ratio * 0.25
        total_weight += 0.25

    # 2. Key match (weight 0.25) – exact = 1.0, same tonic different mode = 0.5.
    key_a = str(fp_a.get('key') or '').strip()
    key_b = str(fp_b.get('key') or '').strip()
    if key_a and key_b:
        if key_a == key_b:
            key_score = 1.0
            reasons.append('Same key')
        else:
            tonic_a = key_a.split()[0] if key_a else ''
            tonic_b = key_b.split()[0] if key_b else ''
            key_score = 0.5 if (tonic_a and tonic_a == tonic_b) else 0.0
            if key_score > 0:
                reasons.append('Same tonic, different mode')
        details['key_match'] = key_score > 0.0
        score += key_score * 0.25
        total_weight += 0.25

    # 3. Chord progression similarity (weight 0.25) – Jaccard index over chord sets.
    # Supports both the legacy ``chord_progression`` list and the current
    # ``chord_profile`` dict produced by build_fingerprint.
    def _chord_set(fp: dict) -> set[str]:
        if fp.get('chord_profile'):
            return set(fp['chord_profile'].keys())
        return set(str(c) for c in (fp.get('chord_progression') or []) if str(c).strip())

    prog_a = _chord_set(fp_a)
    prog_b = _chord_set(fp_b)
    if prog_a and prog_b:
        union = len(prog_a | prog_b)
        chord_score = len(prog_a & prog_b) / union if union > 0 else 0.0
        if chord_score >= _CHORD_SIMILARITY_THRESHOLD:
            reasons.append('Similar chord progression')
        details['chord_similarity'] = round(chord_score, 3)
        score += chord_score * 0.25
        total_weight += 0.25

    # 4. Energy curve similarity (weight 0.25) – cosine similarity.
    energy_a_raw = fp_a.get('energy_profile') or []
    energy_b_raw = fp_b.get('energy_profile') or []
    energy_a = [float(v) for v in energy_a_raw if isinstance(v, (int, float))]
    energy_b = [float(v) for v in energy_b_raw if isinstance(v, (int, float))]
    if energy_a and energy_b:
        min_len = min(len(energy_a), len(energy_b))
        arr_a = np.array(energy_a[:min_len])
        arr_b = np.array(energy_b[:min_len])
        norm_a = float(np.linalg.norm(arr_a))
        norm_b = float(np.linalg.norm(arr_b))
        energy_score = float(np.dot(arr_a, arr_b) / (norm_a * norm_b)) if (norm_a > 0 and norm_b > 0) else 0.0
        energy_score = _clamp(energy_score, 0.0, 1.0)
        if energy_score >= _ENERGY_SIMILARITY_THRESHOLD:
            reasons.append('Similar energy curve')
        details['energy_similarity'] = round(energy_score, 3)
        score += energy_score * 0.25
        total_weight += 0.25

    similarity_pct = int(round((score / total_weight) * 100)) if total_weight > 0 else 0

    return {
        'similarity': similarity_pct,
        'reasons': reasons,
        'details': details,
    }


def _downsample_to(values: list[float], target_bins: int) -> list[float]:
    """Average *values* into exactly *target_bins* bins.

    If *values* is shorter than *target_bins*, the list is zero-padded.
    """
    if not values:
        return [0.0] * target_bins
    if len(values) <= target_bins:
        return list(values) + [0.0] * (target_bins - len(values))
    arr = np.array(values)
    return [round(float(np.mean(chunk)), 5) for chunk in np.array_split(arr, target_bins)]


def _normalize_to_unit(values: list[float]) -> list[float]:
    """Min-max normalise *values* to the [0, 1] range."""
    if not values:
        return values
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [0.0] * len(values)
    scale = max_v - min_v
    return [round((v - min_v) / scale, 5) for v in values]


def build_fingerprint(analysis_result: dict) -> dict:
    """Build a compact Audio DNA fingerprint from *analysis_result*.

    The fingerprint encodes the key musical characteristics of a track so that
    it can be used for:

    * **Duplicate detection** – compare ``fingerprint_hash`` values.
    * **Similar track search** – compare ``energy_profile``, ``spectral_profile``,
      ``chord_profile``, and ``bpm_normalized``.
    * **Collection organisation** – group by ``key`` and ``bpm`` range.
    * **Recommendation engine** – nearest-neighbour search on the feature vectors.

    Parameters
    ----------
    analysis_result:
        Dict as returned by :func:`analyze_audio`.

    Returns
    -------
    dict
        ``version``          – fingerprint schema version string.
        ``bpm``              – raw BPM (float).
        ``bpm_normalized``   – BPM normalised to [0, 1] on a 0–200 BPM scale.
        ``key``              – musical key string, e.g. ``'A minor'``.
        ``key_index``        – integer 0–23 encoding tonic + mode.
        ``chord_profile``    – duration-weighted chord frequency dict.
        ``energy_profile``   – 32-bin normalised energy curve.
        ``spectral_profile`` – 8-bin normalised mel-spectral summary.
        ``duration_seconds`` – track duration in seconds.
        ``fingerprint_hash`` – SHA-256 hex digest over quantised key fields.
    """
    bpm = float(analysis_result.get('bpm') or 0.0)
    key = str(analysis_result.get('key') or 'C major')
    key_index = _key_to_index(key)

    chords = analysis_result.get('chords') or {}
    energy_over_time = analysis_result.get('energy_over_time') or []
    spectrogram_summary = analysis_result.get('spectrogram_summary') or []
    duration_seconds = float(analysis_result.get('duration_seconds') or 0.0)

    bpm_normalized = round(min(bpm / _BPM_NORM_SCALE, 1.0), 4)
    chord_profile = _build_chord_profile(chords)

    raw_energy = [float(v) for v in energy_over_time if isinstance(v, (int, float))]
    energy_profile = _normalize_to_unit(_downsample_to(raw_energy, _FINGERPRINT_ENERGY_BINS))

    raw_spectral = [float(v) for v in spectrogram_summary if isinstance(v, (int, float))]
    spectral_profile = _normalize_to_unit(_downsample_to(raw_spectral, _FINGERPRINT_SPECTRAL_BINS))

    # Build a reproducible hash over quantised fields for duplicate detection.
    hash_data = {
        'bpm_int': round(bpm),
        'key_index': key_index,
        'energy_8': [round(v, 2) for v in _downsample_to(energy_profile, 8)],
        'spectral_4': [round(v, 2) for v in _downsample_to(spectral_profile, 4)],
        'top_chords': list(chord_profile.keys())[:3],
    }
    fingerprint_hash = hashlib.sha256(
        json.dumps(hash_data, sort_keys=True).encode()
    ).hexdigest()

    return {
        'version': _FINGERPRINT_VERSION,
        'bpm': round(bpm, 2),
        'bpm_normalized': bpm_normalized,
        'key': key,
        'key_index': key_index,
        'chord_profile': chord_profile,
        'energy_profile': energy_profile,
        'spectral_profile': spectral_profile,
        'duration_seconds': round(duration_seconds, 2),
        'fingerprint_hash': fingerprint_hash,
    }
