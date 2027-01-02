"""Harmonic analysis: key detection, chord recognition, Roman numerals.

Extracted from ``worker/analyze.py`` without behaviour changes.
"""

from functools import lru_cache
import logging

import librosa
import numpy as np
from music21 import pitch as m21_pitch

from analysis_utils import _clamp

log = logging.getLogger(__name__)



_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])

_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_PITCH_CLASSES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

_MAJOR_THIRD = 4

_MINOR_THIRD = 3

_PERFECT_FIFTH = 7

_CHROMA_ACTIVITY_THRESHOLD = 1e-8

_KEY_CONFIDENCE_DIVISOR = 2.0

_MAJOR_SCALE_STEPS = (0, 2, 4, 5, 7, 9, 11)

_MINOR_SCALE_STEPS = (0, 2, 3, 5, 7, 8, 10)

_MAJOR_DIATONIC_QUALITIES: dict[int, str] = {
    0: 'major',   # I
    2: 'minor',   # ii
    4: 'minor',   # iii
    5: 'major',   # IV
    7: 'major',   # V
    9: 'minor',   # vi
    11: 'minor',  # vii° (diminished treated as minor here)
}

_MINOR_DIATONIC_QUALITIES: dict[int, str] = {
    0: 'minor',   # i
    2: 'minor',   # ii°
    3: 'major',   # III
    5: 'minor',   # iv
    7: 'minor',   # v  (V major possible via harmonic minor; we keep v as diatonic)
    8: 'major',   # VI
    10: 'major',  # VII
}

_ROMAN_NUMERAL_NAMES = ('I', 'II', 'III', 'IV', 'V', 'VI', 'VII')

_MINOR_HARMONIC_ACCEPTED: dict[int, str] = {7: 'major'}

_KEY_CHANGE_WINDOW_SECONDS = 10.0

_KEY_CHANGE_CONFIDENCE_THRESHOLD = 0.05


@lru_cache(maxsize=12)
def _normalize_pitch_name(pitch_class: str) -> str:
    return m21_pitch.Pitch(pitch_class).name


def _pitch_class_index(name: str) -> int:
    """Return the chromatic index (0=C … 11=B) for a pitch name.

    Handles both sharp (e.g. ``'A#'``) and music21 flat notation
    (e.g. ``'B-'``) by using the MIDI pitch-class value.
    """
    return m21_pitch.Pitch(name).midi % 12


def _chord_to_roman_numeral(root: str, quality: str, key: str) -> str:
    """Return a Roman-numeral label for *root*/*quality* relative to *key*.

    Examples
    --------
    >>> _chord_to_roman_numeral('C', 'major', 'C major')
    'I'
    >>> _chord_to_roman_numeral('A', 'minor', 'C major')
    'vi'
    >>> _chord_to_roman_numeral('B-', 'major', 'C major')
    'bVII'
    """
    parts = key.split()
    key_root, key_mode = parts[0], (parts[1] if len(parts) > 1 else 'major')

    tonic_idx = _pitch_class_index(key_root)
    chord_idx = _pitch_class_index(root)
    interval = (chord_idx - tonic_idx) % 12

    scale = _MAJOR_SCALE_STEPS if key_mode == 'major' else _MINOR_SCALE_STEPS

    # Find the scale degree whose semitone position is closest.
    # First try exact match, then check flat (one below) across all degrees
    # before checking sharp (one above), since flat interpretations are
    # standard for borrowed/chromatic chords (e.g. bVII, not #VI).
    for i, step in enumerate(scale):
        if step == interval:
            numeral = _ROMAN_NUMERAL_NAMES[i]
            return numeral if quality == 'major' else numeral.lower()

    for i, step in enumerate(scale):
        if (step - 1) % 12 == interval:
            numeral = 'b' + _ROMAN_NUMERAL_NAMES[i]
            return numeral if quality == 'major' else numeral.lower()

    for i, step in enumerate(scale):
        if (step + 1) % 12 == interval:
            numeral = '#' + _ROMAN_NUMERAL_NAMES[i]
            return numeral if quality == 'major' else numeral.lower()

    return '?'


def _is_borrowed_chord(root: str, quality: str, key: str) -> bool:
    """Return True when the chord is borrowed from the parallel mode.

    A chord is considered borrowed when it is *not* diatonic in the current key
    but *is* diatonic (with the same quality) in the parallel major/minor key.

    The harmonic-minor V major chord (dominant) in minor keys is *not* flagged
    as borrowed even though it is absent from the natural-minor diatonic table,
    because it is standard common-practice usage (raised 7th / leading tone).
    """
    parts = key.split()
    key_root, key_mode = parts[0], (parts[1] if len(parts) > 1 else 'major')

    tonic_idx = _pitch_class_index(key_root)
    chord_idx = _pitch_class_index(root)
    interval = (chord_idx - tonic_idx) % 12

    # Harmonic-minor exception: V major is idiomatic in minor keys.
    if key_mode == 'minor' and _MINOR_HARMONIC_ACCEPTED.get(interval) == quality:
        return False

    diatonic = _MAJOR_DIATONIC_QUALITIES if key_mode == 'major' else _MINOR_DIATONIC_QUALITIES
    # Diatonic: not borrowed.
    if diatonic.get(interval) == quality:
        return False

    parallel_diatonic = _MINOR_DIATONIC_QUALITIES if key_mode == 'major' else _MAJOR_DIATONIC_QUALITIES
    return parallel_diatonic.get(interval) == quality


def _detect_key_changes(
    y: np.ndarray,
    sr: int,
    global_key: str,
    duration_seconds: float,
) -> list[dict]:
    """Detect local key changes by analysing overlapping windows of audio.

    Returns a list of dicts with ``time_seconds``, ``key``, ``timestamp``, and
    ``confidence``.  The list always starts at 0 s with the global key, and
    only windows that differ from the previous reported key are included.
    """
    window_samples = int(_KEY_CHANGE_WINDOW_SECONDS * sr)
    if window_samples <= 0 or y.size < window_samples:
        return [{'time_seconds': 0.0, 'timestamp': '00:00', 'key': global_key, 'confidence': 1.0}]

    hop_samples = window_samples // 2
    key_changes: list[dict] = []
    last_key = global_key

    offset = 0
    while offset < len(y):
        window = y[offset: offset + window_samples]
        if window.size < window_samples // 2:
            break
        local_key, local_conf = _detect_key_and_confidence(window, sr)
        time_s = round(offset / sr, 3)

        if local_key != last_key and local_conf >= _KEY_CHANGE_CONFIDENCE_THRESHOLD:
            minutes = int(time_s) // 60
            seconds = int(time_s) % 60
            key_changes.append({
                'time_seconds': time_s,
                'timestamp': f'{minutes:02d}:{seconds:02d}',
                'key': local_key,
                'confidence': round(local_conf, 3),
            })
            last_key = local_key

        offset += hop_samples

    # Always prepend the global key at 0 s.
    entry_zero = {
        'time_seconds': 0.0,
        'timestamp': '00:00',
        'key': global_key,
        'confidence': 1.0,
    }
    if not key_changes or key_changes[0]['time_seconds'] > 0.0:
        key_changes.insert(0, entry_zero)

    return key_changes


def _harmonic_analysis(
    chords: dict,
    key: str,
    y: np.ndarray,
    sr: int,
    duration_seconds: float,
) -> dict:
    """Augment chord segments with Roman numerals and borrowed-chord flags.

    Returns a dict with:
    - ``key`` – the global detected key.
    - ``key_changes`` – list of key change events (each with ``time_seconds``,
      ``timestamp``, ``key``, ``confidence``).
    - ``segments`` – chord segments enriched with ``roman_numeral`` and
      ``is_borrowed`` fields.
    - ``borrowed_chords`` – filtered list of segments where ``is_borrowed`` is True.
    """
    segments = chords.get('segments', [])

    enriched: list[dict] = []
    for seg in segments:
        root = seg.get('root', '')
        quality = seg.get('quality', 'major')
        try:
            roman = _chord_to_roman_numeral(root, quality, key)
            borrowed = _is_borrowed_chord(root, quality, key)
        except (ValueError, IndexError):
            roman = '?'
            borrowed = False

        enriched.append({
            **seg,
            'roman_numeral': roman,
            'is_borrowed': borrowed,
        })

    key_changes = _detect_key_changes(y, sr, key, duration_seconds)
    borrowed_chords = [s for s in enriched if s.get('is_borrowed')]

    return {
        'key': key,
        'key_changes': key_changes,
        'segments': enriched,
        'borrowed_chords': borrowed_chords,
    }


def _detect_key_and_confidence(y: np.ndarray, sr: int) -> tuple[str, float]:
    """Return the detected musical key as a string, e.g. 'C major'.

    Uses the Krumhansl-Kessler algorithm: the mean chroma energy across time is
    correlated against all 24 major/minor key templates (12 roots × 2 modes).
    The template with the highest Pearson correlation determines the key.
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    best_corr = -1.0  # correlation is bounded to [-1, 1]
    second_best_corr = -1.0
    best_key = 'C major'

    for root in range(12):
        # np.roll(profile, root) aligns the tonic with index *root*
        major_corr = float(np.corrcoef(chroma_mean, np.roll(_MAJOR_PROFILE, root))[0, 1])
        minor_corr = float(np.corrcoef(chroma_mean, np.roll(_MINOR_PROFILE, root))[0, 1])

        if major_corr > best_corr:
            second_best_corr = best_corr
            best_corr = major_corr
            best_key = f'{_PITCH_CLASSES[root]} major'
        elif major_corr > second_best_corr:
            second_best_corr = major_corr

        if minor_corr > best_corr:
            second_best_corr = best_corr
            best_corr = minor_corr
            best_key = f'{_PITCH_CLASSES[root]} minor'
        elif minor_corr > second_best_corr:
            second_best_corr = minor_corr

    margin = best_corr - second_best_corr
    key_confidence = _clamp(float(margin / _KEY_CONFIDENCE_DIVISOR), 0.0, 1.0)
    return best_key, round(key_confidence, 3)


def _detect_key(y: np.ndarray, sr: int) -> str:
    key, _ = _detect_key_and_confidence(y, sr)
    return key


def _detect_chords(y: np.ndarray, sr: int) -> dict:
    """Return a lightweight, time-segmented chord progression summary using librosa chroma.

    Each segment includes a ``confidence`` score (0.0–1.0) reflecting how well
    the detected chord tones dominate the chroma frame energy.
    """
    hop_length = 1024
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    if chroma.size == 0:
        return {'segments': [], 'progression': []}

    frame_boundaries = librosa.frames_to_time(np.arange(chroma.shape[1] + 1), sr=sr, hop_length=hop_length)
    frame_labels: list[dict] = []

    for frame_idx in range(chroma.shape[1]):
        frame = chroma[:, frame_idx]
        root_idx = int(np.argmax(frame))
        if float(frame[root_idx]) <= _CHROMA_ACTIVITY_THRESHOLD:
            continue

        major_indices = [root_idx, (root_idx + _MAJOR_THIRD) % 12, (root_idx + _PERFECT_FIFTH) % 12]
        minor_indices = [root_idx, (root_idx + _MINOR_THIRD) % 12, (root_idx + _PERFECT_FIFTH) % 12]

        major_score = float(np.sum(frame[major_indices]))
        minor_score = float(np.sum(frame[minor_indices]))

        if major_score >= minor_score:
            quality = 'major'
            chord_energy = major_score
        else:
            quality = 'minor'
            chord_energy = minor_score

        total_energy = float(np.sum(frame))
        confidence = round(float(chord_energy / total_energy) if total_energy > 0 else 0.0, 3)

        frame_labels.append({
            'root': _PITCH_CLASSES[root_idx],
            'quality': quality,
            'confidence': confidence,
            'start_seconds': float(frame_boundaries[frame_idx]),
            'end_seconds': float(frame_boundaries[frame_idx + 1]),
        })

    if not frame_labels:
        return {'segments': [], 'progression': []}

    segments: list[dict] = []
    merged_frame_counts: list[int] = []
    for frame in frame_labels:
        root_name = _normalize_pitch_name(frame['root'])
        symbol = f'{root_name}{"m" if frame["quality"] == "minor" else ""}'
        if not segments or segments[-1]['symbol'] != symbol:
            segments.append({
                'symbol': symbol,
                'root': root_name,
                'quality': frame['quality'],
                'confidence': frame['confidence'],
                'start_seconds': round(frame['start_seconds'], 3),
                'end_seconds': round(frame['end_seconds'], 3),
            })
            merged_frame_counts.append(1)
            continue
        # Incrementally update running mean confidence for the merged segment.
        prev = segments[-1]
        n = merged_frame_counts[-1]
        prev['confidence'] = round((prev['confidence'] * n + frame['confidence']) / (n + 1), 3)
        merged_frame_counts[-1] = n + 1
        prev['end_seconds'] = round(frame['end_seconds'], 3)

    return {
        'segments': segments,
        'progression': [segment['symbol'] for segment in segments],
    }


def _madmom_chords(file_path: str) -> dict | None:
    """Attempt chord recognition via madmom.

    Returns a chord dict in the same format as :func:`_detect_chords`, or
    ``None`` when madmom is unavailable or analysis fails.
    """
    try:
        from madmom.audio.chroma import DeepChromaProcessor
        from madmom.features.chords import DeepChromaChordRecognitionProcessor
    except ImportError:  # pragma: no cover - optional dependency
        return None

    try:
        chroma_proc = DeepChromaProcessor()
        chord_proc = DeepChromaChordRecognitionProcessor(fps=10)
        chroma = chroma_proc(file_path)
        raw_chords = chord_proc(chroma)

        if raw_chords is None or len(raw_chords) == 0:
            return {'segments': [], 'progression': []}

        segments: list[dict] = []
        for i, item in enumerate(raw_chords):
            # madmom structured array has fields: time, label (onset-only format)
            # or start/end/label depending on processor version.
            if hasattr(item, 'dtype') and item.dtype.names:
                names = item.dtype.names
                start = float(item['time']) if 'time' in names else float(item[0])
                label_raw = str(item['label']) if 'label' in names else str(item[-1])
                # Use the next element's start time as the end time for onset-only format.
                if 'time' in names and i + 1 < len(raw_chords):
                    end: float | None = float(raw_chords[i + 1]['time'])
                else:
                    end = None
            elif hasattr(item, '__len__') and len(item) >= 3:
                start, end, label_raw = float(item[0]), float(item[1]), str(item[2])
            elif hasattr(item, '__len__') and len(item) == 2:
                start, label_raw = float(item[0]), str(item[1])
                end = None
            else:
                continue

            label_raw = label_raw.strip()
            if label_raw in ('N', 'X', ''):
                continue

            # Convert madmom chord label (e.g. 'C:maj', 'A:min') to our symbol format.
            root, _, quality_str = label_raw.partition(':')
            root = root.strip()
            quality_str = quality_str.strip().lower()
            if quality_str in ('min', 'minor', 'm'):
                quality = 'minor'
                symbol = f'{root}m'
            else:
                quality = 'major'
                symbol = root

            try:
                root = _normalize_pitch_name(root)
                symbol = f'{root}m' if quality == 'minor' else root
            except Exception as norm_exc:
                log.debug('Could not normalize pitch name %r: %s', root, norm_exc)

            seg: dict = {
                'symbol': symbol,
                'root': root,
                'quality': quality,
                'confidence': 1.0,
                'start_seconds': round(start, 3),
                'end_seconds': round(end, 3) if end is not None else round(start, 3),
            }
            segments.append(seg)

        # Fill in end times from next segment start when missing.
        for i in range(len(segments) - 1):
            if segments[i]['end_seconds'] == segments[i]['start_seconds']:
                segments[i]['end_seconds'] = segments[i + 1]['start_seconds']

        return {
            'segments': segments,
            'progression': [s['symbol'] for s in segments],
        }
    except Exception as exc:  # pragma: no cover - optional dependency
        log.debug('madmom chord analysis unavailable: %s', exc)
        return None


def _key_to_index(key: str) -> int:
    """Convert a key string like ``'C major'`` or ``'F# minor'`` to 0–23.

    The index encodes both tonic (0–11) and mode (major = 0–11, minor = 12–23).
    Unknown or malformed keys default to 0 (C major).
    """
    parts = key.strip().split()
    if len(parts) < 2:
        return 0
    pitch_name = parts[0]
    mode = parts[1].lower()
    try:
        pitch_idx = _PITCH_CLASSES.index(pitch_name)
    except ValueError:
        return 0
    return pitch_idx + (12 if mode == 'minor' else 0)


def _build_chord_profile(chords: dict) -> dict[str, float]:
    """Return a duration-weighted, normalised frequency histogram of chord occurrences.

    Keys are ``'<Root>_<quality>'``, e.g. ``'C_major'``.  Values sum to 1.0.
    An empty dict is returned when no chord segments are present.
    """
    segments = chords.get('segments', []) if isinstance(chords, dict) else []
    counts: dict[str, float] = {}
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        root = seg.get('root', '')
        quality = seg.get('quality', '')
        if not root or not quality:
            continue
        chord_key = f'{root}_{quality}'
        start = float(seg.get('start_seconds') or 0.0)
        end = float(seg.get('end_seconds') or 0.0)
        duration = max(end - start, 0.0)
        counts[chord_key] = counts.get(chord_key, 0.0) + duration
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {
        k: round(v / total, 4)
        for k, v in sorted(counts.items(), key=lambda item: -item[1])
    }
