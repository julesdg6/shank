"""Song structure segmentation, LUFS measurement and DJ cue points.

Extracted from ``worker/analyze.py`` without behaviour changes.
"""

import logging

import numpy as np

try:
    import pyloudnorm as pyln
except ImportError:  # pragma: no cover - optional dependency
    pyln = None

log = logging.getLogger(__name__)



_BARS_PER_SECTION = 8

_STRUCTURE_CORE_SEQUENCE = ('Verse', 'Chorus', 'Verse', 'Chorus', 'Bridge', 'Breakdown', 'Chorus')

_STRUCTURE_FALLBACK_SEQUENCE = ('Verse', 'Chorus')

_OUTRO_OFFSET_SECONDS = 8.0

_SILENT_LUFS = -70.0

_CUE_STRUCTURE_LABELS = ('Intro', 'Verse', 'Chorus', 'Breakdown', 'Bridge', 'Outro')

_HOT_CUE_COLORS = (
    '#28E614',  # A – green
    '#F8821A',  # B – orange
    '#C02626',  # C – red
    '#1F9BFA',  # D – blue
    '#FAC000',  # E – yellow
    '#C84B8A',  # F – pink
    '#C364FA',  # G – purple
    '#19D1CE',  # H – cyan
)


def _measure_lufs(y: np.ndarray, sr: int) -> float:
    if not y.size:
        return _SILENT_LUFS
    if pyln is not None:
        meter = pyln.Meter(sr)
        try:
            return round(float(meter.integrated_loudness(y.astype(np.float64))), 2)
        except Exception as exc:  # pragma: no cover - optional dependency
            log.debug('pyloudnorm loudness analysis unavailable: %s', exc)
    rms = float(np.sqrt(np.mean(np.square(y))))
    if rms <= 0.0:
        return _SILENT_LUFS
    return round(float(20.0 * np.log10(rms)), 2)


def _derive_sections(downbeats: list[float], duration_seconds: float) -> list[dict]:
    if not downbeats:
        return [{'start_seconds': 0.0, 'end_seconds': duration_seconds, 'label': 'full_mix'}]

    sections: list[dict] = []
    for index in range(0, len(downbeats), _BARS_PER_SECTION):
        start = downbeats[index]
        end = downbeats[index + _BARS_PER_SECTION] if index + _BARS_PER_SECTION < len(downbeats) else duration_seconds
        section_number = (index // _BARS_PER_SECTION) + 1
        if end < start:
            log.debug('Section boundary corrected: end=%s < start=%s', end, start)
        end = max(end, start)
        sections.append({
            'start_seconds': round(float(start), 3),
            'end_seconds': round(float(end), 3),
            'label': f'section_{section_number}',
        })
    return sections


def _format_timestamp(seconds: float) -> str:
    rounded = max(0, int(seconds))
    minutes, remaining_seconds = divmod(rounded, 60)
    return f'{minutes:02d}:{remaining_seconds:02d}'


def _derive_song_structure(sections: list[dict], duration_seconds: float) -> list[dict]:
    if not sections:
        sections = [{'start_seconds': 0.0, 'end_seconds': duration_seconds, 'label': 'full_mix'}]

    boundaries: list[tuple[float, float]] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        start_raw = section.get('start_seconds')
        end_raw = section.get('end_seconds')
        if not isinstance(start_raw, (int, float)) or not isinstance(end_raw, (int, float)):
            continue
        start = max(0.0, float(start_raw))
        end = max(start, float(end_raw))
        boundaries.append((start, end))

    total_sections = len(boundaries)
    if total_sections == 0:
        return []

    structure: list[dict] = []
    for index, (start, end) in enumerate(boundaries):
        if total_sections == 1:
            label = 'Intro'
        elif index == 0:
            label = 'Intro'
        elif index == total_sections - 1:
            label = 'Outro'
        else:
            core_index = index - 1
            if core_index < len(_STRUCTURE_CORE_SEQUENCE):
                label = _STRUCTURE_CORE_SEQUENCE[core_index]
            else:
                fallback_index = core_index - len(_STRUCTURE_CORE_SEQUENCE)
                label = _STRUCTURE_FALLBACK_SEQUENCE[fallback_index % len(_STRUCTURE_FALLBACK_SEQUENCE)]
        structure.append({
            'label': label,
            'start_seconds': round(start, 3),
            'end_seconds': round(end, 3),
            'timestamp': _format_timestamp(start),
        })
    return structure


def _derive_cue_points(
    downbeats: list[float],
    beats: list[float],
    duration_seconds: float,
    structure: list[dict] | None = None,
) -> list[dict]:
    """Derive DJ-style hot cue points from song structure and beat information.

    When *structure* is provided each unique section label (Intro, Verse, Chorus,
    Breakdown, Bridge, Outro) yields one cue point in the order they first appear.
    The Outro cue falls back to *duration_seconds* offset if no Outro section is
    found.  When structure is absent the function falls back to beat/downbeat
    anchors for the intro and outro.

    Each returned dict contains:
    ``name`` (display label), ``time_seconds`` (float), ``hot_cue`` (0-based
    integer mapping to A–H), and ``color`` (hex string).
    """
    raw: list[dict] = []

    if structure:
        seen: set[str] = set()
        for section in structure:
            label = section.get('label', '')
            if not isinstance(label, str) or label not in _CUE_STRUCTURE_LABELS:
                continue
            if label in seen:
                continue
            seen.add(label)
            start_raw = section.get('start_seconds', 0.0)
            start = round(float(start_raw) if isinstance(start_raw, (int, float)) else 0.0, 3)
            raw.append({'name': label, 'time_seconds': start})
        if 'Outro' not in seen and duration_seconds > 0:
            raw.append({
                'name': 'Outro',
                'time_seconds': round(max(0.0, duration_seconds - _OUTRO_OFFSET_SECONDS), 3),
            })
    else:
        if beats:
            raw.append({'name': 'Intro', 'time_seconds': round(float(beats[0]), 3)})
        if downbeats:
            first_db = round(float(downbeats[0]), 3)
            # Avoid duplicating the intro entry when downbeat matches the first beat.
            if not raw or abs(raw[0]['time_seconds'] - first_db) > 0.01:
                raw.append({'name': 'First Downbeat', 'time_seconds': first_db})
        if duration_seconds > 0:
            raw.append({
                'name': 'Outro',
                'time_seconds': round(max(0.0, duration_seconds - _OUTRO_OFFSET_SECONDS), 3),
            })

    # Deduplicate by name (keep first occurrence) then assign hot_cue indices and colours.
    seen_names: dict[str, dict] = {}
    for cue in raw:
        name = cue['name']
        if name not in seen_names:
            seen_names[name] = cue

    result: list[dict] = []
    for idx, (name, cue) in enumerate(seen_names.items()):
        if idx >= len(_HOT_CUE_COLORS):
            break
        result.append({
            'name': name,
            'time_seconds': cue['time_seconds'],
            'hot_cue': idx,
            'color': _HOT_CUE_COLORS[idx],
        })
    return result
