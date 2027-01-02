"""Structured result writers for the SHANK worker.

Writes per-task analysis artifacts (beats, structure, fingerprint, cue
points, ACE-Step prompt) under ``RESULTS_DIR/<task_id>/``. Extracted
from ``worker/worker_loop.py`` without behaviour changes.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from analyze import build_fingerprint

log = logging.getLogger(__name__)

_MIN_BEAT_INTERVAL_SECONDS = 0.1


def _task_artifact_paths(
    normalized_path: str,
    stem_tracks: dict[str, str] | None,
    mt3_result: dict[str, Any] | None,
    result_artifacts: dict[str, str] | None = None,
    midi_stems_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifacts: dict[str, Any] = {'normalized_wav': normalized_path}

    if stem_tracks:
        artifacts['stems_wav'] = {stem_name: stem_path for stem_name, stem_path in stem_tracks.items()}

    if mt3_result is not None:
        full_mix = mt3_result.get('full_mix')
        if isinstance(full_mix, dict):
            full_mix_artifacts = {
                key: full_mix[key]
                for key in ('midi_path', 'notes_path')
                if isinstance(full_mix.get(key), str) and full_mix.get(key)
            }
            if full_mix_artifacts:
                artifacts['mt3_full_mix'] = full_mix_artifacts

        mt3_stems = mt3_result.get('stems')
        if isinstance(mt3_stems, dict):
            stem_artifacts: dict[str, dict[str, str]] = {}
            for stem_name, stem_data in mt3_stems.items():
                if not isinstance(stem_name, str) or not isinstance(stem_data, dict):
                    continue
                values = {
                    key: stem_data[key]
                    for key in ('midi_path', 'notes_path')
                    if isinstance(stem_data.get(key), str) and stem_data.get(key)
                }
                if values:
                    stem_artifacts[stem_name] = values
            if stem_artifacts:
                artifacts['mt3_stems'] = stem_artifacts

    if midi_stems_result is not None:
        midi_stems = midi_stems_result.get('stems')
        if isinstance(midi_stems, dict):
            midi_stem_artifacts: dict[str, str] = {}
            for role, stem_data in midi_stems.items():
                if not isinstance(role, str) or not isinstance(stem_data, dict):
                    continue
                midi_path = stem_data.get('midi_path')
                if isinstance(midi_path, str) and midi_path:
                    midi_stem_artifacts[role] = midi_path
            if midi_stem_artifacts:
                artifacts['midi_stems'] = midi_stem_artifacts

    if isinstance(result_artifacts, dict):
        for artifact_name, key in (
            ('beatgrid_json', 'beatgrid_json'),
            ('structure_json', 'structure_json'),
            ('fingerprint_json', 'fingerprint_json'),
            ('cue_points_json', 'cue_points_json'),
            ('waveform_beats_png', 'waveform_beats_png'),
            ('tempo_curve_png', 'tempo_curve_png'),
            ('beatgraph_png', 'beatgraph_png'),
            ('lyrics_json', 'lyrics_json'),
            ('credits_json', 'credits_json'),
            ('song_metadata_json', 'song_metadata_json'),
            ('musical_profile_json', 'musical_profile_json'),
            ('ace_step_prompt_json', 'ace_step_prompt_json'),
        ):
            value = result_artifacts.get(key)
            if isinstance(value, str) and value:
                artifacts[artifact_name] = value

    return artifacts


def _structured_result_paths(task_id: str) -> dict[str, str]:
    # Call-time read: tests re-point DATA_DIR and reload worker_loop, which
    # rebinds RESULTS_DIR there; importing at module level would go stale.
    from worker_loop import RESULTS_DIR

    result_dir = RESULTS_DIR / task_id
    return {
        'dir': str(result_dir),
        'task_json': str(result_dir / 'task.json'),
        'analysis_json': str(result_dir / 'analysis.json'),
        'beatgrid_json': str(result_dir / 'beatgrid.json'),
        'structure_json': str(result_dir / 'structure.json'),
        'fingerprint_json': str(result_dir / 'fingerprint.json'),
        'cue_points_json': str(result_dir / 'cue_points.json'),
        'waveform_beats_png': str(result_dir / 'waveform_beats.png'),
        'tempo_curve_png': str(result_dir / 'tempo_curve.png'),
        'beatgraph_png': str(result_dir / 'beatgraph.png'),
        'mt3_json': str(result_dir / 'mt3.json'),
        'midi_stems_json': str(result_dir / 'midi_stems.json'),
        'lyrics_json': str(result_dir / 'lyrics.json'),
        'credits_json': str(result_dir / 'credits.json'),
        'song_metadata_json': str(result_dir / 'song_metadata.json'),
        'musical_profile_json': str(result_dir / 'musical_profile.json'),
        'ace_step_prompt_json': str(result_dir / 'ace_step_prompt.json'),
        'artifacts_json': str(result_dir / 'artifacts.json'),
    }


def _write_beat_outputs(result_artifacts: dict[str, str], analysis_payload: dict[str, Any]) -> None:
    full_mix = analysis_payload.get('full_mix')
    if not isinstance(full_mix, dict):
        return

    beatgrid = full_mix.get('beatgrid')
    if not isinstance(beatgrid, dict):
        beats = full_mix.get('beats')
        bpm = full_mix.get('bpm')
        if isinstance(beats, list) and isinstance(bpm, (int, float)):
            first_beat = beats[0] if beats and isinstance(beats[0], (int, float)) else 0.0
            beatgrid = {
                'bpm': float(bpm),
                'first_beat_seconds': float(first_beat),
                'beats': [
                    {'index': idx + 1, 'time': float(ts)}
                    for idx, ts in enumerate(beats)
                    if isinstance(ts, (int, float))
                ],
            }
        else:
            beatgrid = {'bpm': 0.0, 'first_beat_seconds': 0.0, 'beats': []}

    Path(result_artifacts['beatgrid_json']).write_text(json.dumps(beatgrid, indent=2))

    beat_rows = beatgrid.get('beats')
    waveform = full_mix.get('waveform')
    duration = full_mix.get('duration_seconds')
    if not isinstance(beat_rows, list) or not beat_rows:
        return
    if not isinstance(waveform, list) or not waveform:
        return
    if not isinstance(duration, (int, float)) or duration <= 0:
        return

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        log.warning('Could not generate beat graphs; matplotlib unavailable: %s', exc)
        return

    beat_times: list[float] = []
    for entry in beat_rows:
        if not isinstance(entry, dict):
            continue
        time_raw = entry.get('time')
        if isinstance(time_raw, (int, float)):
            beat_times.append(float(time_raw))
    if not beat_times:
        return

    wave_values = [float(value) for value in waveform if isinstance(value, (int, float))]
    if not wave_values:
        return
    waveform_times = np.linspace(0.0, float(duration), len(wave_values))
    plt.figure(figsize=(12, 3))
    plt.plot(waveform_times, wave_values, color='#4ea1ff', linewidth=1)
    for beat_time in beat_times:
        plt.axvline(beat_time, color='#ff4d4f', linewidth=0.7, alpha=0.4)
    plt.title('Waveform with Beat Markers')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.tight_layout()
    plt.savefig(result_artifacts['waveform_beats_png'], dpi=120)
    plt.close()

    local_bpms: list[float] = []
    for entry in beat_rows:
        if not isinstance(entry, dict):
            continue
        local_bpm_raw = entry.get('local_bpm')
        if isinstance(local_bpm_raw, (int, float)):
            local_bpms.append(float(local_bpm_raw))
    tempo_times: list[float] = []
    tempo_values: list[float] = []
    if local_bpms and len(local_bpms) == len(beat_times):
        tempo_times = beat_times
        tempo_values = local_bpms
    elif len(beat_times) > 1:
        intervals = np.diff(np.array(beat_times))
        tempo_values = []
        for interval in intervals:
            interval_value = float(interval)
            if interval_value > _MIN_BEAT_INTERVAL_SECONDS and interval_value > 0:
                tempo_values.append(round(float(60.0 / interval_value), 2))
        tempo_times = beat_times[1:1 + len(tempo_values)]
    if tempo_values and tempo_times:
        plt.figure(figsize=(12, 3))
        plt.plot(tempo_times, tempo_values, color='#22c55e', linewidth=1.2)
        plt.title('Tempo Curve')
        plt.xlabel('Time (s)')
        plt.ylabel('BPM')
        plt.tight_layout()
        plt.savefig(result_artifacts['tempo_curve_png'], dpi=120)
        plt.close()

    if len(beat_times) > 1:
        intervals = np.diff(np.array(beat_times))
        interval_values = [float(interval) for interval in intervals if interval > _MIN_BEAT_INTERVAL_SECONDS]
        if interval_values:
            plt.figure(figsize=(12, 3))
            plt.plot(range(1, 1 + len(interval_values)), interval_values, color='#f97316', linewidth=1.2)
            plt.title('Beat Interval Graph')
            plt.xlabel('Beat Index')
            plt.ylabel('Interval (s)')
            plt.tight_layout()
            plt.savefig(result_artifacts['beatgraph_png'], dpi=120)
            plt.close()


def _write_structure_output(result_artifacts: dict[str, str], analysis_payload: dict[str, Any]) -> None:
    full_mix = analysis_payload.get('full_mix')
    structure: list[dict[str, Any]] = []
    if isinstance(full_mix, dict):
        structure_raw = full_mix.get('structure')
        if isinstance(structure_raw, list):
            structure = [entry for entry in structure_raw if isinstance(entry, dict)]
    Path(result_artifacts['structure_json']).write_text(json.dumps(structure, indent=2))


def _write_fingerprint_output(result_artifacts: dict[str, str], analysis_payload: dict[str, Any]) -> None:
    full_mix = analysis_payload.get('full_mix')
    fingerprint: dict[str, Any] = {}
    if isinstance(full_mix, dict):
        try:
            fingerprint = build_fingerprint(full_mix)
        except Exception as exc:  # pragma: no cover
            log.warning('Could not build audio fingerprint: %s', exc)
    Path(result_artifacts['fingerprint_json']).write_text(json.dumps(fingerprint, indent=2))


def _build_ace_step_prompt_payload(
    *,
    task: dict[str, Any],
    analysis_payload: dict[str, Any],
    metadata_payload: dict[str, Any],
    stem_tracks: dict[str, str] | None,
    mt3_result: dict[str, Any] | None,
) -> dict[str, Any]:
    full_mix = analysis_payload.get('full_mix') if isinstance(analysis_payload.get('full_mix'), dict) else {}
    chords = full_mix.get('chords') if isinstance(full_mix.get('chords'), dict) else {}
    chord_progression = [
        symbol.strip()
        for symbol in chords.get('progression', [])
        if isinstance(symbol, str) and symbol.strip()
    ][:8]
    structure_sections = []
    if isinstance(full_mix.get('structure'), list):
        for section in full_mix['structure']:
            if not isinstance(section, dict):
                continue
            label = section.get('label')
            if isinstance(label, str) and label and label not in structure_sections:
                structure_sections.append(label)

    genre_style_tags = []
    for value in (
        task.get('genre'),
        task.get('style'),
        full_mix.get('genre'),
        full_mix.get('style'),
    ):
        if isinstance(value, str) and value.strip() and value.strip() not in genre_style_tags:
            genre_style_tags.append(value.strip())

    credits = metadata_payload.get('credits') if isinstance(metadata_payload.get('credits'), dict) else {}
    lyrics = metadata_payload.get('lyrics') if isinstance(metadata_payload.get('lyrics'), dict) else {}
    available_stems = sorted(stem_tracks.keys()) if isinstance(stem_tracks, dict) else []
    bpm_raw = full_mix.get('bpm')
    bpm = round(float(bpm_raw), 2) if isinstance(bpm_raw, (int, float)) else None
    key = full_mix.get('key') if isinstance(full_mix.get('key'), str) and full_mix.get('key').strip() else None
    duration = full_mix.get('duration_seconds')
    duration_seconds = round(float(duration), 2) if isinstance(duration, (int, float)) else None
    midi_available = bool(
        isinstance(mt3_result, dict)
        and isinstance(mt3_result.get('full_mix'), dict)
        and isinstance(mt3_result['full_mix'].get('midi_path'), str)
        and mt3_result['full_mix'].get('midi_path')
    )

    profile = {
        'track_title': credits.get('track_title'),
        'artist': credits.get('artist'),
        'bpm': bpm,
        'key': key,
        'duration_seconds': duration_seconds,
        'genre_style_tags': genre_style_tags,
        'chord_progression': chord_progression,
        'structure_sections': structure_sections,
        'available_stems': available_stems,
        'midi_available': midi_available,
        'lyrics_available': bool(lyrics.get('plain_lyrics') or lyrics.get('synced_lyrics_lrc')),
    }

    tempo_text = f'{int(round(bpm))} BPM' if isinstance(bpm, (int, float)) else 'dynamic tempo'
    key_text = key or 'modal key movement'
    style_text = ', '.join(genre_style_tags) if genre_style_tags else 'modern electronic pop'
    chords_text = ' -> '.join(chord_progression) if chord_progression else 'diatonic progression with tasteful passing chords'
    structure_text = ', '.join(structure_sections) if structure_sections else 'intro, verse, chorus, bridge, outro'
    stems_text = ', '.join(available_stems) if available_stems else 'full mix instrumentation'

    primary_prompt = (
        'Create an ACE-Step production-ready track inspired by this analysis profile: '
        f'style {style_text}; tempo {tempo_text}; key center {key_text}; '
        f'progression {chords_text}; arrangement {structure_text}; instrumentation emphasis {stems_text}. '
        'Target polished transients, cohesive low-end, and strong melodic hooks while keeping section transitions musical.'
    )
    variation_prompt = (
        'Generate an alternate ACE-Step version that keeps the same tempo/key identity and overall arrangement, '
        'but introduces fresh motif development, subtle rhythmic variation, and wider stereo movement for choruses.'
    )
    negative_prompt = (
        'Avoid muddy bass, clipped masters, abrupt key jumps, random tempo drift, dissonant chord clashes, and over-compressed dynamics.'
    )

    return {
        'generator': 'ace_step_prompt_builder_v1',
        'musical_profile': profile,
        'prompts': {
            'primary': primary_prompt,
            'variation': variation_prompt,
            'negative': negative_prompt,
        },
    }


def _write_cue_points_output(result_artifacts: dict[str, str], analysis_payload: dict[str, Any]) -> None:
    full_mix = analysis_payload.get('full_mix')
    cue_points: list[dict[str, Any]] = []
    if isinstance(full_mix, dict):
        cue_points_raw = full_mix.get('cue_points')
        if isinstance(cue_points_raw, list):
            cue_points = [entry for entry in cue_points_raw if isinstance(entry, dict)]
    Path(result_artifacts['cue_points_json']).write_text(json.dumps(cue_points, indent=2))


def _write_structured_results(
    result_artifacts: dict[str, str],
    task_payload: dict[str, Any],
    normalized_path: str,
    analysis_payload: dict[str, Any],
    metadata_payload: dict[str, Any],
    mt3_result: dict[str, Any] | None,
    stem_tracks: dict[str, str] | None,
    ace_step_prompt_payload: dict[str, Any] | None,
    midi_stems_result: dict[str, Any] | None = None,
) -> None:
    result_dir = Path(result_artifacts['dir'])
    result_dir.mkdir(parents=True, exist_ok=True)

    task_path = Path(result_artifacts['task_json'])
    analysis_path = Path(result_artifacts['analysis_json'])
    mt3_path = Path(result_artifacts['mt3_json'])
    midi_stems_path = Path(result_artifacts['midi_stems_json'])
    lyrics_path = Path(result_artifacts['lyrics_json'])
    credits_path = Path(result_artifacts['credits_json'])
    song_metadata_path = Path(result_artifacts['song_metadata_json'])
    profile_path = Path(result_artifacts['musical_profile_json'])
    prompt_path = Path(result_artifacts['ace_step_prompt_json'])
    artifacts_path = Path(result_artifacts['artifacts_json'])

    task_path.write_text(json.dumps(task_payload, indent=2))
    analysis_path.write_text(json.dumps(analysis_payload, indent=2))
    _write_beat_outputs(result_artifacts, analysis_payload)
    _write_structure_output(result_artifacts, analysis_payload)
    _write_fingerprint_output(result_artifacts, analysis_payload)
    _write_cue_points_output(result_artifacts, analysis_payload)
    mt3_payload = mt3_result if isinstance(mt3_result, dict) else {}
    midi_stems_payload = midi_stems_result if isinstance(midi_stems_result, dict) else {}
    lyrics_payload = metadata_payload.get('lyrics') if isinstance(metadata_payload.get('lyrics'), dict) else {}
    credits_payload = metadata_payload.get('credits') if isinstance(metadata_payload.get('credits'), dict) else {}
    mt3_path.write_text(json.dumps(mt3_payload, indent=2))
    midi_stems_path.write_text(json.dumps(midi_stems_payload, indent=2))
    lyrics_path.write_text(json.dumps(lyrics_payload, indent=2))
    credits_path.write_text(json.dumps(credits_payload, indent=2))
    song_metadata_path.write_text(json.dumps(metadata_payload, indent=2))
    profile_payload = (
        ace_step_prompt_payload.get('musical_profile')
        if isinstance(ace_step_prompt_payload, dict) and isinstance(ace_step_prompt_payload.get('musical_profile'), dict)
        else {}
    )
    profile_path.write_text(json.dumps(profile_payload, indent=2))
    prompt_path.write_text(json.dumps(ace_step_prompt_payload if isinstance(ace_step_prompt_payload, dict) else {}, indent=2))
    artifacts_path.write_text(
        json.dumps(
            _task_artifact_paths(
                normalized_path,
                stem_tracks,
                mt3_payload,
                result_artifacts=result_artifacts,
                midi_stems_result=midi_stems_payload,
            ),
            indent=2,
        ),
    )
