"""Task artifact path resolution for the SHANK API.

Resolves the on-disk locations of every artifact belonging to a task
(normalised WAV, stems, MIDI files, structured results) from the task
record, guarding against path traversal outside ``DATA_DIR``.
"""

from pathlib import Path

from api.paths import resolve_data_path


def _mt3_track(task: dict, track_name: str) -> dict | None:
    mt3_data = task.get('mt3')
    if not isinstance(mt3_data, dict):
        return None
    if track_name == 'full_mix':
        track = mt3_data.get('full_mix')
        return track if isinstance(track, dict) else None
    stems = mt3_data.get('stems')
    if isinstance(stems, dict):
        track = stems.get(track_name)
        return track if isinstance(track, dict) else None
    return None


def _task_artifacts(task: dict) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}

    normalized_path = task.get('normalized_path')
    if isinstance(normalized_path, str) and normalized_path:
        resolved = resolve_data_path(normalized_path)
        if resolved is not None:
            artifacts['normalized_wav'] = resolved

    stems = task.get('stems')
    if isinstance(stems, dict):
        for stem_name, stem_path in stems.items():
            if not isinstance(stem_name, str) or not isinstance(stem_path, str) or not stem_path:
                continue
            resolved = resolve_data_path(stem_path)
            if resolved is not None:
                artifacts[f'stem_{stem_name}_wav'] = resolved

    mt3_data = task.get('mt3')
    if isinstance(mt3_data, dict):
        full_mix = mt3_data.get('full_mix')
        if isinstance(full_mix, dict):
            midi_path = full_mix.get('midi_path')
            if isinstance(midi_path, str) and midi_path:
                resolved = resolve_data_path(midi_path)
                if resolved is not None:
                    artifacts['midi'] = resolved

            notes_path = full_mix.get('notes_path')
            if isinstance(notes_path, str) and notes_path:
                resolved = resolve_data_path(notes_path)
                if resolved is not None:
                    artifacts['notes_json'] = resolved

        stems = mt3_data.get('stems')
        if isinstance(stems, dict):
            for stem_name, stem_data in stems.items():
                if not isinstance(stem_name, str) or not isinstance(stem_data, dict):
                    continue
                midi_path = stem_data.get('midi_path')
                if not isinstance(midi_path, str) or not midi_path:
                    continue
                resolved = resolve_data_path(midi_path)
                if resolved is None:
                    continue
                artifacts[f'stem_{stem_name}_midi'] = resolved

    midi_stems_data = task.get('midi_stems')
    if isinstance(midi_stems_data, dict):
        midi_stems = midi_stems_data.get('stems')
        if isinstance(midi_stems, dict):
            for role, stem_info in midi_stems.items():
                if not isinstance(role, str) or not isinstance(stem_info, dict):
                    continue
                midi_path = stem_info.get('midi_path')
                if not isinstance(midi_path, str) or not midi_path:
                    continue
                resolved = resolve_data_path(midi_path)
                if resolved is not None:
                    artifacts[f'midi_stem_{role}'] = resolved

    structured_results = task.get('results')
    if isinstance(structured_results, dict):
        structured_files = {
            'results_task_json': structured_results.get('task_json'),
            'results_analysis_json': structured_results.get('analysis_json'),
            'beatgrid_json': structured_results.get('beatgrid_json'),
            'structure_json': structured_results.get('structure_json'),
            'fingerprint_json': structured_results.get('fingerprint_json'),
            'waveform_beats_png': structured_results.get('waveform_beats_png'),
            'tempo_curve_png': structured_results.get('tempo_curve_png'),
            'beatgraph_png': structured_results.get('beatgraph_png'),
            'results_mt3_json': structured_results.get('mt3_json'),
            'results_midi_stems_json': structured_results.get('midi_stems_json'),
            'lyrics_json': structured_results.get('lyrics_json'),
            'credits_json': structured_results.get('credits_json'),
            'song_metadata_json': structured_results.get('song_metadata_json'),
            'musical_profile_json': structured_results.get('musical_profile_json'),
            'ace_step_prompt_json': structured_results.get('ace_step_prompt_json'),
            'results_artifacts_json': structured_results.get('artifacts_json'),
        }
        for artifact_name, artifact_path in structured_files.items():
            if not isinstance(artifact_path, str) or not artifact_path:
                continue
            resolved = resolve_data_path(artifact_path)
            if resolved is not None:
                artifacts[artifact_name] = resolved

    return artifacts


def _midi_stems_from_task(task: dict) -> dict:
    """Return the ``midi_stems.stems`` dict from a task, or an empty dict."""
    midi_stems_data = task.get('midi_stems')
    if not isinstance(midi_stems_data, dict):
        return {}
    stems = midi_stems_data.get('stems')
    return stems if isinstance(stems, dict) else {}
