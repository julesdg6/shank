"""Audio analysis helpers with optional advanced beat/downbeat/loudness detectors."""

import logging
import os

import librosa
import numpy as np

try:
    import pyloudnorm as pyln
except ImportError:  # pragma: no cover - optional dependency
    pyln = None

log = logging.getLogger(__name__)

_VALID_BEAT_ENGINES = {'librosa', 'mixxx', 'auto'}


def analyze_audio(file_path: str) -> dict:
    """Load audio from *file_path* and return BPM and key analysis results.

    Parameters
    ----------
    file_path:
        Absolute or relative path to an audio file supported by librosa
        (MP3, WAV, FLAC, etc.).

    Returns
    -------
    dict with keys:
        ``bpm``               – estimated beats-per-minute (float, rounded to 2 decimal places).
        ``key``               – detected musical key string, e.g. ``'A minor'``.
        ``duration_seconds``  – audio duration in seconds (float, rounded to 2 decimal places).
    """
    y, sr = librosa.load(file_path, mono=True)

    bpm, beats, bpm_confidence = _librosa_beats(y, sr)
    bpm_source = 'librosa'
    beat_mode = 'constant_tempo'
    detection_confidence: float | None = round(float(bpm_confidence), 3)
    local_bpms: list[float | None] | None = None

    beat_detection_engine = os.getenv('BEAT_DETECTION_ENGINE', 'librosa').strip().lower()
    if beat_detection_engine not in _VALID_BEAT_ENGINES:
        beat_detection_engine = 'librosa'
    mixxx_result = _mixxx_beats(file_path) if beat_detection_engine in {'mixxx', 'auto'} else None
    if mixxx_result is not None:
        mixxx_bpm = mixxx_result.get('bpm')
        if isinstance(mixxx_bpm, (int, float)):
            bpm = round(float(mixxx_bpm), 2)
        beats = [entry['time'] for entry in mixxx_result['beats']]
        local_bpms = [entry.get('local_bpm') for entry in mixxx_result['beats']]
        beat_mode = str(mixxx_result.get('mode', 'constant_tempo'))
        mixxx_confidence = mixxx_result.get('confidence')
        detection_confidence = round(float(mixxx_confidence), 3) if isinstance(mixxx_confidence, (int, float)) else None
        bpm_source = 'mixxx'
    else:
        madmom_result = _madmom_beats(file_path)
        if madmom_result is not None:
            madmom_bpm, madmom_beats, madmom_confidence = madmom_result
            beats = madmom_beats or beats
            bpm_confidence = madmom_confidence
            detection_confidence = round(float(madmom_confidence), 3)
            if madmom_bpm is not None:
                bpm = madmom_bpm
                bpm_source = 'madmom'

    duration_seconds = round(float(librosa.get_duration(y=y, sr=sr)), 2)

    key, key_confidence = _detect_key_and_confidence(y, sr)

    chord_backend = os.getenv('CHORD_BACKEND', 'auto').strip().lower()
    if chord_backend == 'disabled':
        chords: dict = {'segments': [], 'progression': []}
    elif chord_backend == 'madmom':
        chords = _madmom_chords(file_path) or _detect_chords(y, sr)
    else:
        chords = _detect_chords(y, sr)

    harmonic = _harmonic_analysis(chords, key, y, sr, duration_seconds)

    downbeats = _beatnet_downbeats(file_path) or _fallback_downbeats(beats)
    tempo_changes = _detect_tempo_changes(beats)
    if bpm_source != 'mixxx' and beat_mode != 'variable_tempo' and tempo_changes:
        beat_mode = 'variable_tempo'
    lufs = _measure_lufs(y, sr)
    sections = _derive_sections(downbeats, duration_seconds)
    structure = _derive_song_structure(sections, duration_seconds)
    cue_points = _derive_cue_points(downbeats, beats, duration_seconds, structure)
    beatgrid = _build_beatgrid(beats, bpm, beat_mode, local_bpms=local_bpms)
    beat_detection = {
        'engine': 'mixxx' if bpm_source == 'mixxx' else bpm_source,
        'mode': beat_mode,
        'first_beat_seconds': beatgrid['first_beat_seconds'],
        'beat_count': len(beats),
        'confidence': detection_confidence,
    }

    # Lightweight summary artifacts for UI visualizations.
    waveform_bins = 128
    histogram_bins = 64
    curve_bins = 128

    if y.size:
        waveform = [
            round(float(np.mean(chunk)), 5)
            for chunk in np.array_split(y, waveform_bins)
        ]
    else:
        waveform = [0.0] * waveform_bins

    stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    if stft_mag.size:
        mean_by_freq = stft_mag.mean(axis=1)
        frequency_histogram = [
            round(float(np.mean(chunk)), 5)
            for chunk in np.array_split(mean_by_freq, histogram_bins)
        ]
        max_hist = max(max(frequency_histogram, default=1.0), 1.0)
        frequency_histogram = [round(v / max_hist, 5) for v in frequency_histogram]
    else:
        frequency_histogram = [0.0] * histogram_bins

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, hop_length=1024)
    if mel_spec.size:
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        mean_by_band = mel_db.mean(axis=1)
        spectrogram_summary = [
            round(float(np.mean(chunk)), 2)
            for chunk in np.array_split(mean_by_band, 8)
        ]
    else:
        spectrogram_summary = [0.0] * 8

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    if rms.size:
        loudness_curve = [
            round(float(np.mean(chunk)), 5)
            for chunk in np.array_split(rms, curve_bins)
        ]
    else:
        loudness_curve = [0.0] * curve_bins

    frame_energy = rms ** 2 if rms.size else np.array([])
    if frame_energy.size:
        energy_over_time = [
            round(float(np.mean(chunk)), 5)
            for chunk in np.array_split(frame_energy, curve_bins)
        ]
    else:
        energy_over_time = [0.0] * curve_bins

    return {
        'bpm': bpm,
        'bpm_source': bpm_source,
        'bpm_confidence': round(float(bpm_confidence), 3),
        'key': key,
        'key_confidence': key_confidence,
        'lufs': lufs,
        'duration_seconds': duration_seconds,
        'beats': beats,
        'downbeats': downbeats,
        'sections': sections,
        'structure': structure,
        'cue_points': cue_points,
        'chords': chords,
        'harmonic': harmonic,
        'beat_detection': beat_detection,
        'beatgrid': beatgrid,
        'tempo_changes': tempo_changes,
        'waveform': waveform,
        'frequency_histogram': frequency_histogram,
        'spectrogram_summary': spectrogram_summary,
        'loudness_curve': loudness_curve,
        'energy_over_time': energy_over_time,
    }


# Re-exports keep the pre-split module surface intact: tests import these
# names from ``analyze`` and monkeypatch them in the ``analyze`` namespace.
from analysis_utils import _clamp, _env_bool  # noqa: E402,F401
from beats import (  # noqa: E402,F401
    _beatnet_downbeats,
    _build_beatgrid,
    _detect_tempo_changes,
    _fallback_downbeats,
    _librosa_beats,
    _madmom_beats,
    _mixxx_beats,
    _normalize_mixxx_beats,
)
from fingerprints import (  # noqa: E402,F401
    _BPM_NORM_SCALE,
    _BPM_SIMILARITY_THRESHOLD,
    _CHORD_SIMILARITY_THRESHOLD,
    _ENERGY_SIMILARITY_THRESHOLD,
    _FINGERPRINT_ENERGY_BINS,
    _FINGERPRINT_SPECTRAL_BINS,
    _FINGERPRINT_VERSION,
    build_fingerprint,
    compare_fingerprints,
)
from harmonic import (  # noqa: E402,F401
    _build_chord_profile,
    _chord_to_roman_numeral,
    _detect_chords,
    _detect_key,
    _detect_key_and_confidence,
    _detect_key_changes,
    _harmonic_analysis,
    _is_borrowed_chord,
    _key_to_index,
    _madmom_chords,
    _normalize_pitch_name,
    _pitch_class_index,
)
from structure import (  # noqa: E402,F401
    _derive_cue_points,
    _derive_sections,
    _derive_song_structure,
    _format_timestamp,
    _measure_lufs,
)
