"""Mel spectrogram feature extraction.

Computes log-mel spectrogram, windows into fixed-size chunks,
and returns mean-pooled 128d vectors per window.

Vectors are returned RAW (no normalization, no mean-centering).
Normalization happens at database build time.
"""

import gc
import hashlib
import json

import numpy as np


# Default mel spectrogram parameters
DEFAULT_N_FFT = 1024
DEFAULT_MEL_HOP = 256
DEFAULT_N_MELS = 128


def _compute_settings_hash(sample_rate, window, hop, n_fft, mel_hop, n_mels):
    """Hash of all settings that affect output vectors."""
    settings = {
        'model': 'mel',
        'sample_rate': sample_rate,
        'window': window,
        'hop': hop,
        'n_fft': n_fft,
        'mel_hop': mel_hop,
        'n_mels': n_mels,
    }
    raw = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(raw).hexdigest()


def mel_features(y, sr, window_s, hop_s,
                 n_fft=DEFAULT_N_FFT, mel_hop=DEFAULT_MEL_HOP,
                 n_mels=DEFAULT_N_MELS):
    """Extract mel spectrogram features: mean-pooled per window.

    Args:
        y: Audio samples (mono float32).
        sr: Sample rate.
        window_s: Analysis window in seconds.
        hop_s: Hop between windows in seconds.
        n_fft: FFT size for mel spectrogram.
        mel_hop: Hop length for mel spectrogram STFT frames.
        n_mels: Number of mel bands.

    Returns:
        List of {start, end, feature} dicts. Features are raw 128d vectors.
    """
    import librosa

    if len(y) < int(sr * 0.5):
        return []

    # Compute full mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=mel_hop, n_mels=n_mels,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max).T  # (n_frames, n_mels)

    # Window into chunks
    mel_frame_rate = sr / mel_hop
    win_frames = int(window_s * mel_frame_rate)
    hop_frames = int(hop_s * mel_frame_rate)

    if win_frames < 1:
        return []

    n_frames = mel_db.shape[0]
    results = []
    pos = 0

    while pos + win_frames <= n_frames:
        window = mel_db[pos:pos + win_frames]
        vec = window.mean(axis=0).astype(np.float32)

        start_s = pos / mel_frame_rate
        end_s = (pos + win_frames) / mel_frame_rate

        results.append({
            'start': float(start_s),
            'end': float(end_s),
            'feature': vec.tolist(),
        })
        pos += hop_frames

    return results


def analyze_from_array(y, sr, window=1.0, hop=0.5, sample_rate=16000,
                       n_fft=DEFAULT_N_FFT, mel_hop=DEFAULT_MEL_HOP,
                       n_mels=DEFAULT_N_MELS, **kwargs):
    """Analyze pre-loaded audio array. Same return format as analyze_file."""
    features = mel_features(
        y, sr, window, hop,
        n_fft=n_fft, mel_hop=mel_hop, n_mels=n_mels,
    )
    return {
        'settings_hash': _compute_settings_hash(
            sample_rate, window, hop, n_fft, mel_hop, n_mels,
        ),
        'sample_rate': sample_rate,
        'window': window,
        'hop': hop,
        'dim': n_mels,
        'vectors': [f['feature'] for f in features],
        'starts': [f['start'] for f in features],
        'ends': [f['end'] for f in features],
    }


def analyze_file(audio_path, window=1.0, hop=0.5, sample_rate=16000,
                 n_fft=DEFAULT_N_FFT, mel_hop=DEFAULT_MEL_HOP,
                 n_mels=DEFAULT_N_MELS, **kwargs):
    """Analyze an audio file, return dict for sidecar storage."""
    import librosa
    y, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    result = analyze_from_array(
        y, sr, window=window, hop=hop, sample_rate=sample_rate,
        n_fft=n_fft, mel_hop=mel_hop, n_mels=n_mels,
    )
    del y
    gc.collect()
    return result
