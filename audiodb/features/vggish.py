"""VGGish feature extraction with lazy model loading.

Extracts 128d embeddings using a pre-trained VGGish model.
Vectors are returned RAW (pre-normalization).
Normalization happens at database build time.
"""

import gc
import hashlib
import json

import numpy as np

# --- Lazy VGGish model ---
_model = None
_device = None


def get_model_and_device():
    """Lazy-load VGGish model (no postprocessing = raw float32 embeddings)."""
    global _model, _device
    if _model is None:
        import torch
        from torchvggish import vggish

        _model = vggish(postprocess=False)
        _model.eval()

        if torch.backends.mps.is_available():
            _device = torch.device('mps')
        else:
            _device = torch.device('cpu')

        _model.to(_device)
    return _model, _device


def _compute_settings_hash(sample_rate, window, hop):
    """Hash of all settings that affect output vectors."""
    settings = {
        'model': 'vggish',
        'sample_rate': sample_rate,
        'window': window,
        'hop': hop,
        'postprocess': False,
    }
    raw = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(raw).hexdigest()


def ensure_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    return y


def pad_to_min_length(y, sr, win_s=0.96):
    min_len = int(sr * win_s)
    if len(y) < min_len:
        y = np.pad(y, (0, min_len - len(y)), mode='constant')
    return y


def feature_for_time(features, time):
    """Return the feature vector for the window containing `time`, or nearest.

    Works with both old-style [{start, end, feature}] lists and
    new-style {vectors, starts, ends} dicts.
    """
    # New format: dict with parallel arrays
    if isinstance(features, dict) and 'vectors' in features:
        vectors = features['vectors']
        starts = features['starts']
        ends = features['ends']
        best_feat = None
        best_dist = float('inf')
        for i, (s, e) in enumerate(zip(starts, ends)):
            if s <= time < e:
                return np.asarray(vectors[i], dtype=np.float32).flatten()
            center = (s + e) / 2
            dist = abs(center - time)
            if dist < best_dist:
                best_feat = np.asarray(vectors[i], dtype=np.float32).flatten()
                best_dist = dist
        return best_feat

    # Old format: list of dicts
    best_feat = None
    best_dist = float('inf')
    for f in features:
        if f['start'] <= time < f['end']:
            return np.asarray(f['feature'], dtype=np.float32).flatten()
        f_center = (f['start'] + f['end']) / 2
        dist = abs(f_center - time)
        if dist < best_dist:
            best_feat = np.asarray(f['feature'], dtype=np.float32).flatten()
            best_dist = dist
    return best_feat


def vggish_features(y, sr, win_s, hop_s):
    """Extract VGGish embeddings: mean-pooled per window.

    Returns raw (pre-normalization) vectors.
    """
    import torch
    from torchvggish import vggish_input

    model, device = get_model_and_device()

    win_samples = int(win_s * sr)
    hop_samples = int(hop_s * sr)

    if len(y) < win_samples:
        y = np.pad(y, (0, win_samples - len(y)), mode='constant')

    frames = range(0, len(y) - win_samples + 1, hop_samples)
    if not list(frames):
        frames = [0]

    segments = []
    times = []
    for start in frames:
        segment = y[start:start + win_samples]
        if len(segment) < win_samples:
            segment = np.pad(segment, (0, win_samples - len(segment)), mode='constant')
        segments.append(segment)
        times.append((start / sr, (start + win_samples) / sr))

    if sr != 16000:
        import librosa
        segments = [librosa.resample(seg, orig_sr=sr, target_sr=16000) for seg in segments]
        sr_vggish = 16000
    else:
        sr_vggish = sr

    examples = []
    splits = []
    for seg in segments:
        ex = vggish_input.waveform_to_examples(seg, sr_vggish)
        if torch.is_tensor(ex):
            ex = ex.detach().cpu().numpy()

        if ex.ndim == 2 and ex.shape == (96, 64):
            ex = ex[np.newaxis, np.newaxis, :, :]
        elif ex.ndim == 3 and ex.shape[1:] == (96, 64):
            ex = ex[:, np.newaxis, :, :]
        elif ex.ndim == 4 and ex.shape[1:] == (1, 96, 64):
            pass
        elif ex.shape[0] == 0:
            ex = np.zeros((1, 1, 96, 64), dtype=np.float32)
        else:
            ex = np.zeros((1, 1, 96, 64), dtype=np.float32)
        examples.append(ex)
        splits.append(ex.shape[0])

    examples_batch = np.concatenate(examples, axis=0)

    with torch.no_grad():
        input_tensor = torch.from_numpy(examples_batch).to(device)
        feats = model(input_tensor).detach().cpu().numpy()

    if feats.ndim == 1:
        feats = feats[None, :]

    # Mean-pool VGGish frames per analysis window (raw, no normalization)
    results = []
    feat_idx = 0
    for i, (start_t, end_t) in enumerate(times):
        n_frames = splits[i]
        window_feats = feats[feat_idx:feat_idx + n_frames]
        feat_idx += n_frames

        pooled = window_feats.mean(axis=0)

        results.append({
            'start': float(start_t),
            'end': float(end_t),
            'feature': pooled.tolist(),
        })

    return results


def _vggish_features_from_audio(y, sr, window, hop):
    """Extract VGGish features, handling large files by chunking."""
    y = pad_to_min_length(y, sr, win_s=window)

    if len(y) < int(window * sr):
        return []

    if len(y) < 2**26:
        return vggish_features(y, sr, window, hop)
    else:
        result = []
        start = 0
        chunk_size = 2**26
        while start < len(y):
            end = min(len(y), start + chunk_size)
            features = vggish_features(y[start:end], sr, window, hop)
            if features:
                offset = start / sr
                features = [
                    {
                        'start': f['start'] + offset,
                        'end': f['end'] + offset,
                        'feature': f['feature'],
                    }
                    for f in features
                ]
                result.extend(features)
            start = end
        return result


def analyze_file(audio_path, window=1.0, hop=0.5, sample_rate=16000, **kwargs):
    """Analyze an audio file, return dict for sidecar storage.

    Matches the common feature extractor interface.
    Vectors are raw (pre-normalization).

    Returns:
        {
            'settings_hash': str,
            'sample_rate': int,
            'window': float,
            'hop': float,
            'dim': int,
            'vectors': list[list[float]],
            'starts': list[float],
            'ends': list[float],
        }
    """
    import librosa
    y, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)

    features = _vggish_features_from_audio(y, sr, window, hop)

    del y
    gc.collect()

    return {
        'settings_hash': _compute_settings_hash(sample_rate, window, hop),
        'sample_rate': sample_rate,
        'window': window,
        'hop': hop,
        'dim': 128,
        'vectors': [f['feature'] for f in features],
        'starts': [f['start'] for f in features],
        'ends': [f['end'] for f in features],
    }


# --- Legacy interface (used by current database.py) ---

def analyze_audio_file(filepath, settings):
    """Legacy interface. Returns list of {start, end, feature} dicts."""
    import librosa
    y, sr = librosa.load(str(filepath), mono=True)

    win_s = float(settings.get('window_size', 1.0))
    hop_s = float(settings.get('hop_size', 0.5))
    feature_type = settings.get('feature_type', 'vggish')

    if feature_type == 'vggish':
        return _vggish_features_from_audio(y, sr, win_s, hop_s)
    elif feature_type == 'mfcc':
        return _mfcc_features(y, sr, win_s, hop_s,
                              int(settings.get('num_mfcc', 13)))
    else:
        raise NotImplementedError(f"Feature type {feature_type} not supported")


def _mfcc_features(y, sr, win_s, hop_s, num_mfcc):
    """Legacy MFCC extraction."""
    import librosa
    n_fft = int(win_s * sr)
    hop_length = int(hop_s * sr)
    results = []
    frames = range(0, len(y) - n_fft + 1, hop_length)
    for start in frames:
        segment = y[start:start + n_fft]
        if len(segment) < n_fft:
            continue
        mfcc = librosa.feature.mfcc(
            y=segment, sr=sr, n_mfcc=num_mfcc,
            n_fft=n_fft, hop_length=n_fft,
        )
        feature = mfcc.flatten().tolist()
        results.append({
            'start': start / sr,
            'end': (start + n_fft) / sr,
            'feature': feature,
        })
    return results
