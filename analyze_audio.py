import typer
import librosa
import numpy as np
import hashlib
import os
from typing import Optional
import json
import toml
from tqdm import tqdm
from typing import List, Dict, Any
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import warnings
import gc

import tracemalloc

tracemalloc.start()


# For VGGish
import torch
from torchvggish import vggish, vggish_input, vggish_params

AUDIO_EXTS = {'.wav', '.aiff', '.aif', '.flac'}
app = typer.Typer()

def pad_to_min_length(y, sr, win_s=0.96):
    min_len = int(sr * win_s)
    if len(y) < min_len:
        pad_width = min_len - len(y)
        y = np.pad(y, (0, pad_width), mode='constant')
    return y

def load_config(config_path: str) -> Dict[str, Any]:
    return toml.load(config_path)

def compute_settings_hash(settings: Dict[str, Any]) -> str:
    relevant = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(relevant).hexdigest()

def compute_file_modtime(filepath: Path) -> float:
    return os.path.getmtime(filepath)

def find_audio_files(root: str) -> List[Path]:
    audio_files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = Path(fn).suffix.lower()
            if ext in AUDIO_EXTS:
                audio_files.append(Path(dirpath) / fn)
    return audio_files

def ensure_mono(y: np.ndarray) -> np.ndarray:
    # y can be (N,) or (channels, N)
    if y.ndim == 2:
        y = np.mean(y, axis=0)
    return y

def get_torch_device():
    # Use Metal (MPS) if available (Mac), else CPU
    if torch.backends.mps.is_available():
        return torch.device('mps')
    else: 
        return torch.device('cpu')


def move_postproc_to_device(model, device):
    if hasattr(model, 'pproc'):
        for name in ['_pca_matrix', '_pca_means']:
            arr = getattr(model.pproc, name, None)
            if arr is not None:
                if isinstance(arr, np.ndarray):
                    arr = torch.from_numpy(arr)
                arr = arr.to(device)
                setattr(model.pproc, name, arr)

model = vggish()
model.eval()
device = get_torch_device()
model.to(device)
move_postproc_to_device(model, device)


def vggish_features(
    y, sr, win_s, hop_s, 
    return_window_times=True
):
    """
    y: mono audio (numpy array)
    sr: sample rate (int)
    win_s: window size in seconds (float)
    hop_s: hop size in seconds (float)
    model: torch VGGish model (should be already .eval() and .to(device))
    device: torch device ("cpu" or "mps")
    return_window_times: if True, includes 'start' and 'end' for each feature
    
    Returns: list of dicts with 'start', 'end', 'feature'
    """
    global model
    global device
    win_samples = int(win_s * sr)
    hop_samples = int(hop_s * sr)
    
    # Pad audio so there's at least one window
    if len(y) < win_samples:
        y = np.pad(y, (0, win_samples - len(y)), mode='constant')
    
    frames = range(0, len(y) - win_samples + 1, hop_samples)
    if not list(frames):
        frames = [0]  # always at least one window

    # Batch all windows
    segments = []
    times = []
    for start in frames:
        segment = y[start:start+win_samples]
        if len(segment) < win_samples:
            segment = np.pad(segment, (0, win_samples - len(segment)), mode='constant')
        segments.append(segment)
        times.append((start / sr, (start + win_samples) / sr))

    # Preprocess all segments for VGGish in one batch
    # vggish_input.waveform_to_examples expects mono audio and sr=16000
    # If sr != 16000, resample first!
    if sr != 16000:
        import librosa
        segments = [librosa.resample(seg, orig_sr=sr, target_sr=16000) for seg in segments]
        sr = 16000

    # Stack into a 2D array: (batch_size, samples)
    batch = np.stack(segments)  # shape: (N, win_samples)
    
    examples = []
    splits = []
    for seg in batch:
        ex = vggish_input.waveform_to_examples(seg, sr)
        if torch.is_tensor(ex):
            ex = ex.detach().cpu().numpy()

        # --- Robust shape fix: force ex into (n_frames, 1, 96, 64) ---
        if ex.ndim == 2 and ex.shape == (96, 64):
            ex = ex[np.newaxis, np.newaxis, :, :]  # (1, 1, 96, 64)
        elif ex.ndim == 3 and ex.shape[1:] == (96, 64):
            ex = ex[:, np.newaxis, :, :]           # (n_frames, 1, 96, 64)
        elif ex.ndim == 4 and ex.shape[1:] == (1, 96, 64):
            pass  # already good
        elif ex.shape[0] == 0:
            ex = np.zeros((1, 1, 96, 64), dtype=np.float32)
        else:
            print(f"[ERROR] Unexpected ex shape: {ex.shape} (ndim={ex.ndim})")
            ex = np.zeros((1, 1, 96, 64), dtype=np.float32)
        assert ex.ndim == 4 and ex.shape[1:] == (1, 96, 64), f"Bad ex shape: {ex.shape}"
        examples.append(ex)
        splits.append(ex.shape[0])

    examples_batch = np.concatenate(examples, axis=0)  # shape: (sum(splits), 1, 96, 64)

    # Model inference in one go
    with torch.no_grad():
        input_tensor = torch.from_numpy(examples_batch).to(device)
        feats = model(input_tensor).detach().cpu().numpy()  # (sum(splits), 128)

    if feats.ndim == 1:
        feats = feats[None, :]   # reshape (128,) → (1, 128)

    # Now map feats back to window start/end times:
    results = []
    feat_idx = 0
    for i, (start, end) in enumerate(times):
        n_frames = splits[i]
        for j in range(n_frames):
            entry = {
                'start': float(start),  # Optionally, adjust to true frame time if needed
                'end': float(end),
                'feature': feats[feat_idx].tolist(),
            }
            results.append(entry)
            feat_idx += 1

    return results

def mfcc_features(y: np.ndarray, sr: int, win_s: float, hop_s: float, num_mfcc: int) -> List[Dict[str, Any]]:
    n_fft = int(win_s * sr)
    hop_length = int(hop_s * sr)
    results = []
    frames = range(0, len(y) - n_fft + 1, hop_length)
    for start in frames:
        segment = y[start:start + n_fft]
        if len(segment) < n_fft:
            continue
        mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=num_mfcc, n_fft=n_fft, hop_length=n_fft)
        feature = mfcc.flatten().tolist()
        results.append({
            'start': start / sr,
            'end': (start + n_fft) / sr,
            'feature': feature
        })
    return results


def analyze_audio_file_part(y, sr, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    # y = ensure_mono(y)
    y = pad_to_min_length(y, sr, win_s=settings.get('window_size', 0.96))
    win_s = float(settings['window_size'])
    hop_s = float(settings['hop_size'])
    feature_type = settings.get('feature_type', 'mfcc')
    num_mfcc = int(settings.get('num_mfcc', 13))
    # Sanity check: file long enough?
    min_samples = int(win_s * sr)

    if len(y) < min_samples:
        warnings.warn(f"File {filepath} is too short for window size; skipping.")
        return []
    if feature_type == "vggish":
        features = vggish_features(y, sr, win_s, hop_s)
    elif feature_type == "mfcc":
        features = mfcc_features(y, sr, win_s, hop_s, num_mfcc)
    else:
        raise NotImplementedError(f"Feature type {feature_type} not supported")
    
    del y
    gc.collect()

    return features

def analyze_audio_file(filepath: Path, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Loads audio and extracts features using selected method.
    y, sr = librosa.load(str(filepath), mono=True)
    
    if len(y) < 2**26:
        return analyze_audio_file_part(y, sr, settings)
    else:
        result = []
        start = 0
        end = 2**26
        while end < len(y):
            features = analyze_audio_file_part(y[start:end], sr, settings)
            if features:
                features = [{'start': f['start'] + start / sr, 'end': f['end'] + start / sr, 'feature': f['feature']} for f in features]
                result.extend(features)
            start = end
            end = min(len(y), end + 2**26)
        return features

def sidecar_path(audio_path: Path) -> Path:
    return audio_path.with_suffix(audio_path.suffix + '.json')

def should_analyze(audio_path: Path, sidecar: Path, settings_hash: str) -> bool:
    if not sidecar.exists():
        return True
    try:
        with open(sidecar, 'r') as f:
            data = json.load(f)
        prev_mtime = data.get('file_modtime', None)
        prev_settings = data.get('settings_hash', None)
        cur_mtime = compute_file_modtime(audio_path)
        if prev_mtime != cur_mtime or prev_settings != settings_hash:
            return True
        # Also: if feature list is missing or empty, re-analyze
        if 'features' not in data or not data['features']:
            return True
        return False
    except Exception:
        return True

@app.command()
def analyze(
    folder: str = typer.Argument(..., help="Root folder for audio analysis"),
    config: str = typer.Option("config.toml", help="Path to config file"),
    re_analyze: bool = typer.Option(False, help="Re-analyze all files"),
):
    settings = load_config(config)
    settings_hash = compute_settings_hash(settings)
    audio_files = find_audio_files(folder)
    done = 0
    with tqdm(audio_files, desc="Analyzing files") as progress:
        for fpath in progress:
            progress.desc = os.path.basename(fpath).ljust(60, " ")

            sidecar = sidecar_path(fpath)
            if not should_analyze(fpath, sidecar, settings_hash) and not re_analyze:
                continue
            try:
                features = analyze_audio_file(fpath, settings)
                info = {
                    'file_modtime': compute_file_modtime(fpath),
                    'settings_hash': settings_hash,
                    'features': features,
                    'audio_file': str(fpath)
                }
                with open(sidecar, 'w') as outf:
                    json.dump(info, outf, indent=2)

                if not features:
                    typer.echo(f"Warning: {fpath} produced no features.")
                
                done += 1

                del features                
            except Exception as e:
                import traceback
                typer.echo(f"Error analyzing {fpath}: {e}")
                traceback.print_exc()
                continue   

            gc.collect()

            # typer.echo(f"Analysis complete. {done} files (re)analyzed.")

def all_sidecars(root: str) -> List[Path]:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if any(fn.endswith(ext + ".json") for ext in AUDIO_EXTS):
                out.append(Path(dirpath) / fn)
    return out

@app.command()
def cluster(
    folder: str = typer.Argument(..., help="Root folder"),
    n_clusters: int = typer.Option(10, help="Number of clusters"),
    out_json: str = typer.Option("clusters.json", help="Cluster summary output file")
):
    """Clusters all segments from all files."""
    sidecars = all_sidecars(folder)
    all_features = []
    index = []
    for sidecar in sidecars:
        with open(sidecar, 'r') as f:
            data = json.load(f)
        for feat in data['features']:
            fvec = np.asarray(feat['feature']).flatten()
            print(fvec)
            all_features.append(fvec)
            index.append({
                'file': data['audio_file'],
                'start': feat['start'],
                'end': feat['end']
            })

    if not all_features:
        typer.echo("No features found for clustering.")
        return
    
    X = np.array(all_features)
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    labels = kmeans.fit_predict(X)
    clusters = {}
    for label, meta in zip(labels, index):
        clusters.setdefault(int(label), []).append(meta)
    with open(out_json, 'w') as f:
        json.dump(clusters, f, indent=2)
    typer.echo(f"Clustering complete. Clusters written to {out_json}.")

import soundfile as sf  # Add at the top

def ensure_mono(y):
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    return y

def load_config(config_path):
    # Dummy config loader; replace with your implementation
    import toml
    return toml.load(config_path)

def all_sidecars(folder):
    """Find all *.json sidecar files recursively in folder."""
    return list(Path(folder).rglob("*.json"))

def feature_for_time(features, time):
    """
    features: list of dicts with 'start', 'end', 'feature'
    time: float, seconds
    Returns the feature vector (flattened) for the window containing 'time',
    or the nearest window if none contains it.
    """
    best_feat = None
    best_dist = float('inf')
    for f in features:
        f_center = (f['start'] + f['end']) / 2
        if f['start'] <= time < f['end']:
            return np.asarray(f['feature']).flatten()
        dist = abs(f_center - time)
        if dist < best_dist:
            best_feat = np.asarray(f['feature']).flatten()
            best_dist = dist
    return best_feat

@app.command()
def find_similar(
    folder: str = typer.Argument(..., help="Root folder"),
    query_file: str = typer.Argument(..., help="Audio file to query"),
    start: float = typer.Option(0.0, help="Time in query file (s) to use for similarity"),
    duration: float = typer.Option(5.0, help="Audio segment duration to extract for outputs"),
    config: str = typer.Option("config.toml", help="Config file"),
    top_k: int = typer.Option(5, help="Number of similar segments to find"),
    skip_same: bool = typer.Option(True, help="Skip segments from the same file as the query"),
    save_audio_matches: Optional[str] = typer.Option(None, help="If set, extracts and saves audio segments here"),
):
    """
    Finds top-K most similar segments to a single feature at the given time in the query file.
    Optionally extracts and saves audio for the query and matches.
    """
    settings = load_config(config)
    sr = settings.get('sample_rate', 16000)  # Use your default sample rate

    # --- 1. Load query features from sidecar ---
    sidecar_query = Path(query_file).with_suffix(Path(query_file).suffix + ".json")
    if not sidecar_query.exists():
        typer.echo(f"Query sidecar {sidecar_query} not found. Run analyze first.")
        raise typer.Exit(1)
    with open(sidecar_query, "r") as f:
        query_json = json.load(f)

    query_vec = feature_for_time(query_json['features'], start)
    if query_vec is None:
        typer.echo("Could not find any feature near the requested start time.")
        raise typer.Exit(1)

    # --- 2. Gather all features from dataset ---
    sidecars = all_sidecars(folder)
    all_features = []
    index = []
    for sidecar in sidecars:
        with open(sidecar, 'r') as f:
            data = json.load(f)
        same_file = data['audio_file'] == query_json['audio_file']
        
        if same_file and skip_same:
            continue
        
        if (len(data['features']) == 0 or not isinstance(data['features'][0], dict)):
            print(f"Skipping {sidecar}: not a valid JSON file.")
            continue
        
        for feat in data['features']:
            fvec = np.asarray(feat['feature']).flatten()
            all_features.append(fvec)
            index.append({
                'file': data['audio_file'],
                'start': feat['start'],
                'end': feat['end']
            })
    if not all_features:
        typer.echo("No features found for similarity search.")
        return
    X = np.stack(all_features)

    # --- 3. Find nearest neighbors ---
    nbrs = NearestNeighbors(n_neighbors=min(top_k, len(X)), algorithm='auto').fit(X)
    distances, indices = nbrs.kneighbors([query_vec])

    # --- 4. Optionally extract and save audio segments ---
    if save_audio_matches:
        os.makedirs(save_audio_matches, exist_ok=True)
        # Save query segment
        y_query, sr_file = librosa.load(query_file, sr=sr, mono=False)
        y_query = ensure_mono(y_query)
        mid = int(start * sr)
        half = int(duration * sr / 2)
        seg_start = max(0, mid - half)
        seg_end = min(len(y_query), mid + half)
        segment = y_query[seg_start:seg_end]
        query_out = os.path.join(
            save_audio_matches, f"query_{Path(query_file).stem}_{start:.2f}_{duration:.2f}.wav"
        )
        sf.write(query_out, segment, sr)
        typer.echo(f"Saved query segment: {query_out}")

    typer.echo("Most similar segments:")
    for idx, dist in zip(indices[0], distances[0]):
        meta = index[idx]
        fpath = meta['file']
        t0 = meta['start']
        t1 = meta['end']
        typer.echo(f"{fpath} [{t0:.2f}-{t1:.2f}]  distance={dist:.3f}")

        if save_audio_matches:
            # Load matching audio file, extract the segment for the match window
            y, sr_match = librosa.load(fpath, sr=sr, mono=False)
            y = ensure_mono(y)
            s = int(t0 * sr)
            e = int(t1 * sr)
            s = max(0, s)
            e = min(len(y), e)
            match_segment = y[s:e]
            filebase = f"match_{Path(fpath).stem}_{t0:.2f}_{t1:.2f}.wav"
            match_out = os.path.join(save_audio_matches, filebase)
            sf.write(match_out, match_segment, sr)
            typer.echo(f"Saved match segment: {match_out}")

if __name__ == "__main__":
    app()
