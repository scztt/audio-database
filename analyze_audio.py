import typer
import numpy as np
import hashlib
import os
from typing import Optional, List, Dict, Any
import json
import msgpack
import toml
from tqdm import tqdm
from pathlib import Path
import gc
import time as time_module
import soundfile as sf

AUDIO_EXTS = {'.wav', '.aiff', '.aif', '.flac', '.mp3'}
SIDECAR_EXTS = ('.msgpack', '.json')  # preference order
DATA_DIR = Path('data')

app = typer.Typer()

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


# --- Utility functions ---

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
            if fn.startswith('.'):
                continue
            ext = Path(fn).suffix.lower()
            if ext in AUDIO_EXTS:
                audio_files.append(Path(dirpath) / fn)
    return audio_files


def ensure_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    return y


def sidecar_path(audio_path: Path) -> Path:
    """Return the preferred (msgpack) sidecar path for writing."""
    return audio_path.with_suffix(audio_path.suffix + '.msgpack')


def find_sidecar(audio_path: Path) -> Optional[Path]:
    """Find existing sidecar in preference order (msgpack > json). Returns None if missing."""
    for ext in SIDECAR_EXTS:
        p = audio_path.with_suffix(audio_path.suffix + ext)
        if p.exists():
            return p
    return None


def read_sidecar(path: Path) -> Dict[str, Any]:
    """Read a sidecar file (msgpack or json) based on extension."""
    if path.suffix == '.msgpack':
        with open(path, 'rb') as f:
            return msgpack.unpack(f, raw=False)
    else:
        with open(path, 'r') as f:
            return json.load(f)


def write_sidecar(path: Path, data: Dict[str, Any]):
    """Write a sidecar file (msgpack or json) based on extension."""
    if path.suffix == '.msgpack':
        with open(path, 'wb') as f:
            msgpack.pack(data, f, use_bin_type=True)
    else:
        with open(path, 'w') as f:
            json.dump(data, f)


def should_analyze(audio_path: Path, settings_hash: str) -> bool:
    sidecar = find_sidecar(audio_path)
    if sidecar is None:
        return True
    try:
        data = read_sidecar(sidecar)
        prev_mtime = data.get('file_modtime', None)
        prev_settings = data.get('settings_hash', None)
        cur_mtime = compute_file_modtime(audio_path)
        if prev_mtime != cur_mtime or prev_settings != settings_hash:
            return True
        if 'features' not in data or not data['features']:
            return True
        return False
    except Exception:
        return True


def all_sidecars(root: str) -> List[Path]:
    """Find all audio sidecar files (msgpack or json) under root. Prefers msgpack."""
    seen_audio = {}  # audio_stem -> sidecar path (best so far)
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fn_lower = fn.lower()
            for sc_ext in SIDECAR_EXTS:
                for audio_ext in AUDIO_EXTS:
                    suffix = audio_ext + sc_ext
                    if fn_lower.endswith(suffix):
                        full = Path(dirpath) / fn
                        audio_stem = str(full)[:-len(sc_ext)]
                        if audio_stem not in seen_audio or sc_ext == '.msgpack':
                            seen_audio[audio_stem] = full
                        break
    return list(seen_audio.values())


def feature_for_time(features, time):
    """Return the feature vector for the window containing `time`, or nearest."""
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


def pad_to_min_length(y, sr, win_s=0.96):
    min_len = int(sr * win_s)
    if len(y) < min_len:
        y = np.pad(y, (0, min_len - len(y)), mode='constant')
    return y


# --- Feature extraction ---

def vggish_features(y, sr, win_s, hop_s):
    """Extract VGGish embeddings: mean-pooled per window, L2-normalized."""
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

    # Mean-pool VGGish frames per analysis window, then L2-normalize
    results = []
    feat_idx = 0
    for i, (start_t, end_t) in enumerate(times):
        n_frames = splits[i]
        window_feats = feats[feat_idx:feat_idx + n_frames]
        feat_idx += n_frames

        pooled = window_feats.mean(axis=0)
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm

        results.append({
            'start': float(start_t),
            'end': float(end_t),
            'feature': pooled.tolist(),
        })

    return results


def mfcc_features(y, sr, win_s, hop_s, num_mfcc):
    import librosa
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
            'feature': feature,
        })
    return results


def analyze_audio_file_part(y, sr, settings):
    y = pad_to_min_length(y, sr, win_s=settings.get('window_size', 0.96))
    win_s = float(settings['window_size'])
    hop_s = float(settings['hop_size'])
    feature_type = settings.get('feature_type', 'mfcc')
    num_mfcc = int(settings.get('num_mfcc', 13))
    min_samples = int(win_s * sr)

    if len(y) < min_samples:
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


def analyze_audio_file(filepath, settings):
    import librosa
    y, sr = librosa.load(str(filepath), mono=True)

    if len(y) < 2**26:
        return analyze_audio_file_part(y, sr, settings)
    else:
        result = []
        start = 0
        chunk_size = 2**26
        while start < len(y):
            end = min(len(y), start + chunk_size)
            features = analyze_audio_file_part(y[start:end], sr, settings)
            if features:
                offset = start / sr
                features = [
                    {'start': f['start'] + offset, 'end': f['end'] + offset, 'feature': f['feature']}
                    for f in features
                ]
                result.extend(features)
            start = end
        return result


# --- FAISS helpers ---

def load_faiss_index(index_dir='data'):
    """Load FAISS index + metadata. Returns (index, meta_dict) or (None, None)."""
    import faiss

    idx_path = Path(index_dir)
    faiss_path = idx_path / 'audio.faiss'
    if not faiss_path.exists():
        return None, None

    index = faiss.read_index(str(faiss_path))
    meta = np.load(str(idx_path / 'audio_meta.npz'))
    with open(str(idx_path / 'audio_files.json'), 'r') as f:
        files = json.load(f)

    return index, {
        'files': files,
        'file_idx': meta['file_idx'],
        'start': meta['start'],
        'end': meta['end'],
    }


# --- CLI commands ---

@app.command()
def analyze(
    folder: str = typer.Argument(..., help="Root folder for audio analysis"),
    config: str = typer.Option("config.toml", help="Path to config file"),
    re_analyze: bool = typer.Option(False, help="Re-analyze all files"),
):
    """Analyze audio files and write sidecar JSONs with VGGish embeddings."""
    settings = load_config(config)
    settings_hash = compute_settings_hash(settings)
    audio_files = find_audio_files(folder)
    done = 0
    with tqdm(audio_files, desc="Analyzing files") as progress:
        for fpath in progress:
            progress.desc = os.path.basename(fpath).ljust(60, " ")
            if not should_analyze(fpath, settings_hash) and not re_analyze:
                continue
            sidecar = sidecar_path(fpath)
            try:
                features = analyze_audio_file(fpath, settings)
                info = {
                    'file_modtime': compute_file_modtime(fpath),
                    'settings_hash': settings_hash,
                    'features': features,
                    'audio_file': str(fpath),
                }
                write_sidecar(sidecar, info)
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
    typer.echo(f"Analysis complete. {done} files (re)analyzed.")


@app.command()
def cluster(
    folder: str = typer.Argument(..., help="Root folder"),
    n_clusters: int = typer.Option(10, help="Number of clusters"),
    out_json: str = typer.Option("clusters.json", help="Cluster summary output file"),
):
    """Cluster all segments from all sidecar files."""
    from sklearn.cluster import KMeans

    sidecars = all_sidecars(folder)
    all_features = []
    index = []
    for sc in sidecars:
        data = read_sidecar(sc)
        for feat in data['features']:
            fvec = np.asarray(feat['feature']).flatten()
            all_features.append(fvec)
            index.append({
                'file': data['audio_file'],
                'start': feat['start'],
                'end': feat['end'],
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


@app.command()
def build_index(
    folder: str = typer.Argument(..., help="Root folder with sidecar JSONs"),
    output_dir: str = typer.Option("data", help="Directory to save FAISS index"),
):
    """Build FAISS index from all sidecar JSON files."""
    import faiss

    t0 = time_module.time()
    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    sidecars_list = all_sidecars(folder)
    typer.echo(f"Found {len(sidecars_list)} sidecar files")

    all_vecs = []
    file_indices = []
    starts = []
    ends = []
    unique_files = []
    file_to_idx = {}

    for sc in tqdm(sidecars_list, desc="Loading sidecars"):
        try:
            data = read_sidecar(sc)
        except Exception:
            continue

        if 'features' not in data or not data['features']:
            continue
        if not isinstance(data['features'][0], dict):
            continue

        audio_file = data.get('audio_file', str(sc))
        if audio_file not in file_to_idx:
            file_to_idx[audio_file] = len(unique_files)
            unique_files.append(audio_file)
        fidx = file_to_idx[audio_file]

        for feat in data['features']:
            vec = np.asarray(feat['feature'], dtype=np.float32).flatten()
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            all_vecs.append(vec)
            file_indices.append(fidx)
            starts.append(feat['start'])
            ends.append(feat['end'])

    if not all_vecs:
        typer.echo("No vectors found!")
        return

    X = np.stack(all_vecs).astype(np.float32)
    dim = X.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(X)

    faiss.write_index(index, str(out / 'audio.faiss'))
    np.savez(
        str(out / 'audio_meta.npz'),
        file_idx=np.array(file_indices, dtype=np.int32),
        start=np.array(starts, dtype=np.float32),
        end=np.array(ends, dtype=np.float32),
    )
    with open(str(out / 'audio_files.json'), 'w') as f:
        json.dump(unique_files, f)

    elapsed = time_module.time() - t0
    index_mb = os.path.getsize(str(out / 'audio.faiss')) / 1024 / 1024
    typer.echo(f"Index built: {X.shape[0]} vectors, {dim} dims, {len(unique_files)} files")
    typer.echo(f"Index size: {index_mb:.1f} MB")
    typer.echo(f"Build time: {elapsed:.1f}s")


@app.command()
def find_similar(
    folder: str = typer.Argument(..., help="Root folder"),
    query_file: str = typer.Argument(..., help="Audio file to query"),
    start: float = typer.Option(0.0, help="Time in query file (s)"),
    duration: float = typer.Option(5.0, help="Duration for saved audio segments"),
    config: str = typer.Option("config.toml", help="Config file"),
    top_k: int = typer.Option(5, help="Number of similar segments"),
    skip_same: bool = typer.Option(True, help="Skip same-file matches"),
    save_audio_matches: Optional[str] = typer.Option(None, help="Save matched audio here"),
    index_dir: str = typer.Option("data", help="FAISS index directory"),
):
    """Find top-K similar audio segments using FAISS index (or brute-force fallback)."""
    settings = load_config(config)
    sr = settings.get('sample_rate', 16000)

    # Load query vector from sidecar
    sidecar_query = find_sidecar(Path(query_file))
    if sidecar_query is None:
        typer.echo(f"No sidecar found for {query_file}. Run analyze first.")
        raise typer.Exit(1)
    query_json = read_sidecar(sidecar_query)

    query_vec = feature_for_time(query_json['features'], start)
    if query_vec is None:
        typer.echo("No feature found near requested time.")
        raise typer.Exit(1)

    # L2 normalize query
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm
    query_vec = query_vec.reshape(1, -1).astype(np.float32)

    # Try FAISS index
    idx_path = Path(index_dir)
    faiss_path = idx_path / 'audio.faiss'

    if faiss_path.exists():
        import faiss

        t0 = time_module.time()
        index = faiss.read_index(str(faiss_path))
        meta = np.load(str(idx_path / 'audio_meta.npz'))
        with open(str(idx_path / 'audio_files.json'), 'r') as f:
            files_list = json.load(f)
        load_time = time_module.time() - t0

        search_k = top_k * 3 if skip_same else top_k
        t0 = time_module.time()
        scores, indices = index.search(query_vec, min(search_k, index.ntotal))
        search_time = time_module.time() - t0

        typer.echo(f"Index: {index.ntotal} vectors, loaded in {load_time:.3f}s, searched in {search_time * 1000:.1f}ms")

        results = []
        query_audio = query_json.get('audio_file', '')
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            fpath = files_list[meta['file_idx'][idx]]
            if skip_same and fpath == query_audio:
                continue
            results.append({
                'file': fpath,
                'start': float(meta['start'][idx]),
                'end': float(meta['end'][idx]),
                'score': float(score),
            })
            if len(results) >= top_k:
                break
    else:
        typer.echo("No FAISS index found, falling back to brute-force search...")
        t0 = time_module.time()
        sidecars_list = all_sidecars(folder)
        all_features = []
        meta_list = []
        for sc in tqdm(sidecars_list, desc="Loading features"):
            data = read_sidecar(sc)
            if skip_same and data.get('audio_file') == query_json.get('audio_file'):
                continue
            if not data.get('features') or not isinstance(data['features'][0], dict):
                continue
            for feat in data['features']:
                vec = np.asarray(feat['feature'], dtype=np.float32).flatten()
                n = np.linalg.norm(vec)
                if n > 0:
                    vec = vec / n
                all_features.append(vec)
                meta_list.append({
                    'file': data['audio_file'],
                    'start': feat['start'],
                    'end': feat['end'],
                })

        if not all_features:
            typer.echo("No features found.")
            return

        X = np.stack(all_features).astype(np.float32)
        dot_scores = X @ query_vec.flatten()
        top_indices = np.argsort(dot_scores)[::-1][:top_k]

        search_time = time_module.time() - t0
        typer.echo(f"Brute-force: {len(X)} vectors in {search_time:.1f}s")

        results = []
        for idx in top_indices:
            results.append({**meta_list[idx], 'score': float(dot_scores[idx])})

    # Save query audio segment
    if save_audio_matches:
        import librosa
        os.makedirs(save_audio_matches, exist_ok=True)
        y_query, _ = librosa.load(query_file, sr=sr, mono=True)
        mid = int(start * sr)
        half = int(duration * sr / 2)
        seg_start = max(0, mid - half)
        seg_end = min(len(y_query), mid + half)
        query_out = os.path.join(save_audio_matches, f"query_{Path(query_file).stem}_{start:.2f}.wav")
        sf.write(query_out, y_query[seg_start:seg_end], sr)
        typer.echo(f"Saved query: {query_out}")

    typer.echo(f"\nTop {len(results)} similar segments:")
    for rank, r in enumerate(results):
        typer.echo(f"  {rank + 1}. [{r['start']:.1f}-{r['end']:.1f}s] score={r['score']:.4f}  {r['file']}")

        if save_audio_matches:
            import librosa
            try:
                y, _ = librosa.load(r['file'], sr=sr, mono=True)
                s = max(0, int(r['start'] * sr))
                e = min(len(y), int(r['end'] * sr))
                filebase = f"match_{rank + 1:02d}_{Path(r['file']).stem}_{r['start']:.1f}.wav"
                match_out = os.path.join(save_audio_matches, filebase)
                sf.write(match_out, y[s:e], sr)
            except Exception as exc:
                typer.echo(f"    (could not save audio: {exc})")


@app.command()
def benchmark(
    index_dir: str = typer.Option("data", help="FAISS index directory"),
    n_queries: int = typer.Option(100, help="Number of random queries"),
):
    """Benchmark FAISS query speed and measure self-retrieval accuracy."""
    import faiss

    idx_path = Path(index_dir)
    faiss_path = idx_path / 'audio.faiss'
    if not faiss_path.exists():
        typer.echo("No FAISS index found. Run build-index first.")
        raise typer.Exit(1)

    # Load
    t0 = time_module.time()
    index = faiss.read_index(str(faiss_path))
    meta = np.load(str(idx_path / 'audio_meta.npz'))
    with open(str(idx_path / 'audio_files.json'), 'r') as f:
        files_list = json.load(f)
    load_time = time_module.time() - t0

    n_total = index.ntotal
    dim = 128
    typer.echo(f"Index: {n_total} vectors, {dim} dims, {len(files_list)} files")
    typer.echo(f"Load time: {load_time:.3f}s")

    np.random.seed(42)
    query_indices = np.random.randint(0, n_total, size=n_queries)

    query_vecs = np.zeros((n_queries, dim), dtype=np.float32)
    for i, qi in enumerate(query_indices):
        query_vecs[i] = index.reconstruct(int(qi))

    # Single-query latency
    latencies = []
    for i in range(n_queries):
        qv = query_vecs[i:i + 1]
        t0 = time_module.time()
        index.search(qv, 10)
        latencies.append((time_module.time() - t0) * 1000)

    latencies.sort()
    typer.echo(f"\nQuery latency ({n_queries} queries, top-10):")
    typer.echo(f"  p50:  {latencies[n_queries // 2]:.2f} ms")
    typer.echo(f"  p95:  {latencies[int(n_queries * 0.95)]:.2f} ms")
    typer.echo(f"  p99:  {latencies[int(n_queries * 0.99)]:.2f} ms")
    typer.echo(f"  mean: {np.mean(latencies):.2f} ms")

    # Batch query
    t0 = time_module.time()
    scores, result_indices = index.search(query_vecs, 10)
    batch_ms = (time_module.time() - t0) * 1000
    typer.echo(f"  batch ({n_queries} queries): {batch_ms:.1f} ms ({batch_ms / n_queries:.2f} ms/query)")

    # Self-retrieval accuracy
    self_found = 0
    same_file_top5 = 0
    for i in range(n_queries):
        qi = int(query_indices[i])
        if result_indices[i][0] == qi:
            self_found += 1
        qi_file = meta['file_idx'][qi]
        for j in range(min(5, len(result_indices[i]))):
            ridx = result_indices[i][j]
            if ridx >= 0 and meta['file_idx'][ridx] == qi_file and ridx != qi:
                same_file_top5 += 1
                break

    typer.echo(f"\nAccuracy:")
    typer.echo(f"  Self-retrieval (top-1): {self_found}/{n_queries} ({100 * self_found / n_queries:.1f}%)")
    typer.echo(f"  Same-file in top-5: {same_file_top5}/{n_queries} ({100 * same_file_top5 / n_queries:.1f}%)")

    top1_scores = scores[:, 0]
    typer.echo(f"\nScore distribution (top-1, cosine similarity):")
    typer.echo(f"  min:  {top1_scores.min():.4f}")
    typer.echo(f"  mean: {top1_scores.mean():.4f}")
    typer.echo(f"  max:  {top1_scores.max():.4f}")


if __name__ == "__main__":
    app()
