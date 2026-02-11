"""Experiment: time vs timbre priority spectrum.

All configs use the SAME 128-dim budget, so latency/size are equal.
The question is purely: how do you spend those 128 dimensions?

Scale 2 (10s, 2 windows):
  - concat 2×64d  = 128d  → time-sensitive (preserves order)
  - avg 1×128d    = 128d  → timbre-sensitive (preserves detail)

Scale 4 (20s, 4 windows):
  - concat 4×32d  = 128d  → full temporal order
  - concat 2×64d of avg'd pairs = 128d  → half time resolution
  - avg 1×128d    = 128d  → pure timbre, no temporal info

Baseline: Scale 1 single window = 128d
"""

import asyncio
import time
from pathlib import Path

import faiss
import numpy as np
from sklearn.decomposition import PCA

from audiodb.database import AudioDatabase


def train_pca_models(db):
    """Train PCA on all base 128-dim vectors."""
    print(f"Extracting all {db.n_vectors} base vectors...")
    t0 = time.time()
    X = np.zeros((db.n_vectors, 128), dtype=np.float32)
    for i in range(db.n_vectors):
        X[i] = db.index.reconstruct(int(i))
    print(f"  Extracted in {time.time()-t0:.1f}s")

    models = {}
    for dim in [64, 32]:
        print(f"  PCA 128→{dim}...", end=" ", flush=True)
        t0 = time.time()
        pca = PCA(n_components=dim)
        pca.fit(X)
        var = pca.explained_variance_ratio_.sum()
        print(f"{time.time()-t0:.1f}s, {var*100:.1f}% variance")
        models[dim] = pca
    return models


def get_windows(db, start_idx, n_windows):
    """Get n consecutive raw 128d vectors starting at start_idx."""
    return [db.index.reconstruct(int(start_idx + j)) for j in range(n_windows)]


def valid_span(db, i, n_windows):
    """Check if n_windows starting at i are from same file, consecutive."""
    fid = db.file_idx[i]
    for j in range(1, n_windows):
        if db.file_idx[i + j] != fid:
            return False
    for j in range(n_windows - 1):
        gap = db.start[i + j + 1] - db.start[i + j]
        if gap > 10.0 or gap < 0:
            return False
    return True


# ── Strategy functions ──────────────────────────────────────────────────
# Each takes raw windows (list of 128d vectors) and returns a single vector.
# All outputs must be 128d.

def strategy_concat_pca(windows, pca):
    """Compress each chunk with PCA, then concatenate."""
    parts = [pca.transform(w.reshape(1, -1)).astype(np.float32).flatten()
             for w in windows]
    return np.concatenate(parts)


def strategy_avg(windows):
    """Mean-pool all windows into single 128d vector."""
    return np.mean(windows, axis=0).astype(np.float32)


def strategy_concat_avg_pairs(windows, pca):
    """Average pairs of windows, then compress+concat the averages.
    For 4 windows: avg(w0,w1) and avg(w2,w3) → PCA each → concat.
    """
    n = len(windows)
    pair_size = 2
    averages = []
    for start in range(0, n, pair_size):
        end = min(start + pair_size, n)
        avg = np.mean(windows[start:end], axis=0).astype(np.float32)
        averages.append(avg)
    # Now compress each average and concatenate
    parts = [pca.transform(a.reshape(1, -1)).astype(np.float32).flatten()
             for a in averages]
    return np.concatenate(parts)


# ── Index builders ──────────────────────────────────────────────────────

def build_index(db, n_windows, vec_fn, label):
    """Generic index builder. vec_fn(windows) → 128d vector."""
    n = db.n_vectors
    t0 = time.time()

    vecs = []
    file_indices = []
    starts = []
    ends = []

    for i in range(n - n_windows + 1):
        if not valid_span(db, i, n_windows):
            continue
        windows = get_windows(db, i, n_windows)
        vec = vec_fn(windows)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vecs.append(vec)
        file_indices.append(int(db.file_idx[i]))
        starts.append(float(db.start[i]))
        ends.append(float(db.end[i + n_windows - 1]))

    X = np.stack(vecs).astype(np.float32)
    dim = X.shape[1]
    size_mb = X.shape[0] * dim * 4 / 1024 / 1024

    index = faiss.IndexFlatIP(dim)
    index.add(X)

    elapsed = time.time() - t0
    print(f"  {label:45s}  {X.shape[0]:>8,} × {dim:>3}d  {size_mb:>6.1f}MB  {elapsed:.1f}s")

    return {
        'index': index,
        'dim': dim,
        'n_windows': n_windows,
        'vec_fn': vec_fn,
        'file_idx': np.array(file_indices, dtype=np.int32),
        'start': np.array(starts, dtype=np.float32),
        'end': np.array(ends, dtype=np.float32),
        'label': label,
    }


def search(db, idx_data, query_idx, top_k=6):
    """Search an index."""
    n_win = idx_data['n_windows']
    windows = get_windows(db, query_idx, n_win)
    vec = idx_data['vec_fn'](windows)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    vec = vec.reshape(1, -1).astype(np.float32)

    search_k = top_k * 100
    scores, indices = idx_data['index'].search(
        vec, min(search_k, idx_data['index'].ntotal),
    )

    query_file = db.files[db.file_idx[query_idx]]
    results = []
    seen = set()
    for i, score in zip(indices[0], scores[0]):
        if i < 0:
            continue
        fpath = db.files[idx_data['file_idx'][i]]
        if fpath == query_file:
            continue
        if fpath in seen:
            continue
        seen.add(fpath)
        results.append({
            'score': float(score),
            'file': fpath,
            'start': float(idx_data['start'][i]),
            'end': float(idx_data['end'][i]),
        })
        if len(results) >= top_k:
            break
    return results


def main():
    db = AudioDatabase('data', config_path='config.toml')
    asyncio.run(db.load())
    print(f"Loaded: {db.n_vectors} vectors, {db.n_files} files\n")

    pca_models = train_pca_models(db)
    pca64 = pca_models[64]
    pca32 = pca_models[32]

    # ── Build all indexes ───────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("BUILDING INDEXES (all 128-dim)")
    print(f"  {'Label':45s}  {'Vectors':>10s}  {'Dim':>4s}  {'Size':>7s}  {'Time':>5s}")

    indexes = {}

    # Scale 1 — baseline (existing)
    indexes['s1_base'] = {
        'index': db.index,
        'dim': 128,
        'n_windows': 1,
        'vec_fn': lambda ws: ws[0].copy(),
        'file_idx': db.file_idx,
        'start': db.start,
        'end': db.end,
        'label': 'Scale 1: baseline (128d)',
    }
    n = db.index.ntotal
    print(f"  {'Scale 1: baseline (128d)':45s}  {n:>8,} × 128d  {n*128*4/1024/1024:>6.1f}MB  (existing)")

    # Scale 2 — time vs timbre
    indexes['s2_time'] = build_index(
        db, 2,
        lambda ws: strategy_concat_pca(ws, pca64),
        'Scale 2: CONCAT 2×64d (time)',
    )
    indexes['s2_timbre'] = build_index(
        db, 2,
        lambda ws: strategy_avg(ws),
        'Scale 2: AVG 1×128d (timbre)',
    )

    # Scale 4 — full spectrum
    indexes['s4_time'] = build_index(
        db, 4,
        lambda ws: strategy_concat_pca(ws, pca32),
        'Scale 4: CONCAT 4×32d (full time)',
    )
    indexes['s4_hybrid'] = build_index(
        db, 4,
        lambda ws: strategy_concat_avg_pairs(ws, pca64),
        'Scale 4: CONCAT 2×64d avg pairs (hybrid)',
    )
    indexes['s4_timbre'] = build_index(
        db, 4,
        lambda ws: strategy_avg(ws),
        'Scale 4: AVG 1×128d (pure timbre)',
    )

    # ── Latency benchmark ───────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("LATENCY BENCHMARK (200 queries, all 128d)")

    rng = np.random.default_rng(99)
    candidates = []
    for _ in range(5000):
        i = int(rng.integers(0, db.n_vectors - 4))
        if valid_span(db, i, 4):
            candidates.append(i)
        if len(candidates) >= 200:
            break

    print(f"\n  {'Config':45s}  {'p50':>8s}  {'p95':>8s}  {'mean':>8s}")
    print(f"  {'-'*45}  {'-'*8}  {'-'*8}  {'-'*8}")

    for key in ['s1_base', 's2_time', 's2_timbre', 's4_time', 's4_hybrid', 's4_timbre']:
        idx_data = indexes[key]
        times = []
        for qi in candidates:
            # Build query vector
            n_win = idx_data['n_windows']
            windows = get_windows(db, qi, n_win)
            vec = idx_data['vec_fn'](windows)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vec = vec.reshape(1, -1).astype(np.float32)
            # Time the search only
            t0 = time.time()
            idx_data['index'].search(vec, 10)
            times.append(time.time() - t0)

        lat = np.array(times) * 1000
        print(f"  {idx_data['label']:45s}  "
              f"{np.median(lat):>7.2f}ms  {np.percentile(lat, 95):>7.2f}ms  {lat.mean():>7.2f}ms")

    # ── Quality comparison ──────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("QUALITY COMPARISON — time vs timbre")
    print("  For each query, compare strategies at each scale.\n")

    rng2 = np.random.default_rng(42)
    test_indices = []
    for _ in range(5000):
        i = int(rng2.integers(0, db.n_vectors - 4))
        if valid_span(db, i, 4):
            test_indices.append(i)
        if len(test_indices) >= 12:
            break

    for qi in test_indices:
        fpath = db.files[db.file_idx[qi]]
        start_t = db.start[qi]
        end_t = db.end[qi + 3]
        print(f"  Query: {Path(fpath).name} @{start_t:.1f}-{end_t:.1f}s")

        for scale_keys in [
            ['s1_base'],
            ['s2_time', 's2_timbre'],
            ['s4_time', 's4_hybrid', 's4_timbre'],
        ]:
            for key in scale_keys:
                idx_data = indexes[key]
                results = search(db, idx_data, qi, top_k=3)
                label = idx_data['label']

                # Show abbreviated label
                short = label.split(': ', 1)[1] if ': ' in label else label
                print(f"    {short:38s}", end="  ")
                if results:
                    top = results[0]
                    print(f"{top['score']:.4f}  {Path(top['file']).name:40s}  "
                          f"@{top['start']:.0f}-{top['end']:.0f}s", end="")
                    if len(results) > 1:
                        r2 = results[1]
                        print(f"  | {r2['score']:.4f} {Path(r2['file']).name}", end="")
                else:
                    print("(no results)", end="")
                print()

            # Compare overlap between time and timbre strategies
            if len(scale_keys) >= 2:
                time_results = search(db, indexes[scale_keys[0]], qi, top_k=5)
                timbre_results = search(db, indexes[scale_keys[-1]], qi, top_k=5)
                time_files = {r['file'] for r in time_results}
                timbre_files = {r['file'] for r in timbre_results}
                overlap = time_files & timbre_files
                only_time = time_files - timbre_files
                only_timbre = timbre_files - time_files
                if only_time or only_timbre:
                    print(f"    {'':38s}  overlap={len(overlap)}  "
                          f"time-only={len(only_time)}  timbre-only={len(only_timbre)}")

        print()

    # ── Divergence summary ──────────────────────────────────────────────
    print(f"{'='*90}")
    print("DIVERGENCE ANALYSIS — how often do time vs timbre disagree?")

    rng3 = np.random.default_rng(123)
    div_indices = []
    for _ in range(10000):
        i = int(rng3.integers(0, db.n_vectors - 4))
        if valid_span(db, i, 4):
            div_indices.append(i)
        if len(div_indices) >= 100:
            break

    for scale, time_key, timbre_key in [
        ('Scale 2', 's2_time', 's2_timbre'),
        ('Scale 4', 's4_time', 's4_timbre'),
    ]:
        same_top1 = 0
        overlap_counts = []
        score_diffs = []

        for qi in div_indices:
            time_r = search(db, indexes[time_key], qi, top_k=5)
            timbre_r = search(db, indexes[timbre_key], qi, top_k=5)

            if time_r and timbre_r:
                if time_r[0]['file'] == timbre_r[0]['file']:
                    same_top1 += 1
                score_diffs.append(abs(time_r[0]['score'] - timbre_r[0]['score']))

            time_files = {r['file'] for r in time_r}
            timbre_files = {r['file'] for r in timbre_r}
            overlap_counts.append(len(time_files & timbre_files))

        n = len(div_indices)
        avg_overlap = np.mean(overlap_counts)
        avg_diff = np.mean(score_diffs) if score_diffs else 0
        print(f"\n  {scale} (100 random queries, top-5):")
        print(f"    Same #1 result:  {same_top1}/{n} ({same_top1/n*100:.0f}%)")
        print(f"    Avg overlap:     {avg_overlap:.1f}/5 files in common")
        print(f"    Avg score diff:  {avg_diff:.4f} (top-1 score gap)")


if __name__ == '__main__':
    main()
