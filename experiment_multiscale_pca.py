"""Experiment: multi-scale with per-chunk PCA compression.

Compress each 128-dim window vector BEFORE concatenation.
Train PCA once on all base 128-dim vectors, then:
  Scale 1: PCA(128→N) = N-dim per vector
  Scale 2: PCA(128→N) concat PCA(128→N) = 2N-dim per pair
  Scale 4: PCA(128→N) × 4 = 4N-dim per quad

This preserves temporal order (concatenation) while keeping sizes
proportional across scales. The dimensional budget grows linearly
with time scale, but each chunk is compressed identically.
"""

import asyncio
import time
from pathlib import Path

import faiss
import numpy as np
from sklearn.decomposition import PCA

from audiodb.database import AudioDatabase


def train_chunk_pca(db, target_dims):
    """Train PCA on ALL base 128-dim vectors, return fitted models."""
    print(f"Extracting all {db.n_vectors} base vectors for PCA training...")
    t0 = time.time()
    X = np.zeros((db.n_vectors, 128), dtype=np.float32)
    for i in range(db.n_vectors):
        X[i] = db.index.reconstruct(int(i))
    print(f"  Extracted in {time.time()-t0:.1f}s")

    models = {}
    for dim in target_dims:
        print(f"  Training PCA 128 → {dim}...", end=" ", flush=True)
        t0 = time.time()
        pca = PCA(n_components=dim)
        pca.fit(X)
        var = pca.explained_variance_ratio_.sum()
        print(f"{time.time()-t0:.1f}s, {var*100:.1f}% variance retained")
        models[dim] = {'pca': pca, 'variance': var}
    return models


def build_compressed_scale_index(db, n_windows, pca_model, chunk_dim, label):
    """Build index: compress each chunk with PCA, then concatenate."""
    n = db.n_vectors
    total_dim = chunk_dim * n_windows
    pca = pca_model['pca']

    print(f"\n  {label}: {n_windows} windows × {chunk_dim}d = {total_dim}d total")
    t0 = time.time()

    vecs = []
    file_indices = []
    starts = []
    ends = []

    for i in range(n - n_windows + 1):
        fid = db.file_idx[i]
        if not all(db.file_idx[i + j] == fid for j in range(n_windows)):
            continue
        ok = True
        for j in range(n_windows - 1):
            gap = db.start[i + j + 1] - db.start[i + j]
            if gap > 10.0 or gap < 0:
                ok = False
                break
        if not ok:
            continue

        # Compress each chunk independently, then concatenate
        parts = []
        for j in range(n_windows):
            raw = db.index.reconstruct(int(i + j)).reshape(1, -1)
            compressed = pca.transform(raw).astype(np.float32).flatten()
            parts.append(compressed)
        vec = np.concatenate(parts)

        # L2 normalize the concatenated vector
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        vecs.append(vec)
        file_indices.append(int(fid))
        starts.append(float(db.start[i]))
        ends.append(float(db.end[i + n_windows - 1]))

    X = np.stack(vecs).astype(np.float32)
    size_mb = X.shape[0] * X.shape[1] * 4 / 1024 / 1024

    index = faiss.IndexFlatIP(total_dim)
    index.add(X)

    elapsed = time.time() - t0
    print(f"    {X.shape[0]:,} vectors × {total_dim}d = {size_mb:.1f}MB  ({elapsed:.1f}s)")

    return {
        'index': index,
        'dim': total_dim,
        'chunk_dim': chunk_dim,
        'n_windows': n_windows,
        'pca': pca,
        'variance': pca_model['variance'],
        'file_idx': np.array(file_indices, dtype=np.int32),
        'start': np.array(starts, dtype=np.float32),
        'end': np.array(ends, dtype=np.float32),
    }


def build_full_scale_index(db, n_windows, label):
    """Build index with full 128-dim chunks concatenated (no compression)."""
    n = db.n_vectors
    total_dim = 128 * n_windows

    print(f"\n  {label}: {n_windows} windows × 128d = {total_dim}d total")
    t0 = time.time()

    vecs = []
    file_indices = []
    starts = []
    ends = []

    for i in range(n - n_windows + 1):
        fid = db.file_idx[i]
        if not all(db.file_idx[i + j] == fid for j in range(n_windows)):
            continue
        ok = True
        for j in range(n_windows - 1):
            gap = db.start[i + j + 1] - db.start[i + j]
            if gap > 10.0 or gap < 0:
                ok = False
                break
        if not ok:
            continue

        parts = [db.index.reconstruct(int(i + j)) for j in range(n_windows)]
        vec = np.concatenate(parts)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        vecs.append(vec)
        file_indices.append(int(fid))
        starts.append(float(db.start[i]))
        ends.append(float(db.end[i + n_windows - 1]))

    X = np.stack(vecs).astype(np.float32)
    size_mb = X.shape[0] * X.shape[1] * 4 / 1024 / 1024

    index = faiss.IndexFlatIP(total_dim)
    index.add(X)

    elapsed = time.time() - t0
    print(f"    {X.shape[0]:,} vectors × {total_dim}d = {size_mb:.1f}MB  ({elapsed:.1f}s)")

    return {
        'index': index,
        'dim': total_dim,
        'chunk_dim': 128,
        'n_windows': n_windows,
        'file_idx': np.array(file_indices, dtype=np.int32),
        'start': np.array(starts, dtype=np.float32),
        'end': np.array(ends, dtype=np.float32),
    }


def search_index(db, idx_data, query_idx, top_k=6):
    """Search an index, compressing query chunks if needed."""
    n_win = idx_data['n_windows']
    chunk_dim = idx_data['chunk_dim']
    pca = idx_data.get('pca')

    # Build query: compress each chunk, then concatenate
    parts = []
    for j in range(n_win):
        raw = db.index.reconstruct(int(query_idx + j)).reshape(1, -1)
        if pca is not None:
            compressed = pca.transform(raw).astype(np.float32).flatten()
            parts.append(compressed)
        else:
            parts.append(raw.flatten())
    vec = np.concatenate(parts)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    vec = vec.reshape(1, -1)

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

    # --- Step 1: Train PCA on base vectors ---
    chunk_dims = [64, 32]
    pca_models = train_chunk_pca(db, chunk_dims)

    # --- Step 2: Build all indexes ---
    print(f"\n{'='*90}")
    print("BUILDING INDEXES")

    indexes = {}

    # Full quality (no compression) — baseline
    for n_win in [1, 2, 4]:
        span = n_win * 5
        label = f"Scale {n_win} full ({span}s)"
        if n_win == 1:
            # Reuse existing index
            indexes[f's{n_win}_full'] = {
                'index': db.index,
                'dim': 128,
                'chunk_dim': 128,
                'n_windows': 1,
                'file_idx': db.file_idx,
                'start': db.start,
                'end': db.end,
            }
            n_vecs = db.index.ntotal
            size_mb = n_vecs * 128 * 4 / 1024 / 1024
            print(f"\n  {label}: 1 window × 128d = 128d total")
            print(f"    {n_vecs:,} vectors × 128d = {size_mb:.1f}MB  (existing)")
        else:
            indexes[f's{n_win}_full'] = build_full_scale_index(db, n_win, label)

    # Compressed variants
    for chunk_dim in chunk_dims:
        pca_model = pca_models[chunk_dim]
        for n_win in [1, 2, 4]:
            span = n_win * 5
            label = f"Scale {n_win} @{chunk_dim}d ({span}s)"
            indexes[f's{n_win}_c{chunk_dim}'] = build_compressed_scale_index(
                db, n_win, pca_model, chunk_dim, label,
            )

    # --- Step 3: Latency benchmark ---
    print(f"\n{'='*90}")
    print("LATENCY BENCHMARK (200 queries)")

    rng = np.random.default_rng(99)
    candidates = []
    for _ in range(5000):
        i = int(rng.integers(0, db.n_vectors - 4))
        if all(db.file_idx[i+j] == db.file_idx[i] for j in range(4)):
            candidates.append(i)
        if len(candidates) >= 200:
            break

    print(f"\n  {'Config':40s}  {'Vectors':>10s}  {'Dim':>5s}  {'Size':>8s}  "
          f"{'p50':>8s}  {'p95':>8s}  {'Var':>6s}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*5}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}")

    for key in sorted(indexes.keys()):
        idx_data = indexes[key]
        times = []
        for qi in candidates:
            n_win = idx_data['n_windows']
            pca = idx_data.get('pca')
            # Build query
            parts = []
            for j in range(n_win):
                raw = db.index.reconstruct(int(qi + j)).reshape(1, -1)
                if pca is not None:
                    parts.append(pca.transform(raw).astype(np.float32).flatten())
                else:
                    parts.append(raw.flatten())
            vec = np.concatenate(parts).astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vec = vec.reshape(1, -1)
            t0 = time.time()
            idx_data['index'].search(vec, 10)
            times.append(time.time() - t0)

        lat = np.array(times) * 1000
        n_vecs = idx_data['index'].ntotal
        dim = idx_data['dim']
        size_mb = n_vecs * dim * 4 / 1024 / 1024
        var_str = f"{idx_data['variance']*100:.0f}%" if 'variance' in idx_data else "100%"

        print(f"  {key:40s}  {n_vecs:>10,}  {dim:>5}  {size_mb:>7.1f}M  "
              f"{np.median(lat):>7.2f}ms  {np.percentile(lat, 95):>7.2f}ms  {var_str:>6s}")

    # --- Step 4: Quality comparison ---
    print(f"\n{'='*90}")
    print("QUALITY COMPARISON — same query across all configs")

    rng2 = np.random.default_rng(42)
    test_indices = []
    for _ in range(5000):
        i = int(rng2.integers(0, db.n_vectors - 4))
        if all(db.file_idx[i+j] == db.file_idx[i] for j in range(4)):
            test_indices.append(i)
        if len(test_indices) >= 10:
            break

    for qi in test_indices:
        fpath = db.files[db.file_idx[qi]]
        start_t = db.start[qi]
        print(f"\n  Query: {Path(fpath).name} @{start_t:.1f}s")

        for n_win in [1, 2, 4]:
            span = n_win * 5
            print(f"\n    Scale {n_win} ({span}s):")

            for variant in ['full'] + [f'c{d}' for d in chunk_dims]:
                key = f's{n_win}_{variant}'
                idx_data = indexes[key]
                results = search_index(db, idx_data, qi, top_k=3)

                dim = idx_data['dim']
                chunk_d = idx_data['chunk_dim']
                if variant == 'full':
                    dim_label = f"{dim}d full"
                else:
                    var = idx_data.get('variance', 0)
                    dim_label = f"{n_win}×{chunk_d}d={dim}d ({var*100:.0f}%)"

                print(f"      {dim_label:30s}", end="  ")
                if results:
                    top = results[0]
                    print(f"{top['score']:.4f}  {Path(top['file']).name}  "
                          f"@{top['start']:.1f}-{top['end']:.1f}s", end="")
                    if len(results) > 1:
                        r2 = results[1]
                        print(f"  |  {r2['score']:.4f}  {Path(r2['file']).name}", end="")
                else:
                    print("(no results)", end="")
                print()

    # --- Step 5: Size summary ---
    print(f"\n{'='*90}")
    print("TOTAL SIZE BY CONFIGURATION")
    print(f"  {'Configuration':50s}  {'Size':>8s}")
    print(f"  {'-'*50}  {'-'*8}")

    # Single scale
    for key in sorted(indexes.keys()):
        if key.startswith('s1_'):
            idx = indexes[key]
            size = idx['index'].ntotal * idx['dim'] * 4 / 1024 / 1024
            print(f"  {key + ' only':50s}  {size:>7.1f}M")

    # Multi-scale combos
    combos = [
        ("All scales, full quality", ['s1_full', 's2_full', 's4_full']),
        ("All scales, 64d chunks", ['s1_c64', 's2_c64', 's4_c64']),
        ("All scales, 32d chunks", ['s1_c32', 's2_c32', 's4_c32']),
        ("Scale 1 full + 2,4 @64d", ['s1_full', 's2_c64', 's4_c64']),
        ("Scale 1 full + 2,4 @32d", ['s1_full', 's2_c32', 's4_c32']),
    ]
    for label, keys in combos:
        total = sum(indexes[k]['index'].ntotal * indexes[k]['dim'] * 4 / 1024 / 1024 for k in keys)
        print(f"  {label:50s}  {total:>7.1f}M")


if __name__ == '__main__':
    main()
