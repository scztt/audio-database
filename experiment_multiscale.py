"""Experiment: multi-scale concatenated search.

Three scales, all built from the existing 5s windows:
  Scale 1: 1 window  = 5s,  128-dim  (current)
  Scale 2: 2 windows = 10s, 256-dim  (concat [w_i, w_i+1])
  Scale 4: 4 windows = 20s, 512-dim  (concat [w_i, w_i+1, w_i+2, w_i+3])

Sliding hop = 1 window at each scale (like windowing the windows).
"""

import asyncio
import json
import time
from pathlib import Path

import faiss
import numpy as np

from audiodb.database import AudioDatabase


def build_scale_index(db, n_windows, label):
    """Build a concatenated index from n_windows adjacent windows."""
    n = db.n_vectors
    dim = 128 * n_windows
    print(f"\nBuilding scale-{n_windows} index ({dim}-dim, {n_windows * 5}s spans)...")

    vecs = []
    file_indices = []
    starts = []
    ends = []

    for i in range(n - n_windows + 1):
        # All windows must be from the same file
        fid = db.file_idx[i]
        if not all(db.file_idx[i + j] == fid for j in range(n_windows)):
            continue
        # Check consecutive in time (gap should be ~2.5s hop)
        ok = True
        for j in range(n_windows - 1):
            gap = db.start[i + j + 1] - db.start[i + j]
            if gap > 10.0 or gap < 0:
                ok = False
                break
        if not ok:
            continue

        # Concatenate n_windows vectors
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

    t0 = time.time()
    index = faiss.IndexFlatIP(dim)
    index.add(X)
    build_t = time.time() - t0

    print(f"  {X.shape[0]} vectors x {dim}-dim = {size_mb:.1f} MB, built in {build_t:.2f}s")

    return {
        'index': index,
        'n_windows': n_windows,
        'dim': dim,
        'file_idx': np.array(file_indices, dtype=np.int32),
        'start': np.array(starts, dtype=np.float32),
        'end': np.array(ends, dtype=np.float32),
        'size_mb': size_mb,
    }


def search_scale(db, scale, query_start_idx, top_k=8):
    """Search a scale index given the starting window index."""
    n_win = scale['n_windows']
    # Check we have enough consecutive windows
    for j in range(n_win):
        idx = query_start_idx + j
        if idx >= db.n_vectors:
            return []
        if db.file_idx[idx] != db.file_idx[query_start_idx]:
            return []

    parts = [db.index.reconstruct(int(query_start_idx + j)) for j in range(n_win)]
    query = np.concatenate(parts).astype(np.float32)
    norm = np.linalg.norm(query)
    if norm > 0:
        query = query / norm
    query = query.reshape(1, -1)

    search_k = top_k * 100
    scores, indices = scale['index'].search(
        query, min(search_k, scale['index'].ntotal),
    )

    query_file = db.files[db.file_idx[query_start_idx]]
    results = []
    seen = set()
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        fpath = db.files[scale['file_idx'][idx]]
        if fpath == query_file:
            continue
        if fpath in seen:
            continue
        seen.add(fpath)
        results.append({
            'rank': len(results),
            'score': float(score),
            'file': fpath,
            'start': float(scale['start'][idx]),
            'end': float(scale['end'][idx]),
        })
        if len(results) >= top_k:
            break
    return results


def compare_all_scales(db, scales, query_idx, top_k=6):
    """Run search at all scales for the same query position."""
    fpath = db.files[db.file_idx[query_idx]]
    start = db.start[query_idx]

    print(f"\n{'='*90}")
    print(f"Query: {Path(fpath).name} @{start:.1f}s")
    print(f"  {fpath}")

    for s in scales:
        n = s['n_windows']
        span_s = n * 5
        end_t = db.end[min(query_idx + n - 1, db.n_vectors - 1)]
        results = search_scale(db, s, query_idx, top_k)

        label = f"SCALE {n} ({s['dim']}-dim, {start:.1f}-{end_t:.1f}s = {span_s}s)"
        print(f"\n  {label}:")
        if results:
            for r in results:
                print(f"    {r['rank']:2d}  score={r['score']:.4f}  "
                      f"{Path(r['file']).name}  @{r['start']:.1f}-{r['end']:.1f}s")
        else:
            print("    (not enough consecutive windows)")


def benchmark_scales(db, scales, n_bench=200):
    """Benchmark search latency at each scale."""
    print(f"\n{'='*90}")
    print("LATENCY BENCHMARK")

    rng = np.random.default_rng(99)
    max_win = max(s['n_windows'] for s in scales)

    # Find indices where we have enough consecutive windows
    candidates = []
    for _ in range(n_bench * 20):
        idx = int(rng.integers(0, db.n_vectors - max_win))
        fid = db.file_idx[idx]
        if all(db.file_idx[idx + j] == fid for j in range(max_win)):
            candidates.append(idx)
        if len(candidates) >= n_bench:
            break

    for s in scales:
        n = s['n_windows']
        times = []
        for idx in candidates:
            parts = [db.index.reconstruct(int(idx + j)) for j in range(n)]
            query = np.concatenate(parts).astype(np.float32)
            norm = np.linalg.norm(query)
            if norm > 0:
                query = query / norm
            query = query.reshape(1, -1)
            t0 = time.time()
            s['index'].search(query, 10)
            times.append(time.time() - t0)

        lat = np.array(times) * 1000
        print(f"\n  Scale {n} ({s['dim']}-dim, {s['index'].ntotal} vecs, {s['size_mb']:.0f} MB):")
        print(f"    p50={np.median(lat):.2f}ms  p95={np.percentile(lat, 95):.2f}ms  "
              f"mean={lat.mean():.2f}ms")


def main():
    db = AudioDatabase('data', config_path='config.toml')
    asyncio.run(db.load())
    print(f"Loaded: {db.n_vectors} vectors, {db.n_files} files")

    # Build all scales
    # Scale 1 = the existing index
    scale1 = {
        'index': db.index,
        'n_windows': 1,
        'dim': 128,
        'file_idx': db.file_idx,
        'start': db.start,
        'end': db.end,
        'size_mb': db.n_vectors * 128 * 4 / 1024 / 1024,
    }
    scale2 = build_scale_index(db, 2, "2-window")
    scale4 = build_scale_index(db, 4, "4-window")

    scales = [scale1, scale2, scale4]

    # Benchmark
    benchmark_scales(db, scales)

    # Random comparisons
    rng = np.random.default_rng(42)
    n_tests = 12
    candidates = []
    for _ in range(n_tests * 20):
        idx = int(rng.integers(0, db.n_vectors - 4))
        fid = db.file_idx[idx]
        if all(db.file_idx[idx + j] == fid for j in range(4)):
            candidates.append(idx)
        if len(candidates) >= n_tests:
            break

    for idx in candidates:
        compare_all_scales(db, scales, idx, top_k=5)

    # Summary
    print(f"\n{'='*90}")
    print("SUMMARY")
    total_mb = sum(s['size_mb'] for s in scales)
    for s in scales:
        n = s['n_windows']
        print(f"  Scale {n}: {s['index'].ntotal:>8,} vectors x {s['dim']}-dim "
              f"= {s['size_mb']:>6.1f} MB  ({n*5}s windows)")
    print(f"  {'Total':>8}: {total_mb:.1f} MB")


if __name__ == '__main__':
    main()
