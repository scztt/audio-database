"""Experiment: temporal pair search.

Concatenate adjacent 128-dim window vectors into 256-dim pairs,
capturing "this sound followed by that sound" as a single unit.
Compare results with the standard single-window search.
"""

import asyncio
import json
import time

import faiss
import numpy as np

from audiodb.database import AudioDatabase


def build_temporal_index(db: AudioDatabase):
    """Build a 256-dim FAISS index from adjacent window pairs."""
    n = db.n_vectors
    print(f"Building temporal pairs from {n} vectors...")

    pair_vecs = []
    pair_file_idx = []
    pair_start = []
    pair_end = []
    # Map from pair index back to the (i, i+1) source indices
    pair_source = []

    for i in range(n - 1):
        # Only pair adjacent windows from the same file
        if db.file_idx[i] != db.file_idx[i + 1]:
            continue
        # Verify they're actually consecutive in time
        # (end of window i should be close to start of window i+1)
        gap = db.start[i + 1] - db.start[i]
        if gap > 10.0 or gap < 0:
            continue

        vec_a = db.index.reconstruct(int(i))
        vec_b = db.index.reconstruct(int(i + 1))
        pair = np.concatenate([vec_a, vec_b])
        # L2-normalize the 256-dim pair
        norm = np.linalg.norm(pair)
        if norm > 0:
            pair = pair / norm
        pair_vecs.append(pair)
        pair_file_idx.append(int(db.file_idx[i]))
        pair_start.append(float(db.start[i]))
        pair_end.append(float(db.end[i + 1]))
        pair_source.append((i, i + 1))

    X = np.stack(pair_vecs).astype(np.float32)
    print(f"  {len(pair_vecs)} pairs ({X.shape[1]}-dim), "
          f"{X.shape[0] * X.shape[1] * 4 / 1024 / 1024:.1f} MB")

    t0 = time.time()
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    print(f"  FAISS index built in {time.time() - t0:.2f}s")

    return {
        'index': index,
        'file_idx': np.array(pair_file_idx, dtype=np.int32),
        'start': np.array(pair_start, dtype=np.float32),
        'end': np.array(pair_end, dtype=np.float32),
        'source': pair_source,
    }


def search_temporal(db, temporal, query_idx, top_k=8):
    """Search the temporal index using pair starting at query_idx."""
    # Build the 256-dim query from adjacent vectors
    if db.file_idx[query_idx] != db.file_idx[query_idx + 1]:
        print(f"  (index {query_idx} is at a file boundary, can't pair)")
        return []

    vec_a = db.index.reconstruct(int(query_idx))
    vec_b = db.index.reconstruct(int(query_idx + 1))
    query = np.concatenate([vec_a, vec_b]).astype(np.float32)
    norm = np.linalg.norm(query)
    if norm > 0:
        query = query / norm
    query = query.reshape(1, -1)

    # Search
    search_k = top_k * 100
    scores, indices = temporal['index'].search(
        query, min(search_k, temporal['index'].ntotal),
    )

    query_file = db.files[db.file_idx[query_idx]]
    results = []
    seen_files = set()
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        fpath = db.files[temporal['file_idx'][idx]]
        if fpath == query_file:
            continue
        if fpath in seen_files:
            continue
        seen_files.add(fpath)
        results.append({
            'rank': len(results),
            'score': float(score),
            'file': fpath,
            'start': float(temporal['start'][idx]),
            'end': float(temporal['end'][idx]),
        })
        if len(results) >= top_k:
            break
    return results


def compare_query(db, temporal, query_idx, top_k=8):
    """Run both single-window and temporal search, print side by side."""
    fpath = db.files[db.file_idx[query_idx]]
    start = db.start[query_idx]
    end = db.end[query_idx]

    from pathlib import Path
    print(f"\n{'='*80}")
    print(f"Query: {Path(fpath).name} @{start:.1f}-{end:.1f}s")
    print(f"  {fpath}")

    # Single-window search
    vec = db.index.reconstruct(int(query_idx))
    single_results = asyncio.run(_search_single(db, vec, fpath, top_k))

    # Temporal pair search
    temporal_results = search_temporal(db, temporal, query_idx, top_k)

    print(f"\n  SINGLE WINDOW (128-dim, {start:.1f}-{end:.1f}s):")
    for r in single_results:
        print(f"    {r['rank']:2d}  score={r['score']:.4f}  "
              f"{Path(r['file']).name}  @{r['start']:.1f}-{r['end']:.1f}s")

    end2 = db.end[query_idx + 1] if query_idx + 1 < db.n_vectors else end
    print(f"\n  TEMPORAL PAIR (256-dim, {start:.1f}-{end2:.1f}s):")
    if temporal_results:
        for r in temporal_results:
            print(f"    {r['rank']:2d}  score={r['score']:.4f}  "
                  f"{Path(r['file']).name}  @{r['start']:.1f}-{r['end']:.1f}s")
    else:
        print("    (no results — file boundary)")

    # Show overlap
    single_files = {r['file'] for r in single_results}
    temporal_files = {r['file'] for r in temporal_results}
    overlap = single_files & temporal_files
    only_single = single_files - temporal_files
    only_temporal = temporal_files - single_files
    print(f"\n  Overlap: {len(overlap)} files in common, "
          f"{len(only_single)} single-only, {len(only_temporal)} temporal-only")


async def _search_single(db, vec, skip_file, top_k):
    return await db.search(vec, top_k, skip_file=skip_file, unique_files=True)


def main():
    db = AudioDatabase('data', config_path='config.toml')
    asyncio.run(db.load())
    print(f"Loaded: {db.n_vectors} vectors, {db.n_files} files")

    temporal = build_temporal_index(db)

    # --- Latency benchmark ---
    print(f"\nLatency benchmark (256-dim temporal vs 128-dim single)...")
    n_bench = 200
    rng = np.random.default_rng(99)
    bench_indices = []
    for _ in range(n_bench * 10):
        idx = int(rng.integers(0, db.n_vectors - 1))
        if db.file_idx[idx] == db.file_idx[idx + 1]:
            bench_indices.append(idx)
        if len(bench_indices) >= n_bench:
            break

    # Single-window latency
    single_times = []
    for idx in bench_indices:
        vec = db.index.reconstruct(int(idx)).reshape(1, -1)
        t0 = time.time()
        db.index.search(vec, 10)
        single_times.append(time.time() - t0)

    # Temporal pair latency
    temporal_times = []
    for idx in bench_indices:
        vec_a = db.index.reconstruct(int(idx))
        vec_b = db.index.reconstruct(int(idx + 1))
        query = np.concatenate([vec_a, vec_b]).astype(np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
        query = query.reshape(1, -1)
        t0 = time.time()
        temporal['index'].search(query, 10)
        temporal_times.append(time.time() - t0)

    s = np.array(single_times) * 1000
    t = np.array(temporal_times) * 1000
    print(f"\n  Single (128-dim, {db.n_vectors} vecs):")
    print(f"    p50={np.median(s):.2f}ms  p95={np.percentile(s, 95):.2f}ms  "
          f"mean={s.mean():.2f}ms")
    print(f"  Temporal (256-dim, {temporal['index'].ntotal} pairs):")
    print(f"    p50={np.median(t):.2f}ms  p95={np.percentile(t, 95):.2f}ms  "
          f"mean={t.mean():.2f}ms")
    print(f"  Ratio: {t.mean() / s.mean():.2f}x")

    # --- Run random comparisons ---
    rng2 = np.random.default_rng(42)
    n_tests = 15
    candidates = []
    for _ in range(n_tests * 10):
        idx = int(rng2.integers(0, db.n_vectors - 1))
        if db.file_idx[idx] == db.file_idx[idx + 1]:
            candidates.append(idx)
        if len(candidates) >= n_tests:
            break

    for idx in candidates:
        compare_query(db, temporal, idx, top_k=6)

    # Summary stats
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"  Single-window index: {db.n_vectors} vectors x 128-dim")
    print(f"  Temporal-pair index: {temporal['index'].ntotal} pairs x 256-dim")
    print(f"  Pair coverage: {temporal['index'].ntotal / db.n_vectors * 100:.1f}% "
          f"of windows have a temporal pair")


if __name__ == '__main__':
    main()
