# AudioDB: Experiment Results & Architecture Plan

## Part 1: Experiment Summary

### Models Evaluated

| Model | Dim | What it captures | Verdict |
|-------|-----|------------------|---------|
| **VGGish** | 128d | AudioSet-trained timbral features | **Keep**. Best coherence. Finds "uncannily similar" sounds. |
| **Mel spectrogram** | 128d | Raw log-mel frequency shape | **Keep**. Finds unexpected structural connections. More diverse. |
| **PANNs CNN14** | 2048d | AudioSet-trained, higher capacity | **Drop**. ReLU cone problem — all vectors in positive octant, struggled with interpolation. |
| **openSMILE** | 6373d | Hand-crafted acoustic features | **Drop**. Wildly position-dependent similarity (-0.23 to 0.98 for same pair). Unreliable. |
| **EnCodec** | 128d | Neural codec latents (pre-RVQ) | **Defer**. Interesting but not clearly better than VGGish for search. |
| **CLAP** | 512d | Audio-text alignment | **Defer**. Good for semantic queries, not tested for interpolation. |

### Interpolation Techniques Explored

**1. Top-1 deterministic** (`experiment_improvements.py`)
At each step t, query = lerp(A, B, t), return top-1 match. Produces repetitive, predictable paths.

**2. Error-diffusion dithering** (`experiment_topk_dither.py`)
Floyd-Steinberg-style: error accumulates when the match doesn't exactly equal the ideal, and the next query compensates. Breaks out of repetitive loops.

**3. Adaptive-pool dithered** (`experiment_topk_dither.py`)
Score margin calibrated by A-B distance. Pool = all matches within N steps' score drop. Uniform random from pool + dither. Controls diversity vs quality tradeoff.

**4. Slerp + score-weighted pool** (`experiment_random_interp.py`)
- **Slerp** (spherical linear interpolation) instead of lerp — stays on unit sphere, correct for cosine similarity
- **Score-weighted softmax sampling** (~20:1 bias best-to-worst) instead of uniform random
- **Adaptive-K calibration** at midpoint: find margin that gives exactly K candidates

**5. Concatenation fusion** (`experiment_combined_interp.py`, `experiment_combined_pca_interp.py`)
Concat [mel_128d, vggish_128d] -> 256d, L2-normalize. AND-constraint problem: demands simultaneous agreement from both models in a sparse combined space. PCA compression (128d, 64d) didn't help. **Failed approach.**

**6. Score fusion** (`experiment_score_fusion_interp.py`) **<-- Best approach**
Search VGGish and Mel independently, normalize scores within each pool to [0,1], union with weighted fusion, softmax pick. OR behavior: either model can pull in candidates. Dual error accumulators (one per model space). Configurable weight parameter for model balance.

### Key Findings

**Diversity (unique files per 19-step interpolation path):**

| Method | Avg Unique Files |
|--------|-----------------|
| VGGish alone (K=75) | 10.2 |
| Mel alone (K=75) | 9.5 |
| Concat 256d | 8.1 |
| Concat PCA 128d | 8.1 |
| Concat PCA 64d | 8.8 |
| **Score fusion (w=0.5)** | **13.9** |

Score fusion: +36% diversity over best single model, while maintaining path coherence.

**Why concatenation failed:** VGGish avg similarity ~0.5, Mel avg similarity ~-0.1. Anti-correlated distributions. Concatenation creates an AND constraint — must satisfy both models simultaneously in a sparse 256d space. Pool collapses.

**Why score fusion works:** OR constraint. Either model can nominate candidates. Models almost never agree on the same candidates (in-both rate <3%), so the union genuinely expands the search surface. Score normalization per pool puts both models on equal footing despite different similarity distributions.

**Subjective listening findings:**
- VGGish: smooth, coherent paths. Finds "uncannily similar" recordings.
- Mel: unexpected connections, occasionally too different.
- Score fusion: best of both — VGGish coherence with Mel surprises. Trial 5 (previously "all sucked") went from 6 to 14 unique files.
- Combined concat: inconsistent — brilliant when models happen to agree, terrible otherwise.

### Interpolation Algorithm (final version)

```
Input: source_A (file, time), source_B (file, time), N steps, K pool size, weight w
For each model m in [vggish, mel]:
    vec_A_m = lookup(source_A, model=m)
    vec_B_m = lookup(source_B, model=m)
    margins_m = calibrate at t=0.25, 0.5, 0.75 (search top-500, find score at position K)

error_vgg = zeros(128)
error_mel = zeros(128)

For t in [0, 1/N, 2/N, ..., 1]:
    ideal_vgg = slerp(vgg_A, vgg_B, t)
    ideal_mel = slerp(mel_A, mel_B, t)

    query_vgg = ideal_vgg + error_vgg
    query_mel = ideal_mel + error_mel

    margin_vgg = lerp(margins_vgg, t)
    margin_mel = lerp(margins_mel, t)

    vgg_pool = search(vgg_index, query_vgg, top=500) filtered by margin_vgg
    mel_pool = search(mel_index, query_mel, top=500) filtered by margin_mel

    normalize each pool to [0, 1]
    fused_pool = union:
        both:     score = w * norm_vgg + (1-w) * norm_mel
        vgg only: score = w * norm_vgg
        mel only: score = (1-w) * norm_mel

    pick = softmax_weighted_sample(fused_pool, temperature=range/3)

    error_vgg = ideal_vgg - picked_vgg_vec
    error_mel = ideal_mel - picked_mel_vec

    yield pick
```

---

## Part 2: Architecture Plan

### Overview

AudioDB is a similarity search tool for large sound archives. It analyzes audio files into embedding vectors using multiple models, builds searchable indexes at various time scales, and supports single-point search, fused multi-model search, and interpolation between sounds.

### Analysis Layer

#### Base analysis: per-file msgpack sidecars

Each audio file gets a `.audiodb.msgpack` sidecar containing ALL analysis results. Analysis is incremental — only re-run if the file is newer than the sidecar, or if analysis settings changed.

```
/sounds/
  foo.wav
  foo.wav.audiodb.msgpack    <-- sidecar
  bar/
    baz.flac
    baz.flac.audiodb.msgpack
```

Sidecar contents:
```python
{
    "version": 2,
    "file": "foo.wav",
    "file_mtime": 1707000000,
    "analyses": {
        "vggish": {
            "settings_hash": "a1b2c3",      # hash of {model, sr, window, hop}
            "sample_rate": 16000,
            "window": 1.0,                   # seconds
            "hop": 0.5,                      # seconds
            "dim": 128,
            "vectors": [[...], [...]],       # list of float32 arrays, one per window
            "starts": [0.0, 0.5, 1.0, ...],  # seconds
            "ends": [1.0, 1.5, 2.0, ...],
        },
        "mel": {
            "settings_hash": "d4e5f6",
            "sample_rate": 16000,
            "window": 1.0,
            "hop": 0.5,
            "dim": 128,
            "vectors": [[...], [...]],
            "starts": [0.0, 0.5, 1.0, ...],
            "ends": [1.0, 1.5, 2.0, ...],
        }
    }
}
```

**All models use the same base resolution: window=1.0s, hop=0.5s.** This gives ~2 vectors per second of audio. Larger time scales are built from these base vectors at database build time (see below).

**Sidecars store raw (pre-normalization) vectors.** Normalization happens at DB build time. This lets us change normalization strategy without re-analyzing. The global mean for Mel mean-centering is computed at build time from all loaded sidecars.

**VGGish internally produces 0.96s frames** (96 mel frames × 10ms), but we feed it 1.0s windows. The 40ms difference is negligible. What matters is that all models share the same **time alignment**: 1.0s windows on 0.5s boundaries (0.0s, 0.5s, 1.0s, ...). This ensures cross-model vector alignment for fusion.

#### Analysis models

**VGGish (128d)**
- Input: 16kHz mono
- Window: 1.0s, hop 0.5s
- Output: raw 128d float32 per window (postprocess=False)
- Normalization at DB time: L2-normalize

**Mel spectrogram (128d)**
- Input: 16kHz mono
- Window: 1.0s, hop 0.5s (n_fft=1024, mel_hop=256, n_mels=128)
- Output: mean of log-mel frames within window -> 128d float32
- Normalization at DB time: mean-center across corpus, then L2-normalize

**Future: psychoacoustic feature model.** Spectral centroid, spectral flatness, ZCR, RMS, spectral bandwidth — all computable from the same STFT, ~6-10d, near-zero compute cost. Would complement VGGish (learned) and Mel (raw spectral shape) with perceptual descriptors. Note that openSMILE (6373d hand-crafted features) was tested and performed terribly — wildly position-dependent similarity. A small, curated set of psychoacoustic features may do better, but this is deferred until the core system works.

### Database Layer

Databases are built from sidecar data, not from audio files. Building a database means: read all sidecars in a folder, construct vectors at the desired time scale, normalize, build FAISS index.

#### Multi-scale construction

From the base vectors (1.0s window, 0.5s hop), build indexes at multiple time scales by averaging/concatenating base vectors:

| DB Time Scale | Base chunks per span | Behavior |
|---------------|---------------------|----------|
| 1s | 2 chunks | Finest grain, captures transients |
| 2s | 4 chunks | Short phrases |
| 6s | 12 chunks | Longer context, phrase/texture level |

Time always advances in 0.5s steps regardless of scale — all scales share the same base hop, so we always have half-second accuracy.

For each time scale, two **temporal modes**:

| Mode | Description | Vector dim | What it captures |
|------|-------------|-----------|------------------|
| `average` | Mean all chunks in span | 128d | Pure timbre (time-invariant) |
| `concat_2` | Split span in 2 halves, average each, concat | 256d | Coarse temporal shape |

This gives **6 indexes per model** (3 scales × 2 modes), **12 total** for VGGish + Mel.

**PCA compression** is applied automatically to `concat_2` indexes at build time. PCA is trained once per (model, time_scale) on all 128d base vectors, then applied to each half before concatenation. The projection matrix is stored alongside the index. Our experiments showed PCA retains 94-99% variance.

#### Database caching

Each database is cached as a FAISS index + metadata file in `.audiodb/` at the sounds root:

```
/sounds/.audiodb/
  vggish_1s_average.faiss
  vggish_1s_average.meta.json    # file list, starts, ends, normalization params
  vggish_1s_concat2.faiss
  vggish_2s_average.faiss
  vggish_2s_concat2.faiss
  vggish_6s_average.faiss
  vggish_6s_concat2.faiss
  mel_1s_average.faiss
  mel_1s_concat2.faiss
  mel_2s_average.faiss
  mel_2s_concat2.faiss
  mel_6s_average.faiss
  mel_6s_concat2.faiss
  ...
```

Rebuild triggers:
- Any sidecar is newer than the index
- Analysis settings changed (settings_hash mismatch)
- New files added to the folder

**Always full rebuild.** FAISS IndexFlatIP doesn't support removal, so any change requires rebuilding. At 280K vectors, `index.add(all_vectors)` takes <1s — the bottleneck is reading sidecars, not building the index. Incremental add isn't worth the complexity.

### Search Layer

#### Single-point search

```python
results = db.search(
    query_file="path/to/sound.wav",
    query_time=5.0,           # start time in seconds
    model="vggish",           # or "mel"
    time_scale="2s",          # which DB to search
    mode="average",           # average or concat_2
    similarity=0.8,           # minimum cosine similarity
    max_results=20,
    exclude_file=True,        # exclude query's own file from results
)
```

Returns list of `{file, start, end, score}`.

If the query file is not in the database, analyze it on the fly (extract the relevant window, compute features, normalize, search).

#### Fused search

```python
results = db.search_fused(
    query_file="path/to/sound.wav",
    query_time=5.0,
    models=["vggish", "mel"],
    weights=[0.7, 0.3],      # VGGish 70%, Mel 30%
    time_scale="2s",
    mode="average",
    pool_k=75,                # adaptive-K pool size per model
    max_results=20,
)
```

Fusion algorithm:
1. Search each model's index independently (top-500)
2. Form adaptive-K pool per model (margin calibrated from the query point)
3. Normalize scores within each pool to [0, 1]
4. Union pools with weighted fusion:
   - In both pools: `score = w1 * norm1 + w2 * norm2`
   - In one pool: `score = wi * normi`
5. Return top results by fused score

**Constraint:** Fusion requires all models to use the same time scale and mode. Cross-scale fusion (e.g. VGGish at 2s + Mel at 6s) is an interesting future direction — it would let you dial between temporal and timbral matching across scales — but is out of scope for now.

**Both K-based and threshold-based search are supported:**
- **K-based** (`max_results=20`): return top K results — good for exploration
- **Threshold-based** (`min_similarity=0.8`): return everything above threshold — good for strict matching
- **Both** (`max_results=20, min_similarity=0.8`): top K, but only if above threshold

For fused search, margin calibration uses the query point directly (not a slerp midpoint). Search top-500 per model, form K-sized pool per model, normalize and fuse.

#### Interpolation

```python
path = db.interpolate(
    source_a=("file_a.wav", 5.0),
    source_b=("file_b.wav", 10.0),
    n_steps=20,
    models=["vggish", "mel"],
    weights=[0.5, 0.5],
    pool_k=75,
    time_scale="2s",
    mode="average",
)
# Returns list of {file, start, end, fused_score, step, t}
```

Uses the full algorithm from Part 1: slerp + dual error-diffusion + score-weighted softmax pool.

**Interpolation returns metadata only** — list of `{file, start, end, score, step, t}`. Audio snippet extraction is a separate utility. This keeps the core fast and lets callers decide what to do (SuperCollider plays them live, CLI can export WAVs).

**Performance:** Margin calibration ~18ms (3 points × 2 models × ~3ms), each step search ~2ms, full 20-step path <50ms total. Fast enough for interactive use — no pre-computation needed. For longer paths (100+ steps for maximum diversity), pre-rendering is fine since the full path still completes in <250ms.

### Frontend Layer

Thin frontends with zero business logic (existing pattern):

- **CLI** (`audiodb/cli.py`): typer commands for analyze, build, search, interpolate
- **OSC** (`audiodb/osc_api.py`): SuperCollider interface, parse args -> call backend -> reply
- **SuperCollider** (`AudioDB.sc`): SC class that sends OSC, receives results

SuperCollider class needs updating for multi-model architecture. Reference API shape (to be refined):
```
AudioDB.search(file, time)                     // default: fused, 2s, average
AudioDB.search(file, time, model: \vggish)     // single model
AudioDB.search(file, time, weight: 0.7)        // bias toward vggish
AudioDB.interpolate(fileA, timeA, fileB, timeB, steps: 20)
```
OSC results: flat list of `(file, start, end, score)`. Keep it simple — no per-result model attribution for now.

### File Layout (proposed)

```
audiodb/
  database.py          # Backend: analysis, indexing, search, interpolation
  features/
    vggish.py          # VGGish feature extraction
    mel.py             # Mel spectrogram extraction (extract from database.py)
  sidecar.py           # Msgpack sidecar I/O
  config.py            # Constants, settings hash
  cli.py               # Typer CLI frontend
  osc_api.py           # OSC frontend
  daemon.py            # LaunchAgent management
AudioDB.sc             # SuperCollider class
```

**Feature extractors share a common interface.** Each model lives in `audiodb/features/<model>.py` and exposes:

```python
def analyze_file(audio_path, window=1.0, hop=0.5, sample_rate=16000, **model_kwargs):
    """Analyze an audio file, return dict for sidecar storage.

    Returns:
        {
            'settings_hash': str,       # hash of all settings
            'sample_rate': int,
            'window': float,
            'hop': float,
            'dim': int,
            'vectors': list[list[float]],  # raw, pre-normalization
            'starts': list[float],
            'ends': list[float],
        }
    """
```

Generic settings (window, hop, sample_rate) are shared. Model-specific settings (e.g. `n_mels=128` for Mel, `postprocess=False` for VGGish) go in `**model_kwargs`. Adding a new model means creating a new file that implements this interface.

The mel analysis code currently lives in experiment scripts — needs extracting to `audiodb/features/mel.py`.

### Migration from Current State

The current system uses:
- VGGish only, 5s windows, 2.5s hop
- Single `.audiodb/` cache per folder with one FAISS index
- Msgpack sidecars with VGGish vectors only

Migration steps:
1. Add mel extraction to `audiodb/features/mel.py`
2. Update sidecar format to support multiple analyses (version bump)
3. Update `database.py` to build multi-model indexes
4. Add fused search to `database.py`
5. Add interpolation to `database.py`
6. Update CLI/OSC frontends
7. Update SuperCollider class
8. Re-analyze existing archive at new base resolution (1s window, 0.5s hop)

**Re-analysis estimate:** ~27,600 files at 0.5s hop → ~5x more vectors than current. VGGish: ~500 files/min on MPS (~55 min). Mel: faster, ~20 min (just STFT). Total: ~75-90 min. Acceptable as a one-time cost. Analysis is resumable — sidecars are written per-file as we go, so a cancelled run picks up where it left off. This already works with the current `analyze` command.

**Storage estimate:** ~1.25M vectors for the full archive. FAISS indexes: 1.25M × 128d × 4 bytes ≈ 640MB per (model, scale, mode). With 2 models × 3 scales × 2 modes = 12 indexes ≈ 7.5GB total. Plus sidecars ~2-3GB. Total ~10GB — acceptable given the audio archive is orders of magnitude larger. All indexes fit comfortably in memory.

---

## Appendix: Key Reference Implementations

All experiment code lives on the `experiment/multiscale-fx` branch in `_EXPERIMENTS/`.
These are the scripts to reference when implementing the final system:

| Script | Use as reference for | Key functions |
|--------|---------------------|---------------|
| **`experiment_score_fusion_interp.py`** | Fused search + interpolation (the final algorithm) | `search_fused_pool()`, `calibrate_multi_point()`, `run_fusion_interp()`, `build_fusion_data()` |
| **`experiment_combined_interp.py`** | Mel analysis code to extract, VGGish+Mel vector alignment | `analyze_mel()`, `build_combined_data()`, `slerp()`, `search_pool_weighted()` |
| **`experiment_multiscale_report.py`** | Multi-scale index building from base vectors | Smoothing, concat, PCA, multi-scale FAISS construction |
| **`experiment_multiscale_pca.py`** | PCA compression for concat modes | PCA training, projection, variance analysis |

## Appendix: Experiment Index

| Script | What it tested | Key finding |
|--------|---------------|-------------|
| `experiment_interp_warp.py` | VGGish interpolation + frequency warping | Basic interpolation works, warping adds controlled variation |
| `experiment_interp_warp_mel.py` | Mel interpolation + warping | Mel finds different matches than VGGish |
| `experiment_interp_warp_panns.py` | PANNs interpolation + warping | PANNs works but very high-dimensional (2048d) |
| `experiment_interp_warp_clap.py` | CLAP interpolation + warping | 512d, semantic features, works but different character |
| `experiment_interp_warp_encodec.py` | EnCodec interpolation + warping | 128d neural codec latents, interesting but not clearly better |
| `experiment_model_comparison.py` | VGGish vs PANNs vs Mel vs openSMILE | PANNs/openSMILE unreliable for interpolation |
| `experiment_topk_dither.py` | Error-diffusion dithering + adaptive pool | Dither + pool dramatically improves diversity |
| `experiment_focused_dither.py` | Focused dither variants | Fine-tuning dither parameters |
| `experiment_pool_all_models.py` | 4-model comparison with adaptive pool | Mel wins diversity, VGGish wins coherence |
| `experiment_random_interp.py` | Random pairs, slerp, score-weighted, K=10/100 | K=100 better for diversity, Mel K=100 best overall |
| `experiment_combined_interp.py` | VGGish vs Mel vs concat 256d | Concat fails: AND-constraint problem |
| `experiment_combined_pca_interp.py` | PCA on concatenated vectors | PCA doesn't fix concatenation's fundamental problem |
| `experiment_score_fusion_interp.py` | Score-level fusion with pool union | **Best approach**: +36% diversity, OR constraint works |
| `experiment_temporal.py` | Time vs timbre axis | Concat (temporal) vs average (timbre) are genuinely orthogonal |
| `experiment_time_vs_timbre.py` | Detailed time/timbre analysis | 24% disagreement rate between axes |
| `experiment_multiscale.py` | Multi-scale temporal experiments | Different scales surface different relationships |
| `experiment_multiscale_pca.py` | PCA for multi-scale compression | PCA retains 94-99% variance, enables fast search |
