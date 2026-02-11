# Prompt: Upgrade audio-database to FAISS + OSC server

## Context

This project analyzes a sound archive using VGGish (128-dim embeddings, 1s windows). Analysis is already done — 21,799 sidecar JSON files exist alongside audio files, containing ~483,000 total embedding vectors. The current search uses sklearn `NearestNeighbors` which rebuilds from scratch on every query (loads all JSONs, stacks into numpy array, fits, then searches). It's slow.

**Goal:** Replace the search with a persistent FAISS index and add an OSC query server so SuperCollider can query it in real-time. Improve embedding quality for much better similarity accuracy.

## Project location

`/Volumes/chrys-rescue/_final/_code/audio-database`

## Sound database location

`/Volumes/chrys-rescue/_final/_sounds/`

## Codebase notes

- **Single file**: `analyze_audio.py` — typer CLI app with commands: `analyze`, `cluster`, `find-similar`
- **Config**: `config.toml` — currently `window_size=1`, `hop_size=1`, `feature_type="vggish"`, `sample_rate=16000`
- **Settings hash**: `d780d808a6c0d9b3fba564fd5423a113` — all existing sidecars use this hash
- **VGGish model**: loaded at module level (torch + torchvggish), uses MPS (Apple Silicon GPU) when available
- **Postprocessing**: Currently enabled — applies PCA whitening + uint8 quantization (values 0-255). This is **lossy** and hurts similarity search accuracy.
- **Dependencies**: PDM-managed, Python 3.13, macOS Apple Silicon
- **Data dir**: `data/` — currently has `analysis.json` (7MB, appears legacy)
- **Code issues**: duplicate `load_config`, `all_sidecars`, `ensure_mono` definitions; VGGish model loaded at import time (slow startup for non-analysis commands)

## Existing data format

Sidecar files live next to audio files under `/Volumes/chrys-rescue/_final/_sounds/`. They're named `{audiofile}.json` (e.g. `foo.wav.json`). Structure:

```json
{
  "file_modtime": 1500102932.0,
  "settings_hash": "d780d808a6c0d9b3fba564fd5423a113",
  "features": [
    {
      "start": 0.0,
      "end": 1.0,
      "feature": [153.0, 10.0, 156.0, ... ]  // 128 integers (uint8-quantized, range 0-255)
    },
    ...
  ],
  "audio_file": "/Volumes/chrys-rescue/_final/_sounds/path/to/file.wav"
}
```

Current sidecars: 1-second windows, 1-second hops (no overlap), uint8-quantized embeddings.

## Dataset stats

| Dataset | Files | Sidecar JSONs | Total vectors | Avg vectors/file | Size on disk |
|---------|-------|--------------|---------------|------------------|--------------|
| Full archive | ~20,000+ audio | 21,799 | ~483,328 | 22.2 | — |
| AlienIsolation-wav | 9,012 .wav | 2,289 sidecars | ~82,685 | 36.1 | 31 GB |

AlienIsolation files are named like `1000422883.ogg.wav` — converted from game audio. Durations vary (8s to 139s+). Almost all already have sidecars (only 1 missing — a macOS `._` file).

## Problems with current approach

1. **Slow search**: sklearn NearestNeighbors rebuilds from all JSONs every query
2. **Poor embeddings**: uint8-quantized VGGish (0-255 integers) loses fine-grained similarity info
3. **Tiny windows**: 1-second chunks are too small for meaningful sound similarity
4. **No overlap**: Adjacent chunks miss content at boundaries
5. **No persistent index**: Can't do real-time queries
6. **Multiple VGGish frames per window not aggregated**: Current code outputs separate entries per VGGish frame even when they belong to the same analysis window

## What to build

### 1. Improved VGGish embeddings

- **Raw float32 embeddings**: Use `vggish(postprocess=False)` to skip PCA + uint8 quantization. Raw embeddings from the final ReLU layer are 128-dim float32 — much more discriminative for similarity search.
- **5-second windows with 2.5s hop** (50% overlap): Each position is covered by 2 overlapping chunks. VGGish internally processes 0.96s frames, so a 5s window yields ~5 VGGish frames.
- **Mean pooling**: Average the ~5 VGGish frames per window into a single 128-dim vector. This gives a holistic representation of the 5-second segment.
- **L2 normalization**: Normalize each vector to unit length. Combined with inner-product search, this gives cosine similarity — better for comparing embeddings.

New sidecar format (same structure, different values):
```json
{
  "file_modtime": 1500102932.0,
  "settings_hash": "<new_hash>",
  "features": [
    {
      "start": 0.0,
      "end": 5.0,
      "feature": [0.0312, -0.0891, ...]  // 128 float32 values, L2-normalized
    },
    {
      "start": 2.5,
      "end": 7.5,
      "feature": [...]
    }
  ],
  "audio_file": "/path/to/file.wav"
}
```

### 2. FAISS index builder (new `build-index` command in `analyze_audio.py`)

- Walk sound archive and find all sidecar `.json` files
- Load all 128-dim float32 feature vectors
- Build FAISS index: `IndexFlatIP` (inner product = cosine similarity with normalized vectors)
  - 483K vectors x 128-dim x 4 bytes = ~247 MB — fits easily in memory
  - Exact search on 483K vectors takes <5ms per query
- Store compact metadata: unique file list + numpy arrays for file_idx/start/end
- Save: `data/audio.faiss` + `data/audio_meta.npz`
- Idempotent — rebuild from sidecars on demand
- Print stats: num vectors, num files, index size, build time

### 3. Updated `find-similar` command

- Load FAISS index + metadata (one-time, fast)
- Extract query vector from sidecar (or analyze on-the-fly)
- FAISS search: <5ms for top-K
- Optionally save matched audio segments
- Total query time target: <100ms (excluding audio I/O)

### 4. OSC query server (`osc_server.py`)

A persistent Python server that:
- Loads the FAISS index + metadata on startup
- Listens for OSC messages on a configurable port (default 57140)
- Provides these OSC endpoints:

**`/query/by_file <path> <time> <top_k>`**
Find sounds similar to a specific moment in a file.

**`/query/by_index <index_id> <top_k>`**
Search by raw FAISS index ID.

**`/query/by_vector <...128 floats...> <top_k>`**
Search with an arbitrary 128-dim vector (for vector arithmetic in SC).

**`/query/random <top_k>`**
Return `top_k` random entries.

**Response format:**
```
/result <rank> <distance> <file_path> <start_time> <end_time> <index_id>
/result/done <num_results>
```

**`/stats`** → `/stats/reply <num_vectors> <num_files> <index_type>`

Uses `python-osc` (pythonosc). Lightweight — no torch/librosa needed, just faiss + numpy + pythonosc.

### 5. Benchmark command

- `benchmark` command to test query speed and accuracy
- Measures: index load time, query latency (p50/p95/p99), throughput
- Accuracy test: query with a known chunk, check if nearby chunks from same file rank high
- Reports results in a readable table

### 6. Add dependencies

- `faiss-cpu` — FAISS for fast similarity search
- `python-osc` — OSC server for SuperCollider integration

### 7. Code cleanup

- Lazy-load VGGish model only when `analyze` command runs (not at module level)
- Remove duplicate function definitions (`load_config`, `all_sidecars`, `ensure_mono`)
- Keep existing CLI interface working

## Architecture summary

```
[SuperCollider] --OSC--> [osc_server.py] --FAISS--> results --OSC--> [SuperCollider]
                              |
                         loads on startup:
                         - data/audio.faiss
                         - data/audio_meta.npz
                              |
                         built by:
                         - analyze_audio.py build-index (reads sidecar JSONs)
                              |
                         analyzed by:
                         - analyze_audio.py analyze (VGGish -> sidecar JSONs)
```

## Important notes

- Use PDM for dependency management (existing `pyproject.toml` uses PDM)
- Python 3.13
- macOS Apple Silicon — `faiss-cpu` works fine here, VGGish uses MPS
- The sidecar files are on an external drive (`/Volumes/chrys-rescue/`) — the FAISS index should be stored locally in the project's `data/` directory so it works even if the drive is disconnected
- Keep it simple. No web UI, no database server, just FAISS + OSC.
- Test dataset: `_sounds/AlienIsolation-wav/` (9012 wav files, ~82K vectors with current 1s windows)
- Example query: `pdm run python3 analyze_audio.py find-similar /Volumes/chrys-rescue/_final/_sounds/AlienIsolation-wav/ /path/to/query.wav --start 2.5 --duration 5 --top-k 20 --skip-same`

## Implementation order

1. Install faiss-cpu, update pyproject.toml
2. Refactor analyze_audio.py: lazy model loading, fix duplicate definitions
3. Improve VGGish features: float32 embeddings, 5s windows, 2.5s hop, mean pooling, L2 norm
4. Add `build-index` command
5. Update `find-similar` to use FAISS
6. Add `benchmark` command
7. Re-analyze AlienIsolation-wav with new settings
8. Build index, run benchmarks
9. Add OSC server
