# Audio Database Benchmark Results

## Configuration

- **Embeddings**: VGGish raw float32 (128-dim, no postprocessing)
- **Window**: 5.0s with 2.5s hop (50% overlap)
- **Pooling**: Mean-pooled VGGish frames per window, L2-normalized
- **Index**: FAISS IndexFlatIP (exact cosine similarity)
- **Sidecar format**: msgpack (8x faster reads than JSON)
- **Platform**: macOS Apple Silicon (M-series)

## Dataset: SystemShock (medium)

| Metric | Value |
|--------|-------|
| Audio files | 2,388 |
| Vectors | 5,352 |
| Index size | 2.6 MB |
| Index build time | 0.1s |

### FAISS Query Performance (direct, no OSC)

| Metric | Value |
|--------|-------|
| Index load time | 0.001s |
| Query p50 | 0.04 ms |
| Query p95 | 0.05 ms |
| Query p99 | 0.06 ms |
| Batch (200 queries) | 0.9 ms (0.005 ms/query) |

### Accuracy

| Metric | Value |
|--------|-------|
| Self-retrieval (top-1) | 100.0% (200/200) |
| Same-file in top-5 | 42.5% (85/200) |
| Top-1 cosine similarity | 1.0000 (exact self-match) |

### OSC Server Performance (UDP round-trip)

Server: `osc_server.py` on localhost, 5,352 vectors loaded.

| Endpoint | p50 | p95 | Mean | Notes |
|----------|-----|-----|------|-------|
| `/stats` | - | - | 1.10ms | Single call |
| `/query/by_index` | 0.31ms | 0.42ms | 0.32ms | 50 queries, top-10 |
| `/query/by_file` | 0.33ms | 0.39ms | 0.33ms | 20 queries, includes sidecar read |
| `/query/by_vector` | - | - | 0.48ms | 128 floats + top_k |
| `/query/random` | - | - | 8.27ms | 10 results |

### Match Quality Examples

**Query: BRKGLASS.WAV (breaking glass)**
Top matches: `hglabit4` (glass hit), `HMETMET3` (metal hit), `hglabit2`, `HMETMEB3`, `HGLAMET3` - all impact/breakage sounds. Scores: 0.95-0.97.

**Query: EXPSTD1.WAV (standard explosion)**
Top matches: `EXPSTD2`, `EXPHE1`, `EXPSTD3`, `EXPDISR1`, `EXPEMP1` - all explosion variants. Score: 0.93-0.97.

**Query: SH1AT3_0.WAV (Shodan speech)**
Top matches: `SH1AT317` (more Shodan speech), `trg0208` (voice trigger), `xxrmsg04` (voice message) - all speech/voice content. Scores: 0.91-0.93.

## Dataset: SystemShock/Hits (small)

| Metric | Value |
|--------|-------|
| Audio files | 203 |
| Vectors | 203 |
| Index size | 0.1 MB |
| Index build time | 0.0s |
| Analysis time | 19s |

### FAISS Query Performance

| Metric | Value |
|--------|-------|
| Self-retrieval | 96.0% (short sounds, some near-duplicates) |
| Query p50 | <0.01 ms |

### OSC Server Performance

| Endpoint | p50 | p95 | Mean |
|----------|-----|-----|------|
| `/query/by_index` | 0.26ms | 0.38ms | 0.28ms |
| `/query/by_file` | 0.27ms | 0.32ms | 0.27ms |

## Scaling Estimates

Based on the prompt's full archive stats (483K vectors):

| Metric | Estimated |
|--------|-----------|
| Index size | ~247 MB |
| Query latency | <5ms (exact search) |
| Index build time | ~5-10s |
| Memory usage | ~300 MB |

FAISS IndexFlatIP scales linearly with vector count. At 483K vectors, exact search remains well under 5ms per query.
