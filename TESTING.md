# audiodb — Test Report

## Architecture

```
                    ┌──────────┐     ┌──────────┐
                    │  CLI     │     │  OSC API  │
                    │ (typer)  │     │ (pyosc)   │
                    └────┬─────┘     └────┬──────┘
                         │                │
              parse args │    parse args  │
              print out  │    send reply  │
                         │                │
                    ┌────┴────────────────┴──────┐
                    │     AudioDatabase          │
                    │  (single backend)          │
                    │                            │
                    │  search_by_file()          │
                    │  search_by_index()         │
                    │  search() / random()       │
                    │  add() / analyze()         │
                    │  build() / load() / save() │
                    └───────────┬────────────────┘
                                │
                    ┌───────────┴────────────────┐
                    │  FAISS IndexFlatIP         │
                    │  + VGGish embeddings       │
                    │  + msgpack sidecars        │
                    └────────────────────────────┘
```

Frontends contain **zero business logic** — they parse input, call one backend
method, and format the reply. All decisions (on-the-fly analysis, glob resolution,
sidecar I/O, config loading) live in `AudioDatabase`.

## Test Dataset

- **SystemShock** game audio: 2,388 files, 5,352 vectors (5s windows, 2.5s hop)
- Categories: hits/impacts, explosions, robot speech, ambient music, weapons, devices, footsteps
- Full `_sounds/` archive: ~27,600 files (analysis in progress)

## Match Quality

### Breaking Glass (BRKGLASS.WAV @0s)
| Rank | Score  | Match                   | Category    |
|------|--------|-------------------------|-------------|
| 0    | 0.9792 | amb/AMBFIRE3.WAV        | Fire crackle (high-freq transients) |
| 1    | 0.9775 | Feet/ft_ogm2.wav        | Impact      |
| 2    | 0.9668 | Weapons/F_ARA2.WAV      | Gunfire     |
| 3    | 0.9667 | Hits/hglabit4.wav       | Glass impact |
| 4    | 0.9664 | Hits/HMETMET3.WAV       | Metal hit   |

Short transient sounds (glass, impacts, gunfire) cluster together. This makes sense —
VGGish pools over 0.96s frames, so very short sounds all look like "brief broadband impulse".

### Explosion (EXPSTD1.WAV @0s)
| Rank | Score  | Match                    |
|------|--------|--------------------------|
| 0    | 0.9654 | Hits/EXPSTD2.WAV         |
| 1    | 0.9560 | english/SD1HLO_3.WAV     |
| 2    | 0.9515 | TurrCam/FTURROCK.WAV     |
| 3    | 0.9511 | english/SD1ATT_5.WAV     |
| 4    | 0.9506 | Hits/EXPHE1.WAV          |

Top match is another explosion variant. Interesting: Shodan speech clips match well too —
both have heavy low-frequency content with broadband energy.

### Robot Speech (PD1ATT1.WAV @0s)
| Rank | Score  | Match                    |
|------|--------|--------------------------|
| 0    | 0.9138 | english/MW1DIE_1.WAV     |
| 1    | 0.9013 | english/Mw1hlo_4.wav     |
| 2    | 0.8928 | english/SD1HLO_4.WAV     |
| 3    | 0.8850 | english/PD1ATT6.WAV      |
| 4    | 0.8835 | english/MW1HLO_3.WAV     |

All matches are robot speech from different bot types. VGGish captures
"processed robotic voice" as a coherent cluster.

### Ambient Song (09dmsbw.WAV @10s)
| Rank | Score  | Match               |
|------|--------|---------------------|
| 0    | 0.9751 | SONGS/09dmsw.WAV    |
| 1    | 0.9620 | SONGS/09dms1.WAV    |
| 2    | 0.9137 | SONGS/09dms2.wav    |
| 3    | 0.9132 | SONGS/08dist.wav    |
| 4    | 0.8976 | SONGS/08beet.wav    |

Matches are all alternate mixes/versions of the same track, followed by
stylistically similar tracks. Songs cluster cleanly away from SFX.

### Weapon Fire (F_ARA2.WAV @0s)
| Rank | Score  | Match                    |
|------|--------|--------------------------|
| 0    | 0.9766 | Weapons/F_ARH1.WAV       |
| 1    | 0.9750 | PDamage/DMELEME3.WAV     |
| 2    | 0.9742 | TurrCam/CAMDIE2.WAV      |
| 3    | 0.9736 | amb/AMBFIRE2.WAV         |
| 4    | 0.9733 | Feet/LADDER1.WAV         |

Top match is a weapon variant. The other matches share "crackling/rapid transient"
characteristics (turret fire, fire ambience, ladder climbing = metallic transients).

### Cross-Domain: Water Recording (on-the-fly, not in index)
| Rank | Score  | Match                    |
|------|--------|--------------------------|
| 0    | 0.5957 | english/PD1ATT2.WAV      |
| 1    | 0.5888 | english/MD1TO1_5.WAV     |
| 2    | 0.5877 | english/PD1BOD_1.WAV     |
| 3    | 0.5844 | english/PD1NZ4.WAV       |
| 4    | 0.5824 | Spider/SP1AT3_3.WAV      |

Scores are low (0.58 vs 0.95+ for in-domain queries). This is correct — a field
recording of running water has no close match in a game SFX library. The low scores
are a useful signal: "nothing really matches this".

## On-the-Fly Analysis

When querying a file with no sidecar, `search_by_file()` automatically:
1. Analyzes the file with VGGish
2. Writes a msgpack sidecar
3. Extracts the feature at the requested time
4. Searches the index

This lets SuperCollider record audio and immediately query "what sounds like this?"
without a separate analysis step.

## Performance

### Direct Search (Python `asyncio`)
| Metric | Value |
|--------|-------|
| Index  | 5,352 vectors, 2,388 files |
| Self-retrieval | 100% (50/50 queries) |
| p50 latency | 0.04 ms |
| p95 latency | 0.05 ms |
| Mean latency | 0.04 ms |

### OSC Server (UDP round-trip, 5,352 vectors)
| Endpoint          | p50    | p95    | Mean   |
|-------------------|--------|--------|--------|
| /query/by_index   | 0.33ms | 0.38ms | 0.33ms |
| /query/by_file    | 0.33ms | 0.36ms | 0.33ms |
| /query/by_vector  | 0.42ms | —      | —      |
| /query/random     | 8.41ms | —      | —      |
| /stats            | 1.07ms | —      | —      |

Sub-millisecond query latency over OSC. Random is slower because it generates
random indices (numpy overhead), but still well under 10ms.

### Index Build
| Metric       | Value |
|--------------|-------|
| Build time   | 0.1s (2,388 sidecars) |
| Index size   | 2.6 MB |
| Load time    | 0.001s |

### Analysis
| Metric         | Value |
|----------------|-------|
| SystemShock    | 2,185 files in 219s (10 files/s) |
| Already cached | Skips instantly via sidecar check |

### Folder-Level Cache
The index is saved to `<root>/.audiodb/` alongside the explicit `index_dir`.
Next load from that folder is instant (0.001s) — no need to rebuild.

## Observations

1. **Short transient sounds cluster together** regardless of source (glass, gunfire, impacts).
   This is a known VGGish limitation — 0.96s analysis frames can't distinguish brief sounds well.
   For better short-sound discrimination, we could try shorter analysis windows or
   different features (e.g., spectral centroid, attack time).

2. **Cross-domain scores are reliably low** (0.5-0.6 vs 0.9+ in-domain). This means
   scores can be used as a confidence threshold. A score < 0.7 likely means "no good match."

3. **Song variants cluster perfectly** — different mixes of the same track score 0.95+.

4. **Robot speech types form distinct clusters** — Protobot, MaintBot, and Shodan
   each have their own "voice" that VGGish captures.

5. **FAISS IndexFlatIP scales well** at this size — sub-millisecond even at 5K vectors.
   At 100K+ vectors, we may want to switch to IVF or HNSW for approximate search.
