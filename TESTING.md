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

---

## Test Dataset

Tests run against the full `_sounds/` archive as analysis progressed in the background.
Index was rebuilt at several checkpoints to capture the growing collection.

| Round | Vectors  | Files  | Content                                    |
|-------|----------|--------|--------------------------------------------|
| 0     | 5,352    | 2,388  | SystemShock game audio only                |
| 1     | 326,958  | 21,803 | + AlienIsolation (JSON sidecars), zoom-recordings, SFX libraries |
| 2     | 151,444  | 5,870  | Rebuilt after analysis sweep (msgpack preferred over stale JSON) |

---

## Round 0 — SystemShock Only (5,352 vectors)

Small initial dataset. Results test within-domain matching.

### Breaking Glass

```
audio-db find-similar ".../SystemShock/Hits/BRKGLASS.WAV" -k 5
```

| Rank | Score  | Match                   | Notes |
|------|--------|-------------------------|-------|
| 0    | 0.9792 | amb/AMBFIRE3.WAV        | Fire crackle — high-freq transients |
| 1    | 0.9775 | Feet/ft_ogm2.wav        | Impact |
| 2    | 0.9668 | Weapons/F_ARA2.WAV      | Gunfire |
| 3    | 0.9667 | Hits/hglabit4.wav       | Glass impact |
| 4    | 0.9664 | Hits/HMETMET3.WAV       | Metal hit |

Short transient sounds cluster together. VGGish pools over 0.96s frames,
so brief sounds all look like "broadband impulse".

### Robot Speech

```
audio-db find-similar ".../SystemShock/Protobot/english/PD1ATT6.WAV" -k 5
```

| Rank | Score  | Match               |
|------|--------|---------------------|
| 0    | 0.9162 | Midwife/MW1DIE_1    |
| 1    | 0.8937 | Protobot/PD1NZ7     |
| 2    | 0.8904 | vEmails/EM0406 @18s |
| 3    | 0.8850 | Protobot/PD1ATT1    |
| 4    | 0.8850 | Protobot/PD1ATT2    |

All matches are robot speech. VGGish captures "processed robotic voice" as a coherent cluster.

### Cross-Domain: Water vs Game SFX

```
audio-db find-similar "/some/water-recording.wav" -k 5
```

| Rank | Score  | Match               |
|------|--------|---------------------|
| 0    | 0.5957 | english/PD1ATT2.WAV |
| 1    | 0.5888 | english/MD1TO1_5    |
| 2    | 0.5877 | english/PD1BOD_1    |

Scores are 0.58 vs 0.95+ in-domain — correctly signals "nothing really matches this".

---

## Round 2 — Mixed Library (151K vectors, 5,870 files)

This is where things get interesting. The library now includes field recordings
(water, rain, birds, dogs, rocks, bells), SFX libraries (foley, high voltage,
animals), music (Photek, Beach Boys, game songs), and two game SFX sets.

### Water Field Recording

```
audio-db find-similar ".../zoom-recordings/seth-hike-1/water-1.WAV" -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9974 | zoom-recordings/water.flac @42s | Different water recording |
| 1    | 0.9787 | seth-hike-1/surround-water-splashes.wav @52s | Same hike, different spot |
| 2    | 0.9765 | **SystemShock/amb/WTR__SM2.WAV** | Game water ambient! |
| 3    | 0.9762 | water-splash-1-ms.flac @290s | Mid-side water |
| 4    | 0.9749 | greece/220903_014-water-wave-hole-4.WAV @57s | Greece field recording |
| 5    | 0.9728 | seth-hike-1/surround-water-1.wav @70s | Surround water |
| 6    | 0.9718 | greece/220903_011-water-wave-hole-2.WAV @5s | Greece waves |
| 7    | 0.9679 | ZOOM0009.WAV @572s | Unknown long recording |

Water recordings cluster beautifully across very different contexts — a hike
in the Pacific Northwest, waves in Greece, and a **game engine water ambient**
all match at 0.97+. The game SFX water at rank 2 is especially cool — it was
synthesized for SystemShock but VGGish sees it as "the same thing" as real water.

### Breaking Glass (now with SFX libraries)

```
audio-db find-similar ".../SystemShock/Hits/BRKGLASS.WAV" -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9792 | amb/AMBFIRE3.WAV | Fire crackle |
| 1    | 0.9775 | Feet/ft_ogm2.wav | Impact |
| 2    | 0.9755 | **fx/Mechanical/Firetrch Blowtorch...** | Blowtorch! |
| 3    | 0.9729 | **fx/HighVoltage/Welder...Sparks,Burn,Sizzle** | Welding sparks |
| 4    | 0.9668 | Weapons/F_ARA2.WAV | Gunfire |
| 5    | 0.9667 | Hits/hglabit4.wav | Glass impact |
| 6    | 0.9664 | Hits/HMETMET3.WAV | Metal hit |
| 7    | 0.9645 | **fx/HighVoltage/Welder...Crisp_10** | Another weld variant |

New SFX library sounds now appear: blowtorch ignition and welding sparks match
breaking glass. All share the "brief broadband sizzle" spectral profile.

### Rain Walking

```
audio-db find-similar ".../zoom-recordings/rain-walking/STE-001.wav" -t 10 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9877 | _incoming/STE-001.wav @25s | Same recorder, different session? |
| 1    | 0.9351 | _incoming/STE-008.wav @177s | Another field recording |
| 2    | 0.9152 | **winter-2022-lake-house/221216_ice-1.WAV @102s** | Ice sounds! |
| 3    | 0.9086 | seth-hike-1/tree-pull-surround.wav @7s | Tree rustling |
| 4    | 0.9057 | tree-noise/201121_010.flac @372s | More tree noise |
| 5    | 0.9008 | seth-hike-1/grass-brush-surround.wav @200s | Grass brushing |
| 6    | 0.8893 | **winter-2022-lake-house/221216_ice-3.WAV @147s** | More ice |
| 7    | 0.8866 | lummi-2010/SR007R.wav @2230s | Long field recording |

Rain matches ice, tree rustling, and grass — all broadband noise textures.
The ice recordings matching rain is particularly interesting: both are continuous
textured noise with similar spectral slopes. Worth listening to side-by-side.

### Robot Speech (with animal SFX library)

```
audio-db find-similar ".../SystemShock/Protobot/english/PD1ATT6.WAV" -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9162 | Midwife/MW1DIE_1.WAV | Robot speech |
| 1    | 0.9131 | **fx/Laughing Kookaburra...Territorial_04** | Bird! |
| 2    | 0.9027 | **fx/Laughing Kookaburra...Hunting_04** | Same bird species |
| 3    | 0.9004 | **fx/Laughing Kookaburra...Hunting_03** | Again! |
| 4    | 0.8994 | **fx/British Milk Sheep...Lamb,Bleat,Baa** | Lamb! |
| 5    | 0.8949 | **fx/LucasFilm...Horse Cries, Stallion** | Horse |
| 6    | 0.8946 | **fx/LucasFilm...Chicken Excited** | Chicken |
| 7    | 0.8937 | Protobot/PD1NZ7.WAV | Robot speech |

**This is wild.** The robot attack speech matches Laughing Kookaburra calls,
lamb bleats, horse cries, and excited chickens. These are all "short, harsh,
pitched vocalizations" — VGGish is finding the shared spectral envelope between
processed robot speech and animal calls. The kookaburra in particular has a
similar warbling/modulated quality to the Protobot attack sound.

Files worth listening to:
- `SystemShock/Protobot/english/PD1ATT6.WAV` (robot)
- `fx/Animals/Mammal/Laughing Kookaburra - Australia - 0.5 Meters - Birds,Group,Call,Territorial_04.wav` (bird)

### Photek (Drum & Bass) @60s

```
audio-db find-similar ".../photek/full/photek1.wav" -t 60 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9073 | SystemShock/amb/FF_OFF.WAV | Game ambient |
| 1    | 0.9068 | MaintBot/SPARKLP2.WAV | Robot spark |
| 2    | 0.9057 | **fx/Snake Rattle, Bull Snake** | Snake! |
| 3    | 0.9044 | **fx/Robot Glitch Malfunction** | Robot glitch |
| 4    | 0.9038 | SystemShock/SHpdie26.wav | Game trigger |
| 5    | 0.9014 | **fx/Robot Data Entry** | Robot data |
| 6    | 0.9011 | **piano-exp/piano_bumps-12.wav** | Piano experiment |
| 7    | 0.9002 | Protobot/PD1AT3_4.WAV | Robot speech |

DnB matches robot sounds, snake rattles, and piano experiments. The rhythmic,
metallic, glitchy character of Photek's production style maps to mechanical and
rattling sounds. Scores are lower (~0.90) indicating "similar vibe" rather than
"same sound". The piano experiments match is particularly interesting — prepared
piano percussive textures share spectral qualities with breakbeats.

### Dog Growl

```
audio-db find-similar ".../zoom-recordings/dog/doggrowl1.wav" -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9798 | **lummi-2010/STE-001.wav @7s** | Field recording |
| 1    | 0.9458 | argentina/STE-005.wav @1012s | Argentina field rec |
| 2    | 0.9283 | SR007F.wav @325s | Long recording |
| 3    | 0.9234 | lummi-2010/SR007R.wav @5s | Lummi |
| 4    | 0.9164 | korea/SR003F.wav @697s | Korea |
| 5    | 0.9143 | lummi-2010/SR005F.wav @0s | Lummi |
| 6    | 0.9120 | _incoming/STE-004.wav @12s | Unknown |
| 7    | 0.9116 | stacking-wood-in-car.flac @450s | Wood stacking |

Dog growl matches field recordings from diverse locations. The top match
(lummi-2010/STE-001 @7s) likely contains animal sounds. The Argentina and
Korea recordings might have similar low-frequency rumbling.

### Orcas Bells Play @20s

```
audio-db find-similar ".../zoom-recordings/orcas-bells-play-quad.flac" -t 20 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9803 | orcas-bells-play-stereo.flac @80s | Same event, stereo version |
| 1    | 0.9259 | nye-bird.WAV @75s | New Year's Eve bird |
| 2    | 0.9207 | lummi-2010/SR008F.wav @632s | Field recording |
| 3    | 0.9199 | lummi-2010/SR007R.wav @810s | Field recording |
| 4    | 0.9169 | rocks-in-bushes-xy.flac @137s | Rocks in bushes |
| 5    | 0.9167 | seth-hike-1/SR010XY.WAV @137s | Hike recording |
| 6    | 0.9132 | water-slosh-hike.wav @135s | Water sloshing |
| 7    | 0.9118 | bushes-dragging-contact-ms.flac @165s | Contact mic bushes |

The quad and stereo versions of the same recording match perfectly (0.98).
Bells/metallic play sounds match other outdoor recordings with transient content.

### Chickens Morning @5s

```
audio-db find-similar ".../zoom-recordings/chickens-morning.flac" -t 5 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9414 | **radiator.flac @307s** | Radiator clicking! |
| 1    | 0.9368 | bathroom-cranks/220721_012.WAV @197s | Bathroom pipes |
| 2    | 0.9347 | bathroom-cranks/220721_019.WAV @87s | More pipes |
| 3    | 0.9345 | bathroom-cranks/220721_021.WAV @37s | More pipes |
| 4    | 0.9331 | argentina/STE-007.wav @7s | Argentina field |

Chickens match radiators and bathroom pipes! All produce irregular, intermittent
clicking/clucking sounds. VGGish sees them as "bursts of broadband noise with
irregular timing" — which accurately describes both chickens and old plumbing.

Files worth listening to:
- `zoom-recordings/chickens-morning.flac` (chickens)
- `zoom-recordings/radiator.flac` @307s (radiator)

### Ambient Game Song @10s

```
audio-db find-similar ".../SystemShock/SONGS/09dmsbw.WAV" -t 10 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9751 | SONGS/09dmsw.WAV | Alternate mix |
| 1    | 0.9620 | SONGS/09dms1.WAV | Another mix |
| 2    | 0.9137 | SONGS/09dms2.wav | Yet another |
| 3    | 0.9132 | SONGS/08dist.wav | Different track, similar style |
| 4    | 0.9075 | Untitled 1.mp3 @2292s | Unknown long recording |
| 5    | 0.8976 | SONGS/08beet.wav | Another game song |
| 6    | 0.8809 | 4.wav | Unknown |
| 7    | 0.8732 | **talisman/hangwithme.mp3 @5s** | User's own music? |

Song variants cluster perfectly (0.95+). The "Untitled 1.mp3" and "talisman"
matches suggest timbral similarity with non-game music.

---

## Random Queries

The `random-query` command picks a random file+time from the index and searches.

### Contact Mic on Tree

```
audio-db random-query -k 6
```
> Random pick: contact-tree-1.mp3 @297.5-302.5s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 1.0000 | scraping-branches-contact.flac @297s | **Perfect match** — same recording! |
| 1    | 0.9364 | misc-and-thumping-1.mp3 @52s | Contact mic thumps |
| 2    | 0.9338 | swimming_mixdown.wav @660s | Swimming |
| 3    | 0.9324 | cymbal/cymbal-bow-5-low.flac @5s | Bowed cymbal |
| 4    | 0.9276 | contact-mic-noise.flac @62s | Contact mic noise |
| 5    | 0.9209 | vicky-piano.WAV @272s | Piano recording |

Contact mic textures cluster: tree scraping, thumping, swimming (underwater?),
bowed cymbal — all resonant/textural sounds captured with contact transducers.

### Children in Croatia

```
audio-db random-query -k 5
```
> Random pick: children-croatia.wav @325-330s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.8485 | neighbor-cops-2.mp3 @1670s | Distant voices |
| 1    | 0.8398 | **Douglas Quin - Weddell Seals (Mothers and Pups)** @280s | Seal pups! |
| 2    | 0.8389 | **Douglas Quin - At the Sea Ice Edge (Leopard Seals, Orcas)** @692s | Marine mammals |
| 3    | 0.8342 | **LucasFilm - Ambience, Swamp, Very Active** @22s | Swamp |

**Children playing → seal pups → swamp ambience.** All vocal/biological sounds
with similar spectral dynamics. The Weddell seal mothers+pups match is remarkable.
Scores are moderate (0.83-0.84) — "similar character" not "same sound".

Files worth listening to side-by-side:
- `zoom-recordings/children-croatia.wav` @325s
- `fx/Douglas Quin - Antarctica/02 - Weddell Seals (Mothers and Pups).flac` @280s

### Bread Crunching (Foley)

```
audio-db random-query -k 5
```
> Random pick: Bread,Pizza,Crust,Crunch,Focaccia... @0s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9862 | Bread...Focaccia...Various14 | Another bread take |
| 1    | 0.9847 | Bread...Focaccia...Various16 | Another |
| 2    | 0.9836 | **Celery,Crunch,Bone,Break,Stick** | Celery crunch |
| 3    | 0.9832 | **Toast,Crunch,Crumble,Dust,Dirt** | Toast crunch |
| 4    | 0.9827 | Celery...Various22 | More celery |

Foley crunching sounds cluster perfectly. Bread, celery, and toast crunching
are all "brittle fracture noise" — VGGish nails this at 0.98+.

---

## Performance

### Direct Search (Python `asyncio`, 151K vectors)
| Metric | Value |
|--------|-------|
| Self-retrieval | 86% (43/50 queries) |
| p50 latency | 1.26 ms |
| p95 latency | 1.47 ms |
| Mean latency | 1.30 ms |

Self-retrieval < 100% is expected: some windows from long continuous recordings
are nearly identical to windows from other files (e.g., two water recordings).

### OSC Server (UDP round-trip, 5,352 vectors)
| Endpoint          | p50    | p95    | Mean   |
|-------------------|--------|--------|--------|
| /query/by_index   | 0.33ms | 0.38ms | 0.33ms |
| /query/by_file    | 0.33ms | 0.36ms | 0.33ms |
| /query/by_vector  | 0.42ms | —      | —      |
| /query/random     | 8.41ms | —      | —      |
| /stats            | 1.07ms | —      | —      |

### Index Build
| Metric       | Value |
|--------------|-------|
| 5,870 files  | ~2s   |
| Index size   | ~75 MB (151K vectors) |
| Load time    | < 0.1s |

### Analysis
| Metric         | Value |
|----------------|-------|
| Throughput     | ~10 files/s |
| Already cached | Skips instantly via sidecar check |

### Folder-Level Cache
The index is saved to `<root>/.audiodb/` alongside the explicit `index_dir`.
Next load from that folder is instant — no need to rebuild.

---

## Key Observations

1. **Water is water** — real water recordings, game engine water ambients, and
   water from different continents (Pacific NW, Greece) all cluster at 0.97+.

2. **Robot speech ≈ animal calls** — the most surprising finding. Protobot
   attack sounds match laughing kookaburras, bleating lambs, and horse cries.
   All share "short harsh pitched vocalizations" with similar modulation.

3. **Chickens ≈ radiators ≈ bathroom pipes** — irregular clicking/clucking
   matches mechanical clicking. VGGish sees the temporal pattern, not the source.

4. **Children ≈ seal pups** — vocal dynamics of children playing match marine
   mammal vocalizations at 0.83-0.84.

5. **DnB ≈ robot glitches + snake rattles** — Photek's metallic breakbeats
   map to mechanical rattling and percussive textures across domains.

6. **Foley crunching clusters perfectly** — bread, celery, toast at 0.98+.
   Professional SFX library search works out of the box.

7. **Cross-format matching** — quad/stereo versions of the same recording match
   at 0.98. Different spatial formats don't confuse the embeddings.

8. **Score thresholds**:
   - 0.95+ : Same sound or extremely close match
   - 0.90-0.95 : Same category of sound
   - 0.80-0.90 : Similar character/texture
   - < 0.80 : Probably not a useful match

9. **File deduplication matters** — without it, a long water recording can fill
   all 10 result slots with different windows of itself. The `unique_files` flag
   (default: on) returns only the best window per file.

10. **FAISS IndexFlatIP scales well** — 1.3ms at 151K vectors. At 1M+ vectors,
    switch to IVF or HNSW for approximate search.

---

## Round 3 — Growing Library (185K vectors, 12,559 files)

Analysis continued in background. New additions include drum machines, orchestral
samples (philharmonia), owls of Europe, more foley, and more field recordings.

### Chickens Now Match Owls

```
audio-db find-similar ".../zoom-recordings/chickens-morning.flac" -t 5 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9630 | **Pavel Pelz - Owls of Europe / Strix aluco 5** @87s | Tawny Owl! |
| 1    | 0.9563 | **Strix aluco 1** @47s | Same owl species |
| 2    | 0.9467 | **Aegolius funereus 1** @55s | Boreal Owl |
| 3    | 0.9417 | **Asio flammeus 1** @52s | Short-eared Owl |
| 4    | 0.9415 | **Asio flammeus 3** @60s | Another short-eared |
| 5    | 0.9414 | radiator.flac @307s | Radiator clicking (from round 2) |
| 6    | 0.9368 | bathroom-cranks/220721_012 @197s | Bathroom pipes |

**Before owls were analyzed**: chickens matched radiators and plumbing (0.94).
**After**: chickens match owls (0.96+), pushing mechanical sounds down. VGGish
correctly identifies bird vocalizations as more similar to chickens than plumbing.
The remaining radiator/pipe matches are still there as secondary — confirming the
"irregular clicking" observation, but real bird calls are correctly ranked higher.

Files to listen to:
- `zoom-recordings/chickens-morning.flac` @5s
- `fx/Pavel Pelz - Owls of Europe (2009)/45 Strix aluco 5.mp3` @87s

### Photek Now Matches Drum Loops

```
audio-db find-similar ".../photek/full/photek1.wav" -t 60 -k 8
```

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9308 | **drums/leloops/Loop Hat-01.mp3** | Hi-hat loop! |
| 1    | 0.9299 | drums/leloops/Loop Hat-01.wav | Same, WAV version |
| 2    | 0.9230 | drums/leloops/Loop Hat-01a.mp3 | Variant |
| 3    | 0.9230 | drums/leloops/Loop Hat-01a.wav | Same variant, WAV |
| 4    | 0.9076 | **phil-samples/double bass/fortissimo arco** | Double bass! |
| 5    | 0.9076 | Same, MP3 version | |
| 6    | 0.9073 | SystemShock/amb/FF_OFF.WAV | Game ambient |
| 7    | 0.9068 | MaintBot/SPARKLP2.WAV | Robot spark |

**Before drum samples**: DnB matched robot sounds and snake rattles (0.90).
**After**: DnB matches actual hi-hat loops (0.93) and double bass (0.91),
with robot sounds pushed down. As the index grows with more musically-relevant
material, the matches become more musically meaningful.

### Breaking Glass Gets New Matches

```
audio-db find-similar ".../SystemShock/Hits/BRKGLASS.WAV" -k 8
```

New entries vs round 2:
| Rank | Score | Match | Notes |
|------|-------|-------|-------|
| 2    | 0.9764 | **fx/Foley Metal Slide Short 01** | New: foley metal |
| 5    | 0.9715 | **Roland D-70/MaxV - SIDESTK.wav** | New: drum machine sidestick! |

A drum machine sidestick sample matches breaking glass at 0.97 — both are
brief, bright, metallic transients.

### Random Queries

**Cymbal bowing** → matches other cymbal recordings at 0.98+

```
audio-db random-query -k 6
```
> Random pick: cymbal-4.wav @467s

| Rank | Score | Match | Notes |
|------|-------|-------|-------|
| 0    | 0.9887 | cymbal-bow-1.flac @467s | Same type, same time |
| 1    | 0.9843 | SR005MS.WAV @467s | Field recording at same offset |
| 2    | 0.9738 | SR006XY.WAV @260s | Field recording |
| 3    | 0.9708 | cymbal-3.wav @380s | Another cymbal |
| 4    | 0.9706 | cymbal-bow-3.flac @377s | Bowed cymbal variant |

### Performance (185K vectors)

| Metric | Value |
|--------|-------|
| Self-retrieval | 94% (47/50) |
| p50 latency | 1.74 ms |
| p95 latency | 2.00 ms |
| Mean latency | 1.76 ms |
| Build time | 4.0s (12,559 files) |
| Index size | 90.5 MB |

---

## How Results Evolve as the Index Grows

The most interesting finding from testing across rounds is how results shift
as more material enters the index:

| Query | Round 0 (5K) | Round 2 (151K) | Round 3 (185K) |
|-------|-------------|----------------|----------------|
| Chickens | N/A | Radiators, pipes (0.94) | **Owls** (0.96), then radiators |
| Photek | N/A | Robots, snakes (0.90) | **Hi-hat loops** (0.93), then robots |
| Glass | Game SFX only | + Welding sparks | + Foley metal, **drum machine sidestick** |
| Water | N/A | Water cross-continent + **game water** | Stable |

The pattern: as domain-appropriate material appears, it correctly displaces
cross-domain "structural similarity" matches. VGGish gets the ranking right —
it just needs appropriate material in the index to find.

---

## Round 4 — Full Database (253K vectors, 27,362 files)

All audio files fully analyzed. This is the complete `_sounds/` archive —
field recordings from Greece/Argentina/Korea/Pacific NW, game SFX (SystemShock,
AlienIsolation), SFX libraries (foley, animals, mechanical), orchestral samples
(Philharmonia), drum machines, music, contact mic experiments, and more.

### Stats

| Metric             | Value       |
|--------------------|-------------|
| Total files        | 27,362      |
| Total vectors      | 253,000     |
| Index size         | 124 MB      |
| Build time         | 6.7s        |
| Index type         | FAISS IndexFlatIP (exact cosine) |

### Benchmark

```
audio-db benchmark --n-queries 200 --top-k 10
```

| Metric           | Value  |
|------------------|--------|
| Self-retrieval   | 95.0% (190/200) |
| p50 latency      | 2.20 ms |
| p95 latency      | 2.31 ms |
| Mean latency     | 2.20 ms |

Self-retrieval improved from 94% (185K) to 95% (253K) — more material means
fewer ambiguous boundary cases. Latency scales roughly linearly with vector count
as expected for flat (exact) search: ~1.3ms at 151K → ~2.2ms at 253K.

### Random Query Highlights

#### Waves in Greece → Tree Noise, Contact Ants, Hike Recordings

```
audio-db random-query -k 8
```
> Random pick: 220903_005-waves.WAV @485.0-490.0s (Greece)

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9346 | tree-noise/201121_011.flac @32s | Tree rustling |
| 1    | 0.9212 | contact-ants.WAV @232s | Contact mic on ants! |
| 2    | 0.9166 | bitsy-hike/200712_006.WAV @32s | Hike recording |
| 3    | 0.9090 | tree-noise/201121_008.flac @120s | More tree noise |
| 4    | 0.9030 | ZOOM0009.WAV @385s | Long field recording |
| 5    | 0.9029 | pool-contact-mic-1.flac @385s | Pool with contact mic |
| 6    | 0.9018 | tree-noise/crunching-1.flac @22s | Crunching |

Ocean waves match broadband nature textures: tree noise, insect contact recordings,
and outdoor ambiences. All share continuous broadband noise profiles.

#### Cougar Vocalization → Other Big Cats, Camels

```
audio-db random-query -k 8
```
> Random pick: 5086 FX Oneshot Animal Cougar Various Vocalizations.wav @0s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9618 | Cougar Various Vocalizations (take 2) | Same animal |
| 1    | 0.9545 | Cougar Various Vocalizations (take 3) | Same animal |
| 2    | 0.9466 | Cougar Various Vocalizations (take 4) | Same animal |
| 3    | 0.9349 | ZOOM0006.WAV @5323s | Field recording (animal?) |
| 4    | 0.9317 | Camel Vocals Expressive (take 1) | Camel! |
| 5    | 0.9314 | Camel Vocals Expressive (take 2) | Another camel |

Cougar calls cluster perfectly, and camels are the next closest match at 0.93 —
both have similar harsh, throaty vocalizations.

#### Cello A3 pp → Other Cellos + French Horn

```
audio-db random-query -k 8
```
> Random pick: cello_A3_1_pianissimo_arco-normal.mp3 @0s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9909 | cello A3 mezzo-piano arco-normal | Same note, louder |
| 1    | 0.9905 | cello E3 pianissimo arco-normal | Different pitch |
| 2    | 0.9905 | **french horn C3 piano normal** | Different instrument! |
| 3    | 0.9897 | cello D4 forte arco-normal | Higher, louder |
| 4    | 0.9893 | cello Ds2 piano arco-normal | Lower |
| 5    | 0.9891 | cello D3 pianissimo arco-normal | Similar |
| 6    | 0.9891 | cello A2 forte arco-normal | Octave lower |

Orchestral timbral similarity at 0.99. The french horn match is perfect —
both are sustained, warm tones in a similar register. VGGish captures
instrument family (bowed strings / brass) as secondary to "sustained pitched tone".

#### Rain Contact Mic → Sink Contact Mic

```
audio-db random-query -k 8
```
> Random pick: rain-contact-mic.flac @3673s (Argentina)

| Rank | Score  | Match |
|------|--------|-------|
| 0    | 0.9187 | sink-contact.flac @55s |
| 1    | 0.9187 | sink-1.wav @55s |

Only 2 results returned — rain on contact mic is such a distinctive texture
that only water-on-surface through piezo pickups matches. The sparse result
set itself is informative.

#### Alien Isolation SFX → Other Alien Isolation + Personal Recording

```
audio-db random-query -k 8
```
> Random pick: 939536383.ogg.wav @17s (Alien Isolation)

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 1.0000 | 254695198.ogg.wav @17s | **Perfect duplicate** |
| 1    | 0.9694 | 1319439.ogg.wav @112s | Same game |
| 2    | 0.9694 | 536767474.ogg.wav @112s | Same game |
| 3    | 0.9569 | 136445635.ogg.wav @107s | Same game |

Score of 1.0000 — bit-identical audio packaged under different filenames.
Useful for deduplication in game asset libraries.

#### Short-Eared Owl → Other Owls + Weddell Seal + Elephant Seal Cub

```
audio-db random-query -k 8
```
> Random pick: 68 Asio flammeus 1.mp3 @7s (Owls of Europe)

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.8945 | Bubo bubo 5 @12s | Eagle owl |
| 1    | 0.8863 | metro.aiff @297s | Metro station! |
| 2    | 0.8832 | **Weddell Seal** @40s | Antarctic seal |
| 3    | 0.8827 | **Elephant Seal Cub Growls** @22s | Seal pup |
| 4    | 0.8811 | Athene noctua 2 @15s | Little owl |
| 5    | 0.8669 | lummi-2010/SR002R.wav @210s | Field recording |
| 6    | 0.8644 | Bubo bubo 2 @30s | Eagle owl |

Cross-species match: owl vocalizations match marine mammal vocalizations
(seals, seal pups). Both are low-frequency, resonant, somewhat mournful calls.
The metro station match is unexpected — likely platform announcements or
echoing tunnel sounds have similar spectral envelope.

#### Christmas Fireworks Buenos Aires → NYE Fireworks + Orcas Fireworks

```
audio-db random-query -k 8
```
> Random pick: christmas fireworks, buenos aires, 2014.mp3 @1992s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9562 | argentina/STE-004.wav @2120s | Same event, different recorder |
| 1    | 0.9085 | argentina/nye/SR001R.wav @2892s | NYE fireworks, same city |
| 2    | 0.9068 | scsounds/walk-2.wav @122s | Walking sounds |
| 3    | 0.9058 | argentina/nye/SR001F.wav @2892s | Same NYE, front mic |
| 4    | 0.9152 | **fireworks-marked.wav @747s** | Fireworks from elsewhere |
| 5    | 0.9110 | lummi-2010/SR011F.wav @492s | Field recording |
| 6    | 0.8985 | neighbor-cops-2.mp3 @1055s | Outdoor sounds |

Fireworks from Christmas 2014 match NYE fireworks and fireworks from
a completely different location (Orcas Island). Explosions cluster across
years and continents.

#### Drum Study → Double Bass + SystemShock Ambient

```
audio-db random-query -k 8
```
> Random pick: 00-White Flare.flac @5s (drum study)

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9386 | 00-Unknown Fluid.flac @325s | Another drum study |
| 1    | 0.9178 | **double bass E1 arco-portato** | Double bass! |
| 2    | 0.9172 | **double bass E1 arco-detache** | Different bowing |
| 3    | 0.9106 | **SystemShock/amb/opsbuzz.wav** | Game ambient |
| 4    | 0.9067 | **tuba Cs2 minor-trill** | Tuba! |

Drum study matches low-frequency orchestral instruments and game drones.
All share sustained, resonant low-frequency energy.

#### Syracuse Cicadas → Other Cicada Recordings + Children in Croatia

```
audio-db random-query -k 8
```
> Random pick: syracuse-cicadas-1.flac @1572s

| Rank | Score  | Match | Notes |
|------|--------|-------|-------|
| 0    | 0.9562 | cicadas-syracuse-xy.flac @1537s | Same event, XY mic |
| 1    | 0.9505 | cicadas-syracuse-ms.flac @1622s | Same event, MS mic |
| 2    | 0.9448 | **children-croatia.wav @1610s** | Children! |
| 3    | 0.9328 | neighbor-cops-2.mp3 @1037s | Outdoor voices |
| 4    | 0.9267 | orcas-birds-quad.flac @915s | Birds |
| 5    | 0.9235 | korea/SR005R.wav @65s | Korea field rec |

Cicadas match children playing (both are dense, continuous, high-frequency
outdoor soundscapes). The multi-mic recordings of the same cicada event
cluster perfectly across format (stereo, XY, MS).

### Performance Scaling Summary

| Round | Vectors | Files  | Build   | p50 Latency | Self-Retrieval | Index Size |
|-------|---------|--------|---------|-------------|----------------|------------|
| 0     | 5,352   | 2,388  | < 1s    | ~0.3ms      | ~100%          | ~2.6 MB    |
| 2     | 151,444 | 5,870  | ~2s     | 1.26ms      | 86%            | ~75 MB     |
| 3     | 185,356 | 12,559 | 4.0s    | 1.74ms      | 94%            | 90.5 MB    |
| **4** | **253,000** | **27,362** | **6.7s** | **2.20ms** | **95%** | **124 MB** |

Latency scales linearly (~0.87ms per 100K vectors). At 253K vectors, 2.2ms
queries are still instant for interactive use and well within OSC round-trip
requirements for SuperCollider. The FAISS flat index should remain viable
up to ~1M vectors; beyond that, switch to IVF or HNSW.

### Updated Evolution Table

| Query | R0 (5K) | R2 (151K) | R3 (185K) | R4 (253K) |
|-------|---------|-----------|-----------|-----------|
| Chickens | N/A | Radiators (0.94) | **Owls** (0.96) | Owls (stable) |
| Photek | N/A | Robots (0.90) | **Hi-hats** (0.93) | Hi-hats (stable) |
| Glass | Game SFX | + Welding | + Foley metal | Stable |
| Cello | N/A | N/A | N/A | Other cellos + **french horn** (0.99) |
| Owl | N/A | N/A | N/A | Other owls + **Weddell seal** (0.88) |
| Cougar | N/A | N/A | N/A | Other cougars + **camels** (0.93) |
| Fireworks | N/A | N/A | N/A | Fireworks across years/continents |
