"""Tidal v5 — two-stream, varispeed, parameter slewing.

9 drone anchors (cello, melodica, bowls, 2x SystemShock, AlienIsolation,
3x live recording timepoints). Two parallel OLA streams with drifting
channel assignment. ±20% varispeed per grain. Parameter slewing within
transitions. 30% more overlap. Biased toward fast sections.
"""

import asyncio
from tidal_engine import run_tidal

SOUNDS_ROOT = "/Volumes/chrys-rescue/_final/_sounds/"
RECORDING = SOUNDS_ROOT + "nov 6 ro and scott/Imported Files/2021-11-05_21h47m05.wav"

CFG = dict(
    SOUNDS_ROOT=SOUNDS_ROOT,
    OUTPUT_DIR="report_interp_showcase",
    OUTPUT_NAME="showcase_tidal6.wav",
    SAMPLE_RATE=44100,
    SCALE="1s",
    MODE="average",
    POOL_K=80,
    NO_REPEATS=True,
    TARGET_MINUTES=30,
    SEED=6060,
    ANCHOR_SCALE="6s",

    # 9 drone/sustained anchors: (file_path, query_time_at_~20%)
    MUSIC_ANCHORS=[
        (SOUNDS_ROOT + "cello/scelsi.wav", 8.0),                          # bowed cello (40s)
        (SOUNDS_ROOT + "melodica/1.wav", 0.8),                            # melodica drone (4.1s)
        (SOUNDS_ROOT + "bowls/slide.flac", 14.7),                         # metallic slide (73.6s)
        (SOUNDS_ROOT + "SystemShock/amb/AMBHOR3.WAV", 2.7),               # SS ambient (13.3s)
        (SOUNDS_ROOT + "SystemShock/amb/CLASSIC.WAV", 12.0),              # SS ambient (60s)
        (SOUNDS_ROOT + "AlienIsolation-wav/201863912.ogg.wav", 39.7),     # AI ambient (198.7s)
        (RECORDING, 2898.0),                                               # live recording ~20%
        (RECORDING, 7246.0),                                               # live recording ~50%
        (RECORDING, 11594.0),                                              # live recording ~80%
    ],
    SIMILARITY_POOL_K=250,          # per anchor, unique files
    POOL_PROB=0.20,                 # 20% of non-anchor destinations from pool

    # Rendering
    OVERLAP_BOOST=1.3,              # 30% more overlap everywhere
    ANCHOR_OVERLAP_MIN=8.0,         # 8x layering floor for anchor/pool moments
    ANCHOR_GRAIN_MULT=2.0,          # grain size multiplier for anchor/pool
    SPEED_RANGE=(0.8, 1.2),         # ±20% varispeed
    TIDE_ADVANCE=(0.10, 0.25),      # faster phase advance → more fast sections
)

if __name__ == "__main__":
    asyncio.run(run_tidal(CFG))
