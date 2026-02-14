"""Tidal compose v2 — sine tide, deterministic section lengths, no path queries.

Reads a YAML config, runs the random walk + similarity pool, produces a lean
score (YAML) with section structure.  The score does NOT contain interpolation
paths or subdivision details — the renderer generates those from the section
seed and queries the database.

Usage:
    python tidal_compose.py tidal_config.yaml [-o score.yaml]
"""

import argparse
import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from audiodb.database import AudioDatabase
from tidal_engine import build_similarity_pool, random_entry


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(path):
    """Parse YAML config and resolve anchor paths."""
    with open(path) as f:
        cfg = yaml.safe_load(f)

    root = cfg["sounds_root"]
    if not root.endswith("/"):
        root += "/"
        cfg["sounds_root"] = root

    # Resolve anchor file paths (relative -> absolute)
    for item in cfg.get("anchors", {}).get("items", []):
        if not item["file"].startswith("/"):
            item["_abs_file"] = root + item["file"]
        else:
            item["_abs_file"] = item["file"]

    return cfg


def _parse_models(search_cfg):
    """Extract model names and weights from config's models dict."""
    models_dict = search_cfg["models"]
    names = list(models_dict.keys())
    weights = list(models_dict.values())
    return names, weights


# ---------------------------------------------------------------------------
# Distribution helpers
# ---------------------------------------------------------------------------


def _resolve_skew(cfg_dict):
    """Compute skew exponent from {min, max, mid}.

    skew = log((mid-min)/(max-min)) / log(0.5).
    mid == (min+max)/2 → skew = 1 (uniform).  mid closer to min → skew > 1.
    """
    if "mid" in cfg_dict:
        lo, hi = cfg_dict["min"], cfg_dict["max"]
        mid = cfg_dict["mid"]
        frac = (mid - lo) / (hi - lo)
        frac = max(1e-6, min(1 - 1e-6, frac))
        return float(np.log(frac) / np.log(0.5))
    return cfg_dict.get("skew", 1.0)


def _skewed_uniform(rng, lo, hi, skew=1.0):
    """Draw from [lo, hi] with power-curve skew. skew=1 is uniform."""
    return lo + (hi - lo) * float(rng.uniform() ** skew)


# ---------------------------------------------------------------------------
# Tide
# ---------------------------------------------------------------------------


def compute_tide(time_s, speed, start_phase):
    """Sine tide oscillator: returns value in [-1, +1].

    speed = period in seconds for one full cycle.
    """
    return float(np.sin(time_s * 2 * np.pi / speed + start_phase))


def tide_label(tide):
    """Character label for tide value (-1..+1)."""
    if tide < -0.6:
        return "#### FAST"
    elif tide < -0.2:
        return "###  falling"
    elif tide < 0.2:
        return "##   neutral"
    elif tide < 0.6:
        return "#    rising"
    else:
        return ".    DEEP"


# ---------------------------------------------------------------------------
# Main compose loop
# ---------------------------------------------------------------------------


async def compose(cfg, config_path=None):
    """Run the compose stage: pick sections, build score dict.

    No interpolation queries — the renderer handles those.
    """
    rng = np.random.default_rng(cfg["seed"])
    sr = cfg["output"]["sample_rate"]

    # Parse search config
    search = cfg["search"]
    anchor_cfg = cfg.get("anchors", {})
    scales = list(
        {
            search["scale"],
            anchor_cfg.get("search_scale", search["scale"]),
        }
    )
    modes = [search["mode"]]

    db = AudioDatabase(cfg["sounds_root"])
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=scales, modes=modes)
    print(f"  Loaded in {time.perf_counter() - t0:.1f}s")
    for key, idx in db.indexes.items():
        print(
            f"  {key}: {idx.n_vectors:,} vectors, "
            f"{idx.dim}d, {len(idx.files):,} files"
        )

    # Build similarity pool from anchors
    anchor_items = anchor_cfg.get("items", [])
    pool_size = anchor_cfg.get("pool_size", 250)
    anchor_scale = anchor_cfg.get("search_scale", "6s")

    similarity_pool = []
    if anchor_items:
        music_anchors = [(item["_abs_file"], item["time"]) for item in anchor_items]
        print(
            f"\nBuilding similarity pool from "
            f"{len(anchor_items)} anchors ({anchor_scale} index):"
        )
        similarity_pool = await build_similarity_pool(
            db,
            music_anchors,
            rng,
            pool_k=pool_size,
            scale=anchor_scale,
            mode=search["mode"],
        )
        print(f"  Total pool: {len(similarity_pool)} unique entries")

    pool_probability = anchor_cfg.get("probability", 0.20)
    root = cfg["sounds_root"]

    def _rel(filepath):
        """Make path relative to sounds_root if possible."""
        if filepath.startswith(root):
            return filepath[len(root):]
        return filepath

    # --- Tide setup ---
    tide_cfg = cfg["tide"]
    tide_start_phase = float(rng.uniform(0, 2 * np.pi))

    # --- Generate section lengths ---
    sec_cfg = cfg["section_length"]
    overall_time = float(cfg["overall_time"])
    section_lengths = []
    total = 0.0
    while total < overall_time:
        length = _skewed_uniform(
            rng, sec_cfg["min"], sec_cfg["max"], _resolve_skew(sec_cfg)
        )
        section_lengths.append(length)
        total += length

    # Trim first and last to fit exactly
    overshoot = total - overall_time
    if overshoot > 0 and len(section_lengths) >= 2:
        trim_each = overshoot / 2.0
        section_lengths[0] = max(2.0, section_lengths[0] - trim_each)
        section_lengths[-1] = max(2.0, section_lengths[-1] - trim_each)
        # Recalc and fix any remaining overshoot
        total = sum(section_lengths)
        if total > overall_time:
            section_lengths[-1] = max(1.0, section_lengths[-1] - (total - overall_time))
    elif overshoot > 0 and len(section_lengths) == 1:
        section_lengths[0] = overall_time

    actual_total = sum(section_lengths)

    print(f"\nTarget: {overall_time:.0f}s ({overall_time / 60:.1f} min)")
    print(f"Generated {len(section_lengths)} sections, total {actual_total:.1f}s")
    print(f"Tide: speed={tide_cfg['speed']}s, "
          f"deep={tide_cfg['deep_weight']}, fast={tide_cfg['fast_weight']}")
    print("=" * 70)

    # --- Channel drift ---
    stream_cfg = cfg.get("streams", {})
    ch_drift = stream_cfg.get("channel_drift", {"min": 0.02, "max": 0.06})
    channel_phase = 0.0

    # --- Build sections ---
    source = random_entry(db, rng, search["scale"], search["mode"])
    sections = []
    start_time = 0.0
    t_start = time.perf_counter()

    for i, length in enumerate(section_lengths):
        # Tide at section midpoint
        mid_time = start_time + length / 2.0
        tide = compute_tide(mid_time, tide_cfg["speed"], tide_start_phase)

        # Channel drift
        channel_phase += _skewed_uniform(
            rng, ch_drift["min"], ch_drift["max"], _resolve_skew(ch_drift)
        )
        prob_a = 0.5 + 0.4 * float(np.sin(channel_phase * 2 * np.pi))

        # Destination type: pool or random
        if similarity_pool and rng.uniform() < pool_probability:
            dest = similarity_pool[int(rng.integers(0, len(similarity_pool)))]
            dest_type = "pool"
            tag = "  (pool)"
        else:
            dest = random_entry(db, rng, search["scale"], search["mode"])
            dest_type = "random"
            tag = ""

        # Section seed
        section_seed = int(rng.integers(0, 2**32))

        a_name = Path(source["file"]).stem[:25]
        b_name = Path(dest["file"]).stem[:25]
        label = tide_label(tide)

        print(
            f"[{i:3d}] {label} tide={tide:+.2f}  "
            f"{a_name} -> {b_name}{tag}  "
            f"len={length:.1f}s  @{start_time:.0f}s  ch={prob_a:.2f}"
        )

        sections.append({
            "seed": section_seed,
            "source": {
                "file": _rel(source["file"]),
                "time": round(float(source["start"]), 3),
            },
            "destination": {
                "file": _rel(dest["file"]),
                "time": round(float(dest["start"]), 3),
                "type": dest_type,
            },
            "length": round(float(length), 3),
            "start_time": round(float(start_time), 3),
            "tide": round(float(tide), 6),
            "channel": {"prob_a": round(float(prob_a), 4)},
        })

        start_time += length
        source = dest

    print(f"\n{'=' * 70}")
    print(f"Composed {len(sections)} sections, {actual_total:.0f}s total")
    print(f"Compose time: {(time.perf_counter() - t_start):.1f}s")

    # --- Assemble score ---
    blend_cfg = cfg.get("blend", {})
    boost_cfg = cfg.get("pool_boost", {})

    score = {
        "version": 2,
        "metadata": {
            "config_file": (str(config_path) if config_path else None),
            "master_seed": cfg["seed"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "similarity_pool_size": len(similarity_pool),
            "total_sections": len(sections),
            "total_duration_s": round(actual_total),
        },
        "render": {
            "sounds_root": root,
            "sample_rate": sr,
            "output_directory": cfg["output"]["directory"],
            "output_filename": cfg["output"]["filename"],
            "search": {
                "scale": search["scale"],
                "mode": search["mode"],
                "models": search["models"],
                "rerank_k": search["rerank_k"],
                "no_repeats": search.get("no_repeats", True),
            },
            "tide": {
                "deep_weight": tide_cfg["deep_weight"],
                "fast_weight": tide_cfg["fast_weight"],
                "speed": tide_cfg["speed"],
                "start_phase": round(float(tide_start_phase), 6),
            },
            "subdivision_length": cfg["subdivision_length"],
            "grain_step": cfg["grain_step"],
            "grain_overlap": cfg["grain_overlap"],
            "blend_fft_size": cfg["blend_fft_size"],
            "blend": {
                "taper_divisor": blend_cfg.get("taper_divisor", 16),
                "curve_power": blend_cfg.get("curve_power", 3.0),
                "phase_mode": blend_cfg.get("phase_mode", "magdist"),
            },
            "speed_range": cfg.get("speed_range", 0.3),
            "streams": {
                "mix_levels": stream_cfg.get("mix_levels", [0.7, 0.7]),
                "min_grains_per_stream": stream_cfg.get("min_grains_per_stream", 2),
            },
            "pool_boost": {
                "overlap_mult": boost_cfg.get("overlap_mult", 1.0),
                "grain_mult": boost_cfg.get("grain_mult", 1.0),
            },
            "mastering": cfg.get(
                "mastering",
                {
                    "per_section_peak": 0.9,
                    "final_peak": 0.9,
                    "fade_in": 3.0,
                    "fade_out": 3.0,
                },
            ),
        },
        "sections": sections,
    }

    return score


def save_score(score, path):
    """Write score to YAML."""
    with open(path, "w") as f:
        yaml.dump(
            score,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        )
    print(f"Wrote score: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Compose a tidal score from config")
    parser.add_argument("config", help="YAML config file")
    parser.add_argument(
        "-o", "--output", help="Score output path (default: <config_stem>_score.yaml)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    score = asyncio.run(compose(cfg, config_path=args.config))

    out_path = args.output or Path(args.config).stem + "_score.yaml"
    save_score(score, out_path)


if __name__ == "__main__":
    main()
