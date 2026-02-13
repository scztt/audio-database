"""Tidal compose — read a YAML config, run the random walk + DB queries,
produce a lean score (YAML) with transition structure and parameters.

The score does NOT contain interpolation paths — the renderer re-queries
the database using the source/dest/search settings. This keeps the score
small and human-editable.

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
from tidal_engine import build_similarity_pool, loglerp, random_entry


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
    """Extract model names and weights from config's models dict.

    Config format:  models: {vggish: 0.5, mel: 0.5}
    Returns:        (["vggish", "mel"], [0.5, 0.5])
    """
    models_dict = search_cfg["models"]
    names = list(models_dict.keys())
    weights = list(models_dict.values())
    return names, weights


# ---------------------------------------------------------------------------
# Parameter generation from tide + config
# ---------------------------------------------------------------------------


def _resolve_skew(cfg_dict):
    """Compute skew exponent from {min, max, mid} or return explicit skew.

    If 'mid' is present, reverse-engineer skew so the median of the
    distribution equals mid:  skew = log((mid-min)/(max-min)) / log(0.5).
    If mid == (min+max)/2, skew = 1 (uniform).  mid closer to min → skew > 1.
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


def _jittered_loglerp(value_deep, value_fast, tide, jitter, rng):
    """loglerp(deep, fast, tide) * pow(2, uniform(-jitter, +jitter)).

    jitter is in octaves: 0.15 ≈ ±10% variation, 1.0 = ±1 octave.
    """
    base = float(loglerp(value_deep, value_fast, tide))
    if jitter > 0:
        base *= float(2.0 ** rng.uniform(-jitter, jitter))
    return base


def generate_tide_params(tide, rng, cfg):
    """Generate grain, overlap, section_duration, n_fft from tide."""
    gc = cfg["grain_duration"]
    grain = _jittered_loglerp(gc["deep"], gc["fast"], tide, gc.get("jitter", 0.1), rng)
    grain = float(np.clip(grain, gc["clip"][0], gc["clip"][1]))

    oc = cfg["grain_overlap"]
    ext = oc.get("extreme", {})
    if (
        ext
        and tide < ext.get("tide_threshold", 0.3)
        and rng.uniform() < ext.get("prob", 0.1)
    ):
        overlap = _jittered_loglerp(
            ext["deep"],
            ext["fast"],
            tide / ext["tide_threshold"],
            oc.get("jitter", 0.1),
            rng,
        )
    else:
        overlap = _jittered_loglerp(
            oc["deep"], oc["fast"], tide, oc.get("jitter", 0.1), rng
        )
    overlap *= oc.get("boost", 1.0)
    overlap = float(np.clip(overlap, oc["clip"][0], oc["clip"][1]))

    tc = cfg["section_duration"]
    trans_dur = _jittered_loglerp(
        tc["deep"], tc["fast"], tide, tc.get("jitter", 0.1), rng
    )
    trans_dur = float(np.clip(trans_dur, tc["clip"][0], tc["clip"][1]))

    # FFT band selection
    bc = cfg["blend"]
    n_fft = 2048  # fallback
    for band in bc["bands"]:
        lo, hi = band["tide"]
        if lo <= tide < hi or (hi == 1.0 and tide >= 1.0):
            n_fft = int(rng.choice(band["sizes"]))
            break

    return grain, overlap, trans_dur, n_fft


# ---------------------------------------------------------------------------
# Main compose loop
# ---------------------------------------------------------------------------


async def compose(cfg, config_path=None):
    """Run the compose stage: random walk + DB queries -> score dict."""
    rng = np.random.default_rng(cfg["seed"])
    sr = cfg["output"]["sample_rate"]

    # Parse search config
    search = cfg["search"]
    model_names, model_weights = _parse_models(search)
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

    target_s = cfg["target_minutes"] * 60
    tide_adv = cfg["tide"].get("advance", {"min": 0.10, "max": 0.25})
    stream_cfg = cfg.get("streams", {})
    ch_drift = stream_cfg.get("channel_drift", {"min": 0.02, "max": 0.06})
    bal_center = 0.5
    bal_range = 0.4
    boost_cfg = cfg.get("pool_boost", {})
    blend_cfg = cfg["blend"]
    min_steps = cfg.get("min_steps", 4)

    # Oscillator state
    tide_phase = 0.0
    channel_phase = 0.0
    total_estimated_s = 0.0
    pair_idx = 0
    transitions = []
    t_start = time.perf_counter()

    source = random_entry(db, rng, search["scale"], search["mode"])
    root = cfg["sounds_root"]

    def _rel(filepath):
        """Make path relative to sounds_root if possible."""
        if filepath.startswith(root):
            return filepath[len(root) :]
        return filepath

    print(f"\nTarget: {cfg['target_minutes']} min ({target_s:.0f}s)")
    print("=" * 70)

    while total_estimated_s < target_s:
        # Advance tide
        tide_phase += _skewed_uniform(
            rng, tide_adv["min"], tide_adv["max"], _resolve_skew(tide_adv)
        )
        tide = float((1.0 - np.cos(tide_phase * 2 * np.pi)) / 2.0)

        # Advance channel drift
        channel_phase += _skewed_uniform(
            rng, ch_drift["min"], ch_drift["max"], _resolve_skew(ch_drift)
        )
        prob_a = bal_center + bal_range * np.sin(channel_phase * 2 * np.pi)

        # Destination type: pool or random
        if similarity_pool and rng.uniform() < pool_probability:
            dest_type = "pool"
        else:
            dest_type = "random"

        # Generate START and END params (parameter slewing)
        g_start, ov_start, trans_dur, n_fft = generate_tide_params(tide, rng, cfg)
        g_end, ov_end, _, _ = generate_tide_params(tide, rng, cfg)

        # Pool boost: denser grains when drawing from pool
        if dest_type == "pool":
            ov_min = boost_cfg.get("overlap_min", 8.0)
            g_mult = boost_cfg.get("grain_mult", 2.0)
            ov_start = max(ov_start, ov_min)
            ov_end = max(ov_end, ov_min)
            g_start *= g_mult
            g_end *= g_mult

        taper = max(4, n_fft // blend_cfg.get("taper_divisor", 16))
        grain_avg = (g_start + g_end) / 2.0
        ov_avg = (ov_start + ov_end) / 2.0
        hop_avg = grain_avg / ov_avg
        n_steps = max(min_steps, int(trans_dur / hop_avg))

        # Choose destination
        if dest_type == "pool":
            dest = similarity_pool[int(rng.integers(0, len(similarity_pool)))]
            tag = "  (pool)"
        else:
            dest = random_entry(db, rng, search["scale"], search["mode"])
            tag = ""

        # Verify the query works before committing
        t_query = time.perf_counter()
        try:
            path = await db.interpolate(
                source_a=(source["file"], source["start"]),
                source_b=(dest["file"], dest["start"]),
                n_steps=n_steps,
                models=model_names,
                weights=model_weights,
                pool_k=search["rerank_k"],
                scale=search["scale"],
                mode=search["mode"],
                no_repeats=search.get("no_repeats", True),
            )
        except Exception as e:
            print(f"  QUERY ERROR: {e} -- skipping")
            source = dest
            continue

        if not path:
            print(" -- empty, skipping")
            source = dest
            continue

        query_time = time.perf_counter() - t_query
        actual_steps = len(path)

        # Character label
        if tide < 0.2:
            char = "#### DEEP"
        elif tide < 0.4:
            char = "###  rising"
        elif tide < 0.6:
            char = "##   surface"
        elif tide < 0.8:
            char = "#    falling"
        else:
            char = ".    FAST"

        a_name = Path(source["file"]).stem[:25]
        b_name = Path(dest["file"]).stem[:25]

        # Estimate duration
        est_dur = trans_dur
        total_estimated_s += est_dur

        # Per-section seed for render-time randomness
        section_seed = int(rng.integers(0, 2**32))

        print(
            f"\n[{pair_idx:3d}] {char} t={tide:.2f}  "
            f"{a_name} -> {b_name}{tag}\n"
            f"       grain={g_start:.1f}->{g_end:.1f}s  "
            f"ov={ov_start:.1f}->{ov_end:.1f}x  "
            f"trans={trans_dur:.0f}s  steps={actual_steps}  "
            f"fft={n_fft}  ch={prob_a:.2f}"
        )
        print(
            f"  query: {query_time:.1f}s  "
            f"est: {est_dur:.0f}s  "
            f"total: {total_estimated_s:.0f}/{target_s:.0f}s"
        )

        # Build lean score transition entry
        src_time = round(float(source["start"]), 3)
        dst_time = round(float(dest["start"]), 3)

        destination = {
            "file": _rel(dest["file"]),
            "time": dst_time,
            "type": dest_type,
        }

        transition = {
            "seed": section_seed,
            "tide": round(float(tide), 6),
            "source": {
                "file": _rel(source["file"]),
                "time": src_time,
            },
            "destination": destination,
            "grain_duration": {
                "start": round(float(g_start), 3),
                "end": round(float(g_end), 3),
            },
            "grain_overlap": {
                "start": round(float(ov_start), 3),
                "end": round(float(ov_end), 3),
            },
            "blend": {
                "type": "updown",
                "fft_size": n_fft,
                "taper": taper,
                "duration": round(float(trans_dur), 3),
                "steps": n_steps,
            },
            "channel": {
                "phase": round(float(channel_phase), 4),
                "prob_a": round(float(prob_a), 4),
            },
        }

        transitions.append(transition)
        pair_idx += 1
        source = dest

    print(f"\n{'=' * 70}")
    print(f"Composed {pair_idx} transitions, " f"~{total_estimated_s:.0f}s estimated")
    print(f"Compose time: " f"{(time.perf_counter() - t_start) / 60:.1f} minutes")

    # Assemble score
    speed_range = cfg.get("speed_range", 0.3)
    score = {
        "version": 1,
        "metadata": {
            "config_file": (str(config_path) if config_path else None),
            "master_seed": cfg["seed"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "similarity_pool_size": len(similarity_pool),
            "total_transitions": len(transitions),
            "estimated_duration_s": round(total_estimated_s),
        },
        "render": {
            "sounds_root": cfg["sounds_root"],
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
            "speed_range": speed_range,
            "blend": {
                "curve_power": blend_cfg.get("curve_power", 3.0),
                "phase_mode": blend_cfg.get("phase_mode", "magdist"),
            },
            "streams": {
                "mix_levels": stream_cfg.get("mix_levels", [0.7, 0.7]),
                "min_grains_per_stream": stream_cfg.get("min_grains_per_stream", 2),
            },
            "mastering": cfg.get(
                "mastering",
                {
                    "per_transition_peak": 0.9,
                    "final_peak": 0.9,
                    "fade_in": 3.0,
                    "fade_out": 3.0,
                },
            ),
        },
        "transitions": transitions,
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
