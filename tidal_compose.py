"""Tidal compose — read a YAML config, run the random walk + DB queries,
produce a deterministic score (YAML) that can be rendered without the database.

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


# ---------------------------------------------------------------------------
# Parameter generation from tide + config
# ---------------------------------------------------------------------------


def _skewed_uniform(rng, lo, hi, skew=1.0):
    """Draw from [lo, hi] with power-curve skew. skew=1 is uniform."""
    return lo + (hi - lo) * float(rng.uniform() ** skew)


def _jittered_loglerp(value_deep, value_fast, tide, jitter_sigma, rng):
    """loglerp(deep, fast, tide) * lognormal jitter."""
    base = float(loglerp(value_deep, value_fast, tide))
    if jitter_sigma > 0:
        base *= float(np.exp(rng.normal(0, jitter_sigma)))
    return base


def generate_tide_params(tide, rng, cfg):
    """Generate grain, overlap, transition_duration, n_fft from tide + config."""
    gc = cfg["grain"]
    grain = _jittered_loglerp(gc["deep"], gc["fast"], tide, gc.get("jitter", 0.1), rng)
    grain = float(np.clip(grain, gc["clip"][0], gc["clip"][1]))

    oc = cfg["overlap"]
    ext = oc.get("extreme", {})
    if ext and tide < ext.get("tide_threshold", 0.3) and rng.uniform() < ext.get("prob", 0.1):
        overlap = _jittered_loglerp(ext["deep"], ext["fast"], tide / ext["tide_threshold"],
                                    oc.get("jitter", 0.1), rng)
    else:
        overlap = _jittered_loglerp(oc["deep"], oc["fast"], tide, oc.get("jitter", 0.1), rng)
    overlap *= oc.get("boost", 1.0)
    overlap = float(np.clip(overlap, oc["clip"][0], oc["clip"][1]))

    tc = cfg["transition_duration"]
    trans_dur = _jittered_loglerp(tc["deep"], tc["fast"], tide, tc.get("jitter", 0.1), rng)
    trans_dur = float(np.clip(trans_dur, tc["clip"][0], tc["clip"][1]))

    # FFT band selection
    fc = cfg["fft"]
    n_fft = 2048  # fallback
    for band in fc["bands"]:
        lo, hi = band["tide"]
        if lo <= tide < hi or (hi == 1.0 and tide >= 1.0):
            n_fft = int(rng.choice(band["sizes"]))
            break

    return grain, overlap, trans_dur, n_fft


def compute_crossfade(tide_prev, tide_curr, cfg):
    """Compute crossfade params between two transitions."""
    xc = cfg["crossfade"]
    avg_tide = (tide_prev + tide_curr) / 2.0
    frac = float(loglerp(xc["fraction"]["deep"], xc["fraction"]["fast"], avg_tide))
    max_s = float(loglerp(xc["max_seconds"]["deep"], xc["max_seconds"]["fast"], avg_tide))
    return {"fraction": round(frac, 4), "max_seconds": round(max_s, 3)}


# ---------------------------------------------------------------------------
# Main compose loop
# ---------------------------------------------------------------------------


async def compose(cfg, config_path=None):
    """Run the compose stage: random walk + DB queries -> score dict."""
    rng = np.random.default_rng(cfg["seed"])
    sr = cfg["output"]["sample_rate"]

    # Load database
    search = cfg["search"]
    anchor_cfg = cfg.get("anchors", {})
    scales = list({search["scale"], anchor_cfg.get("search_scale", search["scale"])})
    modes = [search["mode"]]

    db = AudioDatabase(cfg["sounds_root"])
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=scales, modes=modes)
    print(f"  Loaded in {time.perf_counter() - t0:.1f}s")
    for key, idx in db.indexes.items():
        print(f"  {key}: {idx.n_vectors:,} vectors, {idx.dim}d, {len(idx.files):,} files")

    # Build similarity pool from anchors
    anchor_items = anchor_cfg.get("items", [])
    pool_k = anchor_cfg.get("similarity_pool_k", 250)
    anchor_scale = anchor_cfg.get("search_scale", "6s")

    similarity_pool = []
    if anchor_items:
        music_anchors = [(item["_abs_file"], item["time"]) for item in anchor_items]
        print(f"\nBuilding similarity pool from {len(anchor_items)} anchors ({anchor_scale} index):")
        similarity_pool = await build_similarity_pool(
            db, music_anchors, rng,
            pool_k=pool_k,
            scale=anchor_scale, mode=search["mode"],
        )
        print(f"  Total pool: {len(similarity_pool)} unique entries")

    # Anchor scheduling setup
    anchors = []
    for item in anchor_items:
        anchors.append({
            "file": item["_abs_file"],
            "rel_file": item["file"],
            "start": max(0.0, item["time"] - 0.5),
            "end": item["time"] + 0.5,
        })

    sched = anchor_cfg.get("scheduling", {})
    repeats = anchor_cfg.get("repeats_per_anchor", 5)
    anchor_queue = list(range(len(anchors))) * repeats
    rng.shuffle(anchor_queue)
    transitions_since_anchor = 0
    min_gap = sched.get("min_gap", 2)
    ramp_rate = sched.get("ramp_rate", 6.0)
    max_anchor_prob = sched.get("max_prob", 0.80)
    pool_prob = anchor_cfg.get("pool_prob", 0.20)

    if anchors:
        print(f"\nAnchors ({len(anchors)}, each ~{repeats}x):")
        for i, a in enumerate(anchors):
            print(f"  [{i}] {Path(a['file']).stem[:50]}  @ {a['start']:.1f}s")

    target_s = cfg["target_minutes"] * 60
    tide_adv = cfg["tide"].get("advance", {"min": 0.10, "max": 0.25})
    stream_cfg = cfg.get("streams", {})
    ch_drift = stream_cfg.get("channel_drift", {"min": 0.02, "max": 0.06})
    amp_center = stream_cfg.get("amplitude_center", 0.5)
    amp_range = stream_cfg.get("amplitude_range", 0.4)
    boost_cfg = cfg.get("anchor_boost", {})
    fft_cfg = cfg["fft"]
    min_steps = cfg.get("min_steps", 4)

    # Oscillator state
    tide_phase = 0.0
    channel_phase = 0.0
    total_estimated_s = 0.0
    pair_idx = 0
    transitions = []
    prev_tide = 0.5
    t_start = time.perf_counter()

    source = random_entry(db, rng, search["scale"], search["mode"])
    root = cfg["sounds_root"]

    def _rel(filepath):
        """Make path relative to sounds_root if possible."""
        if filepath.startswith(root):
            return filepath[len(root):]
        return filepath

    print(f"\nTarget: {cfg['target_minutes']} min ({target_s:.0f}s)")
    print("=" * 70)

    while total_estimated_s < target_s:
        # Advance tide
        tide_phase += _skewed_uniform(rng, tide_adv["min"], tide_adv["max"],
                                      tide_adv.get("skew", 1.0))
        tide = float((1.0 - np.cos(tide_phase * 2 * np.pi)) / 2.0)

        # Advance channel drift
        channel_phase += _skewed_uniform(rng, ch_drift["min"], ch_drift["max"],
                                         ch_drift.get("skew", 1.0))
        prob_a = amp_center + amp_range * np.sin(channel_phase * 2 * np.pi)

        # Destination type
        transitions_since_anchor += 1
        dest_type = "random"

        if anchor_queue and transitions_since_anchor >= min_gap:
            prob = min(max_anchor_prob, transitions_since_anchor / ramp_rate)
            if rng.uniform() < prob:
                dest_type = "anchor"

        if dest_type == "random" and similarity_pool and rng.uniform() < pool_prob:
            dest_type = "pool"

        # Generate START and END params (parameter slewing)
        g_start, ov_start, trans_dur, n_fft = generate_tide_params(tide, rng, cfg)
        g_end, ov_end, _, _ = generate_tide_params(tide, rng, cfg)

        # Anchor/pool boost
        anchor_idx = None
        if dest_type in ("anchor", "pool"):
            ov_min = boost_cfg.get("overlap_min", 8.0)
            g_mult = boost_cfg.get("grain_mult", 2.0)
            ov_start = max(ov_start, ov_min)
            ov_end = max(ov_end, ov_min)
            g_start *= g_mult
            g_end *= g_mult

        taper = max(4, n_fft // fft_cfg.get("taper_divisor", 16))
        grain_avg = (g_start + g_end) / 2.0
        ov_avg = (ov_start + ov_end) / 2.0
        hop_avg = grain_avg / ov_avg
        n_steps = max(min_steps, int(trans_dur / hop_avg))

        # Choose destination
        if dest_type == "anchor":
            anchor_idx = int(anchor_queue.pop())
            dest = anchors[anchor_idx]
            transitions_since_anchor = 0
            tag = f"  ~[{anchor_idx}]"
        elif dest_type == "pool":
            dest = similarity_pool[int(rng.integers(0, len(similarity_pool)))]
            tag = "  (pool)"
        else:
            dest = random_entry(db, rng, search["scale"], search["mode"])
            tag = ""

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
        print(
            f"\n[{pair_idx:3d}] {char} t={tide:.2f}  "
            f"{a_name} -> {b_name}{tag}\n"
            f"       grain={g_start:.1f}->{g_end:.1f}s  ov={ov_start:.1f}->{ov_end:.1f}x  "
            f"trans={trans_dur:.0f}s  steps={n_steps}  fft={n_fft}  ch={prob_a:.2f}"
        )

        # Run interpolation query
        t_query = time.perf_counter()
        try:
            path = await db.interpolate(
                source_a=(source["file"], source["start"]),
                source_b=(dest["file"], dest["start"]),
                n_steps=n_steps,
                models=search["models"],
                weights=search["weights"],
                pool_k=search["pool_k"],
                scale=search["scale"],
                mode=search["mode"],
                no_repeats=search.get("no_repeats", True),
            )
        except Exception as e:
            print(f"  QUERY ERROR: {e} -- skipping")
            source = dest
            continue
        query_time = time.perf_counter() - t_query
        print(f"  query: {query_time:.1f}s  ({len(path)} steps)", end="", flush=True)

        if not path:
            print(" -- empty, skipping")
            source = dest
            continue

        # Estimate duration for this transition
        est_dur = trans_dur  # rough estimate
        total_estimated_s += est_dur

        # Generate per-section seed for render-time randomness
        section_seed = int(rng.integers(0, 2**32))

        # Crossfade to next transition
        xfade = compute_crossfade(prev_tide, tide, cfg) if pair_idx > 0 else None

        # Build score transition entry
        transition = {
            "index": pair_idx,
            "seed": section_seed,
            "tide_phase": round(float(tide_phase), 6),
            "tide_value": round(float(tide), 6),
            "source": {
                "file": _rel(source["file"]),
                "start": round(float(source["start"]), 3),
                "end": round(float(source["end"]), 3),
            },
            "destination": {
                "file": _rel(dest["file"]),
                "start": round(float(dest["start"]), 3),
                "end": round(float(dest["end"]), 3),
            },
            "dest_type": dest_type,
            "grain_start": round(float(g_start), 3),
            "grain_end": round(float(g_end), 3),
            "overlap_start": round(float(ov_start), 3),
            "overlap_end": round(float(ov_end), 3),
            "transition_duration": round(float(trans_dur), 3),
            "n_fft": n_fft,
            "taper": taper,
            "channel_phase": round(float(channel_phase), 6),
            "channel_prob_a": round(float(prob_a), 4),
            "path": [
                {
                    "file": _rel(step["file"]),
                    "start": round(float(step["start"]), 3),
                    "end": round(float(step["end"]), 3),
                    "score": round(float(step.get("score", 0.0)), 4),
                    "t": round(float(step.get("t", 0.0)), 4),
                }
                for step in path
            ],
        }
        if anchor_idx is not None:
            transition["anchor_index"] = anchor_idx
        if xfade:
            transition["crossfade"] = xfade

        transitions.append(transition)

        elapsed = time.perf_counter() - t_start
        rate = total_estimated_s / elapsed if elapsed > 0 else 0
        remaining = (target_s - total_estimated_s) / rate if rate > 0 else float("inf")
        print(f"  est: {est_dur:.0f}s  total: {total_estimated_s:.0f}/{target_s:.0f}s  ETA: {remaining / 60:.0f}min")

        prev_tide = tide
        pair_idx += 1
        source = dest

    print(f"\n{'=' * 70}")
    print(f"Composed {pair_idx} transitions, ~{total_estimated_s:.0f}s estimated")
    print(f"Compose time: {(time.perf_counter() - t_start) / 60:.1f} minutes")

    # Assemble score
    speed_cfg = cfg.get("speed", {"min": 0.8, "max": 1.2})
    score = {
        "version": 1,
        "render": {
            "sounds_root": cfg["sounds_root"],
            "sample_rate": sr,
            "output_directory": cfg["output"]["directory"],
            "output_filename": cfg["output"]["filename"],
            "speed": {
                "min": speed_cfg.get("min", 0.8),
                "max": speed_cfg.get("max", 1.2),
                "skew": speed_cfg.get("skew", 1.0),
            },
            "streams": {
                "mix_levels": stream_cfg.get("mix_levels", [0.7, 0.7]),
                "min_grains_per_stream": stream_cfg.get("min_grains_per_stream", 2),
            },
            "fft": {
                "curve_power": fft_cfg.get("curve_power", 3.0),
                "phase_mode": fft_cfg.get("phase_mode", "magdist"),
                "taper_divisor": fft_cfg.get("taper_divisor", 16),
            },
            "crossfade": cfg.get("crossfade", {
                "fraction": {"deep": 0.20, "fast": 0.08},
                "max_seconds": {"deep": 4.0, "fast": 0.5},
            }),
            "mastering": cfg.get("mastering", {
                "per_transition_peak": 0.9,
                "final_peak": 0.9,
                "fade_in": 3.0,
                "fade_out": 3.0,
            }),
        },
        "compose": {
            "config_file": str(config_path) if config_path else None,
            "master_seed": cfg["seed"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "similarity_pool_size": len(similarity_pool),
            "total_transitions": len(transitions),
            "estimated_duration_s": round(total_estimated_s),
        },
        "transitions": transitions,
    }

    return score


def save_score(score, path):
    """Write score to YAML."""
    with open(path, "w") as f:
        yaml.dump(score, f, default_flow_style=False, sort_keys=False,
                  allow_unicode=True, width=120)
    print(f"Wrote score: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Compose a tidal score from config")
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("-o", "--output", help="Score output path (default: <config_stem>_score.yaml)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    score = asyncio.run(compose(cfg, config_path=args.config))

    out_path = args.output or Path(args.config).stem + "_score.yaml"
    save_score(score, out_path)


if __name__ == "__main__":
    main()
