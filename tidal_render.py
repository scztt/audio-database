"""Tidal render — read a score (YAML), render audio grains with deterministic
per-section randomness (varispeed, channel assignment), produce WAV.

No database needed. Each section's seed guarantees identical output on re-render.

Usage:
    python tidal_render.py tidal_config_score.yaml [-o output.wav]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from tidal_engine import (
    load_window,
    loglerp,
    make_blend_fn,
    render_two_streams,
    spectral_ola,
)


# ---------------------------------------------------------------------------
# Score loading
# ---------------------------------------------------------------------------


def load_score(path):
    """Parse a score YAML."""
    with open(path) as f:
        score = yaml.safe_load(f)
    if "transitions" not in score:
        raise ValueError("Score YAML missing 'transitions' key")
    if "render" not in score:
        raise ValueError("Score YAML missing 'render' key")
    return score


# ---------------------------------------------------------------------------
# Per-transition rendering
# ---------------------------------------------------------------------------


def render_transition(trans, render_cfg):
    """Render one transition section deterministically from its seed.

    Returns audio array or None if too few grains.
    """
    sr = render_cfg["sample_rate"]
    root = render_cfg["sounds_root"]
    speed_cfg = render_cfg.get("speed", {"min": 0.8, "max": 1.2})
    stream_cfg = render_cfg.get("streams", {})
    fft_cfg = render_cfg.get("fft", {})
    mastering = render_cfg.get("mastering", {})

    speed_min = speed_cfg.get("min", 0.8)
    speed_max = speed_cfg.get("max", 1.2)
    speed_skew = speed_cfg.get("skew", 1.0)
    min_grains = stream_cfg.get("min_grains_per_stream", 2)
    mix_a, mix_b = stream_cfg.get("mix_levels", [0.7, 0.7])
    prob_a = trans["channel_prob_a"]

    grain_start = trans["grain_start"]
    grain_end = trans["grain_end"]
    ov_start = trans["overlap_start"]
    ov_end = trans["overlap_end"]
    n_fft = trans["n_fft"]
    taper = trans["taper"]
    path = trans["path"]

    if not path:
        return None

    # Per-section deterministic RNG
    rng = np.random.default_rng(trans["seed"])

    segs_a, ovs_a = [], []
    segs_b, ovs_b = [], []

    for i, step in enumerate(path):
        t_local = i / max(len(path) - 1, 1)

        # Slew grain size and overlap
        grain_i = grain_start + (grain_end - grain_start) * t_local
        ov_i = ov_start + (ov_end - ov_start) * t_local

        # Draw speed (deterministic from section seed)
        if speed_skew != 1.0:
            speed = speed_min + (speed_max - speed_min) * float(rng.uniform() ** speed_skew)
        else:
            speed = float(rng.uniform(speed_min, speed_max))

        # Draw stream assignment (deterministic from section seed)
        goes_to_a = rng.uniform() < prob_a

        # Resolve absolute path
        fpath = step["file"]
        if not fpath.startswith("/"):
            fpath = root + fpath

        center = (step["start"] + step["end"]) / 2.0
        try:
            seg = load_window(fpath, center, window_s=grain_i, sr=sr, speed=speed)
        except Exception:
            continue
        if len(seg) < 100:
            continue

        actual_dur_s = len(seg) / sr
        overlap_s = actual_dur_s * (1.0 - 1.0 / ov_i)

        if goes_to_a:
            segs_a.append(seg)
            ovs_a.append(overlap_s)
        else:
            segs_b.append(seg)
            ovs_b.append(overlap_s)

    total_grains = len(segs_a) + len(segs_b)
    if total_grains < 2:
        return None

    # If one stream got < min_grains, dump everything into the other
    if len(segs_a) < min_grains and len(segs_b) >= min_grains:
        segs_b.extend(segs_a)
        ovs_b.extend(ovs_a)
        segs_a, ovs_a = [], []
    elif len(segs_b) < min_grains and len(segs_a) >= min_grains:
        segs_a.extend(segs_b)
        ovs_a.extend(ovs_b)
        segs_b, ovs_b = [], []

    # Build blend functions
    curve_power = fft_cfg.get("curve_power", 3.0)
    phase_mode = fft_cfg.get("phase_mode", "magdist")
    fn_up = make_blend_fn("up", n_fft, taper)
    fn_down = make_blend_fn("down", n_fft, taper)

    # Render two streams
    rendered = render_two_streams(
        segs_a, ovs_a, segs_b, ovs_b,
        fn_up, fn_down, sr,
    )

    # Per-transition peak normalize
    peak_target = mastering.get("per_transition_peak", 0.9)
    peak = np.abs(rendered).max()
    if peak > 0:
        rendered = rendered * (peak_target / peak)

    return rendered


# ---------------------------------------------------------------------------
# Full render pipeline
# ---------------------------------------------------------------------------


def render(score, output_override=None):
    """Render all transitions from a score, concatenate, write WAV."""
    render_cfg = score["render"]
    sr = render_cfg["sample_rate"]
    mastering = render_cfg.get("mastering", {})
    transitions = score["transitions"]

    out_dir = Path(render_cfg.get("output_directory", "."))
    out_dir.mkdir(exist_ok=True)
    out_name = output_override or render_cfg.get("output_filename", "output.wav")
    out_path = out_dir / out_name

    print(f"Rendering {len(transitions)} transitions @ {sr}Hz")
    print(f"Output: {out_path}")
    print("=" * 70)

    all_audio = []
    all_tides = []
    t_start = time.perf_counter()

    for trans in transitions:
        idx = trans["index"]
        tide = trans["tide_value"]
        a_name = Path(trans["source"]["file"]).stem[:25]
        b_name = Path(trans["destination"]["file"]).stem[:25]
        dest_type = trans.get("dest_type", "random")
        tag = ""
        if dest_type == "anchor":
            tag = f"  ~[{trans.get('anchor_index', '?')}]"
        elif dest_type == "pool":
            tag = "  (pool)"

        print(f"[{idx:3d}] t={tide:.2f}  {a_name} -> {b_name}{tag}  "
              f"({len(trans['path'])} steps)", end="", flush=True)

        t_render = time.perf_counter()
        rendered = render_transition(trans, render_cfg)
        render_time = time.perf_counter() - t_render

        if rendered is None or len(rendered) == 0:
            print(f"  -- skipped (no grains)")
            continue

        dur_s = len(rendered) / sr
        all_audio.append(rendered)
        all_tides.append(tide)
        print(f"  {render_time:.1f}s  dur={dur_s:.1f}s")

    if not all_audio:
        print("No audio rendered!")
        return

    # Concatenate with crossfade params from score
    print(f"\n{'=' * 70}")
    print(f"Rendered {len(all_audio)} transitions, concatenating...")

    final = all_audio[0]
    for i in range(1, len(all_audio)):
        seg = all_audio[i]
        trans = transitions[i] if i < len(transitions) else {}
        xfade_cfg = trans.get("crossfade")

        if xfade_cfg:
            frac = xfade_cfg["fraction"]
            max_xfade_s = xfade_cfg["max_seconds"]
        else:
            # Fallback: compute from tide values
            avg_tide = (all_tides[i - 1] + all_tides[i]) / 2.0
            frac = float(loglerp(0.20, 0.08, avg_tide))
            max_xfade_s = float(loglerp(4.0, 0.5, avg_tide))

        shorter = min(len(final), len(seg))
        xfade_n = min(int(shorter * frac), int(max_xfade_s * sr))
        ov = min(xfade_n, len(final), len(seg) - 1)

        if ov > 0:
            fade_out = np.linspace(1, 0, ov, dtype=np.float32)
            fade_in = np.linspace(0, 1, ov, dtype=np.float32)
            xfade_region = final[-ov:] * fade_out + seg[:ov] * fade_in
            final = np.concatenate([final[:-ov], xfade_region, seg[ov:]])
        else:
            final = np.concatenate([final, seg])

    # Final fade in/out
    fade_in_s = mastering.get("fade_in", 3.0)
    fade_out_s = mastering.get("fade_out", 3.0)
    fade_in_n = min(int(fade_in_s * sr), len(final) // 4)
    fade_out_n = min(int(fade_out_s * sr), len(final) // 4)
    if fade_in_n > 0:
        final[:fade_in_n] *= np.linspace(0, 1, fade_in_n, dtype=np.float32)
    if fade_out_n > 0:
        final[-fade_out_n:] *= np.linspace(1, 0, fade_out_n, dtype=np.float32)

    # Final peak normalize
    final_peak = mastering.get("final_peak", 0.9)
    peak = np.abs(final).max()
    if peak > 0:
        final = final * (final_peak / peak)

    sf.write(str(out_path), final, sr)
    total_time = time.perf_counter() - t_start
    print(f"\nWrote {out_path}  ({len(final) / sr / 60:.1f} minutes)")
    print(f"Render time: {total_time / 60:.1f} minutes")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Render a tidal score to WAV")
    parser.add_argument("score", help="Score YAML file")
    parser.add_argument("-o", "--output", help="Output WAV path (overrides score)")
    args = parser.parse_args()

    score = load_score(args.score)
    render(score, output_override=args.output)


if __name__ == "__main__":
    main()
