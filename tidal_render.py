"""Tidal render — read a score (YAML), re-query the database for interpolation
paths, render audio grains with deterministic per-section randomness, produce WAV.

Each transition's seed controls varispeed and channel assignment, so re-rendering
the same score produces identical output. The database is needed to resolve
interpolation paths from source/dest pairs.

Usage:
    python tidal_render.py tidal_config_score.yaml [-o output.wav]
"""

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from audiodb.database import AudioDatabase
from tidal_engine import (
    load_window,
    loglerp,
    make_blend_fn,
    render_two_streams,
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


def _parse_models(search_cfg):
    """Extract model names and weights from score's models dict.

    Score format:  models: {vggish: 0.5, mel: 0.5}
    Returns:       (["vggish", "mel"], [0.5, 0.5])
    """
    models_dict = search_cfg["models"]
    names = list(models_dict.keys())
    weights = list(models_dict.values())
    return names, weights


# ---------------------------------------------------------------------------
# Per-transition rendering
# ---------------------------------------------------------------------------


def render_transition(trans, path, render_cfg):
    """Render one transition deterministically from its seed + path.

    Returns audio array or None if too few grains.
    """

    sr = render_cfg["sample_rate"]
    root = render_cfg["sounds_root"]
    speed_range = render_cfg.get("speed_range", 0.3)
    stream_cfg = render_cfg.get("streams", {})
    mastering = render_cfg.get("mastering", {})

    min_grains = stream_cfg.get("min_grains_per_stream", 2)

    gd = trans["grain_duration"]
    go = trans["grain_overlap"]
    grain_start = gd["start"]
    grain_end = gd["end"]
    ov_start = go["start"]
    ov_end = go["end"]

    blend = trans["blend"]
    n_fft = blend["fft_size"]
    taper = blend["taper"]

    channel = trans.get("channel", {})
    prob_a = channel.get("prob_a", 0.5)

    if not path:
        return None

    # Per-section deterministic RNG
    rng = np.random.default_rng(trans["seed"])

    segs_a, ovs_a = [], []
    segs_b, ovs_b = [], []

    for i, step in enumerate(path):
        t_local = i / max(len(path) - 1, 1)

        grain_i = grain_start + (grain_end - grain_start) * t_local
        ov_i = ov_start + (ov_end - ov_start) * t_local

        # Draw speed: pow(2, uniform(-range, +range))
        speed = float(2.0 ** rng.uniform(-speed_range, speed_range))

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

    # If one stream got < min_grains, merge into the other
    if len(segs_a) < min_grains and len(segs_b) >= min_grains:
        segs_b.extend(segs_a)
        ovs_b.extend(ovs_a)
        segs_a, ovs_a = [], []
    elif len(segs_b) < min_grains and len(segs_a) >= min_grains:
        segs_a.extend(segs_b)
        ovs_a.extend(ovs_b)
        segs_b, ovs_b = [], []

    fn_up = make_blend_fn("up", n_fft, taper)
    fn_down = make_blend_fn("down", n_fft, taper)

    rendered = render_two_streams(
        segs_a,
        ovs_a,
        segs_b,
        ovs_b,
        fn_up,
        fn_down,
        sr,
    )

    # Per-transition peak normalize
    peak_target = mastering.get("per_transition_peak", 0.9)
    peak = np.abs(rendered).max()
    if peak > 0:
        rendered = rendered * (peak_target / peak)

    return rendered


# ---------------------------------------------------------------------------
# Markdown log
# ---------------------------------------------------------------------------


def _fmt_time(seconds):
    """Format seconds as M:SS."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m}:{s:02d}"


def _write_log(log_path, log_entries, playback_offsets, root, score):
    """Write a markdown log with per-section playlists."""
    meta = score.get("metadata", {})
    lines = [
        "# Tidal Render Log",
        "",
        f"- **Seed:** {meta.get('master_seed', '?')}",
        f"- **Transitions:** {len(log_entries)}",
        f"- **Config:** {meta.get('config_file', '?')}",
        "",
    ]

    for idx, (trans_i, tide, dest_type, path, dur_s) in enumerate(log_entries):
        offset = playback_offsets[idx] if idx < len(playback_offsets) else 0.0
        pool_tag = " (pool)" if dest_type == "pool" else ""

        lines.append(
            f"## [{trans_i}] {_fmt_time(offset)}"
            f" — {dur_s:.1f}s{pool_tag}  tide={tide:.2f}"
        )
        lines.append("")
        lines.append("| time | dur | file | @ |")
        lines.append("|------|-----|------|---|")

        grain_offset = 0.0
        for step in path:
            f = step["file"]
            # Make relative to root if absolute
            if f.startswith(root):
                f = f[len(root) :]
            start = step["start"]
            end = step["end"]
            step_dur = end - start
            lines.append(
                f"| {_fmt_time(offset + grain_offset)}"
                f" | {step_dur:.1f}s"
                f" | {f}"
                f" | {start:.1f}s |"
            )
            grain_offset += step_dur

        lines.append("")

    with open(log_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote log: {log_path}")


# ---------------------------------------------------------------------------
# Full render pipeline
# ---------------------------------------------------------------------------


async def render(score, output_override=None):
    """Render all transitions from a score, concatenate, write WAV."""
    render_cfg = score["render"]
    sr = render_cfg["sample_rate"]
    mastering = render_cfg.get("mastering", {})
    transitions = score["transitions"]
    search = render_cfg["search"]

    # Parse models dict -> lists for db calls
    model_names, model_weights = _parse_models(search)

    out_dir = Path(render_cfg.get("output_directory", "."))
    out_dir.mkdir(exist_ok=True)
    out_name = output_override or render_cfg.get("output_filename", "output.wav")
    out_path = out_dir / out_name

    # Load database for interpolation queries
    root = render_cfg["sounds_root"]
    db = AudioDatabase(root)
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=[search["scale"]], modes=[search["mode"]])
    print(f"  Loaded in {time.perf_counter() - t0:.1f}s")
    for key, idx in db.indexes.items():
        print(
            f"  {key}: {idx.n_vectors:,} vectors, "
            f"{idx.dim}d, {len(idx.files):,} files"
        )

    print(f"\nRendering {len(transitions)} transitions @ {sr}Hz")
    print(f"Output: {out_path}")
    print("=" * 70)

    all_audio = []
    all_tides = []
    log_entries = []  # (trans_index, tide, dest_type, path, dur_s)
    t_start = time.perf_counter()

    for i, trans in enumerate(transitions):
        tide = trans["tide"]
        src = trans["source"]
        dst = trans["destination"]
        blend = trans["blend"]
        a_name = Path(src["file"]).stem[:25]
        b_name = Path(dst["file"]).stem[:25]
        dest_type = dst.get("type", "random")
        tag = "  (pool)" if dest_type == "pool" else ""

        # Re-query interpolation path from DB
        src_file = src["file"] if src["file"].startswith("/") else root + src["file"]
        dst_file = dst["file"] if dst["file"].startswith("/") else root + dst["file"]

        print(
            f"[{i:3d}] t={tide:.2f}  " f"{a_name} -> {b_name}{tag}", end="", flush=True
        )

        try:
            path = await db.interpolate(
                source_a=(src_file, src["time"]),
                source_b=(dst_file, dst["time"]),
                n_steps=blend["steps"],
                models=model_names,
                weights=model_weights,
                pool_k=search["rerank_k"],
                scale=search["scale"],
                mode=search["mode"],
                no_repeats=search.get("no_repeats", True),
            )
        except Exception as e:
            print(f"  QUERY ERROR: {e} -- skipping")
            continue

        if not path:
            print("  -- empty path, skipping")
            continue

        print(f"  ({len(path)} steps)", end="", flush=True)

        t_render = time.perf_counter()
        rendered = render_transition(trans, path, render_cfg)
        render_time = time.perf_counter() - t_render

        if rendered is None or len(rendered) == 0:
            print("  -- skipped (no grains)")
            continue

        dur_s = len(rendered) / sr
        all_audio.append(rendered)
        all_tides.append(tide)
        log_entries.append((i, tide, dest_type, path, dur_s))
        print(f"  {render_time:.1f}s  dur={dur_s:.1f}s")

    if not all_audio:
        print("No audio rendered!")
        return

    # Concatenate with tide-derived crossfades, tracking playback offsets
    print(f"\n{'=' * 70}")
    print(f"Rendered {len(all_audio)} transitions, concatenating...")

    playback_offsets = [0.0]  # start time of each transition in final mix
    final = all_audio[0]
    for i in range(1, len(all_audio)):
        seg = all_audio[i]
        avg_tide = (all_tides[i - 1] + all_tides[i]) / 2.0

        # Crossfade derived from tide
        frac = float(loglerp(0.20, 0.08, avg_tide))
        max_xfade_s = float(loglerp(4.0, 0.5, avg_tide))

        shorter = min(len(final), len(seg))
        xfade_n = min(int(shorter * frac), int(max_xfade_s * sr))
        ov = min(xfade_n, len(final), len(seg) - 1)

        playback_offsets.append((len(final) - ov) / sr)

        if ov > 0:
            fade_out = np.linspace(1, 0, ov, dtype=np.float32)
            fade_in = np.linspace(0, 1, ov, dtype=np.float32)
            xfade = final[-ov:] * fade_out + seg[:ov] * fade_in
            final = np.concatenate([final[:-ov], xfade, seg[ov:]])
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
    print(f"\nWrote {out_path}  " f"({len(final) / sr / 60:.1f} minutes)")
    print(f"Render time: {total_time / 60:.1f} minutes")

    # Write markdown log
    log_path = out_path.with_suffix(".md")
    _write_log(log_path, log_entries, playback_offsets, root, score)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Render a tidal score to WAV")
    parser.add_argument("score", help="Score YAML file")
    parser.add_argument("-o", "--output", help="Output WAV path (overrides score)")
    args = parser.parse_args()

    score = load_score(args.score)
    asyncio.run(render(score, output_override=args.output))


if __name__ == "__main__":
    main()
