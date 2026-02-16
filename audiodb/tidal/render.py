"""Tidal render v2 — subdivisions, grain lists, stereo output.

Reads a v2 score (with pre-computed subdivisions), builds a grain list,
queries the DB for interpolation paths, and renders stereo audio with
cepstral wipe blending.

Usage:
    audio-db tidal render score.yaml [-o output.wav]
"""

import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from ..database import AudioDatabase
from .engine import (
    load_window,
    make_blend_fn,
    spectral_ola,
)


# ---------------------------------------------------------------------------
# Score loading
# ---------------------------------------------------------------------------


def load_score(path):
    """Parse a score YAML."""
    with open(path) as f:
        score = yaml.safe_load(f)
    if "sections" not in score:
        raise ValueError("Score YAML missing 'sections' key")
    if "render" not in score:
        raise ValueError("Score YAML missing 'render' key")
    return score


def _parse_models(search_cfg):
    """Extract model names and weights from score's models dict."""
    models_dict = search_cfg["models"]
    names = list(models_dict.keys())
    weights = list(models_dict.values())
    return names, weights


# ---------------------------------------------------------------------------
# Grain list generation
# ---------------------------------------------------------------------------


def build_grain_list(subdivisions):
    """Build a list of all grains from subdivisions.

    Each grain has: time (within section), duration, fft_size, taper.
    Grain times are placed at grain_step intervals, linearly ramped
    within each subdivision.  Duration = grain_step * grain_overlap.

    Returns list of grain dicts.
    """
    grains = []

    for si, sub in enumerate(subdivisions):
        offset = sub["offset"]
        length = sub["length"]
        gs_start = sub["grain_step"]["start"]
        gs_end = sub["grain_step"]["end"]
        ov_start = sub["grain_overlap"]["start"]
        ov_end = sub["grain_overlap"]["end"]
        fft_size = sub["fft_size"]
        taper = sub["taper"]

        t = 0.0  # time within subdivision
        while t < length:
            # Local fraction within subdivision
            frac = t / length if length > 0 else 0.0

            # Linearly interpolate grain_step and overlap
            gs = gs_start + (gs_end - gs_start) * frac
            ov = ov_start + (ov_end - ov_start) * frac

            grain_duration = gs * ov

            grains.append(
                {
                    "time": offset + t,
                    "duration": grain_duration,
                    "grain_step": gs,
                    "overlap_factor": ov,
                    "fft_size": fft_size,
                    "taper": taper,
                    "subdivision_index": si,
                }
            )

            t += gs

    return grains


# ---------------------------------------------------------------------------
# Per-section rendering
# ---------------------------------------------------------------------------


def render_section(section, path, grains, render_cfg):
    """Render one section: load grains, blend, produce stereo audio.

    Returns (samples, 2) stereo array or None.
    """
    sr = render_cfg["sample_rate"]
    root = render_cfg["sounds_root"]
    speed_cfg = render_cfg.get("speed_range", 0.3)
    stream_cfg = render_cfg.get("streams", {})
    blend_cfg = render_cfg.get("blend", {})
    mastering = render_cfg.get("mastering", {})
    boost_cfg = render_cfg.get("pool_boost", {})

    min_grains_per_stream = stream_cfg.get("min_grains_per_stream", 2)
    mix_levels = stream_cfg.get("mix_levels", [0.7, 0.7])
    curve_power = blend_cfg.get("curve_power", 3.0)
    phase_mode = blend_cfg.get("phase_mode", "magdist")
    rms_correction = blend_cfg.get("rms_correction", False)

    prob_a = section.get("channel", {}).get("prob_a", 0.5)
    dest_type = section["destination"].get("type", "random")

    if not path or not grains:
        return None

    # Per-section deterministic RNG
    rng = np.random.default_rng(section["seed"])

    # Map grain index to path step (grains may exceed path length)
    n_grains = len(grains)
    n_steps = len(path)

    # Pool boost
    is_pool = dest_type == "pool"
    overlap_mult = boost_cfg.get("overlap_mult", 1.0) if is_pool else 1.0
    grain_mult = boost_cfg.get("grain_mult", 1.0) if is_pool else 1.0

    # Group grains by FFT size for efficient blend function creation
    # But we need to maintain order for OLA, so we process sequentially
    # and create blend functions as needed (cached by fft_size)
    blend_fn_cache = {}

    def _get_blend_fns(fft_size, taper):
        key = (fft_size, taper)
        if key not in blend_fn_cache:
            blend_fn_cache[key] = (
                make_blend_fn("up", fft_size, taper, curve_power, phase_mode,
                              rms_correction=rms_correction),
                make_blend_fn("down", fft_size, taper, curve_power, phase_mode,
                              rms_correction=rms_correction),
            )
        return blend_fn_cache[key]

    # Build grain segments with stream assignment
    segs_a, ovs_a, fft_a = [], [], []
    segs_b, ovs_b, fft_b = [], [], []

    for gi, grain in enumerate(grains):
        # Map grain to path step
        path_idx = min(int(gi * n_steps / n_grains), n_steps - 1)
        step = path[path_idx]

        # Draw speed (octaves, then 2^x)
        if isinstance(speed_cfg, dict):
            from .compose import _resolve_skew, _skewed_uniform
            octave = _skewed_uniform(rng, speed_cfg["min"], speed_cfg["max"], _resolve_skew(speed_cfg))
        else:
            octave = float(rng.uniform(-speed_cfg, speed_cfg))
        speed = float(2.0 ** octave)

        # Draw stream assignment
        goes_to_a = rng.uniform() < prob_a

        # Resolve file path
        fpath = step["file"]
        if not fpath.startswith("/"):
            fpath = root + fpath

        center = (step["start"] + step["end"]) / 2.0
        grain_dur = grain["duration"] * grain_mult

        try:
            seg = load_window(
                fpath, center, window_s=grain_dur, sr=sr, speed=speed, stereo=True
            )
        except Exception:
            continue
        if len(seg) < 100:
            continue

        # Compute overlap in seconds
        actual_dur_s = len(seg) / sr
        ov_factor = grain["overlap_factor"] * overlap_mult
        overlap_s = actual_dur_s * (1.0 - 1.0 / max(ov_factor, 1.01))

        fft_size = grain["fft_size"]
        taper = grain["taper"]

        if goes_to_a:
            segs_a.append(seg)
            ovs_a.append(overlap_s)
            fft_a.append((fft_size, taper))
        else:
            segs_b.append(seg)
            ovs_b.append(overlap_s)
            fft_b.append((fft_size, taper))

    total_grains = len(segs_a) + len(segs_b)
    if total_grains < 2:
        return None

    # Merge small streams
    if len(segs_a) < min_grains_per_stream and len(segs_b) >= min_grains_per_stream:
        segs_b.extend(segs_a)
        ovs_b.extend(ovs_a)
        fft_b.extend(fft_a)
        segs_a, ovs_a, fft_a = [], [], []
    elif len(segs_b) < min_grains_per_stream and len(segs_a) >= min_grains_per_stream:
        segs_a.extend(segs_b)
        ovs_a.extend(ovs_b)
        fft_a.extend(fft_b)
        segs_b, ovs_b, fft_b = [], [], []

    # Pick the most common FFT size per stream for the blend function
    # (subdivisions may use different sizes, but spectral_ola needs one pair)
    def _majority_fft(fft_list):
        if not fft_list:
            return 2048, 128
        from collections import Counter

        c = Counter(fft_list)
        return c.most_common(1)[0][0]

    fft_a_pick = _majority_fft(fft_a)
    fft_b_pick = _majority_fft(fft_b)

    fn_up_a, fn_down_a = _get_blend_fns(*fft_a_pick)
    fn_up_b, fn_down_b = _get_blend_fns(*fft_b_pick)

    # Render each stream
    rendered_a = (
        spectral_ola(segs_a, ovs_a, fn_up_a, fn_down_a, sr)
        if segs_a
        else np.zeros((0, 2), dtype=np.float32)
    )
    rendered_b = (
        spectral_ola(segs_b, ovs_b, fn_up_b, fn_down_b, sr)
        if segs_b
        else np.zeros((0, 2), dtype=np.float32)
    )

    # Mix streams
    if len(rendered_a) == 0 and len(rendered_b) == 0:
        return None

    if len(rendered_a) == 0:
        mixed = rendered_b * mix_levels[1]
    elif len(rendered_b) == 0:
        mixed = rendered_a * mix_levels[0]
    else:
        max_len = max(len(rendered_a), len(rendered_b))
        ndim = rendered_a.ndim
        shape = (max_len, 2) if ndim == 2 else (max_len,)
        a_pad = np.zeros(shape, dtype=np.float32)
        b_pad = np.zeros(shape, dtype=np.float32)
        a_pad[: len(rendered_a)] = rendered_a
        b_pad[: len(rendered_b)] = rendered_b
        mixed = mix_levels[0] * a_pad + mix_levels[1] * b_pad

    # Ensure stereo
    if mixed.ndim == 1:
        mixed = np.stack([mixed, mixed], axis=1)

    # Per-section peak normalize
    peak_target = mastering.get("per_section_peak", 0.9)
    peak = np.abs(mixed).max()
    if peak > 0:
        mixed = mixed * (peak_target / peak)

    return mixed


# ---------------------------------------------------------------------------
# Markdown log
# ---------------------------------------------------------------------------


def _fmt_time(seconds):
    """Format seconds as M:SS."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m}:{s:02d}"


def _rel_path(filepath, root):
    """Shorten path for display."""
    if filepath.startswith(root):
        return filepath[len(root) :]
    return filepath


def _write_log(log_path, log_entries, playback_offsets, root, score):
    """Write a markdown log with per-grain detail in table format."""
    meta = score.get("metadata", {})
    total_grains = sum(e["n_grains"] for e in log_entries)
    total_dur = sum(e["duration_s"] for e in log_entries)
    lines = [
        "# Tidal Render Log (v2)",
        "",
        f"- **Seed:** {meta.get('master_seed', '?')}",
        f"- **Config:** {meta.get('config_file', '?')}",
        f"- **Sections:** {len(log_entries)}  "
        f"**Grains:** {total_grains}  "
        f"**Duration:** {_fmt_time(total_dur)}",
        "",
    ]

    for idx, entry in enumerate(log_entries):
        sec_i = entry["section_index"]
        tide = entry["tide"]
        dest_type = entry["dest_type"]
        dur_s = entry["duration_s"]
        src = entry["source"]
        dst = entry["dest"]
        grains = entry["grains"]
        path = entry["path"]
        subdivisions = entry["subdivisions"]

        offset = playback_offsets[idx] if idx < len(playback_offsets) else 0.0
        pool_tag = " (pool)" if dest_type == "pool" else ""

        lines.append(
            f"## [{sec_i}] {_fmt_time(offset)}"
            f" — {dur_s:.1f}s{pool_tag}  tide={tide:+.2f}"
        )
        lines.append("")
        lines.append(
            f"**{src['file']}** @{src['time']:.1f}s -> "
            f"**{dst['file']}** @{dst['time']:.1f}s"
        )
        lines.append("")

        # Table header
        lines.append("| Time | Sub | File | @t | Dur | Step | OV | FFT |")
        lines.append("|------|-----|------|----|-----|------|----|-----|")

        n_grains = len(grains)
        n_steps = len(path)
        prev_sub = -1

        for gi, grain in enumerate(grains):
            # Map grain to path step (same logic as render_section)
            path_idx = min(int(gi * n_steps / n_grains), n_steps - 1)
            step = path[path_idx]

            grain_time = offset + grain["time"]
            sub_i = grain.get("subdivision_index", 0)
            fpath = _rel_path(step["file"], root)
            center = (step["start"] + step["end"]) / 2.0

            # Subdivision separator
            if sub_i != prev_sub:
                if prev_sub >= 0:
                    sub_info = subdivisions[sub_i] if sub_i < len(subdivisions) else {}
                    tide_s = sub_info.get("tide_start", 0)
                    tide_e = sub_info.get("tide_end", 0)
                    lines.append(
                        f"| | **{sub_i}** | "
                        f"tide {tide_s:+.2f}->{tide_e:+.2f} | | | | | |"
                    )
                prev_sub = sub_i

            lines.append(
                f"| {_fmt_time(grain_time)} | {sub_i} "
                f"| {fpath} "
                f"| {center:.1f} "
                f"| {grain['duration']:.1f} "
                f"| {grain['grain_step']:.2f} "
                f"| {grain['overlap_factor']:.1f} "
                f"| {grain['fft_size']} |"
            )

        lines.append("")

    with open(log_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote log: {log_path}")


# ---------------------------------------------------------------------------
# Full render pipeline
# ---------------------------------------------------------------------------


async def render(score, output_override=None):
    """Render all sections from a score, concatenate, write stereo WAV."""
    render_cfg = score["render"]
    sr = render_cfg["sample_rate"]
    mastering = render_cfg.get("mastering", {})
    sections = score["sections"]
    search = render_cfg["search"]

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

    print(f"\nRendering {len(sections)} sections @ {sr}Hz (stereo)")
    print(f"Output: {out_path}")
    print("=" * 70)

    all_audio = []
    all_boundary = []  # grain params at section edges for OLA joins
    log_entries = []
    t_start = time.perf_counter()

    for i, section in enumerate(sections):
        tide = section["tide"]
        src = section["source"]
        dst = section["destination"]
        dest_type = dst.get("type", "random")
        a_name = Path(src["file"]).stem[:25]
        b_name = Path(dst["file"]).stem[:25]
        tag = "  (pool)" if dest_type == "pool" else ""

        print(
            f"[{i:3d}] tide={tide:+.2f}  "
            f"{a_name} -> {b_name}{tag}  "
            f"len={section['length']:.1f}s",
            end="",
            flush=True,
        )

        # Read pre-computed subdivisions from score, build grain list
        subdivisions = section["subdivisions"]
        grains = build_grain_list(subdivisions)

        n_grains = len(grains)
        n_subdivs = len(subdivisions)

        if n_grains < 2:
            print(f"  -- only {n_grains} grains, skipping")
            continue

        print(f"  ({n_subdivs} subdivs, {n_grains} grains)", end="", flush=True)

        # Query DB for interpolation path
        src_file = src["file"] if src["file"].startswith("/") else root + src["file"]
        dst_file = dst["file"] if dst["file"].startswith("/") else root + dst["file"]

        try:
            path = await db.interpolate(
                source_a=(src_file, src["time"]),
                source_b=(dst_file, dst["time"]),
                n_steps=n_grains,
                models=model_names,
                weights=model_weights,
                pool_k=search["pool_size"],
                scale=search["scale"],
                mode=search["mode"],
                no_repeats=search.get("no_repeats", True),
                seed=section["seed"],
            )
        except Exception as e:
            print(f"  QUERY ERROR: {e} -- skipping")
            continue

        if not path:
            print("  -- empty path, skipping")
            continue

        actual_steps = len(path)
        print(f"  ({actual_steps} steps)", end="", flush=True)

        # Render section
        t_render = time.perf_counter()
        rendered = render_section(section, path, grains, render_cfg)
        render_time = time.perf_counter() - t_render

        if rendered is None or len(rendered) == 0:
            print("  -- skipped (no grains)")
            continue

        dur_s = len(rendered) / sr
        all_audio.append(rendered)
        all_boundary.append({"first": grains[0], "last": grains[-1]})
        log_entries.append(
            {
                "section_index": i,
                "tide": tide,
                "dest_type": dest_type,
                "n_subdivisions": n_subdivs,
                "n_grains": n_grains,
                "n_steps": actual_steps,
                "duration_s": dur_s,
                "source": src,
                "dest": dst,
                "grains": grains,
                "path": path,
                "subdivisions": subdivisions,
            }
        )
        print(f"  {render_time:.1f}s  dur={dur_s:.1f}s")

    if not all_audio:
        print("No audio rendered!")
        return

    # Concatenate with cepstral wipe at section boundaries
    # Overlap derived from grain parameters — same mechanism as within-section OLA
    print(f"\n{'=' * 70}")
    print(f"Rendered {len(all_audio)} sections, concatenating with cepstral wipe...")

    blend_cfg = render_cfg.get("blend", {})
    curve_power = blend_cfg.get("curve_power", 3.0)
    phase_mode = blend_cfg.get("phase_mode", "magdist")
    rms_correction = blend_cfg.get("rms_correction", False)

    playback_offsets = [0.0]
    final = all_audio[0]
    for i in range(1, len(all_audio)):
        seg = all_audio[i]

        # Overlap from grain params at the boundary
        last_g = all_boundary[i - 1]["last"]
        first_g = all_boundary[i]["first"]

        # grain_step * (overlap_factor - 1) = how much consecutive grains overlap
        ov_last = last_g["grain_step"] * max(0, last_g["overlap_factor"] - 1.0)
        ov_first = first_g["grain_step"] * max(0, first_g["overlap_factor"] - 1.0)
        overlap_s = (ov_last + ov_first) / 2.0

        ov_n = int(overlap_s * sr)
        ov_n = min(ov_n, len(final) - 1, len(seg) - 1)

        playback_offsets.append((len(final) - ov_n) / sr)

        if ov_n > 0:
            # Use cepstral wipe — same blend as within-section grain overlaps
            fft_size = max(last_g["fft_size"], first_g["fft_size"])
            taper = max(last_g["taper"], first_g["taper"])

            if ov_n >= fft_size * 2:
                direction = "down" if (i % 2 == 1) else "up"
                fn = make_blend_fn(direction, fft_size, taper, curve_power, phase_mode,
                                   rms_correction=rms_correction)
                blended = fn(final[-ov_n:], seg[:ov_n], sr)
            else:
                # Too short for cepstral wipe — linear fallback
                fade_out = np.linspace(1, 0, ov_n, dtype=np.float32)
                fade_in = np.linspace(0, 1, ov_n, dtype=np.float32)
                if final.ndim == 2:
                    fade_out = fade_out[:, np.newaxis]
                    fade_in = fade_in[:, np.newaxis]
                blended = final[-ov_n:] * fade_out + seg[:ov_n] * fade_in

            final = np.concatenate([final[:-ov_n], blended, seg[ov_n:]])
        else:
            final = np.concatenate([final, seg])

    # Ensure stereo
    if final.ndim == 1:
        final = np.stack([final, final], axis=1)

    # Final fade in/out
    fade_in_s = mastering.get("fade_in", 3.0)
    fade_out_s = mastering.get("fade_out", 3.0)
    fade_in_n = min(int(fade_in_s * sr), len(final) // 4)
    fade_out_n = min(int(fade_out_s * sr), len(final) // 4)
    if fade_in_n > 0:
        fade = np.linspace(0, 1, fade_in_n, dtype=np.float32)[:, np.newaxis]
        final[:fade_in_n] *= fade
    if fade_out_n > 0:
        fade = np.linspace(1, 0, fade_out_n, dtype=np.float32)[:, np.newaxis]
        final[-fade_out_n:] *= fade

    # Final peak normalize
    final_peak = mastering.get("final_peak", 0.9)
    peak = np.abs(final).max()
    if peak > 0:
        final = final * (final_peak / peak)

    sf.write(str(out_path), final, sr)
    total_time = time.perf_counter() - t_start
    print(f"\nWrote {out_path}  ({len(final) / sr / 60:.1f} minutes, stereo)")
    print(f"Render time: {total_time / 60:.1f} minutes")

    # Write markdown log
    log_path = out_path.with_suffix(".md")
    _write_log(log_path, log_entries, playback_offsets, root, score)
