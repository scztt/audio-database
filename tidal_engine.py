"""Tidal interpolation engine — shared infrastructure.

Contains: cepstral wipe, spectral OLA, tidal helpers, two-stream rendering.
Settings and anchors live in the experiment entrypoint files.
"""

import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from audiodb.database import AudioDatabase


# ---------------------------------------------------------------------------
# Audio loading with varispeed
# ---------------------------------------------------------------------------


def load_window(filepath, center_s, window_s=4.0, sr=44100, speed=1.0, stereo=False):
    """Load a window of audio, optionally with varispeed (±20% etc).

    speed > 1 = faster/shorter/higher pitch, speed < 1 = slower/longer/lower.

    If stereo=True, returns (samples, 2) array.  Mono files are duplicated
    to both channels.  If stereo=False, returns 1-D mono array (legacy).
    """
    half = window_s / 2.0
    start_s = max(0.0, center_s - half)
    info = sf.info(filepath)
    file_dur = info.duration
    end_s = min(file_dur, start_s + window_s)
    start_s = max(0.0, end_s - window_s)
    duration = end_s - start_s

    if stereo:
        y, _ = librosa.load(
            filepath, sr=sr, offset=start_s, duration=duration, mono=False
        )
        # Conform to stereo (2, samples):
        #   mono (samples,)        → duplicate to both channels
        #   mono (1, samples)      → duplicate to both channels
        #   multichannel (>2, N)   → take first two channels
        if y.ndim == 1:
            y = np.stack([y, y])
        elif y.shape[0] == 1:
            y = np.concatenate([y, y], axis=0)
        elif y.shape[0] > 2:
            y = y[:2]

        if abs(speed - 1.0) > 0.01 and y.shape[1] > 1:
            new_len = max(1, int(y.shape[1] / speed))
            xs_old = np.arange(y.shape[1])
            xs_new = np.linspace(0, y.shape[1] - 1, new_len)
            y = np.stack(
                [
                    np.interp(xs_new, xs_old, y[ch]).astype(np.float32)
                    for ch in range(2)
                ]
            )

        return y.T  # (samples, 2)

    else:
        y, _ = librosa.load(
            filepath, sr=sr, offset=start_s, duration=duration, mono=True
        )
        if abs(speed - 1.0) > 0.01 and len(y) > 1:
            new_len = max(1, int(len(y) / speed))
            y = np.interp(
                np.linspace(0, len(y) - 1, new_len),
                np.arange(len(y)),
                y,
            ).astype(np.float32)
        return y


# ---------------------------------------------------------------------------
# Cepstral wipe
# ---------------------------------------------------------------------------


def _build_cep_mask(n_ceps, half, boundary_f, taper=4):
    bins = np.arange(half + 1, dtype=np.float64)
    if taper > 0:
        half_mask = np.clip((boundary_f - bins) / taper, 0.0, 1.0)
    else:
        half_mask = (bins < boundary_f).astype(np.float64)
    mask = np.zeros(n_ceps, dtype=np.float64)
    mask[: half + 1] = half_mask
    mask[half + 1 :] = half_mask[half - 1 : 0 : -1]
    return mask


def cepwipe_core(
    a_audio,
    b_audio,
    sr,
    n_fft=2048,
    hop_length=512,
    direction="down",
    curve_power=3.0,
    curve_type="ease_out",
    taper=64,
    phase_mode="magdist",
):
    """Energy-conserving cepstral wipe."""
    n = min(len(a_audio), len(b_audio))
    a_audio = a_audio[:n].astype(np.float32)
    b_audio = b_audio[:n].astype(np.float32)

    if n < n_fft * 2:
        alpha = np.linspace(0, 1, n, dtype=np.float32)
        return a_audio * (1 - alpha) + b_audio * alpha

    A = librosa.stft(a_audio, n_fft=n_fft, hop_length=hop_length)
    B = librosa.stft(b_audio, n_fft=n_fft, hop_length=hop_length)

    n_freq, n_time = A.shape
    if n_time < 3:
        alpha = np.linspace(0, 1, n, dtype=np.float32)
        return a_audio * (1 - alpha) + b_audio * alpha

    eps = 1e-8
    result = np.zeros_like(A)

    A_mag = np.abs(A)
    B_mag = np.abs(B)
    A_logmag = np.log(A_mag + eps)
    B_logmag = np.log(B_mag + eps)
    A_phase = np.unwrap(np.angle(A), axis=1)
    B_phase = np.unwrap(np.angle(B), axis=1)

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        a_full = np.concatenate([A_logmag[:, t_idx], A_logmag[-2:0:-1, t_idx]])
        b_full = np.concatenate([B_logmag[:, t_idx], B_logmag[-2:0:-1, t_idx]])
        a_ceps = np.fft.ifft(a_full).real
        b_ceps = np.fft.ifft(b_full).real

        n_ceps = len(a_ceps)
        half = n_ceps // 2

        if curve_type == "ease_out":
            t_curved = 1.0 - (1.0 - t) ** curve_power
        else:
            t_curved = t**curve_power

        if direction == "down":
            boundary_f = half * (1.0 - t_curved)
        else:
            boundary_f = half * t_curved

        mask = _build_cep_mask(n_ceps, half, boundary_f, taper=taper)
        if direction == "up":
            mask = 1.0 - mask

        merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps
        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # Energy conservation
        a_energy = np.sum(A_mag[:, t_idx] ** 2)
        b_energy = np.sum(B_mag[:, t_idx] ** 2)
        target_energy = (1.0 - t) * a_energy + t * b_energy
        merged_energy = np.sum(merged_mag**2)
        if merged_energy > eps:
            merged_mag = merged_mag * np.sqrt(target_energy / merged_energy)

        # Phase blending
        if phase_mode == "magdist":
            mag_a = A_mag[:, t_idx]
            mag_b = B_mag[:, t_idx]
            denom = mag_a - mag_b
            alpha = np.where(
                np.abs(denom) > eps,
                np.clip((merged_mag - mag_b) / (denom + eps), 0.0, 1.0),
                0.5,
            )
            weighted = alpha * A[:, t_idx] + (1.0 - alpha) * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == "matched":
            a_frac = np.mean(mask[: half + 1])
            weighted = a_frac * A[:, t_idx] + (1.0 - a_frac) * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == "natural":
            weighted = (1.0 - t) * A[:, t_idx] + t * B[:, t_idx]
            phase = np.angle(weighted)
        else:
            phase = (1.0 - t) * A_phase[:, t_idx] + t * B_phase[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------------------------------------------------------------------------
# Spectral OLA with alternating up/down wipe
# ---------------------------------------------------------------------------


def spectral_ola(segments, overlaps_s, blend_fn_up, blend_fn_down, sr=44100):
    """OLA using alternating up/down cepstral wipe for overlap regions.

    Segments can be 1-D (mono) or 2-D (samples, channels).  The blend
    functions handle both cases transparently.
    """
    if not segments:
        return np.array([], dtype=np.float32)
    if len(segments) == 1:
        return segments[0].copy()

    fns = [blend_fn_up, blend_fn_down]
    out = segments[0].copy()

    for i in range(1, len(segments)):
        seg = segments[i]
        ov = int(overlaps_s[i - 1] * sr) if (i - 1) < len(overlaps_s) else 0
        ov = min(ov, len(out), len(seg) - 1)

        if ov <= 0:
            out = np.concatenate([out, seg])
            continue

        a_tail = out[-ov:]
        b_head = seg[:ov]
        blended = fns[(i - 1) % 2](a_tail, b_head, sr)
        out = np.concatenate([out[:-ov], blended, seg[ov:]])

    # Fade edges
    fade_n = min(1024, len(out) // 4)
    if fade_n > 0:
        fade_in = np.linspace(0, 1, fade_n, dtype=np.float32)
        fade_out = np.linspace(1, 0, fade_n, dtype=np.float32)
        if out.ndim == 2:
            fade_in = fade_in[:, np.newaxis]
            fade_out = fade_out[:, np.newaxis]
        out[:fade_n] *= fade_in
        out[-fade_n:] *= fade_out

    return out.astype(np.float32)


def make_blend_fn(direction, n_fft, taper, curve_power=3.0, phase_mode="magdist"):
    curve_type = "ease_out" if direction == "down" else "ease_in"

    def fn(a, b, sr):
        # Handle stereo: process each channel independently
        if a.ndim == 2 and b.ndim == 2:
            n = min(len(a), len(b))
            result = np.zeros((n, a.shape[1]), dtype=np.float32)
            for ch in range(a.shape[1]):
                result[:, ch] = cepwipe_core(
                    a[:n, ch], b[:n, ch], sr,
                    n_fft=n_fft, hop_length=n_fft // 4,
                    direction=direction, curve_type=curve_type,
                    curve_power=curve_power, taper=taper,
                    phase_mode=phase_mode,
                )
            return result

        return cepwipe_core(
            a, b, sr,
            n_fft=n_fft, hop_length=n_fft // 4,
            direction=direction, curve_type=curve_type,
            curve_power=curve_power, taper=taper,
            phase_mode=phase_mode,
        )

    return fn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def loglerp(a, b, t):
    """Geometric interpolation."""
    return np.exp((1.0 - t) * np.log(a) + t * np.log(b))


def random_entry(db, rng, scale="1s", mode="average"):
    """Pick a random (file, start, end) from the index."""
    key = f"vggish_{scale}_{mode}"
    idx = db.indexes.get(key)
    vi = int(rng.integers(0, idx.n_vectors))
    return {
        "file": idx.files[idx.file_idx[vi]],
        "start": float(idx.start[vi]),
        "end": float(idx.end[vi]),
    }


def tide_params(tide, rng, overlap_boost=1.0):
    """Generate transition parameters from tide value.

    tide=0 -> deep/smeared, tide=1 -> fast.
    overlap_boost: multiplicative factor on overlap (e.g. 1.3 for 30% more).
    """
    # @TODO can we redo all jitter parans to be pow(2, +-jitter), so 1 means the range is 0.5 - 1.0?
    # then, when we calulate, we pick random number in +-jitter, and do value * pow(2, chosen_jitter)
    # make sure to adjust values in yaml file to reflect the new meaning!
    jitter = lambda: float(np.exp(rng.normal(0, 0.1)))

    # Grain: 15s deep, 0.2s fast
    grain = float(loglerp(15.0, 0.2, tide)) * jitter()
    grain = float(np.clip(grain, 0.12, 20.0))

    # Overlap: 3x deep, 1.5x fast, with boost
    if tide < 0.3 and rng.uniform() < 0.10:
        overlap = float(loglerp(8.0, 4.0, tide / 0.3)) * jitter()
    else:
        overlap = float(loglerp(3.0, 1.5, tide)) * jitter()
    overlap *= overlap_boost
    overlap = float(np.clip(overlap, 1.1, 14.0))

    # Transition: 60s deep, 3s fast
    transition = float(loglerp(60.0, 3.0, tide)) * jitter()
    transition = float(np.clip(transition, 2.0, 80.0))

    # FFT: full spread 1024-16384
    if tide < 0.2:
        n_fft = int(rng.choice([8192, 16384]))
    elif tide < 0.4:
        n_fft = int(rng.choice([4096, 8192, 16384]))
    elif tide < 0.6:
        n_fft = int(rng.choice([2048, 4096, 8192]))
    elif tide < 0.8:
        n_fft = int(rng.choice([1024, 2048, 4096]))
    else:
        n_fft = int(rng.choice([1024, 2048]))

    return grain, overlap, transition, n_fft


async def build_similarity_pool(
    db, anchors, rng, pool_k=50, scale="6s", mode="average"
):
    """Search wide from each anchor, build a pool of unique entries."""
    pool = []
    seen_files = set()

    for anchor_file, anchor_time in anchors:
        anchor_name = Path(anchor_file).stem[:30]
        print(
            f"  Searching from {anchor_name} @ {anchor_time:.0f}s ...",
            end="",
            flush=True,
        )
        try:
            results = await db.search(
                anchor_file,
                anchor_time,
                model="vggish",
                scale=scale,
                mode=mode,
                max_results=pool_k,
                unique_files=True,
                exclude_file=False,
            )
            added = 0
            for r in results:
                if r["file"] not in seen_files:
                    seen_files.add(r["file"])
                    pool.append(r)
                    added += 1
            print(f" {len(results)} results, {added} new unique files")
        except Exception as e:
            print(f" ERROR: {e}")

    rng.shuffle(pool)
    return pool


# ---------------------------------------------------------------------------
# Two-stream rendering
# ---------------------------------------------------------------------------


def render_two_streams(
    segments_a, overlaps_a, segments_b, overlaps_b, fn_up, fn_down,
    sr=44100, mix_levels=(0.7, 0.7),
):
    """Render two independent OLA streams and mix them.

    mix_levels: (gain_a, gain_b) applied to each stream before summing.
    Supports both mono (1-D) and stereo (samples, 2) segments.
    """
    rendered_a = spectral_ola(segments_a, overlaps_a, fn_up, fn_down, sr)
    rendered_b = spectral_ola(segments_b, overlaps_b, fn_up, fn_down, sr)

    if len(rendered_a) == 0:
        return rendered_b * mix_levels[1]
    if len(rendered_b) == 0:
        return rendered_a * mix_levels[0]

    # Pad to same length and mix
    max_len = max(len(rendered_a), len(rendered_b))
    shape = (max_len,) if rendered_a.ndim == 1 else (max_len, rendered_a.shape[1])
    a_padded = np.zeros(shape, dtype=np.float32)
    b_padded = np.zeros(shape, dtype=np.float32)
    a_padded[: len(rendered_a)] = rendered_a
    b_padded[: len(rendered_b)] = rendered_b

    return mix_levels[0] * a_padded + mix_levels[1] * b_padded


# ---------------------------------------------------------------------------
# Main tidal loop
# ---------------------------------------------------------------------------


async def run_tidal(cfg):
    """Run the tidal interpolation with the given config dict.

    Required cfg keys:
        SOUNDS_ROOT, OUTPUT_DIR, SAMPLE_RATE, SCALE, MODE, POOL_K,
        NO_REPEATS, TARGET_MINUTES, SEED, ANCHOR_SCALE, MUSIC_ANCHORS,
        SIMILARITY_POOL_K, POOL_PROB, OVERLAP_BOOST, TIDE_ADVANCE,
        ANCHOR_OVERLAP_MIN, ANCHOR_GRAIN_MULT, SPEED_RANGE, OUTPUT_NAME
    """
    sr = cfg["SAMPLE_RATE"]
    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg["SEED"])

    db = AudioDatabase(cfg["SOUNDS_ROOT"])
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=[cfg["SCALE"], cfg["ANCHOR_SCALE"]], modes=[cfg["MODE"]])
    print(f"  Loaded in {time.perf_counter() - t0:.1f}s")
    for key, idx in db.indexes.items():
        print(
            f"  {key}: {idx.n_vectors:,} vectors, {idx.dim}d, {len(idx.files):,} files"
        )

    # Build similarity pool
    print(
        f"\nBuilding similarity pool from {len(cfg['MUSIC_ANCHORS'])} anchors ({cfg['ANCHOR_SCALE']} index):"
    )
    similarity_pool = await build_similarity_pool(
        db,
        cfg["MUSIC_ANCHORS"],
        rng,
        pool_k=cfg["SIMILARITY_POOL_K"],
        scale=cfg["ANCHOR_SCALE"],
        mode=cfg["MODE"],
    )
    print(f"  Total pool: {len(similarity_pool)} unique entries")

    # Anchor entries
    anchors = []
    for anchor_file, anchor_time in cfg["MUSIC_ANCHORS"]:
        anchors.append(
            {
                "file": anchor_file,
                "start": max(0.0, anchor_time - 0.5),
                "end": anchor_time + 0.5,
            }
        )

    anchor_queue = list(range(len(anchors))) * 5
    rng.shuffle(anchor_queue)
    transitions_since_anchor = 0

    print(
        f"\nAnchors ({len(anchors)}, each ~5x, {cfg['ANCHOR_OVERLAP_MIN']}x layering):"
    )
    for i, a in enumerate(anchors):
        print(f"  [{i}] {Path(a['file']).stem[:50]}  @ {a['start']:.1f}s")

    target_s = cfg["TARGET_MINUTES"] * 60
    total_rendered_s = 0.0
    pair_idx = 0
    all_pair_audio = []
    all_tides = []
    t_start = time.perf_counter()
    source = random_entry(db, rng, cfg["SCALE"], cfg["MODE"])

    # Oscillators
    tide_phase = 0.0
    channel_phase = 0.0  # slow drift for stream assignment

    tide_lo, tide_hi = cfg["TIDE_ADVANCE"]
    speed_lo, speed_hi = cfg["SPEED_RANGE"]
    overlap_boost = cfg["OVERLAP_BOOST"]

    print(f"\nTarget: {cfg['TARGET_MINUTES']} min ({target_s:.0f}s)")
    print(
        f"TIDAL v5: 2-stream, varispeed ±{int((speed_hi-1)*100)}%, "
        f"overlap x{overlap_boost:.1f}, pool {cfg['POOL_PROB']:.0%}"
    )
    print("=" * 70)

    while total_rendered_s < target_s:
        # Advance tide
        tide_phase += rng.uniform(tide_lo, tide_hi)
        tide = float((1.0 - np.cos(tide_phase * 2 * np.pi)) / 2.0)

        # Advance channel drift (very slow)
        channel_phase += rng.uniform(0.02, 0.06)
        prob_a = 0.5 + 0.4 * np.sin(channel_phase * 2 * np.pi)

        # Destination type
        transitions_since_anchor += 1
        dest_type = "random"

        if anchor_queue and transitions_since_anchor >= 2:
            prob = min(0.8, transitions_since_anchor / 6.0)
            if rng.uniform() < prob:
                dest_type = "anchor"

        if (
            dest_type == "random"
            and similarity_pool
            and rng.uniform() < cfg["POOL_PROB"]
        ):
            dest_type = "pool"

        # Parameter slewing: generate START and END params for this transition
        g_start, ov_start, trans_dur, n_fft = tide_params(tide, rng, overlap_boost)
        g_end, ov_end, _, _ = tide_params(tide, rng, overlap_boost)

        # Use average for step count calculation
        grain_avg = (g_start + g_end) / 2.0
        ov_avg = (ov_start + ov_end) / 2.0

        # Anchor/pool layering boost
        if dest_type in ("anchor", "pool"):
            ov_start = max(ov_start, cfg["ANCHOR_OVERLAP_MIN"])
            ov_end = max(ov_end, cfg["ANCHOR_OVERLAP_MIN"])
            g_start *= cfg["ANCHOR_GRAIN_MULT"]
            g_end *= cfg["ANCHOR_GRAIN_MULT"]
            grain_avg = (g_start + g_end) / 2.0
            ov_avg = (ov_start + ov_end) / 2.0

        taper = max(4, n_fft // 16)
        hop_avg = grain_avg / ov_avg
        n_steps = max(4, int(trans_dur / hop_avg))

        # Choose destination
        if dest_type == "anchor":
            anchor_idx = anchor_queue.pop()
            dest = anchors[anchor_idx]
            transitions_since_anchor = 0
            tag = f"  ~[{anchor_idx}]"
        elif dest_type == "pool":
            dest = similarity_pool[int(rng.integers(0, len(similarity_pool)))]
            tag = "  (pool)"
        else:
            dest = random_entry(db, rng, cfg["SCALE"], cfg["MODE"])
            tag = ""

        # Character label
        if tide < 0.2:
            character = "#### DEEP"
        elif tide < 0.4:
            character = "###  rising"
        elif tide < 0.6:
            character = "##   surface"
        elif tide < 0.8:
            character = "#    falling"
        else:
            character = ".    FAST"

        a_name = Path(source["file"]).stem[:25]
        b_name = Path(dest["file"]).stem[:25]
        print(
            f"\n[{pair_idx:3d}] {character} t={tide:.2f}  "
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
                models=["vggish", "mel"],
                weights=[0.5, 0.5],
                pool_k=cfg["POOL_K"],
                scale=cfg["SCALE"],
                mode=cfg["MODE"],
                no_repeats=cfg["NO_REPEATS"],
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

        # Extract grains with parameter slewing + speed variation + stream assignment
        segs_a, ovs_a = [], []
        segs_b, ovs_b = [], []

        for i, step_info in enumerate(path):
            t_local = i / max(len(path) - 1, 1)

            # Slew grain size and overlap
            grain_i = g_start + (g_end - g_start) * t_local
            ov_i = ov_start + (ov_end - ov_start) * t_local

            # Random speed variation
            speed = float(rng.uniform(speed_lo, speed_hi))

            fpath = step_info["file"]
            center = (step_info["start"] + step_info["end"]) / 2.0
            try:
                seg = load_window(fpath, center, window_s=grain_i, sr=sr, speed=speed)
            except Exception:
                continue
            if len(seg) < 100:
                continue

            # Compute overlap for this grain based on actual duration
            actual_dur_s = len(seg) / sr
            overlap_s = actual_dur_s * (1.0 - 1.0 / ov_i)

            # Assign to stream A or B
            if rng.uniform() < prob_a:
                segs_a.append(seg)
                ovs_a.append(overlap_s)
            else:
                segs_b.append(seg)
                ovs_b.append(overlap_s)

        total_grains = len(segs_a) + len(segs_b)
        if total_grains < 2:
            print(" -- too few grains, skipping")
            source = dest
            continue

        # If one stream got < 2 grains, dump everything into the other
        if len(segs_a) < 2 and len(segs_b) >= 2:
            segs_b.extend(segs_a)
            ovs_b.extend(ovs_a)
            segs_a, ovs_a = [], []
        elif len(segs_b) < 2 and len(segs_a) >= 2:
            segs_a.extend(segs_b)
            ovs_a.extend(ovs_b)
            segs_b, ovs_b = [], []

        # Render two streams
        t_render = time.perf_counter()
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
        render_time = time.perf_counter() - t_render

        # Normalize this transition
        peak = np.abs(rendered).max()
        if peak > 0:
            rendered = rendered * (0.9 / peak)

        dur_s = len(rendered) / sr
        total_rendered_s += dur_s
        all_pair_audio.append(rendered)
        all_tides.append(tide)
        pair_idx += 1

        elapsed = time.perf_counter() - t_start
        rate = total_rendered_s / elapsed if elapsed > 0 else 0
        remaining_s = (target_s - total_rendered_s) / rate if rate > 0 else float("inf")

        sa, sb = len(segs_a), len(segs_b)
        print(
            f"  render: {render_time:.1f}s  dur: {dur_s:.1f}s  "
            f"A:{sa} B:{sb}  "
            f"total: {total_rendered_s:.0f}/{target_s:.0f}s  "
            f"ETA: {remaining_s / 60:.0f}min"
        )

        source = dest

    # Concatenate with tide-aware crossfades
    print(f"\n{'=' * 70}")
    print(f"Generated {pair_idx} transitions, {total_rendered_s:.0f}s total")
    print("Concatenating with tide-aware crossfades...")

    if len(all_pair_audio) == 1:
        final = all_pair_audio[0]
    else:
        final = all_pair_audio[0]
        for i in range(1, len(all_pair_audio)):
            seg = all_pair_audio[i]
            avg_tide = (all_tides[i - 1] + all_tides[i]) / 2.0
            frac = loglerp(0.20, 0.08, avg_tide)
            max_xfade = loglerp(4.0, 0.5, avg_tide)
            shorter = min(len(final), len(seg))
            xfade_n = min(int(shorter * frac), int(max_xfade * sr))
            ov = min(xfade_n, len(final), len(seg) - 1)
            if ov > 0:
                fade_out = np.linspace(1, 0, ov, dtype=np.float32)
                fade_in = np.linspace(0, 1, ov, dtype=np.float32)
                xfade_region = final[-ov:] * fade_out + seg[:ov] * fade_in
                final = np.concatenate([final[:-ov], xfade_region, seg[ov:]])
            else:
                final = np.concatenate([final, seg])

    # Final fade in/out
    fade_n = min(sr * 3, len(final) // 4)
    final[:fade_n] *= np.linspace(0, 1, fade_n, dtype=np.float32)
    final[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)

    # Final peak normalize
    peak = np.abs(final).max()
    if peak > 0:
        final = final * (0.9 / peak)

    outpath = output_dir / cfg["OUTPUT_NAME"]
    sf.write(str(outpath), final, sr)
    final_dur = len(final) / sr
    total_time = time.perf_counter() - t_start
    print(f"\nWrote {outpath}  ({final_dur / 60:.1f} minutes)")
    print(f"Total processing time: {total_time / 60:.1f} minutes")
