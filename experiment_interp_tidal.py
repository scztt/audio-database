"""Long-form generative interpolation — tidal.

A phase oscillator breathes between two extremes:

  LOW TIDE (deep)  — ultra-smeared drones: 20-40s grains, 6-12x overlap,
                      FFT 8192/16384, transitions 60-120s
  HIGH TIDE (fast) — pointillistic bursts: 0.2-2s grains, 1.3-2x overlap,
                      FFT 2048/4096, transitions 4-12s

The oscillation speed itself varies randomly, creating long stretches in
deep territory, sudden surfacings, and quick dips back down.

5 anchor sounds are chosen at random and revisited ~4 times each throughout
the piece, creating recurring moments of recognition amid the wandering.

Generates ~30 minutes of continuous audio.
"""

import asyncio
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from audiodb.database import AudioDatabase

SOUNDS_ROOT = "/Volumes/chrys-rescue/_final/_sounds/"
OUTPUT_DIR = Path("report_interp_showcase")
SAMPLE_RATE = 44100
SCALE = "1s"
MODE = "average"
POOL_K = 200
NO_REPEATS = True
TARGET_MINUTES = 30
SEED = 2025
N_ANCHORS = 5


def load_window(
    filepath: str, center_s: float, window_s: float = 4.0, sr: int = SAMPLE_RATE
) -> np.ndarray:
    half = window_s / 2.0
    start_s = max(0.0, center_s - half)
    info = sf.info(filepath)
    file_dur = info.duration
    end_s = min(file_dur, start_s + window_s)
    start_s = max(0.0, end_s - window_s)
    duration = end_s - start_s
    y, _ = librosa.load(filepath, sr=sr, offset=start_s, duration=duration, mono=True)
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


def _spectral_ola(segments, overlaps_s, blend_fn_up, blend_fn_down, sr=SAMPLE_RATE):
    """OLA using alternating up/down cepstral wipe for overlap regions."""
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
        out[:fade_n] *= np.linspace(0, 1, fade_n, dtype=np.float32)
        out[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)

    return out.astype(np.float32)


def make_blend_fn(direction, n_fft, taper):
    curve_type = "ease_out" if direction == "down" else "ease_in"

    def fn(a, b, sr):
        return cepwipe_core(
            a,
            b,
            sr,
            n_fft=n_fft,
            hop_length=n_fft // 4,
            direction=direction,
            curve_type=curve_type,
            curve_power=3.0,
            taper=taper,
            phase_mode="magdist",
        )

    return fn


# ---------------------------------------------------------------------------
# Tidal helpers
# ---------------------------------------------------------------------------


def loglerp(a, b, t):
    """Geometric interpolation."""
    return np.exp((1.0 - t) * np.log(a) + t * np.log(b))


def random_entry(db, rng, scale=SCALE, mode=MODE):
    """Pick a random (file, start, end) from the index using our seeded rng."""
    key = f"vggish_{scale}_{mode}"
    idx = db.indexes.get(key)
    vi = int(rng.integers(0, idx.n_vectors))
    return {
        'file': idx.files[idx.file_idx[vi]],
        'start': float(idx.start[vi]),
        'end': float(idx.end[vi]),
    }


def tide_params(tide, rng):
    """Generate transition parameters from tide value.

    tide=0 → ultra-smeared (deep), tide=1 → rapid-fire (fast).
    Each parameter gets slight per-transition jitter for organic feel.
    """
    jitter = lambda: float(np.exp(rng.normal(0, 0.12)))

    # Grain: 30s when deep, 0.2s when fast
    grain = float(loglerp(30.0, 0.2, tide)) * jitter()
    grain = float(np.clip(grain, 0.12, 45.0))

    # Overlap: 10x when deep, 1.3x when fast
    overlap = float(loglerp(10.0, 1.3, tide)) * jitter()
    overlap = float(np.clip(overlap, 1.1, 14.0))

    # Transition duration: 100s when deep, 4s when fast
    transition = float(loglerp(100.0, 4.0, tide)) * jitter()
    transition = float(np.clip(transition, 3.0, 150.0))

    # FFT: bigger when deep, smaller when fast
    if tide < 0.25:
        n_fft = int(rng.choice([8192, 16384]))
    elif tide < 0.55:
        n_fft = int(rng.choice([4096, 8192, 16384]))
    elif tide < 0.75:
        n_fft = int(rng.choice([2048, 4096, 8192]))
    else:
        n_fft = int(rng.choice([2048, 4096]))

    return grain, overlap, transition, n_fft


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    db = AudioDatabase(SOUNDS_ROOT)
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=[SCALE], modes=[MODE])
    load_time = time.perf_counter() - t0
    print(f"  Loaded in {load_time:.1f}s")
    for key, idx in db.indexes.items():
        print(
            f"  {key}: {idx.n_vectors:,} vectors, {idx.dim}d, {len(idx.files):,} files"
        )

    # Pick anchor sounds — these will recur throughout the piece
    anchors = [random_entry(db, rng) for _ in range(N_ANCHORS)]
    # Each anchor appears ~4 times, shuffled
    anchor_queue = list(range(N_ANCHORS)) * 4
    rng.shuffle(anchor_queue)
    transitions_since_anchor = 0

    print(f"\nAnchors ({N_ANCHORS} sounds, each returns ~4x):")
    for i, a in enumerate(anchors):
        print(f"  [{i}] {Path(a['file']).stem[:50]}  @ {a['start']:.1f}s")

    target_s = TARGET_MINUTES * 60
    total_rendered_s = 0.0
    pair_idx = 0
    all_pair_audio = []
    all_tides = []  # store tide per transition for crossfade sizing
    t_start = time.perf_counter()

    source = random_entry(db, rng)

    # Tidal oscillator — phase advances irregularly
    tide_phase = 0.0  # start deep (smeared)

    print(f"\nTarget: {TARGET_MINUTES} minutes ({target_s:.0f}s)")
    print("TIDAL: breathing between ultra-smeared and rapid-fire")
    print("=" * 70)

    while total_rendered_s < target_s:
        # Advance tide phase by irregular amount
        tide_phase += rng.uniform(0.06, 0.18)
        tide = float((1.0 - np.cos(tide_phase * 2 * np.pi)) / 2.0)

        # Anchor insertion: probability ramps with distance from last anchor
        transitions_since_anchor += 1
        use_anchor = False
        if anchor_queue and transitions_since_anchor >= 3:
            prob = min(0.7, transitions_since_anchor / 12.0)
            if rng.uniform() < prob:
                use_anchor = True

        # Get parameters from tide
        grain_size, overlap_factor, transition_dur, n_fft = tide_params(tide, rng)
        taper = max(4, n_fft // 16)
        hop = grain_size / overlap_factor
        overlap_s = max(0.0, grain_size - hop)
        n_steps = max(4, int(transition_dur / hop))

        # Destination: anchor or random walk
        if use_anchor:
            anchor_idx = anchor_queue.pop()
            dest = anchors[anchor_idx]
            transitions_since_anchor = 0
            anchor_tag = f"  *[{anchor_idx}]"
        else:
            dest = random_entry(db, rng)
            anchor_tag = ""

        # Character label for display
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

        a_name = Path(source['file']).stem[:25]
        b_name = Path(dest['file']).stem[:25]
        print(
            f"\n[{pair_idx:3d}] {character} t={tide:.2f}  "
            f"{a_name} -> {b_name}{anchor_tag}\n"
            f"       grain={grain_size:.1f}s  ov={overlap_factor:.1f}x  "
            f"trans={transition_dur:.0f}s  steps={n_steps}  fft={n_fft}"
        )

        # Run interpolation query
        t_query = time.perf_counter()
        try:
            path = await db.interpolate(
                source_a=(source['file'], source['start']),
                source_b=(dest['file'], dest['start']),
                n_steps=n_steps,
                models=["vggish", "mel"],
                weights=[0.5, 0.5],
                pool_k=POOL_K,
                scale=SCALE,
                mode=MODE,
                no_repeats=NO_REPEATS,
            )
        except Exception as e:
            print(f"  QUERY ERROR: {e} -- skipping")
            source = dest
            continue
        query_time = time.perf_counter() - t_query
        print(
            f"  query: {query_time:.1f}s  ({len(path)} steps returned)",
            end="",
            flush=True,
        )

        if not path:
            print(" -- empty path, skipping")
            source = dest
            continue

        # Extract audio grains
        segments = []
        overlaps = []
        for step_info in path:
            fpath = step_info["file"]
            center = (step_info["start"] + step_info["end"]) / 2.0
            try:
                seg = load_window(fpath, center, window_s=grain_size)
                if len(seg) > 0:
                    segments.append(seg)
                    overlaps.append(overlap_s)
            except Exception:
                pass

        if len(segments) < 2:
            print(" -- too few segments, skipping")
            source = dest
            continue

        # Render with alternating up/down cepstral wipe
        t_render = time.perf_counter()
        fn_up = make_blend_fn("up", n_fft, taper)
        fn_down = make_blend_fn("down", n_fft, taper)
        rendered = _spectral_ola(segments, overlaps, fn_up, fn_down, SAMPLE_RATE)
        render_time = time.perf_counter() - t_render

        # Normalize this transition
        peak = np.abs(rendered).max()
        if peak > 0:
            rendered = rendered * (0.9 / peak)

        dur_s = len(rendered) / SAMPLE_RATE
        total_rendered_s += dur_s
        all_pair_audio.append(rendered)
        all_tides.append(tide)
        pair_idx += 1

        elapsed = time.perf_counter() - t_start
        rate = total_rendered_s / elapsed if elapsed > 0 else 0
        remaining_s = (target_s - total_rendered_s) / rate if rate > 0 else float("inf")

        print(
            f"  render: {render_time:.1f}s  dur: {dur_s:.1f}s  "
            f"total: {total_rendered_s:.0f}/{target_s:.0f}s  "
            f"ETA: {remaining_s / 60:.0f}min"
        )

        # Walk: destination becomes source for next transition
        source = dest

    print(f"\n{'=' * 70}")
    print(f"Generated {pair_idx} transitions, {total_rendered_s:.0f}s total")
    print("Concatenating with tide-aware crossfades...")

    # Crossfades: longer when deep (smeared), shorter when fast
    if len(all_pair_audio) == 1:
        final = all_pair_audio[0]
    else:
        final = all_pair_audio[0]
        for i in range(1, len(all_pair_audio)):
            seg = all_pair_audio[i]
            # Crossfade proportional to tide: deep=25% (max 6s), fast=10% (max 1s)
            avg_tide = (all_tides[i - 1] + all_tides[i]) / 2.0
            frac = loglerp(0.25, 0.10, avg_tide)
            max_xfade = loglerp(6.0, 1.0, avg_tide)
            shorter = min(len(final), len(seg))
            xfade_n = min(int(shorter * frac), int(max_xfade * SAMPLE_RATE))
            ov = min(xfade_n, len(final), len(seg) - 1)
            if ov > 0:
                fade_out = np.linspace(1, 0, ov, dtype=np.float32)
                fade_in = np.linspace(0, 1, ov, dtype=np.float32)
                xfade_region = final[-ov:] * fade_out + seg[:ov] * fade_in
                final = np.concatenate([final[:-ov], xfade_region, seg[ov:]])
            else:
                final = np.concatenate([final, seg])

    # Final fade in/out
    fade_n = min(SAMPLE_RATE * 3, len(final) // 4)
    final[:fade_n] *= np.linspace(0, 1, fade_n, dtype=np.float32)
    final[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)

    # Final peak normalize
    peak = np.abs(final).max()
    if peak > 0:
        final = final * (0.9 / peak)

    outpath = OUTPUT_DIR / "showcase_tidal.wav"
    sf.write(str(outpath), final, SAMPLE_RATE)
    final_dur = len(final) / SAMPLE_RATE
    total_time = time.perf_counter() - t_start
    print(f"\nWrote {outpath}  ({final_dur / 60:.1f} minutes)")
    print(f"Total processing time: {total_time / 60:.1f} minutes")


if __name__ == "__main__":
    asyncio.run(main())
