"""Long-form generative interpolation — tidal v4.

Tidal breathing between smeared and fast, now with:
- 6 drone/sustained anchors (cello, melodica, bowls, game amb, chrysanth)
- Smaller similarity pool (~400 entries) seeded from anchors via 6s index
- 16% of non-anchor destinations from similarity pool
- 8x layering target for anchor/pool moments, light (2-3x) otherwise
- Full FFT spread: 1024, 2048, 4096, 8192, 16384
- Anchors return frequently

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
SEED = 5001
ANCHOR_SCALE = "6s"  # wider context for anchor similarity search

# 6 drone/sustained anchors: (file_path, query_time_at_~20%)
MUSIC_ANCHORS = [
    (SOUNDS_ROOT + "cello/scelsi.wav", 8.0),                    # sustained bowed cello (40s, 20%=8s)
    (SOUNDS_ROOT + "melodica/1.wav", 0.8),                      # melodica drone (4.1s, 20%=0.8s)
    (SOUNDS_ROOT + "bowls/slide.flac", 14.7),                   # resonant metallic slide (73.6s, 20%=14.7s)
    (SOUNDS_ROOT + "SystemShock/amb/AMBHOR3.WAV", 2.7),         # game ambient drone (13.3s, 20%=2.7s)
    (SOUNDS_ROOT + "sampled/drone/coltranehorn1.wav", 3.7),     # horn drone (18.3s, 20%=3.7s)
    (SOUNDS_ROOT + "chrysanth -_SC_210726_185606.mp3", 178.8),  # live performance (893s, 20%=179s)
]
SIMILARITY_POOL_K = 70  # per anchor, unique files → ~400 total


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
# Tidal v3 helpers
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

    tide=0 -> deep/smeared, tide=1 -> fast.
    v4: light base layering (2-3x), anchor moments get boosted to 8x separately.
    """
    jitter = lambda: float(np.exp(rng.normal(0, 0.1)))

    # Grain: 15s deep, 0.2s fast (less extreme than v1's 30s)
    grain = float(loglerp(15.0, 0.2, tide)) * jitter()
    grain = float(np.clip(grain, 0.12, 20.0))

    # Overlap: 3x deep, 1.5x fast — usually light layering
    # 10% chance of heavier layering (up to 8x) when deep
    if tide < 0.3 and rng.uniform() < 0.10:
        overlap = float(loglerp(8.0, 4.0, tide / 0.3)) * jitter()
    else:
        overlap = float(loglerp(3.0, 1.5, tide)) * jitter()
    overlap = float(np.clip(overlap, 1.1, 10.0))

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


async def build_similarity_pool(db, rng):
    """Search wide from each anchor using 6s index, build a pool of ~400 unique entries."""
    pool = []
    seen_files = set()

    for anchor_file, anchor_time in MUSIC_ANCHORS:
        anchor_name = Path(anchor_file).stem[:30]
        print(f"  Searching from {anchor_name} @ {anchor_time:.0f}s ...", end="", flush=True)
        try:
            results = await db.search(
                anchor_file, anchor_time,
                model='vggish', scale=ANCHOR_SCALE, mode=MODE,
                max_results=SIMILARITY_POOL_K,
                unique_files=True, exclude_file=False,
            )
            added = 0
            for r in results:
                if r['file'] not in seen_files:
                    seen_files.add(r['file'])
                    pool.append(r)
                    added += 1
            print(f" {len(results)} results, {added} new unique files")
        except Exception as e:
            print(f" ERROR: {e}")

    # Shuffle the pool
    rng.shuffle(pool)
    return pool


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    db = AudioDatabase(SOUNDS_ROOT)
    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=[SCALE, ANCHOR_SCALE], modes=[MODE])
    load_time = time.perf_counter() - t0
    print(f"  Loaded in {load_time:.1f}s")
    for key, idx in db.indexes.items():
        print(
            f"  {key}: {idx.n_vectors:,} vectors, {idx.dim}d, {len(idx.files):,} files"
        )

    # Build similarity pool from drone anchors (using 6s index)
    print(f"\nBuilding similarity pool from {len(MUSIC_ANCHORS)} drone anchors (6s index):")
    similarity_pool = await build_similarity_pool(db, rng)
    print(f"  Total pool: {len(similarity_pool)} unique entries")

    # Anchor entries for direct returns (with their index metadata)
    anchors = []
    for anchor_file, anchor_time in MUSIC_ANCHORS:
        anchors.append({
            'file': anchor_file,
            'start': max(0.0, anchor_time - 0.5),
            'end': anchor_time + 0.5,
        })

    # Each anchor appears ~5 times (more repetition than v1)
    anchor_queue = list(range(len(anchors))) * 5
    rng.shuffle(anchor_queue)
    transitions_since_anchor = 0

    print(f"\nAnchors ({len(anchors)} drones, each returns ~5x, 8x layering on approach):")
    for i, a in enumerate(anchors):
        print(f"  [{i}] {Path(a['file']).stem[:50]}  @ {a['start']:.1f}s")

    target_s = TARGET_MINUTES * 60
    total_rendered_s = 0.0
    pair_idx = 0
    all_pair_audio = []
    all_tides = []
    t_start = time.perf_counter()

    source = random_entry(db, rng)

    # Tidal oscillator — faster advancement = more cycles = more fast sections
    tide_phase = 0.0

    print(f"\nTarget: {TARGET_MINUTES} minutes ({target_s:.0f}s)")
    print("TIDAL v4: drone anchors (6s), ~400 pool, 8x anchor layering, full FFT")
    print("=" * 70)

    while total_rendered_s < target_s:
        # Advance tide — faster than v1 for more fast/slow cycling
        tide_phase += rng.uniform(0.08, 0.22)
        tide = float((1.0 - np.cos(tide_phase * 2 * np.pi)) / 2.0)

        # Decide destination source: anchor / similarity pool / random
        transitions_since_anchor += 1
        dest_type = "random"

        # Anchor: high probability, tight interval (every 3-6 transitions)
        if anchor_queue and transitions_since_anchor >= 2:
            prob = min(0.8, transitions_since_anchor / 6.0)
            if rng.uniform() < prob:
                dest_type = "anchor"

        # Similarity pool: 16% of non-anchor destinations
        if dest_type == "random" and similarity_pool and rng.uniform() < 0.16:
            dest_type = "pool"

        # Get parameters from tide
        grain_size, overlap_factor, transition_dur, n_fft = tide_params(tide, rng)

        # Moving toward an anchor or pool entry: heavy layering (8x target)
        if dest_type in ("anchor", "pool"):
            overlap_factor = max(overlap_factor, 8.0)
            grain_size = max(grain_size, grain_size * 2.0)

        taper = max(4, n_fft // 16)
        hop = grain_size / overlap_factor
        overlap_s = max(0.0, grain_size - hop)
        n_steps = max(4, int(transition_dur / hop))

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
            dest = random_entry(db, rng)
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

        a_name = Path(source['file']).stem[:25]
        b_name = Path(dest['file']).stem[:25]
        print(
            f"\n[{pair_idx:3d}] {character} t={tide:.2f}  "
            f"{a_name} -> {b_name}{tag}\n"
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

        # Walk: destination becomes source
        source = dest

    print(f"\n{'=' * 70}")
    print(f"Generated {pair_idx} transitions, {total_rendered_s:.0f}s total")
    print("Concatenating with tide-aware crossfades...")

    # Crossfades: longer when deep, shorter when fast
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

    outpath = OUTPUT_DIR / "showcase_tidal4.wav"
    sf.write(str(outpath), final, SAMPLE_RATE)
    final_dur = len(final) / SAMPLE_RATE
    total_time = time.perf_counter() - t_start
    print(f"\nWrote {outpath}  ({final_dur / 60:.1f} minutes)")
    print(f"Total processing time: {total_time / 60:.1f} minutes")


if __name__ == "__main__":
    asyncio.run(main())
