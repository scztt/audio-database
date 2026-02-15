"""Tidal interpolation engine — shared infrastructure.

Contains: cepstral wipe, spectral OLA, tidal helpers, two-stream rendering.
Settings and anchors live in the experiment entrypoint files.
"""

import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ..database import AudioDatabase


# ---------------------------------------------------------------------------
# Audio loading with varispeed
# ---------------------------------------------------------------------------


def load_window(filepath, center_s, window_s=4.0, sr=44100, speed=1.0, stereo=False):
    """Load a window of audio, optionally with varispeed (+-20% etc).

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
        #   mono (samples,)        -> duplicate to both channels
        #   mono (1, samples)      -> duplicate to both channels
        #   multichannel (>2, N)   -> take first two channels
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
    rms_correction=False,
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

    # --- Time-domain RMS correction ---
    if not rms_correction:
        return blended.astype(np.float32)

    # ISTFT overlap-add with blended phases causes energy loss (destructive
    # interference at frame boundaries).  Measure actual vs expected RMS in
    # short windows and apply a smooth gain envelope to compensate.
    rms_win = n_fft
    rms_hop = hop_length
    n_rms = 1 + (n - rms_win) // rms_hop
    if n_rms >= 3:
        expected_rms = np.zeros(n_rms, dtype=np.float64)
        actual_rms = np.zeros(n_rms, dtype=np.float64)
        for ri in range(n_rms):
            s = ri * rms_hop
            e = s + rms_win
            t_center = (s + e) / 2.0 / n
            a_rms = np.sqrt(np.mean(a_audio[s:e].astype(np.float64) ** 2))
            b_rms = np.sqrt(np.mean(b_audio[s:e].astype(np.float64) ** 2))
            expected_rms[ri] = (1.0 - t_center) * a_rms + t_center * b_rms
            actual_rms[ri] = np.sqrt(np.mean(blended[s:e].astype(np.float64) ** 2))

        # Compute gain ratio, clamp to avoid extreme boosts
        gain = np.where(
            actual_rms > eps,
            np.clip(expected_rms / actual_rms, 0.5, 2.0),
            1.0,
        )
        # Smooth the gain curve to avoid clicks
        from scipy.ndimage import uniform_filter1d
        gain = uniform_filter1d(gain, size=min(5, n_rms)).astype(np.float32)

        # Interpolate to sample-level and apply
        gain_samples = np.interp(
            np.arange(n),
            np.arange(n_rms) * rms_hop + rms_win // 2,
            gain,
        ).astype(np.float32)
        blended = blended * gain_samples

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


def make_blend_fn(direction, n_fft, taper, curve_power=3.0, phase_mode="magdist",
                  rms_correction=False):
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
                    rms_correction=rms_correction,
                )
            return result

        return cepwipe_core(
            a, b, sr,
            n_fft=n_fft, hop_length=n_fft // 4,
            direction=direction, curve_type=curve_type,
            curve_power=curve_power, taper=taper,
            phase_mode=phase_mode,
            rms_correction=rms_correction,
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
    db, anchors, rng, pool_k=50, scale="6s", mode="average",
    models=None, weights=None,
):
    """Search wide from each anchor, build a pool of unique entries.

    Uses all configured models with weighted score fusion.
    Always includes the anchor files themselves in the pool.
    """
    models = models or ["vggish"]
    weights = weights or [1.0] * len(models)
    scale_s = float(scale.rstrip("s"))

    pool = []
    seen_files = set()

    # Always inject anchors themselves first
    for anchor_file, anchor_time in anchors:
        if anchor_file not in seen_files:
            seen_files.add(anchor_file)
            pool.append({
                "file": anchor_file,
                "start": anchor_time,
                "end": anchor_time + scale_s,
            })

    for anchor_file, anchor_time in anchors:
        anchor_name = Path(anchor_file).stem[:30]
        print(
            f"  Searching from {anchor_name} @ {anchor_time:.0f}s ...",
            end="",
            flush=True,
        )
        try:
            # Search each model, fuse scores by file
            file_scores = {}
            for model, weight in zip(models, weights):
                results = await db.search(
                    anchor_file,
                    anchor_time,
                    model=model,
                    scale=scale,
                    mode=mode,
                    max_results=pool_k * 2,
                    unique_files=True,
                    exclude_file=False,
                )
                for r in results:
                    f = r["file"]
                    if f not in file_scores:
                        file_scores[f] = {"entry": r, "score": 0.0}
                    file_scores[f]["score"] += r.get("score", 0) * weight

            # Sort by fused score, take top pool_k
            ranked = sorted(
                file_scores.values(), key=lambda x: x["score"], reverse=True
            )
            added = 0
            for item in ranked[:pool_k]:
                entry = item["entry"]
                if entry["file"] not in seen_files:
                    seen_files.add(entry["file"])
                    pool.append(entry)
                    added += 1
            print(f" {len(ranked)} results, {added} new unique files")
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
