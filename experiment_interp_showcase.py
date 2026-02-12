"""Interpolation showcase experiment.

Runs 10 diverse interpolation pairs across 3 search modes (vggish, mel, fused)
with 40 steps each. Extracts 4s windows around each match, crossfade-concatenates
them into continuous audio files, and writes a markdown report with benchmarks.
"""

import asyncio
import json
import os
import time
from pathlib import Path
from random import random

import librosa
import numpy as np
import soundfile as sf

from audiodb.database import AudioDatabase

SOUNDS_ROOT = "/Volumes/chrys-rescue/_final/_sounds/"
OUTPUT_DIR = Path("report_interp_showcase")
SAMPLE_RATE = 44100  # output sample rate
N_STEPS = 180
SCALE = "6s"
MODE = "average"

_grain_rng = np.random.default_rng(42)

def GRAIN_PARAMS(t: float) -> tuple[float, float]:
    """Return (grain_s, grain_hop_s) for interpolation position t in [0, 1].

    Examples:
        lambda t: (0.2, 0.1)                          # constant
        lambda t: (0.2 + 0.8*t, 0.05 + 0.15*t)       # both grow with t
        lambda t: (_grain_rng.uniform(0.01, 1.0), 0.1) # random grain, fixed hop
    """
    grain_s = 0
    grain_hop_s = _grain_rng.uniform(0.0, 1.0)
    grain_hop_s = pow(grain_hop_s, 4.0) * 4 + 0.2
    # return grain_hop_s * _grain_rng.uniform(grain_hop_s + 0.2, grain_hop_s * 3), grain_hop_s
    return 1.5, 0.5

POOL_K = 180  # adaptive pool size — higher = more diverse/lower-similarity picks (default was 75)
NO_REPEATS = True  # exclude previously picked segments from the pool

# --- Cepstral blend / wipe configuration ---
CEP_FFT = 1024       # FFT size for cepstral processing
CEP_TAPER = 40       # quefrency boundary taper (bins)
CEP_CURVE = 3.0      # ease curve power

# Blend modes to render. Comment/uncomment as needed:
#   'hann'              — simple Hann crossfade (reference)
#   'cepwipe_down'      — quefrency wipe high->low (A envelope lingers)
#   'cepwipe_up'        — quefrency wipe low->high (B envelope arrives first)
#   'cepblend_max'      — pick larger cepstral magnitude per bin
#   'cepblend_softmax'  — smooth dominant-feature selection (k=4)
#   'cepblend_rms'      — additive, both signals always contribute
#   'cepblend_min'      — spectral intersection, only shared features
#   'cepblend_multiply' — geometric mean, spectral gate effect
#   'cepwipe_up_down'   — alternates up and down wipe per overlap
BLEND_LIST = [
    # 'hann',
    # 'cepwipe_down',
    # 'cepwipe_up',
    'cepwipe_up_down',
    # 'cepblend_max',
    # 'cepblend_softmax',
    # 'cepblend_rms',
    # 'cepblend_min',
    # 'cepblend_multiply',
]

# Interpolation pairs — (file_a, time_a, file_b, time_b, description)
PAIRS = [
    # organic -> synthetic
    # (
    #     "fx/Douglas Quin - Antarctica (1998) flac/01 - Emperor Penguins.flac", 30.0,
    #     "fx/HighVoltage/High Voltage Lab - Electric Wand - 0.1 Meters. Electricity,Arc,50Hz,Large,Sparks,Tonal,Crunch,Fast,Various_01.wav", 3.0,
    #     "Emperor penguins -> electric arc"
    # ),
    # # tonal -> noise
    # (
    #     "cello/scelsi.wav", 15.0,
    #     # "rawNoise/1-good.wav"
    #     "/Volumes/chrys-rescue/_final/_sounds/salamander/A1v1.wav", 0.0,
    #     "Scelsi cello -> raw noise"
    # ),
    # # nature -> rhythm
    # (
    #     "fx/Animals/Amphibians/5104 FX Oneshot Animal Frog Chorus.wav", 2.0,
    #     "bowls/hits.flac", 15.0,
    #     "Frog chorus -> bowl hits"
    # ),
    # # voice -> machine
    # (
    #     "angelvox/vox-292.wav", 10.0,
    #     "ambient propane/DRILL.WAV", 4.0,
    #     "Processed vocal -> industrial drill"
    # ),
    # # underwater -> air
    # (
    #     "fx/British Library - Sounds of the Deep (2007) flac/05 - Weddell Seal.flac", 20.0,
    #     "zoom-recordings/cicadas-syracuse-xy.flac", 60.0,
    #     "Weddell seal -> cicadas"
    # ),
    # # instrument -> texture
    # (
    #     "kalimba/1=kalimba_f126-v2.wav", 1.0,
    #     "noise/noise 11.aiff", 10.0,
    #     "Kalimba -> noise texture"
    # ),
    # # rainforest -> percussion
    # (
    #     "fx/Douglas Quin - Caratinga; Soundscapes from Brazil's Atlantic Rainforest (2001) flac/02 - Brown Howler Monkeys.flac", 30.0,
    #     "_drum_studies/00-Dolly.flac", 40.0,
    #     "Howler monkeys -> drums"
    # ),
    # # small instrument -> scary voice
    # (
    #     "melodica/1.wav", 0.5,
    #     "zoom-recordings/adalyn-scary-vox-xy.flac", 5.0,
    #     "Melodica -> scary child voice"
    # ),
    # # walrus -> dense harmonic
    # (
    #     "fx/British Library - Sounds of the Deep (2007) flac/02 - Walrus.flac", 30.0,
    #     "poems/Landry-Dickie_Fifteen-Saxophones_01-Fifteen-Saxophones.flac", 45.0,
    #     "Walrus -> 15 saxophones"
    # ),
    # # crackling -> sustained
    # (
    #     "freesound/Fireworks Crackle.wav", 10.0,
    #     "cello/scelsi-24.wav", 15.0,
    #     "Fireworks crackle -> Scelsi cello"
    # ),
    # # glacier -> breakbeat
    # (
    #     "fx/Douglas Quin - Antarctica (1998) flac/05 - Canada Glacier.flac", 20.0,
    #     "_drum_studies/00-Chroma 3 (Dark Dub).flac", 30.0,
    #     "Glacier ice -> dark dub"
    # ),
    # # creature -> electronic
    # (
    #     "fx/CreatureVocals/Vocal Creature 01.wav", 2.0,
    #     "noise/autechre.flac", 60.0,
    #     "Creature vocal -> Autechre"
    # ),
    # # metallic -> melodic
    # (
    #     "bowls/rattle.flac", 10.0,
    #     "Vince Guaraldi Trio - Christmas Time Is Here (Instrumental).wav", 30.0,
    #     "Rattle -> Guaraldi jazz piano"
    # ),
    # # squelch -> crackle
    # (
    #     "fx/Squelches/FX Squelch 1.wav", 1.0,
    #     "freesound/Fireworks Crackle.wav", 10.0,
    #     "Squelches -> fireworks crackle"
    # ),
    # # candelabra -> seal
    # (
    #     "candelabra-hit/Marker 01.flac", 1.0,
    #     "fx/British Library - Sounds of the Deep (2007) flac/05 - Weddell Seal.flac", 40.0,
    #     "Candelabra hit -> Weddell seal"
    # ),
    # # lamp scrape -> kalimba
    # (
    #     "lamp-scrape/Marker 01.flac", 2.0,
    #     "kalimba/1=kalimba_f126-v2.wav", 0.5,
    #     "Lamp scrape -> kalimba"
    # ),
    (
        "SystemShock/vEmails/english/EM0407.WAV", 20.0,
        "poems/Alice Notley/Notley-Alice_19_Woman-with-Antlers_UPenn_11-6-06.flac", 15,
        "assasin -> shodan"
    )
]


def resolve_path(rel: str) -> str:
    """Resolve relative path against SOUNDS_ROOT, checking existence."""
    full = os.path.join(SOUNDS_ROOT, rel)
    if os.path.exists(full):
        return full
    # Try glob for fuzzy match
    parent = Path(full).parent
    name = Path(full).name
    if parent.exists():
        matches = list(parent.glob(f"{name}*"))
        if not matches:
            # try case-insensitive
            matches = [p for p in parent.iterdir()
                       if p.name.lower().startswith(name.lower().split('.')[0])]
        if matches:
            return str(matches[0])
    return full  # return as-is, let it fail later with clear error


def load_window(filepath: str, center_s: float, window_s: float = 4.0,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a window of audio centered on center_s, with padding at edges."""
    half = window_s / 2.0
    start_s = max(0.0, center_s - half)

    # Get file duration without loading
    info = sf.info(filepath)
    file_dur = info.duration
    end_s = min(file_dur, start_s + window_s)
    start_s = max(0.0, end_s - window_s)  # readjust if end-clamped

    duration = end_s - start_s
    y, _ = librosa.load(filepath, sr=sr, offset=start_s, duration=duration, mono=True)
    return y


def granular_ola(segments: list, overlaps_s: list,
                 sr: int = SAMPLE_RATE) -> np.ndarray:
    """Overlap-add segments with Hann windows and per-segment overlap.

    Each grain gets a Hann window applied, then grains are summed at
    hop = grain_length - overlap. The Hann envelope gives smooth
    amplitude transitions between grains.

    overlaps_s: per-segment overlap in seconds (len == len(segments)).
    The overlap for segment i controls how much it overlaps with segment i+1.
    """
    if not segments:
        return np.array([], dtype=np.float32)
    if len(segments) == 1:
        seg = segments[0]
        win = np.hanning(len(seg)).astype(np.float32)
        return seg * win

    def _overlap_samples(i):
        return int(overlaps_s[i] * sr) if i < len(overlaps_s) else 0

    # Calculate total output length
    total_len = len(segments[0])
    for i, seg in enumerate(segments[1:]):
        ov = _overlap_samples(i)
        hop = max(1, len(seg) - min(ov, len(seg) - 1))
        total_len += hop

    out = np.zeros(total_len, dtype=np.float32)
    pos = 0

    for i, seg in enumerate(segments):
        n = len(seg)
        win = np.hanning(n).astype(np.float32)
        grain = seg * win

        end = min(pos + n, total_len)
        actual = end - pos
        out[pos:end] += grain[:actual]

        ov = _overlap_samples(i)
        hop = max(1, n - min(ov, n - 1))
        pos += hop

    # Normalize by the overlap envelope to avoid amplitude bumps
    env = np.zeros(total_len, dtype=np.float32)
    pos = 0
    for i, seg in enumerate(segments):
        n = len(seg)
        win = np.hanning(n).astype(np.float32)
        end = min(pos + n, total_len)
        actual = end - pos
        env[pos:end] += win[:actual]
        ov = _overlap_samples(i)
        hop = max(1, n - min(ov, n - 1))
        pos += hop

    # Avoid division by zero, normalize where envelope > threshold
    mask = env > 0.01
    out[mask] /= env[mask]

    return out




def _build_cep_mask(n_ceps, half, boundary_f, taper=4):
    """Build a symmetric cepstral mask with anti-aliased (float) boundary.

    boundary_f: how many cepstral bins "belong to A" (0.0 to half).
    Taper creates a linear ramp BELOW the boundary only.
    """
    bins = np.arange(half + 1, dtype=np.float64)
    if taper > 0:
        half_mask = np.clip((boundary_f - bins) / taper, 0.0, 1.0)
    else:
        half_mask = (bins < boundary_f).astype(np.float64)
    mask = np.zeros(n_ceps, dtype=np.float64)
    mask[:half + 1] = half_mask
    mask[half + 1:] = half_mask[half - 1:0:-1]
    return mask


def cepwipe_core(a_audio, b_audio, sr, n_fft=2048, hop_length=512,
                 direction='down', curve_power=1.0, curve_type='ease_in',
                 taper=4, phase_mode='linear', merge='blend'):
    """Energy-conserving cepstral wipe with direction, curve, taper, and phase control.

    direction: 'down' sweeps high→low quefrency (B's fine structure first),
               'up' sweeps low→high (B's envelope first).
    curve_type: 'ease_out' = 1-(1-t)^p (correct for down), 'ease_in' = t^p.
    taper: bins of smooth crossover at boundary.
    phase_mode: 'matched' (default best), 'steered', 'natural', 'linear', etc.
    merge: 'blend' (wipe with mask), 'max', 'softmax', 'rms', 'min', 'multiply'.
    """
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

        if curve_type == 'ease_out':
            t_curved = 1.0 - (1.0 - t) ** curve_power
        else:
            t_curved = t ** curve_power

        if direction == 'down':
            boundary_f = half * (1.0 - t_curved)
        else:
            boundary_f = half * t_curved

        mask = _build_cep_mask(n_ceps, half, boundary_f, taper=taper)

        if direction == 'up':
            mask = 1.0 - mask

        if merge == 'blend':
            merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps
        else:
            # All non-blend modes: uniform (1-t)/t crossfade, no wipe
            a_term = (1.0 - t) * a_ceps
            b_term = t * b_ceps
            if merge == 'max':
                merged_ceps = np.where(np.abs(a_term) >= np.abs(b_term), a_term, b_term)
            elif merge == 'softmax':
                k = 4.0
                abs_a = np.abs(a_term) ** k + eps
                abs_b = np.abs(b_term) ** k + eps
                w = abs_a / (abs_a + abs_b)
                merged_ceps = w * a_term + (1.0 - w) * b_term
            elif merge == 'rms':
                s = np.sign(a_term + b_term + eps)
                merged_ceps = s * np.sqrt(a_term ** 2 + b_term ** 2)
            elif merge == 'min':
                intersection = np.where(np.abs(a_ceps) <= np.abs(b_ceps),
                                        a_ceps, b_ceps)
                if t <= 0.5:
                    t2 = t * 2.0
                    merged_ceps = (1.0 - t2) * a_ceps + t2 * intersection
                else:
                    t2 = (t - 0.5) * 2.0
                    merged_ceps = (1.0 - t2) * intersection + t2 * b_ceps
            elif merge == 'multiply':
                s = np.sign(a_ceps + b_ceps + eps)
                geomean = s * np.sqrt(np.abs(a_ceps * b_ceps))
                if t <= 0.5:
                    t2 = t * 2.0
                    merged_ceps = (1.0 - t2) * a_ceps + t2 * geomean
                else:
                    t2 = (t - 0.5) * 2.0
                    merged_ceps = (1.0 - t2) * geomean + t2 * b_ceps
            else:
                merged_ceps = a_term + b_term  # fallback: sum
        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # Energy conservation
        a_energy = np.sum(A_mag[:, t_idx] ** 2)
        b_energy = np.sum(B_mag[:, t_idx] ** 2)
        target_energy = (1.0 - t) * a_energy + t * b_energy
        merged_energy = np.sum(merged_mag ** 2)
        if merged_energy > eps:
            merged_mag = merged_mag * np.sqrt(target_energy / merged_energy)

        # Phase blending
        if phase_mode == 'matched':
            a_frac = np.mean(mask[:half + 1])
            weighted = a_frac * A[:, t_idx] + (1.0 - a_frac) * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == 'steered':
            a_frac = np.mean(mask[:half + 1])
            rel_mag = merged_mag / (np.max(merged_mag) + eps)
            per_bin_a = a_frac ** (1.0 / (rel_mag + 0.1))
            weighted = per_bin_a * A[:, t_idx] + (1.0 - per_bin_a) * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == 'natural':
            weighted = (1.0 - t) * A[:, t_idx] + t * B[:, t_idx]
            phase = np.angle(weighted)
        else:
            phase = (1.0 - t) * A_phase[:, t_idx] + t * B_phase[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


def _spectral_ola(segments, overlaps_s, blend_fn, sr=SAMPLE_RATE):
    """Generic OLA using a spectral blend function for overlap regions."""
    if not segments:
        return np.array([], dtype=np.float32)
    if len(segments) == 1:
        return segments[0].copy()

    def _ov_samples(i):
        return int(overlaps_s[i] * sr) if i < len(overlaps_s) else 0

    out = segments[0].copy()

    for i in range(1, len(segments)):
        seg = segments[i]
        ov = _ov_samples(i - 1)
        ov = min(ov, len(out), len(seg) - 1)

        if ov <= 0:
            out = np.concatenate([out, seg])
            continue

        a_tail = out[-ov:]
        b_head = seg[:ov]
        blended = blend_fn(a_tail, b_head, sr)

        out = np.concatenate([out[:-ov], blended, seg[ov:]])

    # Short fade in/out to avoid clicks at edges
    fade_n = min(1024, len(out) // 4)
    if fade_n > 0:
        fade_in = np.linspace(0, 1, fade_n, dtype=np.float32)
        fade_out = np.linspace(1, 0, fade_n, dtype=np.float32)
        out[:fade_n] *= fade_in
        out[-fade_n:] *= fade_out

    return out.astype(np.float32)


def _make_blend_fn(merge, direction):
    """Create a cepstral blend/wipe function from current config."""
    curve_type = 'ease_out' if direction == 'down' else 'ease_in'
    def fn(a, b, sr):
        return cepwipe_core(a, b, sr, n_fft=CEP_FFT, hop_length=CEP_FFT // 4,
                            direction=direction, curve_type=curve_type,
                            curve_power=CEP_CURVE, taper=CEP_TAPER,
                            phase_mode='matched', merge=merge)
    return fn


def _make_ola_fn(blend_fn):
    """Create an OLA wrapper for a spectral blend function."""
    def fn(segments, overlaps_s, sr=SAMPLE_RATE):
        return _spectral_ola(segments, overlaps_s, blend_fn, sr)
    return fn


def _make_alternating_ola_fn(blend_fn_a, blend_fn_b):
    """Create an OLA wrapper that alternates between two blend functions per overlap."""
    def fn(segments, overlaps_s, sr=SAMPLE_RATE):
        if not segments:
            return np.array([], dtype=np.float32)
        if len(segments) == 1:
            return segments[0].copy()

        def _ov_samples(i):
            return int(overlaps_s[i] * sr) if i < len(overlaps_s) else 0

        out = segments[0].copy()
        fns = [blend_fn_a, blend_fn_b]

        for i in range(1, len(segments)):
            seg = segments[i]
            ov = _ov_samples(i - 1)
            ov = min(ov, len(out), len(seg) - 1)

            if ov <= 0:
                out = np.concatenate([out, seg])
                continue

            a_tail = out[-ov:]
            b_head = seg[:ov]
            blended = fns[(i - 1) % 2](a_tail, b_head, sr)

            out = np.concatenate([out[:-ov], blended, seg[ov:]])

        fade_n = min(1024, len(out) // 4)
        if fade_n > 0:
            fade_in = np.linspace(0, 1, fade_n, dtype=np.float32)
            fade_out = np.linspace(1, 0, fade_n, dtype=np.float32)
            out[:fade_n] *= fade_in
            out[-fade_n:] *= fade_out

        return out.astype(np.float32)
    return fn


# Build BLEND_MODES dynamically from BLEND_LIST + config
BLEND_MODES = {}
for _name in BLEND_LIST:
    if _name == 'hann':
        BLEND_MODES[_name] = granular_ola
    elif _name == 'cepwipe_up_down':
        BLEND_MODES[_name] = _make_alternating_ola_fn(
            _make_blend_fn('blend', 'up'), _make_blend_fn('blend', 'down'))
    elif _name.startswith('cepwipe_'):
        _dir = _name.split('_', 1)[1]  # 'down' or 'up'
        BLEND_MODES[_name] = _make_ola_fn(_make_blend_fn('blend', _dir))
    elif _name.startswith('cepblend_'):
        _merge = _name.split('_', 1)[1]  # 'max', 'softmax', etc.
        BLEND_MODES[_name] = _make_ola_fn(_make_blend_fn(_merge, 'down'))


async def run_interp(db: AudioDatabase, pair_idx: int,
                     file_a: str, time_a: float,
                     file_b: str, time_b: float,
                     search_mode: str) -> dict:
    """Run one interpolation and return results + timing."""
    t0 = time.perf_counter()

    if search_mode == 'fused':
        path = await db.interpolate(
            source_a=(file_a, time_a),
            source_b=(file_b, time_b),
            n_steps=N_STEPS,
            models=['vggish', 'mel'],
            weights=[0.5, 0.5],
            pool_k=POOL_K,
            scale=SCALE, mode=MODE,
            no_repeats=NO_REPEATS,
        )
    else:
        # Single model — use the model-specific interpolation
        path = await db.interpolate(
            source_a=(file_a, time_a),
            source_b=(file_b, time_b),
            n_steps=N_STEPS,
            models=[search_mode],
            weights=[1.0],
            pool_k=POOL_K,
            scale=SCALE, mode=MODE,
            no_repeats=NO_REPEATS,
        )

    elapsed = time.perf_counter() - t0
    return {
        'pair_idx': pair_idx,
        'mode': search_mode,
        'path': path,
        'elapsed_s': elapsed,
        'file_a': file_a,
        'time_a': time_a,
        'file_b': file_b,
        'time_b': time_b,
    }


def extract_and_render(result, audio_files):
    """Extract audio segments from an interpolation result and render all blend modes."""
    pair_idx = result['pair_idx']
    mode = result['mode']
    path = result['path']

    if not path:
        return

    segments = []
    overlaps = []
    for step_info in path:
        t = step_info['t']
        grain_s, grain_hop_s = GRAIN_PARAMS(t)
        overlap_s = max(0.0, grain_s - grain_hop_s)

        fpath = step_info['file']
        center = (step_info['start'] + step_info['end']) / 2.0
        try:
            seg = load_window(fpath, center, window_s=grain_s)
            if len(seg) > 0:
                segments.append(seg)
                overlaps.append(overlap_s)
        except Exception as e:
            print(f"    WARN: could not load {fpath} @{center:.1f}s: {e}")

    if not segments:
        return

    for blend_name, blend_fn in BLEND_MODES.items():
        concat = blend_fn(segments, overlaps)
        peak = np.abs(concat).max()
        if peak > 0:
            concat = concat * (0.9 / peak)

        fname = f"pair{pair_idx:02d}_{mode}_{blend_name}.wav"
        outpath = OUTPUT_DIR / fname
        sf.write(str(outpath), concat, SAMPLE_RATE)
        dur = len(concat) / SAMPLE_RATE
        audio_files.append({
            'pair_idx': pair_idx,
            'mode': mode,
            'blend': blend_name,
            'filename': fname,
            'duration_s': dur,
            'n_segments': len(segments),
        })
        print(f"    {fname}: {dur:.1f}s ({len(segments)} segments)")


async def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    db = AudioDatabase(SOUNDS_ROOT)

    print("Loading indexes...")
    t0 = time.perf_counter()
    await db.load(scales=[SCALE], modes=[MODE])
    load_time = time.perf_counter() - t0
    print(f"  Loaded in {load_time:.1f}s")

    # Print index stats
    index_stats = {}
    for key, idx in db.indexes.items():
        index_stats[key] = {
            'n_vectors': idx.n_vectors,
            'dim': idx.dim,
            'n_files': len(idx.files),
        }
        print(f"  {key}: {idx.n_vectors:,} vectors, {idx.dim}d, {len(idx.files):,} files")

    # Resolve all paths first and validate
    resolved_pairs = []
    for i, (fa, ta, fb, tb, desc) in enumerate(PAIRS):
        fa_full = resolve_path(fa)
        fb_full = resolve_path(fb)
        if not os.path.exists(fa_full):
            print(f"  SKIP pair {i}: {fa} not found")
            continue
        if not os.path.exists(fb_full):
            print(f"  SKIP pair {i}: {fb} not found")
            continue
        resolved_pairs.append((i, fa_full, ta, fb_full, tb, desc))
        print(f"  Pair {i}: {desc}")

    if not resolved_pairs:
        print("No valid pairs found!")
        return

    # Run interpolation + render audio for each query immediately
    all_results = []
    audio_files = []
    modes = ['vggish', 'mel', 'fused']

    for idx, fa, ta, fb, tb, desc in resolved_pairs:
        print(f"\n--- Pair {idx}: {desc} ---")
        for mode in modes:
            print(f"  {mode}...", end="", flush=True)
            try:
                result = await run_interp(db, idx, fa, ta, fb, tb, mode)
                result['description'] = desc
                all_results.append(result)
                print(f" {result['elapsed_s']:.2f}s ({len(result['path'])} steps)")
                # Render audio immediately after query
                extract_and_render(result, audio_files)
            except Exception as e:
                print(f" ERROR: {e}")

    # Write markdown report
    print("\nWriting report...")
    write_report(all_results, audio_files, index_stats, load_time)

    # Write raw JSON data
    json_data = {
        'index_stats': index_stats,
        'load_time_s': load_time,
        'results': [
            {
                'pair_idx': r['pair_idx'],
                'mode': r['mode'],
                'description': r.get('description', ''),
                'elapsed_s': r['elapsed_s'],
                'file_a': r['file_a'],
                'time_a': r['time_a'],
                'file_b': r['file_b'],
                'time_b': r['time_b'],
                'n_steps': len(r['path']),
                'steps': [
                    {
                        'step': s['step'],
                        't': s['t'],
                        'score': s['score'],
                        'pool_size': s.get('pool_size'),
                        'pool_score_min': s.get('pool_score_min'),
                        'pool_score_max': s.get('pool_score_max'),
                        'file': s['file'],
                        'start': s['start'],
                        'end': s['end'],
                    }
                    for s in r['path']
                ],
            }
            for r in all_results
        ],
    }
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"\nDone! Output in {OUTPUT_DIR}/")


def write_report(all_results, audio_files, index_stats, load_time):
    """Write the markdown report."""
    lines = []
    lines.append("# Interpolation Showcase Report")
    lines.append("")
    # Show grain params at t=0, 0.5, 1 to characterize the functions
    g0, h0 = GRAIN_PARAMS(0)
    g5, h5 = GRAIN_PARAMS(0.5)
    g1, h1 = GRAIN_PARAMS(1)
    grain_desc = (f"grain={g0:.2f}/{g5:.2f}/{g1:.2f}s "
                  f"hop={h0:.2f}/{h5:.2f}/{h1:.2f}s (t=0/0.5/1)")
    lines.append(f"**Scale:** {SCALE} | **Mode:** {MODE} | **Steps:** {N_STEPS} | **Pool K:** {POOL_K} | {grain_desc}")
    lines.append("")

    # Index stats
    lines.append("## Index Statistics")
    lines.append("")
    lines.append("| Index | Vectors | Dim | Files |")
    lines.append("|-------|---------|-----|-------|")
    for key, stats in index_stats.items():
        lines.append(f"| {key} | {stats['n_vectors']:,} | {stats['dim']} | {stats['n_files']:,} |")
    lines.append("")
    lines.append(f"Index load time: {load_time:.1f}s")
    lines.append("")

    # Benchmark summary
    lines.append("## Benchmark Summary")
    lines.append("")
    lines.append("| Mode | Mean (s) | Median (s) | Min (s) | Max (s) | Total (s) |")
    lines.append("|------|----------|------------|---------|---------|-----------|")
    for mode in ['vggish', 'mel', 'fused']:
        times = [r['elapsed_s'] for r in all_results if r['mode'] == mode]
        if times:
            lines.append(
                f"| {mode} | {np.mean(times):.2f} | {np.median(times):.2f} | "
                f"{min(times):.2f} | {max(times):.2f} | {sum(times):.2f} |"
            )
    lines.append("")

    # Per-pair details
    lines.append("## Interpolation Results")
    lines.append("")

    # Group by pair
    pair_indices = sorted(set(r['pair_idx'] for r in all_results))
    for pidx in pair_indices:
        pair_results = [r for r in all_results if r['pair_idx'] == pidx]
        if not pair_results:
            continue

        r0 = pair_results[0]
        desc = r0.get('description', '')
        lines.append(f"### Pair {pidx}: {desc}")
        lines.append("")
        lines.append(f"- **Source A:** `{Path(r0['file_a']).name}` @ {r0['time_a']:.1f}s")
        lines.append(f"- **Source B:** `{Path(r0['file_b']).name}` @ {r0['time_b']:.1f}s")
        lines.append("")

        for r in pair_results:
            mode = r['mode']
            elapsed = r['elapsed_s']
            path = r['path']

            # Find corresponding audio files (one per blend mode)
            blend_files = [a for a in audio_files
                           if a['pair_idx'] == pidx and a['mode'] == mode]
            if blend_files:
                audio_info = " | " + ", ".join(
                    f"`{a['filename']}` ({a['duration_s']:.1f}s)" for a in blend_files
                )
            else:
                audio_info = ""

            lines.append(f"**{mode}** — {elapsed:.2f}s query time{audio_info}")
            lines.append("")
            lines.append("| Step | t | Score | Pool | Score Range | File | Window |")
            lines.append("|------|---|-------|------|-------------|------|--------|")

            for s in path:
                fname = Path(s['file']).name
                pool_sz = s.get('pool_size', '?')
                s_min = s.get('pool_score_min', 0)
                s_max = s.get('pool_score_max', 0)
                lines.append(
                    f"| {s['step']:2d} | {s['t']:.3f} | {s['score']:.4f} | "
                    f"{pool_sz} | {s_min:.4f}-{s_max:.4f} | "
                    f"`{fname}` | {s['start']:.1f}-{s['end']:.1f}s |"
                )
            lines.append("")

    with open(OUTPUT_DIR / "report.md", "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
