"""Quick test: render a 10s cepstral wipe transition between two files.

Diagnoses:
1. Round-trip test (all-A cepstrum should reconstruct A perfectly)
2. Check for NaN/Inf in intermediate values
3. Render the actual transition
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

SOUNDS_ROOT = "/Volumes/chrys-rescue/_final/_sounds/"
SR = 44100
OUTPUT = Path("test_cepwipe_output")
OUTPUT.mkdir(exist_ok=True)

# Use two files from our pairs list
FILE_A = SOUNDS_ROOT + "bowls/balls.flac"
FILE_B = SOUNDS_ROOT + "noise/autechre.flac"

# Test pairs — fresh set for taper sweep
PAIRS_TEST = [
    # Cheerful pop ↔ dark/heavy
    (
        SOUNDS_ROOT + "Beach Boys - Kokomo.flac",
        60.0,
        SOUNDS_ROOT + "DieSlow.wav",
        30.0,
        "kokomo_dieslow",
    ),
    # A cappella vocal ↔ ghostly/haunted vocal
    (
        SOUNDS_ROOT
        + "Kevin Blechdom sings Song To The Siren Multi-track A Cappella-13224473.mp3",
        30.0,
        SOUNDS_ROOT + "angelvox/haunt.wav",
        30.0,
        "blechdom_haunt",
    ),
    # Atmospheric ↔ German pop vocal
    (
        SOUNDS_ROOT + "Pale Star.wav",
        60.0,
        SOUNDS_ROOT + "Herz an Herz.wav",
        60.0,
        "palestar_herz",
    ),
    # Metallic percussion ↔ bass solo
    (
        SOUNDS_ROOT + "bowls/rattle.flac",
        10.0,
        SOUNDS_ROOT + "vanhalen/BassSolo.flac",
        60.0,
        "rattle_bass",
    ),
]


def load_clip(path, offset_s, dur_s, sr=SR):
    y, _ = librosa.load(path, sr=sr, offset=offset_s, duration=dur_s, mono=True)
    return y.astype(np.float32)


# ---------- Current (buggy) implementation ----------


def cepwipe_original(a_audio, b_audio, sr, n_fft=2048, hop_length=512):
    """Original implementation — for comparison."""
    n = min(len(a_audio), len(b_audio))
    a_audio = a_audio[:n].astype(np.float32)
    b_audio = b_audio[:n].astype(np.float32)

    A = librosa.stft(a_audio, n_fft=n_fft, hop_length=hop_length)
    B = librosa.stft(b_audio, n_fft=n_fft, hop_length=hop_length)

    n_freq, n_time = A.shape
    eps = 1e-10
    result = np.zeros_like(A)
    half = n_fft // 2

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        a_frame = A[:, t_idx]
        b_frame = B[:, t_idx]
        a_full = np.concatenate([a_frame, np.conj(a_frame[-2:0:-1])])
        b_full = np.concatenate([b_frame, np.conj(b_frame[-2:0:-1])])

        a_ceps = np.fft.ifft(np.log(np.abs(a_full) + eps) + 1j * np.angle(a_full))
        b_ceps = np.fft.ifft(np.log(np.abs(b_full) + eps) + 1j * np.angle(b_full))

        cutoff = int(round(half * (1.0 - t)))

        merged = b_ceps.copy()
        if cutoff > 0:
            merged[:cutoff] = a_ceps[:cutoff]
            merged[-cutoff:] = a_ceps[-cutoff:]

        full_spectrum = np.exp(np.fft.fft(merged))
        result[:, t_idx] = full_spectrum[:n_freq]

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------- Fixed implementation ----------


def cepwipe_fixed(a_audio, b_audio, sr, n_fft=2048, hop_length=512):
    """Fixed cepstral wipe.

    Key fixes:
    1. Work with log-magnitude + phase SEPARATELY (not complex log)
       - The complex cepstrum via log(|X|) + j*angle(X) conflates magnitude
         and phase in a way that doesn't survive mixing from two signals
    2. Instead: wipe the real cepstrum (IFFT of log|X|) which controls
       spectral envelope shape, and interpolate phase separately
    3. Clamp log magnitudes to prevent exp() overflow
    4. Smooth crossfade at the cutoff boundary (3-bin taper)
    """
    n = min(len(a_audio), len(b_audio))
    a_audio = a_audio[:n].astype(np.float32)
    b_audio = b_audio[:n].astype(np.float32)

    A = librosa.stft(a_audio, n_fft=n_fft, hop_length=hop_length)
    B = librosa.stft(b_audio, n_fft=n_fft, hop_length=hop_length)

    n_freq, n_time = A.shape
    eps = 1e-8
    result = np.zeros_like(A)

    # Work with log-magnitude cepstrum (real cepstrum) + phase interpolation
    A_logmag = np.log(np.abs(A) + eps)
    B_logmag = np.log(np.abs(B) + eps)
    A_phase = np.angle(A)
    B_phase = np.angle(B)

    # Unwrap phase along time for smooth interpolation
    A_phase_unwrap = np.unwrap(A_phase, axis=1)
    B_phase_unwrap = np.unwrap(B_phase, axis=1)

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        # --- Log-magnitude cepstral wipe ---
        # Real cepstrum of each frame's log-magnitude
        a_logmag_frame = A_logmag[:, t_idx]
        b_logmag_frame = B_logmag[:, t_idx]

        # Mirror to full spectrum for real-valued cepstrum
        a_full_logmag = np.concatenate([a_logmag_frame, a_logmag_frame[-2:0:-1]])
        b_full_logmag = np.concatenate([b_logmag_frame, b_logmag_frame[-2:0:-1]])

        # Real cepstrum: IFFT of log|X| (result is real-valued for real signals)
        a_ceps = np.fft.ifft(a_full_logmag).real
        b_ceps = np.fft.ifft(b_full_logmag).real

        # Cutoff sweeps from half to 0 — determines the wipe position
        half = len(a_ceps) // 2
        cutoff = int(round(half * (1.0 - t)))

        # Build soft crossfade mask instead of hard cutoff
        # mask=1 means "use A", mask=0 means "use B"
        taper_width = 4  # bins of taper on each side of cutoff
        mask = np.zeros(len(a_ceps), dtype=np.float64)
        if cutoff > 0:
            # Low quefrency: A's envelope
            mask[:cutoff] = 1.0
            # Mirror for negative quefrencies
            mask[-cutoff:] = 1.0
            # Soft taper around the boundary
            for k in range(1, taper_width + 1):
                alpha = k / (taper_width + 1)
                if cutoff + k < half:
                    mask[cutoff + k] = 1.0 - alpha
                    mask[-(cutoff + k)] = 1.0 - alpha
                if cutoff - k >= 0:
                    pass  # already 1.0

        merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps

        # Reconstruct log-magnitude: FFT of merged cepstrum
        merged_logmag_full = np.fft.fft(merged_ceps).real  # should be real
        merged_logmag = merged_logmag_full[:n_freq]

        # Clamp to prevent exp() overflow/underflow
        merged_logmag = np.clip(merged_logmag, -20.0, 20.0)

        # Reconstruct magnitude
        merged_mag = np.exp(merged_logmag)

        # --- Phase: simple linear interpolation ---
        phase = (1.0 - t) * A_phase_unwrap[:, t_idx] + t * B_phase_unwrap[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------- Even simpler: magnitude-only cepstral wipe ----------


def cepwipe_magonly(a_audio, b_audio, sr, n_fft=2048, hop_length=512):
    """Cepstral wipe on magnitude only, phase from whichever signal dominates.

    Simplest correct version:
    - Compute cepstrum of log-magnitudes
    - Wipe with soft taper
    - Use A's phase when t<0.5, B's phase when t>=0.5
      (avoids phase interpolation artifacts entirely)
    """
    n = min(len(a_audio), len(b_audio))
    a_audio = a_audio[:n].astype(np.float32)
    b_audio = b_audio[:n].astype(np.float32)

    A = librosa.stft(a_audio, n_fft=n_fft, hop_length=hop_length)
    B = librosa.stft(b_audio, n_fft=n_fft, hop_length=hop_length)

    n_freq, n_time = A.shape
    eps = 1e-8
    result = np.zeros_like(A)

    A_logmag = np.log(np.abs(A) + eps)
    B_logmag = np.log(np.abs(B) + eps)

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        # Real cepstrum of log-magnitudes
        a_full = np.concatenate([A_logmag[:, t_idx], A_logmag[-2:0:-1, t_idx]])
        b_full = np.concatenate([B_logmag[:, t_idx], B_logmag[-2:0:-1, t_idx]])

        a_ceps = np.fft.ifft(a_full).real
        b_ceps = np.fft.ifft(b_full).real

        half = len(a_ceps) // 2
        cutoff = int(round(half * (1.0 - t)))

        # Soft mask with 4-bin taper
        mask = np.zeros(len(a_ceps), dtype=np.float64)
        taper = 4
        if cutoff > 0:
            mask[:cutoff] = 1.0
            mask[-cutoff:] = 1.0
            for k in range(1, taper + 1):
                w = 1.0 - k / (taper + 1)
                if cutoff + k < half:
                    mask[cutoff + k] = w
                    mask[-(cutoff + k)] = w

        merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps

        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # Phase: use source signal's phase (hard switch at midpoint)
        if t < 0.5:
            phase = np.angle(A[:, t_idx])
        else:
            phase = np.angle(B[:, t_idx])

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------- Energy-conserving cepstral wipe ----------


def cepwipe_energycon(a_audio, b_audio, sr, n_fft=2048, hop_length=512):
    """Cepstral wipe with energy conservation.

    The core problem with naive cepstral wipe: mixing low-quefrency cepstrum
    from A with high-quefrency from B can create magnitudes LARGER than either
    source (constructive interference in log-domain). This causes clipping.

    Fix: after the cepstral wipe reconstructs a spectral shape, rescale it
    so its total energy matches a crossfade between A's and B's energy.
    This preserves the *shape* from the cepstral wipe but constrains *level*.

    Phase: smooth crossfade using unwrapped phase interpolation.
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

    # Unwrap phase for smooth interpolation
    A_phase = np.unwrap(np.angle(A), axis=1)
    B_phase = np.unwrap(np.angle(B), axis=1)

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        # --- Cepstral wipe for spectral SHAPE ---
        a_full = np.concatenate([A_logmag[:, t_idx], A_logmag[-2:0:-1, t_idx]])
        b_full = np.concatenate([B_logmag[:, t_idx], B_logmag[-2:0:-1, t_idx]])

        a_ceps = np.fft.ifft(a_full).real
        b_ceps = np.fft.ifft(b_full).real

        half = len(a_ceps) // 2
        cutoff = int(round(half * (1.0 - t)))

        # Soft mask with taper
        taper = 4
        mask = np.zeros(len(a_ceps), dtype=np.float64)
        if cutoff > 0:
            mask[:cutoff] = 1.0
            mask[-cutoff:] = 1.0
            for k in range(1, taper + 1):
                w = 1.0 - k / (taper + 1)
                if cutoff + k < half:
                    mask[cutoff + k] = w
                    mask[-(cutoff + k)] = w

        merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps
        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # --- Energy conservation ---
        # Target energy: crossfade between A and B energy per-frame
        a_energy = np.sum(A_mag[:, t_idx] ** 2)
        b_energy = np.sum(B_mag[:, t_idx] ** 2)
        target_energy = (1.0 - t) * a_energy + t * b_energy
        merged_energy = np.sum(merged_mag**2)

        if merged_energy > eps:
            scale = np.sqrt(target_energy / merged_energy)
            merged_mag = merged_mag * scale

        # --- Phase: smooth interpolation ---
        phase = (1.0 - t) * A_phase[:, t_idx] + t * B_phase[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------- Parameterized energy-conserving cepstral wipe ----------


def _build_cep_mask(n_ceps, half, boundary_f, taper=4):
    """Build a symmetric cepstral mask with anti-aliased (float) boundary.

    boundary_f: how many cepstral bins "belong to A" (0.0 to half).
      boundary_f = 0   → all B (mask = 0)
      boundary_f = half → all A (mask = 1)

    Taper creates a linear ramp BELOW the boundary:
      - bins < boundary_f - taper: 1.0 (fully A)
      - bins in [boundary_f - taper, boundary_f]: linear ramp
      - bins >= boundary_f: 0.0 (fully B)

    Critical: taper never extends past bin 0, so boundary_f=0 gives
    a clean all-zeros mask (no A contamination at low quefrency).
    """
    bins = np.arange(half + 1, dtype=np.float64)
    # Ramp sits entirely below boundary_f: from boundary_f-taper up to boundary_f
    if taper > 0:
        half_mask = np.clip((boundary_f - bins) / taper, 0.0, 1.0)
    else:
        half_mask = (bins < boundary_f).astype(np.float64)

    # Assemble full symmetric mask
    mask = np.zeros(n_ceps, dtype=np.float64)
    mask[: half + 1] = half_mask
    # Mirror: cepstrum bin k <-> bin N-k for k=1..half-1
    mask[half + 1 :] = half_mask[half - 1 : 0 : -1]
    return mask


def cepwipe_core(
    a_audio,
    b_audio,
    sr,
    n_fft=2048,
    hop_length=512,
    direction="down",
    curve_power=1.0,
    curve_type="ease_in",
    taper=4,
    phase_mode="linear",
    merge="blend",
):
    """Core cepstral wipe with direction, curve, taper, and phase control.

    direction:
      'down' — sweep high→low quefrency. A's fine structure (pitch/harmonics)
               is replaced first; A's envelope (timbre/formants) leaves last.
      'up'   — sweep low→high quefrency. A's envelope is replaced first
               (B's timbre arrives early); A's fine structure lingers longest.

    curve_type + curve_power:
      'ease_in'  — t^p. Slow start, fast end. Spends time on HIGH quefrency
                   (subtle), rushes through LOW quefrency (dominant). WRONG for
                   perceptual uniformity but kept for comparison.
      'ease_out' — 1-(1-t)^p. Fast start, slow end. Rushes through high
                   quefrency, lingers on LOW quefrency (perceptually dominant).
                   This is the correct curve for even-sounding transitions.

    taper: bins of smooth crossover at boundary (default 4). Wider = broader
           blend zone in quefrency domain = smoother spectral transitions.

    phase_mode:
      'matched'  — (default best) complex crossfade weighted by cepstral mask
                   ratio. Phase tracks magnitude uniformly (same scalar for all
                   bins). Complex crossfade implicitly does magnitude-weighted
                   phase selection — loud bins dominate naturally.
      'natural'  — complex crossfade with linear t. Phase-magnitude mismatch
                   with non-linear curves (phase cut at transition endpoints).
      'magdist'  — per-bin alpha from magnitude distance to A vs B.
      'perfreq'  — per-frequency: weight A/B phase by log-mag distance.
      'adaptive' — per-frame scalar: phase tracks mean of cepstral mask.
      'linear'   — phase = (1-t)*A + t*B on unwrapped phase.

    merge (all non-blend modes use uniform (1-t)/t crossfade, not wipe mask):
      'blend'   — (default) linear sum with wipe mask: mask*A + (1-mask)*B.
      'max'     — pick larger |value|. Features persist, never cancel.
      'softmax' — smooth max: weight by |value|^k, dominant features win
                  gradually. k=4 (hardness) is between blend and max.
      'rms'     — sign(sum) * sqrt(a²+b²). Both always contribute, additive.
                  Brighter mid-transitions, energy conservation rescales.
      'min'     — pick smaller |value|. Only shared features survive — thin,
                  subtractive, spectral intersection.
      'multiply'— sign(sum) * sqrt(|a*b|). Geometric mean — both must be
                  present. Spectral gate effect, sparse/hollow.

    With energy conservation to prevent clipping.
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

        # --- Cepstral wipe for spectral SHAPE ---
        a_full = np.concatenate([A_logmag[:, t_idx], A_logmag[-2:0:-1, t_idx]])
        b_full = np.concatenate([B_logmag[:, t_idx], B_logmag[-2:0:-1, t_idx]])

        a_ceps = np.fft.ifft(a_full).real
        b_ceps = np.fft.ifft(b_full).real

        n_ceps = len(a_ceps)
        half = n_ceps // 2

        # Apply curve mapping
        if curve_type == "ease_out":
            # 1-(1-t)^p: fast through high quefrency, lingers on low (dominant)
            t_curved = 1.0 - (1.0 - t) ** curve_power
        else:
            # t^p: lingers on high quefrency, rushes through low (old behavior)
            t_curved = t**curve_power

        # Float boundary for anti-aliased crossover (no integer stepping)
        # Wipe DOWN: boundary goes half→0. A keeps low quefrency (envelope).
        # Wipe UP: we invert the mask, so boundary must go 0→half instead.
        if direction == "down":
            boundary_f = half * (1.0 - t_curved)
        else:
            boundary_f = half * t_curved

        mask = _build_cep_mask(n_ceps, half, boundary_f, taper=taper)

        if direction == "up":
            # Invert: A keeps HIGH quefrency (fine structure), B provides LOW
            mask = 1.0 - mask

        if merge == "blend":
            merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps
        else:
            # All non-blend modes: uniform (1-t)/t crossfade, no wipe
            a_term = (1.0 - t) * a_ceps
            b_term = t * b_ceps
            if merge == "max":
                merged_ceps = np.where(np.abs(a_term) >= np.abs(b_term), a_term, b_term)
            elif merge == "softmax":
                k = 4.0
                abs_a = np.abs(a_term) ** k + eps
                abs_b = np.abs(b_term) ** k + eps
                w = abs_a / (abs_a + abs_b)
                merged_ceps = w * a_term + (1.0 - w) * b_term
            elif merge == "rms":
                s = np.sign(a_term + b_term + eps)
                merged_ceps = s * np.sqrt(a_term**2 + b_term**2)
            elif merge == "min":
                # Spectral intersection: keep only shared features.
                # Can't pre-weight by (1-t)/t — min would always pick the
                # vanishing term near endpoints → near-zero cepstrum → noise.
                # Instead: compute intersection of raw cepstra, then crossfade
                # A → intersection → B as t goes 0 → 0.5 → 1.
                intersection = np.where(
                    np.abs(a_ceps) <= np.abs(b_ceps), a_ceps, b_ceps
                )
                if t <= 0.5:
                    t2 = t * 2.0
                    merged_ceps = (1.0 - t2) * a_ceps + t2 * intersection
                else:
                    t2 = (t - 0.5) * 2.0
                    merged_ceps = (1.0 - t2) * intersection + t2 * b_ceps
            elif merge == "multiply":
                # Geometric mean: both must be present for signal to pass.
                # Same endpoint problem as min — sqrt(|(1-t)*t * a*b|) vanishes
                # at both ends. Fix: compute geomean of raw cepstra, crossfade
                # A → geomean → B.
                s = np.sign(a_ceps + b_ceps + eps)
                geomean = s * np.sqrt(np.abs(a_ceps * b_ceps))
                if t <= 0.5:
                    t2 = t * 2.0
                    merged_ceps = (1.0 - t2) * a_ceps + t2 * geomean
                else:
                    t2 = (t - 0.5) * 2.0
                    merged_ceps = (1.0 - t2) * geomean + t2 * b_ceps
            else:
                merged_ceps = a_term + b_term  # fallback
        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # --- Energy conservation ---
        a_energy = np.sum(A_mag[:, t_idx] ** 2)
        b_energy = np.sum(B_mag[:, t_idx] ** 2)
        target_energy = (1.0 - t) * a_energy + t * b_energy
        merged_energy = np.sum(merged_mag**2)

        if merged_energy > eps:
            scale = np.sqrt(target_energy / merged_energy)
            merged_mag = merged_mag * scale

        # --- Phase blending ---
        if phase_mode == "matched":
            # Complex crossfade weighted by cepstral mask ratio (not linear t).
            a_frac = np.mean(mask[: half + 1])
            weighted = a_frac * A[:, t_idx] + (1.0 - a_frac) * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == "natural":
            # Complex crossfade with linear t — phase-magnitude mismatch with curves
            weighted = (1.0 - t) * A[:, t_idx] + t * B[:, t_idx]
            phase = np.angle(weighted)
        elif phase_mode == "magdist":
            # Per-bin phase from magnitude distance: where does the merged
            # magnitude sit between A and B?  Use that ratio directly as
            # the complex-crossfade weight.  Guarantees perfect phase match
            # at wipe endpoints (merged==A → pure A phase, etc.).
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
        elif phase_mode == "perfreq":
            d_a = np.abs(merged_logmag - A_logmag[:, t_idx])
            d_b = np.abs(merged_logmag - B_logmag[:, t_idx])
            temp = 2.0
            w_a = np.exp(-d_a / temp)
            w_b = np.exp(-d_b / temp)
            phase_alpha = w_a / (w_a + w_b + eps)
            phase = (
                phase_alpha * A_phase[:, t_idx]
                + (1.0 - phase_alpha) * B_phase[:, t_idx]
            )
        elif phase_mode == "adaptive":
            a_frac = np.mean(mask[: half + 1])
            phase = a_frac * A_phase[:, t_idx] + (1.0 - a_frac) * B_phase[:, t_idx]
        else:
            phase = (1.0 - t) * A_phase[:, t_idx] + t * B_phase[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# --- Settled defaults ---
# n_fft=1024, taper=64, matched phase, ease_out p3 (down) / ease_in p3 (up)
# All params exposed to caller for creative control.

_FFT = 1024
_HOP = 256
_TAPER = 64
_CURVE = 3.0


def cepwipe_down(a, b, sr, n_fft=_FFT, taper=_TAPER, phase_mode="matched"):
    """Cepstral wipe DOWN — A's envelope lingers, B's fine structure arrives first."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=taper,
        phase_mode=phase_mode,
    )


def cepwipe_up(a, b, sr, n_fft=_FFT, taper=_TAPER, phase_mode="matched"):
    """Cepstral wipe UP — B's envelope arrives first, A's fine structure lingers."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="up",
        curve_type="ease_in",
        curve_power=_CURVE,
        taper=taper,
        phase_mode=phase_mode,
    )


def cepwipe_down_max(a, b, sr, n_fft=_FFT, taper=_TAPER, phase_mode="matched"):
    """Cepstral wipe DOWN with MAX merge — features persist, never cancel."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=taper,
        phase_mode=phase_mode,
        merge="max",
    )


def cepwipe_up_max(a, b, sr, n_fft=_FFT, taper=_TAPER, phase_mode="matched"):
    """Cepstral wipe UP with MAX merge — features persist, never cancel."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="up",
        curve_type="ease_in",
        curve_power=_CURVE,
        taper=taper,
        phase_mode=phase_mode,
        merge="max",
    )


def cepblend_softmax(a, b, sr, n_fft=_FFT, phase_mode="matched"):
    """Cepstral blend with softmax — smooth dominant-feature selection."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=_TAPER,
        phase_mode=phase_mode,
        merge="softmax",
    )


def cepblend_rms(a, b, sr, n_fft=_FFT, phase_mode="matched"):
    """Cepstral blend with RMS — additive, both signals always contribute."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=_TAPER,
        phase_mode=phase_mode,
        merge="rms",
    )


def cepblend_min(a, b, sr, n_fft=_FFT, phase_mode="matched"):
    """Cepstral blend with MIN — spectral intersection, only shared features."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=_TAPER,
        phase_mode=phase_mode,
        merge="min",
    )


def cepblend_multiply(a, b, sr, n_fft=_FFT, phase_mode="matched"):
    """Cepstral blend with multiply — spectral gate, geometric mean."""
    return cepwipe_core(
        a,
        b,
        sr,
        n_fft=n_fft,
        hop_length=n_fft // 4,
        direction="down",
        curve_type="ease_out",
        curve_power=_CURVE,
        taper=_TAPER,
        phase_mode=phase_mode,
        merge="multiply",
    )


# ---------- Per-bin energy-capped cepstral wipe ----------


def cepwipe_capped(a_audio, b_audio, sr, n_fft=2048, hop_length=512):
    """Cepstral wipe with per-bin magnitude capping.

    Same cepstral shape wipe, but clamps each frequency bin's magnitude
    to max(A_mag, B_mag) — so no bin can ever be louder than the louder
    of the two source signals. This prevents the constructive interference
    artifacts while preserving the cepstral morph character.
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

        half = len(a_ceps) // 2
        cutoff = int(round(half * (1.0 - t)))

        taper = 4
        mask = np.zeros(len(a_ceps), dtype=np.float64)
        if cutoff > 0:
            mask[:cutoff] = 1.0
            mask[-cutoff:] = 1.0
            for k in range(1, taper + 1):
                w = 1.0 - k / (taper + 1)
                if cutoff + k < half:
                    mask[cutoff + k] = w
                    mask[-(cutoff + k)] = w

        merged_ceps = mask * a_ceps + (1.0 - mask) * b_ceps
        merged_logmag = np.clip(np.fft.fft(merged_ceps).real[:n_freq], -20, 20)
        merged_mag = np.exp(merged_logmag)

        # Cap each bin to max of A and B — prevents constructive interference
        max_mag = np.maximum(A_mag[:, t_idx], B_mag[:, t_idx])
        merged_mag = np.minimum(merged_mag, max_mag)

        # Phase interpolation
        phase = (1.0 - t) * A_phase[:, t_idx] + t * B_phase[:, t_idx]

        result[:, t_idx] = merged_mag * np.exp(1j * phase)

    blended = librosa.istft(result, n_fft=n_fft, hop_length=hop_length, length=n)
    return blended.astype(np.float32)


# ---------- Tests ----------


def test_roundtrip():
    """Verify that using all-A cepstrum reconstructs A."""
    print("=== Round-trip test ===")
    a = load_clip(FILE_A, 30.0, 2.0)

    n_fft = 2048
    hop = 512
    A = librosa.stft(a, n_fft=n_fft, hop_length=hop)
    n_freq, n_time = A.shape
    eps = 1e-8

    # Reconstruct using real cepstrum path
    result = np.zeros_like(A)
    for t_idx in range(n_time):
        logmag = np.log(np.abs(A[:, t_idx]) + eps)
        full_logmag = np.concatenate([logmag, logmag[-2:0:-1]])
        ceps = np.fft.ifft(full_logmag).real
        recon_logmag = np.fft.fft(ceps).real[:n_freq]
        recon_mag = np.exp(recon_logmag)
        orig_mag = np.abs(A[:, t_idx])
        result[:, t_idx] = recon_mag * np.exp(1j * np.angle(A[:, t_idx]))

        # Check error
        mag_err = np.max(np.abs(recon_mag - orig_mag))
        if t_idx == 0:
            print(f"  Frame 0 max mag error: {mag_err:.2e}")

    recon = librosa.istft(result, n_fft=n_fft, hop_length=hop, length=len(a))
    err = np.max(np.abs(recon - a))
    rms_err = np.sqrt(np.mean((recon - a) ** 2))
    print(f"  Max sample error: {err:.6f}")
    print(f"  RMS error: {rms_err:.6f}")
    print(f"  Original RMS: {np.sqrt(np.mean(a**2)):.6f}")
    print(f"  PASS" if err < 0.01 else f"  FAIL — error too large!")
    print()


def test_numerical_issues():
    """Check for NaN/Inf in the original implementation."""
    print("=== Numerical diagnostics (original impl) ===")
    a = load_clip(FILE_A, 30.0, 5.0)
    b = load_clip(FILE_B, 2.0, 5.0)

    n_fft = 2048
    hop = 512

    A = librosa.stft(a, n_fft=n_fft, hop_length=hop)
    B = librosa.stft(b, n_fft=n_fft, hop_length=hop)

    n_freq, n_time = A.shape
    eps = 1e-10
    half = n_fft // 2

    issues = {"nan": 0, "inf": 0, "large_mag": 0, "silent": 0}
    n_time = min(A.shape[1], B.shape[1])

    for t_idx in range(n_time):
        t = t_idx / max(n_time - 1, 1)

        a_frame = A[:, t_idx]
        b_frame = B[:, t_idx]
        a_full = np.concatenate([a_frame, np.conj(a_frame[-2:0:-1])])
        b_full = np.concatenate([b_frame, np.conj(b_frame[-2:0:-1])])

        # This is the problematic step: log of complex magnitude + j*phase
        a_logspec = np.log(np.abs(a_full) + eps) + 1j * np.angle(a_full)
        b_logspec = np.log(np.abs(b_full) + eps) + 1j * np.angle(b_full)

        a_ceps = np.fft.ifft(a_logspec)
        b_ceps = np.fft.ifft(b_logspec)

        cutoff = int(round(half * (1.0 - t)))
        merged = b_ceps.copy()
        if cutoff > 0:
            merged[:cutoff] = a_ceps[:cutoff]
            merged[-cutoff:] = a_ceps[-cutoff:]

        recon_logspec = np.fft.fft(merged)
        full_spectrum = np.exp(recon_logspec)

        if np.any(np.isnan(full_spectrum)):
            issues["nan"] += 1
        if np.any(np.isinf(full_spectrum)):
            issues["inf"] += 1

        max_mag = np.max(np.abs(full_spectrum[:n_freq]))
        if max_mag > 1e6:
            issues["large_mag"] += 1
        if max_mag < 1e-6:
            issues["silent"] += 1

        # The real problem: exp() of real part can explode
        max_real = np.max(recon_logspec.real)
        min_real = np.min(recon_logspec.real)
        if t_idx % 10 == 0:
            print(
                f"  t={t:.2f} cutoff={cutoff:4d} "
                f"log_real=[{min_real:.1f}, {max_real:.1f}] "
                f"max_mag={max_mag:.2e}"
            )

    print(f"\n  Issues across {n_time} frames:")
    print(f"    NaN frames: {issues['nan']}")
    print(f"    Inf frames: {issues['inf']}")
    print(f"    Large mag (>1e6): {issues['large_mag']}")
    print(f"    Silent (<1e-6): {issues['silent']}")
    print()


def _hann_crossfade(a, b, sr):
    n = min(len(a), len(b))
    t = np.linspace(0, 1, n, dtype=np.float32)
    return a[:n] * (1 - t) + b[:n] * t


METHODS = {
    "hann": _hann_crossfade,
    "cepwipe_down": lambda a, b, sr: cepwipe_down(a, b, sr),
    "cepwipe_up": lambda a, b, sr: cepwipe_up(a, b, sr),
    "cepblend_max": lambda a, b, sr: cepwipe_down_max(a, b, sr),
    "cepblend_softmax": lambda a, b, sr: cepblend_softmax(a, b, sr),
    "cepblend_rms": lambda a, b, sr: cepblend_rms(a, b, sr),
    "cepblend_min": lambda a, b, sr: cepblend_min(a, b, sr),
    "cepblend_multiply": lambda a, b, sr: cepblend_multiply(a, b, sr),
}


LEAD_S = 2.0  # seconds of clean A before transition
TRAIL_S = 2.0  # seconds of clean B after transition
TRANS_S = 10.0  # transition duration


def render_all_pairs():
    """Render transitions with 2s lead-in A + 10s transition + 2s tail B."""
    print(f"=== {LEAD_S}s A | {TRANS_S}s transition | {TRAIL_S}s B ===\n")

    for pair_a, off_a, pair_b, off_b, name in PAIRS_TEST:
        print(f"--- {name} ---")
        try:
            # Load extra for lead/trail
            a_full = load_clip(pair_a, off_a, LEAD_S + TRANS_S)
            b_full = load_clip(pair_b, off_b, TRANS_S + TRAIL_S)
        except Exception as e:
            print(f"  SKIP: {e}\n")
            continue

        lead_n = int(LEAD_S * SR)
        trail_n = int(TRAIL_S * SR)
        trans_n = int(TRANS_S * SR)

        # Carve out the pieces
        a_lead = a_full[:lead_n]  # 2s clean A
        a_trans = a_full[lead_n : lead_n + trans_n]  # 10s A for transition
        b_trans = b_full[:trans_n]  # 10s B for transition
        b_trail = b_full[trans_n : trans_n + trail_n]  # 2s clean B

        # Truncate transition to shorter of the two
        n = min(len(a_trans), len(b_trans))
        a_trans = a_trans[:n]
        b_trans = b_trans[:n]

        print(
            f"  lead={len(a_lead)/SR:.1f}s  trans={n/SR:.1f}s  trail={len(b_trail)/SR:.1f}s"
        )

        # Save full input refs
        sf.write(
            str(OUTPUT / f"{name}_input_A.wav"), np.concatenate([a_lead, a_trans]), SR
        )
        sf.write(
            str(OUTPUT / f"{name}_input_B.wav"), np.concatenate([b_trans, b_trail]), SR
        )

        for method_name, fn in METHODS.items():
            try:
                blended = fn(a_trans, b_trans, SR)

                # Crossfade at splice points to eliminate STFT edge clicks.
                # 50ms crossfade between raw lead/trail and STFT-processed transition.
                xf_n = int(0.050 * SR)  # 50ms
                xf = np.linspace(0, 1, xf_n, dtype=np.float32)

                # Lead → transition splice
                splice_start = a_lead[-xf_n:] * (1 - xf) + blended[:xf_n] * xf
                # Transition → trail splice
                splice_end = blended[-xf_n:] * (1 - xf) + b_trail[:xf_n] * xf

                out = np.concatenate(
                    [
                        a_lead[:-xf_n],
                        splice_start,
                        blended[xf_n:-xf_n],
                        splice_end,
                        b_trail[xf_n:],
                    ]
                )

                rms = np.sqrt(np.mean(blended**2))
                peak = np.max(np.abs(blended))
                fname = f"{name}_{method_name}.wav"
                sf.write(str(OUTPUT / fname), out, SR)
                print(
                    f"  {method_name:20s}  RMS={rms:.4f}  peak={peak:.4f}  total={len(out)/SR:.1f}s"
                )
            except Exception as e:
                print(f"  {method_name:20s}  ERROR: {e}")

        print()

    print(f"All outputs in {OUTPUT}/")


if __name__ == "__main__":
    render_all_pairs()
