/*
    PV_CepWipe — Cepstral wipe UGen for SuperCollider

    Morphs between two FFT signals by blending in the cepstral (quefrency) domain.
    Separates spectral envelope (low quefrency) from fine structure / pitch (high quefrency),
    allowing directional transitions between two sounds.

    SC usage:
        chain = PV_CepWipe(chainA, chainB, wipe, taper)

    Inputs:
        0: chainA    — FFT chain A (result written back here)
        1: chainB    — FFT chain B
        2: wipe      — -1..0 = down (B's detail first, A's envelope lingers)
                        0    = no wipe (pass-through A)
                        0..1 = up   (B's envelope first, A's detail lingers)
        3: taper     — anti-aliasing width in quefrency bins (default 4)

    Algorithm per FFT frame:
        1. Extract magnitudes from both polar buffers
        2. Log magnitudes → symmetric real spectrum
        3. IDCT (real cepstrum) on each
        4. Build directional mask from wipe parameter
        5. Blend cepstra: mask*A + (1-mask)*B
        6. DCT back to log-magnitude
        7. exp() → new magnitudes, energy-conserve scale
        8. Phase: complex crossfade weighted by mask ratio
        9. Write polar result back to buf1
*/

#include "FFT_UGens.h"
#include <cmath>
#include <cstring>
#include <algorithm>

//--------------------------------------------------------------------
// Struct
//--------------------------------------------------------------------
struct PV_CepWipe : Unit {
    // Scratch buffers (allocated once in Ctor, sized to numbins+2 or n_fft)
    float* m_logmag_a;     // log magnitudes A  [half+1]
    float* m_logmag_b;     // log magnitudes B  [half+1]
    float* m_ceps_a;       // real cepstrum A   [half+1]
    float* m_ceps_b;       // real cepstrum B   [half+1]
    float* m_ceps_blend;   // blended cepstrum  [half+1]
    float* m_logmag_out;   // output log mags   [half+1]
    float* m_mask;         // quefrency mask    [half+1]
    int    m_numbins;      // cached bin count
};

//--------------------------------------------------------------------
// Forward declarations
//--------------------------------------------------------------------
extern "C" {
    void PV_CepWipe_Ctor(PV_CepWipe* unit);
    void PV_CepWipe_Dtor(PV_CepWipe* unit);
    void PV_CepWipe_next(PV_CepWipe* unit, int inNumSamples);
}

//--------------------------------------------------------------------
// DCT-I and IDCT-I (real symmetric transforms)
//
// Because our log-magnitude spectrum is real and symmetric,
// the "IFFT to get real cepstrum" reduces to a DCT-I.
//
// DCT-I:  C[k] = x[0] + (-1)^k * x[N-1]
//              + 2 * sum_{n=1}^{N-2} x[n] * cos(pi*k*n / (N-1))
//
// This is O(N^2) — fine for a sketch. In production you'd use
// vDSP_DCT on macOS or a split-radix FFT trick.
//
// half+1 is typically 256-1024 so this is ~65K-1M mults per frame,
// which at hop=1024 @ 48kHz is ~21 frames/sec → manageable but
// worth optimizing.
//--------------------------------------------------------------------

// Forward DCT-I: logmag[half+1] → ceps[half+1]
static void dct1_forward(const float* x, float* c, int N) {
    // N = half+1 (number of positive frequencies including DC and Nyquist)
    double inv = 1.0 / (double)(N - 1);
    for (int k = 0; k < N; ++k) {
        double sum = 0.5 * (x[0] + ((k & 1) ? -x[N-1] : x[N-1]));
        for (int n = 1; n < N - 1; ++n) {
            sum += x[n] * cos(M_PI * k * n * inv);
        }
        c[k] = (float)(sum * inv);  // normalize by 1/(N-1) so round-trip works
    }
}

// Inverse DCT-I: ceps[half+1] → logmag[half+1]
// DCT-I is its own inverse (up to scaling): IDCT-I = 2*(N-1) * DCT-I
// Since forward already has 1/(N-1), inverse just multiplies by 2*(N-1)^2 ...
// Actually let's just be explicit and do unnormalized forward:
static void dct1_inverse(const float* c, float* x, int N) {
    // Unnormalized synthesis: x[n] = c[0] + (-1)^n * c[N-1]
    //                              + 2 * sum_{k=1}^{N-2} c[k] * cos(pi*k*n/(N-1))
    for (int n = 0; n < N; ++n) {
        double sum = c[0] + ((n & 1) ? -c[N-1] : c[N-1]);
        double inv = 1.0 / (double)(N - 1);
        for (int k = 1; k < N - 1; ++k) {
            sum += 2.0 * c[k] * cos(M_PI * k * n * inv);
        }
        x[n] = (float)sum;
    }
}

//--------------------------------------------------------------------
// Build the quefrency mask
//
// mask[k] = amount of signal A at quefrency bin k
//   1.0 = all A,  0.0 = all B
//
// For wipe UP (positive wipe):
//   low quefrency → B (envelope), high quefrency → A (detail)
//   boundary sweeps from 0 → half as |wipe| goes 0→1
//   mask[k] = clip((k - boundary) / taper, 0, 1)
//
// For wipe DOWN (negative wipe):
//   low quefrency → A (envelope), high quefrency → B (detail)
//   boundary sweeps from half → 0 as |wipe| goes 0→1
//   mask[k] = clip((boundary - k) / taper, 0, 1)
//--------------------------------------------------------------------
static void build_cep_mask(float* mask, int half, float wipe, float taper) {
    float amount = std::abs(wipe);    // 0..1
    // Optional: apply ease curve for smoother perceptual transition
    // amount = 1.f - (1.f - amount) * (1.f - amount) * (1.f - amount); // ease-out cubic

    float inv_taper = (taper > 0.001f) ? (1.f / taper) : 1000.f;

    if (wipe >= 0.f) {
        // WIPE UP: B's envelope (low quefrency) arrives first
        float boundary = amount * half;
        for (int k = 0; k <= half; ++k) {
            // A keeps high quefrency (k > boundary), B takes low quefrency
            mask[k] = sc_clip(((float)k - boundary) * inv_taper, 0.f, 1.f);
        }
    } else {
        // WIPE DOWN: B's fine structure (high quefrency) arrives first
        float boundary = (1.f - amount) * half;
        for (int k = 0; k <= half; ++k) {
            // A keeps low quefrency (k < boundary), B takes high quefrency
            mask[k] = sc_clip((boundary - (float)k) * inv_taper, 0.f, 1.f);
        }
    }
}

//--------------------------------------------------------------------
// Constructor
//--------------------------------------------------------------------
void PV_CepWipe_Ctor(PV_CepWipe* unit) {
    // Initialize pointers to null so Dtor is safe if alloc fails
    unit->m_logmag_a   = nullptr;
    unit->m_logmag_b   = nullptr;
    unit->m_ceps_a     = nullptr;
    unit->m_ceps_b     = nullptr;
    unit->m_ceps_blend = nullptr;
    unit->m_logmag_out = nullptr;
    unit->m_mask       = nullptr;
    unit->m_numbins    = 0;

    SETCALC(PV_CepWipe_next);
    ZOUT0(0) = ZIN0(0);
}

//--------------------------------------------------------------------
// Lazy init: allocate scratch buffers on first frame
// (We don't know numbins until we see the first FFT frame)
//--------------------------------------------------------------------
static bool PV_CepWipe_init_buffers(PV_CepWipe* unit, int numbins) {
    int half = numbins + 1;  // DC + numbins + Nyquist... actually:
    // SC buffer has: dc, nyq, bin[0..numbins-1]
    // Positive frequencies: dc, bin[0].mag .. bin[numbins-1].mag, nyq
    // That's numbins + 2 magnitude values.
    // For DCT, N = numbins + 2  (or we can call it half+1 where half = numbins+1)

    int N = numbins + 2;  // number of positive frequency magnitudes

    unit->m_logmag_a   = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_logmag_b   = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_ceps_a     = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_ceps_b     = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_ceps_blend = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_logmag_out = (float*)RTAlloc(unit->mWorld, N * sizeof(float));
    unit->m_mask       = (float*)RTAlloc(unit->mWorld, N * sizeof(float));

    if (!unit->m_logmag_a || !unit->m_logmag_b ||
        !unit->m_ceps_a || !unit->m_ceps_b ||
        !unit->m_ceps_blend || !unit->m_logmag_out || !unit->m_mask) {
        return false;
    }

    unit->m_numbins = numbins;
    return true;
}

//--------------------------------------------------------------------
// Destructor
//--------------------------------------------------------------------
void PV_CepWipe_Dtor(PV_CepWipe* unit) {
    if (unit->m_logmag_a)   RTFree(unit->mWorld, unit->m_logmag_a);
    if (unit->m_logmag_b)   RTFree(unit->mWorld, unit->m_logmag_b);
    if (unit->m_ceps_a)     RTFree(unit->mWorld, unit->m_ceps_a);
    if (unit->m_ceps_b)     RTFree(unit->mWorld, unit->m_ceps_b);
    if (unit->m_ceps_blend) RTFree(unit->mWorld, unit->m_ceps_blend);
    if (unit->m_logmag_out) RTFree(unit->mWorld, unit->m_logmag_out);
    if (unit->m_mask)       RTFree(unit->mWorld, unit->m_mask);
}

//--------------------------------------------------------------------
// Per-frame processing
//--------------------------------------------------------------------
void PV_CepWipe_next(PV_CepWipe* unit, int inNumSamples) {
    // ---- Get both FFT buffers via standard PV macro ----
    PV_GET_BUF2

    // ---- Read control inputs ----
    float wipe  = sc_clip(ZIN0(2), -1.f, 1.f);   // -1..1
    float taper = sc_max(ZIN0(3), 0.f);           // >= 0, default 4

    // ---- Fast path: no wipe → pass through A unchanged ----
    if (std::abs(wipe) < 0.001f) {
        // buf1 already contains A's data, output is fbufnum1 (set by PV_GET_BUF2)
        return;
    }

    // ---- Lazy-init scratch buffers ----
    if (unit->m_numbins == 0) {
        if (!PV_CepWipe_init_buffers(unit, numbins)) {
            return;  // alloc failed, pass through
        }
    }
    if (numbins != unit->m_numbins) {
        return;  // FFT size changed — bail (shouldn't happen)
    }

    // ---- Convert both buffers to polar ----
    SCPolarBuf* pa = ToPolarApx(buf1);
    SCPolarBuf* pb = ToPolarApx(buf2);

    int N = numbins + 2;  // number of positive-frequency magnitudes

    const float eps = 1e-8f;
    const float log_clamp_lo = -20.f;
    const float log_clamp_hi =  20.f;

    // ---- Step 1: Extract log-magnitudes ----
    // Layout: [dc, bin[0].mag, bin[1].mag, ..., bin[numbins-1].mag, nyq]
    unit->m_logmag_a[0] = sc_clip(logf(std::abs(pa->dc) + eps), log_clamp_lo, log_clamp_hi);
    unit->m_logmag_b[0] = sc_clip(logf(std::abs(pb->dc) + eps), log_clamp_lo, log_clamp_hi);

    for (int i = 0; i < numbins; ++i) {
        unit->m_logmag_a[i + 1] = sc_clip(logf(pa->bin[i].mag + eps), log_clamp_lo, log_clamp_hi);
        unit->m_logmag_b[i + 1] = sc_clip(logf(pb->bin[i].mag + eps), log_clamp_lo, log_clamp_hi);
    }

    unit->m_logmag_a[N - 1] = sc_clip(logf(std::abs(pa->nyq) + eps), log_clamp_lo, log_clamp_hi);
    unit->m_logmag_b[N - 1] = sc_clip(logf(std::abs(pb->nyq) + eps), log_clamp_lo, log_clamp_hi);

    // ---- Step 2: DCT-I → real cepstrum ----
    // (The log-magnitude spectrum is real and symmetric by construction,
    //  so IFFT reduces to a cosine transform over the positive half.)
    dct1_forward(unit->m_logmag_a, unit->m_ceps_a, N);
    dct1_forward(unit->m_logmag_b, unit->m_ceps_b, N);

    // ---- Step 3: Build quefrency mask ----
    int half = N - 1;  // highest quefrency index
    build_cep_mask(unit->m_mask, half, wipe, taper);

    // ---- Step 4: Blend cepstra ----
    float mask_sum = 0.f;
    for (int k = 0; k < N; ++k) {
        float m = unit->m_mask[k];
        unit->m_ceps_blend[k] = m * unit->m_ceps_a[k] + (1.f - m) * unit->m_ceps_b[k];
        mask_sum += m;
    }
    float a_frac = mask_sum / (float)N;  // average mask value, used for phase blend

    // ---- Step 5: IDCT-I → back to log-magnitude ----
    dct1_inverse(unit->m_ceps_blend, unit->m_logmag_out, N);

    // ---- Step 6: exp() → linear magnitudes ----
    // Also accumulate energies for conservation
    float energy_a = 0.f, energy_b = 0.f, energy_out = 0.f;

    // We'll store temporary magnitudes back into m_logmag_out (reuse buffer)
    for (int i = 0; i < N; ++i) {
        float clamped = sc_clip(unit->m_logmag_out[i], log_clamp_lo, log_clamp_hi);
        float mag = expf(clamped);
        unit->m_logmag_out[i] = mag;  // now holds linear magnitude
        energy_out += mag * mag;
    }

    // Compute source energies
    {
        float da = std::abs(pa->dc), db = std::abs(pb->dc);
        energy_a += da * da;
        energy_b += db * db;
    }
    for (int i = 0; i < numbins; ++i) {
        float ma = pa->bin[i].mag, mb = pb->bin[i].mag;
        energy_a += ma * ma;
        energy_b += mb * mb;
    }
    {
        float na = std::abs(pa->nyq), nb = std::abs(pb->nyq);
        energy_a += na * na;
        energy_b += nb * nb;
    }

    // ---- Step 7: Energy conservation ----
    // Target energy = crossfade between A and B based on wipe amount
    float t = std::abs(wipe);
    float target_energy = (1.f - t) * energy_a + t * energy_b;
    float scale = 1.f;
    if (energy_out > eps) {
        scale = sqrtf(target_energy / energy_out);
    }

    // ---- Step 8+9: Steered phase blending + write back to buf1 ----
    //
    // "Steered" mode: per-bin phase weight derived from magnitude.
    //   per_bin_a = a_frac ^ (1 / (rel_mag + 0.1))
    //
    // Loud bins (rel_mag ≈ 1): exponent ≈ 1/(1+0.1) ≈ 0.9
    //   → per_bin_a ≈ a_frac^0.9 ≈ a_frac  (follows the cepstral blend)
    //
    // Quiet bins (rel_mag ≈ 0): exponent ≈ 1/0.1 = 10
    //   → per_bin_a ≈ a_frac^10 ≈ 0        (races to B's phase — inaudible anyway)
    //
    // Effect: phase transitions happen where you can't hear them,
    // preserving coherence in the perceptually dominant bins.

    // Find max output magnitude for relative scaling
    float max_mag = eps;
    for (int i = 0; i < N; ++i) {
        if (unit->m_logmag_out[i] > max_mag)
            max_mag = unit->m_logmag_out[i];
    }
    float inv_max_mag = 1.f / max_mag;

    // DC (real-only, encode sign as phase=0 or phase=pi)
    {
        float new_mag = unit->m_logmag_out[0] * scale;
        float rel = unit->m_logmag_out[0] * inv_max_mag;
        float per_bin_a = powf(a_frac, 1.f / (rel + 0.1f));
        float dc_blend = per_bin_a * pa->dc + (1.f - per_bin_a) * pb->dc;
        pa->dc = (dc_blend >= 0.f) ? new_mag : -new_mag;
    }

    // Bins: steered complex crossfade
    for (int i = 0; i < numbins; ++i) {
        float new_mag = unit->m_logmag_out[i + 1] * scale;

        // Per-bin phase weight: loud bins track cepstral blend, quiet bins race to B
        float rel = unit->m_logmag_out[i + 1] * inv_max_mag;
        float per_bin_a = powf(a_frac, 1.f / (rel + 0.1f));

        // Complex crossfade with per-bin weight
        float a_re = pa->bin[i].mag * cosf(pa->bin[i].phase);
        float a_im = pa->bin[i].mag * sinf(pa->bin[i].phase);
        float b_re = pb->bin[i].mag * cosf(pb->bin[i].phase);
        float b_im = pb->bin[i].mag * sinf(pb->bin[i].phase);

        float blend_re = per_bin_a * a_re + (1.f - per_bin_a) * b_re;
        float blend_im = per_bin_a * a_im + (1.f - per_bin_a) * b_im;

        pa->bin[i].mag   = new_mag;
        pa->bin[i].phase = atan2f(blend_im, blend_re);
    }

    // Nyquist (real-only)
    {
        float new_mag = unit->m_logmag_out[N - 1] * scale;
        float nyq_blend = a_frac * pa->nyq + (1.f - a_frac) * pb->nyq;
        pa->nyq = (nyq_blend >= 0.f) ? new_mag : -new_mag;
    }
}

//--------------------------------------------------------------------
// Plugin registration
//--------------------------------------------------------------------
PluginLoad(PV_CepWipe) {
    ft = inTable;
    DefineDtorUnit(PV_CepWipe);
}


/*
========================================================================
 NOTES / TODO for a production version:
========================================================================

1. DCT PERFORMANCE
   The naive O(N^2) DCT is fine for FFT sizes up to ~512 (N=258).
   For FFT 2048 (N=1026), that's ~1M mults per frame x2 transforms =
   ~2M mults at ~21 frames/sec = ~42M mults/sec. Manageable on modern
   CPU but worth optimizing:
   - macOS: vDSP_DCT_Execute (hardware-accelerated)
   - General: split-radix real FFT on the symmetric data
   - Or: use scfft with a mirrored real buffer (N*2 real FFT, discard imag)

2. EASE CURVE
   The Python version applies a cubic ease-out curve to the wipe
   parameter for perceptually smoother transitions. Uncomment the
   curve line in build_cep_mask() or add a curve input.

3. PHASE MODE SELECTION
   Currently hardcoded to "steered" (per-bin amplitude-weighted phase).
   Could add a mode input to switch between:
     'steered'  — current: loud bins follow cepstral blend, quiet bins race to B
     'matched'  — simpler: single a_frac = mean(mask) for all bins
     'natural'  — linear t crossfade, ignores mask entirely
     'linear'   — direct unwrapped phase interpolation

4. SUPERCOLLIDER CLASS DEFINITION (sclang side):

   PV_CepWipe : PV_ChainUGen {
       *new { |chainA, chainB, wipe = 0, taper = 4|
           ^this.multiNew('control', chainA, chainB, wipe, taper)
       }
   }

   // Usage:
   (
   {
       var sigA = PlayBuf.ar(1, bufA, loop: 1);
       var sigB = PlayBuf.ar(1, bufB, loop: 1);
       var chainA = FFT(LocalBuf(2048), sigA);
       var chainB = FFT(LocalBuf(2048), sigB);
       var wipe = MouseX.kr(-1, 1);
       var chain = PV_CepWipe(chainA, chainB, wipe, taper: 8);
       IFFT(chain)
   }.play
   )

5. MERGE MODES
   The Python supports multiple cepstral merge modes beyond linear blend:
     'max'      — pick larger |cepstral bin|  (features persist)
     'softmax'  — smooth max weighted by |value|^k
     'rms'      — sign(a+b) * sqrt(a^2 + b^2)
     'multiply' — sign(a+b) * sqrt(|a*b|)
   Could add a `mode` input to select these.

6. THREAD SAFETY
   PV_GET_BUF2 handles buffer locking. The scratch buffers are
   per-unit so no contention. RTAlloc is RT-safe.

========================================================================
*/
