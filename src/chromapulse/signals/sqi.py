"""Signal-quality indices of a pulse power spectrum.

Two measures are defined on a one-sided power spectrum ``P`` sampled at frequencies ``f``:

- ``snr_db``: the signal-to-noise ratio (SNR) measure of the CHROM paper (IEEE Trans. Biomed.
  Eng., 2013). The signal power is the power within +-0.1 Hz of the pulse frequency f0 and
  within +-0.2 Hz of its first harmonic 2 f0; the noise power is the remaining power in the
  analysed band; the SNR is 10 log10(signal / noise) in dB.
- ``peak_sharpness``: the ratio of the highest to the second-highest spectral peak in the
  band.

The chrominance branch uses the SNR to weight the regions of interest and to score its window
spectrum, the network branch uses it to score its own spectrum, and the fusion stage combines
the two branch spectra with weights derived from their SNR values.
"""

from __future__ import annotations

import numpy as np


def snr_db(f: np.ndarray, P: np.ndarray, f0: float, f_lo: float = 0.7, f_hi: float = 4.0,
           half_width: float = 0.1) -> float:
    """SNR in dB of a power spectrum around the pulse frequency ``f0`` and its first harmonic.

    The signal bins are those within +-``half_width`` of ``f0`` and within
    +-2 x ``half_width`` of 2 x ``f0``; the noise bins are all other bins of
    [``f_lo``, ``f_hi``]. ``f_hi`` is limited to the highest frequency of the spectrum; the
    harmonic band is counted in full only if ``f_hi`` >= 2 x ``f0`` + 2 x ``half_width``.

    Args:
        f: (K,) ascending frequencies in Hz.
        P: (K,) power spectrum (squared magnitude), not an amplitude spectrum.
        f0: pulse frequency in Hz.
        f_lo, f_hi: limits of the analysed band in Hz.
        half_width: half-width of the fundamental band in Hz.

    Returns:
        The SNR in dB; -inf if ``f0`` is not a positive finite number or the signal bins hold
        no power; 60.0 if the noise bins hold no power.
    """
    if not np.isfinite(f0) or f0 <= 0:
        return float("-inf")
    band = (f >= f_lo) & (f <= min(f_hi, f[-1]))
    sig = band & ((np.abs(f - f0) <= half_width) | (np.abs(f - 2 * f0) <= 2 * half_width))
    noise = band & ~sig
    ps, pn = P[sig].sum(), P[noise].sum()
    if ps <= 0:
        return float("-inf")
    if pn <= 0:
        return 60.0
    return float(10 * np.log10(ps / pn))


def peak_sharpness(f: np.ndarray, P: np.ndarray, f_lo: float, f_hi: float) -> float:
    """Ratio of the highest to the second-highest local maximum of ``P`` in [f_lo, f_hi].

    A clean pulse spectrum has one dominant peak, which gives a large ratio; the ratio is
    always >= 1. Returns 1.0 if the band has fewer than three bins or no local maximum, and
    100.0 if it has a single local maximum.
    """
    band = np.flatnonzero((f >= f_lo) & (f <= f_hi))
    if band.size < 3:
        return 1.0
    p = P[band]
    # interior bins that exceed the left neighbour and are not below the right neighbour
    is_max = np.r_[False, (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]), False]
    peaks = np.sort(p[is_max])[::-1]
    if peaks.size == 0:
        return 1.0
    if peaks.size == 1 or peaks[1] <= 0:
        return 100.0
    return float(peaks[0] / peaks[1])
