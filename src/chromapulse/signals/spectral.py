"""Spectral estimation and peak picking in the heart-rate (HR) band.

The power spectrum of one analysis window is estimated with a Hann-windowed periodogram that
is zero-padded to at least 4096 points. At the 10 Hz sampling rate of the uniform grid this
gives a frequency grid of 10 / 4096 Hz, about 0.15 bpm. Zero padding interpolates the
spectrum and does not add resolution, which is set by the window length (0.1 Hz for a 10 s
window); the spectral peak is therefore refined by parabolic interpolation of the log power
around the maximum bin.

``periodogram`` and ``band_peak`` are used by the chrominance branch and by the network
branch, and ``band_peak`` also by the fusion stage. ``hr_from_signal`` gives the HR of a
single window and is used for the reference signal. A Welch estimate (``welch_psd``) is
provided for longer segments.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window, welch


def next_pow2(n: int) -> int:
    """Smallest power of two that is >= ``n`` (1 for ``n`` <= 1)."""
    return 1 << int(np.ceil(np.log2(max(n, 1))))


def periodogram(x: np.ndarray, fs: float, min_nfft: int = 4096,
                window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """Windowed, zero-padded periodogram of a 1-D signal.

    The mean is removed, the signal is multiplied by the window ``w`` and transformed with an
    FFT of length max(``min_nfft``, next power of two of the signal length). The power is
    scaled as a density, P = |X|^2 / (fs x sum(w^2)); the one-sided spectrum is not doubled,
    which does not affect peak positions or power ratios.

    Args:
        x: (N,) signal.
        fs: sampling rate in Hz.
        min_nfft: minimum FFT length.
        window: window name accepted by ``scipy.signal.get_window``.

    Returns:
        (f, P): frequencies in Hz from 0 to fs/2 and the power at each frequency.
    """
    x = np.asarray(x, np.float64)
    x = x - x.mean()
    w = get_window(window, x.size)
    nfft = max(min_nfft, next_pow2(x.size))
    X = np.fft.rfft(x * w, nfft)
    P = (np.abs(X) ** 2) / (fs * (w ** 2).sum())
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    return f, P


def welch_psd(x: np.ndarray, fs: float, seg_s: float = 8.0, min_nfft: int = 4096
              ) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density of a 1-D signal.

    Segments of ``seg_s`` seconds (at least 8 samples, at most the whole signal) overlap by
    50 %, are detrended linearly and are zero-padded to at least ``min_nfft`` points.

    Returns:
        (f, P): frequencies in Hz and the power spectral density.
    """
    x = np.asarray(x, np.float64)
    nperseg = min(x.size, max(8, int(round(seg_s * fs))))
    nfft = max(min_nfft, next_pow2(nperseg))
    return welch(x - x.mean(), fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft,
                 detrend="linear")


def band_peak(f: np.ndarray, P: np.ndarray, f_lo: float, f_hi: float) -> tuple[float, float]:
    """Frequency and power of the largest spectral peak in [f_lo, f_hi].

    The frequency of the maximum bin is refined by fitting a parabola to the log power of the
    bin and its two neighbours; the correction is limited to half a bin. ``f`` must be
    uniformly spaced.

    Returns:
        (frequency in Hz, power of the maximum bin); (nan, 0.0) if the band contains no bin
        with positive power.
    """
    band = np.flatnonzero((f >= f_lo) & (f <= f_hi))
    if band.size == 0 or not np.any(P[band] > 0):
        return float("nan"), 0.0
    i = band[np.argmax(P[band])]
    if 0 < i < len(P) - 1 and P[i - 1] > 0 and P[i + 1] > 0:
        a, b, c = np.log(P[i - 1]), np.log(P[i]), np.log(P[i + 1])
        # vertex of the parabola through the three points, in bins relative to bin i; the
        # second difference is negative only at a true local maximum
        den = a - 2 * b + c
        delta = 0.5 * (a - c) / den if den < 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    df = f[1] - f[0]
    return float(f[i] + delta * df), float(P[i])


def hr_from_signal(x: np.ndarray, fs: float, f_lo: float = 0.7, f_hi: float = 3.0) -> float:
    """HR in bpm of one window, from the periodogram peak in [f_lo, f_hi] Hz.

    Returns nan if the band contains no power.
    """
    f, P = periodogram(x, fs)
    fp, _ = band_peak(f, P, f_lo, f_hi)
    return 60.0 * fp
