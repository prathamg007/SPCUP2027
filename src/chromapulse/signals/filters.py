"""Butterworth band-pass filtering and linear detrending.

The sampling rate is an explicit argument of every function; no frame rate is assumed. The
default pass band is 0.7-3.0 Hz (42-180 bpm).

Two forms of the band-pass filter are provided:

- ``bandpass`` applies the filter forwards and backwards (``scipy.signal.sosfiltfilt``).
  The result has zero phase, hence no group delay, so that a filtered blood volume pulse
  (BVP) signal stays aligned in time with the reference. It needs the whole segment and is
  used by the offline processing.
- ``CausalBandpass`` applies the filter in one direction (``scipy.signal.sosfilt``) and
  carries the filter state from one block to the next. It introduces a delay and needs no
  future samples, which suits sample-by-sample processing.

Filters are designed as second-order sections for numerical stability.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt


def bandpass_sos(fs: float, f_lo: float, f_hi: float, order: int = 2) -> np.ndarray:
    """Second-order sections of a Butterworth band-pass filter.

    Args:
        fs: sampling rate in Hz.
        f_lo, f_hi: pass-band edges in Hz; ``f_hi`` is limited to 0.95 x fs/2.
        order: order of the low-pass prototype (the band-pass has twice this order).

    Returns:
        (order, 6) array of second-order sections.
    """
    # Designs are cached: CHROM filters every 1.6 s sub-window, so the same design is
    # requested many times per HR window. A copy is returned so that the cached array cannot
    # be modified by a caller.
    return _bandpass_sos(float(fs), float(f_lo), float(f_hi), int(order)).copy()


@lru_cache(maxsize=64)
def _bandpass_sos(fs: float, f_lo: float, f_hi: float, order: int) -> np.ndarray:
    """Cached filter design behind ``bandpass_sos``; raises ValueError for an invalid band."""
    nyq = fs / 2.0
    if not (0 < f_lo < f_hi):
        raise ValueError(f"bad band {f_lo}-{f_hi} Hz")
    # the upper edge must stay below the Nyquist frequency: at fs = 6 Hz a 3 Hz edge
    # coincides with it
    hi = min(f_hi, 0.95 * nyq)
    if f_lo >= hi:
        raise ValueError(f"band {f_lo}-{f_hi} Hz impossible at fs={fs} Hz")
    return butter(order, [f_lo / nyq, hi / nyq], btype="bandpass", output="sos")


def bandpass(x: np.ndarray, fs: float, f_lo: float = 0.7, f_hi: float = 3.0,
             order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0.

    Args:
        x: (N,) or (N, C) signal sampled at ``fs`` Hz.
        f_lo, f_hi: pass-band edges in Hz.
        order: order of the low-pass prototype.

    Returns:
        The filtered signal as float64, same shape as ``x``. An input that is not longer than
        the edge padding of ``sosfiltfilt`` cannot be filtered; its mean is removed instead.
    """
    x = np.asarray(x, np.float64)
    sos = bandpass_sos(fs, f_lo, f_hi, order)
    # edge padding applied by sosfiltfilt, 3 x (2 x sections + 1) samples; the signal must be
    # longer than this
    padlen = 3 * (2 * len(sos) + 1)
    if x.shape[0] <= padlen:
        return x - x.mean(axis=0)
    return sosfiltfilt(sos, x, axis=0)


def detrend_linear(x: np.ndarray) -> np.ndarray:
    """Remove the mean and the least-squares straight line along axis 0.

    ``x`` has shape (N,) or (N, C); each column is detrended separately. Fewer than two
    samples are returned with the mean removed.
    """
    x = np.asarray(x, np.float64)
    n = x.shape[0]
    if n < 2:
        return x - x.mean(axis=0)
    # centred time index: orthogonal to the constant term, so the slope is t.x / t.t
    t = np.arange(n) - (n - 1) / 2
    xm = x - x.mean(axis=0)
    slope = (t @ xm) / (t @ t)
    return xm - (np.outer(t, slope) if xm.ndim > 1 else t * slope)


class CausalBandpass:
    """Causal Butterworth band-pass for block-wise (streaming) filtering.

    The filter state is kept between ``process`` calls, so that consecutive blocks are
    filtered as one continuous signal. Arguments as for ``bandpass_sos``.
    """

    def __init__(self, fs: float, f_lo: float = 0.7, f_hi: float = 3.0, order: int = 2):
        self.sos = bandpass_sos(fs, f_lo, f_hi, order)
        self.zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        """Filter the next block of samples, shape (N,), and return the filtered block.

        On the first call the state is initialised to the steady state for a constant input
        equal to the first sample, which suppresses the start-up transient.
        """
        x = np.asarray(x, np.float64)
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos) * (x[0] if x.size else 0.0)
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y
