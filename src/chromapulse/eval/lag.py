"""Time lag between a video-derived pulse and the reference signal of a dataset.

A constant offset between the video clock and the clock of the contact sensor has little
effect on the heart rate (HR) of a 10-second window, but it corrupts the waveform targets
used to train the network branch, which would then learn a shifted pulse. ``estimate_lag``
measures that offset for one recording, so that the alignment of a dataset can be verified
before its reference is used as a training target.

The estimate is the blood volume pulse (BVP) of the chrominance branch on the uniform 10 Hz
grid. The reference is resampled onto the same grid; both signals are band-passed to the
heart-rate band and normalised to unit energy, and the lag is the position of the maximum
of their cross-correlation within +- ``max_lag_s``. The maximum of the signed correlation
is taken, so the two signals are assumed to have the same polarity. A physiological delay
of about 0.1-0.3 s between the face and a finger sensor (pulse transit time) is part of
the measured lag.
"""

from __future__ import annotations

import numpy as np

from ..resample import resample_signal
from ..signals.filters import bandpass
from ..types import Signal


def estimate_lag(est: Signal, ref: Signal, f_lo: float = 0.7, f_hi: float = 3.0,
                 max_lag_s: float = 3.0) -> tuple[float, float]:
    """Estimate the lag of the reference relative to the video-derived pulse.

    ``est`` is the pulse on a uniform grid and ``ref`` the reference signal on its own time
    stamps; ``f_lo`` and ``f_hi`` bound the pass band in Hz and ``max_lag_s`` the search
    range in seconds. Returns (lag, correlation): the lag in seconds to add to the reference
    times so that the reference lines up with the estimate (positive when the reference
    leads the video), and the normalised cross-correlation at that lag. Both are nan when
    the two signals are jointly valid for less than 10 s.
    """
    fs = est.fs
    r, rv = resample_signal(ref.t, ref.x, est.t)
    ok = est.valid & rv & np.isfinite(r)
    if ok.sum() < 10 * fs:
        return float("nan"), float("nan")
    # The analysis is restricted to the span between the first and last jointly valid sample.
    idx = np.flatnonzero(ok)
    a = est.x[idx[0]:idx[-1] + 1].copy()
    b = r[idx[0]:idx[-1] + 1].copy()
    bad = ~ok[idx[0]:idx[-1] + 1]
    # Invalid samples inside the span are filled with a constant before filtering, so that
    # the filter receives finite input, and set to zero afterwards, so that they add nothing
    # to the correlation.
    a[bad] = 0.0
    b[bad] = np.nanmean(b[~bad])
    a = bandpass(a, fs, f_lo, f_hi)
    b = bandpass(b, fs, f_lo, f_hi)
    a[bad] = 0.0
    b[bad] = 0.0
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    n = len(a)
    full = np.correlate(a, b, mode="full")          # index k <-> lag of k - (n - 1) samples
    lags = np.arange(-(n - 1), n) / fs
    m = np.abs(lags) <= max_lag_s
    k = int(np.argmax(full[m]))
    return float(lags[m][k]), float(full[m][k])
