"""Reference (ground-truth) heart rate (HR) for every analysis window.

The reference blood volume pulse (BVP) of a contact sensor is processed at its native
sampling rate (typically 30-256 Hz) and not after downsampling to the 10 Hz grid of the
estimator, so that the reference is as accurate as the device allows. The windows are the
same as those of the estimate (``signals/windows.py``), so that estimate i and reference i
cover the same seconds. Three methods convert the reference into one HR value per window:

- ``fft``   : frequency of the periodogram peak of the band-passed reference BVP over the
              window. This is the convention of the rPPG-Toolbox and keeps the results
              comparable with the literature. Default.
- ``peaks`` : 60 / median inter-beat interval between the systolic peaks in the window,
              which is robust to irregular beats.
- ``device``: mean over the window of an HR series reported by the device itself (for
              example the HR column of a pulse oximeter), i.e. a direct comparison with
              the reference device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .signals.filters import bandpass
from .signals.spectral import hr_from_signal
from .signals.windows import window_mask
from .types import Signal


@dataclass
class Reference:
    """Reference measurements of one recording; either signal may be absent."""

    bvp: Signal | None = None        # contact PPG/BVP at the native rate of the sensor
    hr: Signal | None = None         # HR series reported by the device (bpm), if available

    def hr_windows(self, centers: np.ndarray, win_s: float, f_lo: float = 0.7,
                   f_hi: float = 3.0, method: str = "fft", min_cover: float = 0.9
                   ) -> tuple[np.ndarray, np.ndarray]:
        """Reference HR for each analysis window.

        Args:
            centers: window centres in seconds.
            win_s: window length in seconds.
            f_lo, f_hi: limits of the HR band in Hz (band-pass and peak search).
            method: ``fft``, ``peaks`` or ``device`` (see the module docstring).
            min_cover: minimum fraction of the window that the reference must cover.

        Returns:
            (hr, valid): HR in bpm per window (NaN where no value is available) and the
            matching boolean mask. For ``fft`` and ``peaks`` a window needs at least
            ``min_cover`` x ``win_s`` of reference samples, all of them valid; for
            ``device`` the valid HR samples in the window must span that duration.
            Raises ``ValueError`` when the required signal is absent or the method is
            unknown.
        """
        out = np.full(len(centers), np.nan)
        if method == "device":
            if self.hr is None:
                raise ValueError("no device HR series in this reference")
            for i, c in enumerate(centers):
                m = window_mask(self.hr.t, c, win_s) & self.hr.valid
                tm = self.hr.t[m]
                # time covered by the valid HR samples: their extent plus one sample interval
                span = np.ptp(tm) + np.median(np.diff(tm)) if tm.size >= 2 else 0.0
                if span >= min_cover * win_s:
                    out[i] = float(np.nanmean(self.hr.x[m]))
            return out, np.isfinite(out)
        if self.bvp is None:
            raise ValueError("no reference BVP in this reference")
        # The BVP is resampled onto a uniform grid at its mean rate before filtering.
        # Reference timestamps can be irregular (a mixture of short and long intervals, as in
        # UBFC-rPPG); a rate taken from the median interval would then scale every FFT
        # frequency by the ratio of the median to the mean interval.
        t, v = self.bvp.t, self.bvp.valid
        fs = (t.size - 1) / (t[-1] - t[0])
        tu = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs)) + 1) / fs
        x = bandpass(np.interp(tu, t, self.bvp.x), fs, f_lo, f_hi)
        # a grid sample is valid only where both neighbouring source samples are valid
        valid = np.interp(tu, t, v.astype(float)) > 0.999
        for i, c in enumerate(centers):
            m = window_mask(tu, c, win_s)
            if m.sum() < min_cover * win_s * fs or not valid[m].all():
                continue
            seg = x[m]
            if method == "fft":
                out[i] = hr_from_signal(seg, fs, f_lo, f_hi)
            elif method == "peaks":
                out[i] = _hr_from_peaks(seg, fs, f_hi)
            else:
                raise ValueError(f"unknown reference method {method}")
        return out, np.isfinite(out)


def _hr_from_peaks(x: np.ndarray, fs: float, f_hi: float) -> float:
    """HR in bpm as 60 / median inter-beat interval of the systolic peaks of ``x``.

    Peaks are at least 0.8 / ``f_hi`` seconds apart and have a prominence of at least
    0.3 standard deviations of ``x`` (band-passed BVP segment sampled at ``fs`` Hz). NaN is
    returned for fewer than three peaks.
    """
    min_dist = max(1, int(fs / f_hi * 0.8))
    prom = 0.3 * np.std(x)
    peaks, _ = find_peaks(x, distance=min_dist, prominence=prom)
    if peaks.size < 3:
        return float("nan")
    ibi = np.diff(peaks) / fs
    return float(60.0 / np.median(ibi))
