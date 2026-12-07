"""Classical rPPG projections: POS, CHROM and GREEN.

Each function takes the mean-colour trace of one skin region, an array of shape (N, 3) with
columns R, G, B sampled uniformly at ``fs`` Hz, and returns a pulse signal of length N in
arbitrary units. The traces must be finite; gaps are filled or split by the caller.

- **POS**, the plane-orthogonal-to-skin method (IEEE Trans. Biomed. Eng., 2017,
  Algorithm 1). In every sliding window of l samples the trace is divided by its temporal
  mean and projected onto the plane orthogonal to the skin tone with
  P = [[0, 1, -1], [-2, 1, 1]], giving S1 and S2. The window pulse is
  h = S1 + (std(S1) / std(S2)) S2; the zero-mean h of all windows (step: one sample) are
  overlap-added.
- **CHROM**, the chrominance method (IEEE Trans. Biomed. Eng., 2013), in its windowed form.
  With the mean-normalised channels Rn, Gn, Bn of a window, the chrominance signals are
  X = 3 Rn - 2 Gn and Y = 1.5 Rn + Gn - 1.5 Bn. Both are band-pass filtered and combined as
  S = Xf - (std(Xf) / std(Yf)) Yf; the windows are weighted with a Hann window and
  overlap-added with 50 % overlap.
- **GREEN**, the green-channel method (Optics Express, 2008): the green channel divided by
  its mean, used as a baseline.

Window lengths are given in seconds and converted to samples with ``fs``: the 1.6 s window
of POS is 48 samples at 30 Hz and 16 samples at 10 Hz.

The chrominance branch (``chrominance.py``) selects a method by name through ``METHODS``; its
default is CHROM.
"""

from __future__ import annotations

import numpy as np

from .filters import bandpass

# POS projection matrix: rows give S1 = G - B and S2 = -2R + G + B
_P_POS = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])


def _check(rgb: np.ndarray) -> np.ndarray:
    """Return the traces as a float64 (N, 3) array; raise ValueError if the shape is wrong
    or a value is not finite."""
    rgb = np.asarray(rgb, np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"expected (N, 3) RGB traces, got {rgb.shape}")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("RGB traces contain NaN/inf; fill or split gaps first")
    return rgb


def pos(rgb: np.ndarray, fs: float, window_s: float = 1.6) -> np.ndarray:
    """Pulse signal by the POS method.

    Args:
        rgb: (N, 3) mean RGB trace of one region.
        fs: sampling rate in Hz.
        window_s: length of the sliding window in seconds (at least 2 samples; the whole
            trace if it is shorter than one window).

    Returns:
        (N,) pulse signal. Windows in which a channel mean is not positive contribute nothing.
    """
    rgb = _check(rgb)
    n = rgb.shape[0]
    l = max(2, int(round(window_s * fs)))
    h_out = np.zeros(n)
    if n < l:
        l = n
    for start in range(0, n - l + 1):
        c = rgb[start:start + l]
        mu = c.mean(axis=0)
        if np.any(mu <= 0):
            continue
        cn = c / mu                               # temporal normalisation
        s = cn @ _P_POS.T                         # projection onto the plane orthogonal to skin
        s1, s2 = s[:, 0], s[:, 1]
        sd2 = s2.std()
        alpha = s1.std() / sd2 if sd2 > 1e-12 else 0.0
        h = s1 + alpha * s2                       # alpha tuning
        h_out[start:start + l] += h - h.mean()    # overlap-add
    return h_out


def chrom(rgb: np.ndarray, fs: float, window_s: float = 1.6, f_lo: float = 0.7,
          f_hi: float = 3.0) -> np.ndarray:
    """Pulse signal by the CHROM method (windowed form).

    Args:
        rgb: (N, 3) mean RGB trace of one region.
        fs: sampling rate in Hz.
        window_s: length of the sub-window in seconds; the number of samples is made even
            (at least 4, or the largest even number <= N for a shorter trace).
        f_lo, f_hi: pass band in Hz of the filter applied to the chrominance signals.

    Returns:
        (N,) pulse signal. Sub-windows start every half window; samples after the last
        complete sub-window remain zero, and sub-windows in which a channel mean is not
        positive contribute nothing.
    """
    rgb = _check(rgb)
    n = rgb.shape[0]
    l = max(4, int(round(window_s * fs)))
    l += l % 2                                     # even, for 50 % Hann overlap
    if n < l:
        l = n - n % 2
    out = np.zeros(n)
    win = np.hanning(l)
    hop = l // 2
    for start in range(0, n - l + 1, hop):
        c = rgb[start:start + l]
        mu = c.mean(axis=0)
        if np.any(mu <= 0):
            continue
        cn = c / mu                                # temporal normalisation
        x = 3 * cn[:, 0] - 2 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        xf = bandpass(x, fs, f_lo, f_hi)
        yf = bandpass(y, fs, f_lo, f_hi)
        sy = yf.std()
        # alpha equalises the amplitudes of the two filtered chrominance signals, so that
        # distortions common to both cancel in the difference
        alpha = xf.std() / sy if sy > 1e-12 else 0.0
        s = xf - alpha * yf
        out[start:start + l] += win * (s - s.mean())
    return out


def green(rgb: np.ndarray, fs: float, window_s: float = 1.6) -> np.ndarray:
    """Pulse signal from the green channel alone.

    The green channel is divided by its mean over the whole trace and the sign is inverted,
    so that an increase in blood volume (systole), which lowers the reflected green light,
    is positive. ``fs`` and ``window_s`` are unused; they keep the signature common to all
    methods.

    Returns:
        (N,) pulse signal.
    """
    rgb = _check(rgb)
    g = rgb[:, 1]
    return -(g / g.mean() - 1.0)


# method name -> function(rgb, fs, ...) returning the pulse signal
METHODS = {"pos": pos, "chrom": chrom, "green": green}
