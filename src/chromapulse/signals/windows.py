"""Analysis-window geometry shared by every estimator and by the reference.

One heart-rate (HR) value is estimated per analysis window. A window of ``win_s`` seconds
centred at time ``c`` covers the half-open interval [c - win_s/2, c + win_s/2); centres
are spaced ``hop_s`` seconds apart, the first one half a window after the start of the
recording. The chrominance branch, the network branch, the fusion stage and the reference HR
all obtain their windows from the two functions below, so that estimate ``i`` and
reference ``i`` cover exactly the same samples.
"""

from __future__ import annotations

import numpy as np


def window_centers(t_start: float, t_end: float, win_s: float, hop_s: float) -> np.ndarray:
    """Centres of all complete windows [c - win_s/2, c + win_s/2) inside [t_start, t_end].

    Args:
        t_start, t_end: limits of the recording in seconds.
        win_s: window length in seconds.
        hop_s: spacing of the window centres in seconds.

    Returns:
        float64 array of centre times in seconds; empty if the interval is shorter than one
        window.
    """
    first = t_start + win_s / 2
    last = t_end - win_s / 2
    # the 1e-9 s tolerances absorb floating-point rounding of the interval limits
    if last < first - 1e-9:
        return np.array([], dtype=np.float64)
    n = int(np.floor((last - first) / hop_s + 1e-9)) + 1
    return first + hop_s * np.arange(n)


def window_mask(t: np.ndarray, center: float, win_s: float) -> np.ndarray:
    """Boolean mask of the timestamps ``t`` (seconds) inside the window centred at ``center``.

    The interval is closed at its start and open at its end, so that a sample on a window
    boundary belongs to exactly one of two adjacent non-overlapping windows.
    """
    return (t >= center - win_s / 2) & (t < center + win_s / 2)
