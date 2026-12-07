"""Frame-rate reduction that reproduces a camera with a low frame rate (C5 low bandwidth).

A camera running at 10 fps takes one short exposure every 100 ms; it does not average
three frames of a 30 fps camera. The simulation therefore selects, for each tick of the
target clock, the source frame nearest in time and keeps the true timestamp of that frame.
The selected frames are in general not equally spaced. No temporal averaging is done here:
the uniform grid needed for the analysis is produced later by the resampler of the pipeline
(``resample.py``).

``select_frames`` works on a complete array of timestamps. ``StreamSelector`` makes the
same selection on a frame stream without holding the whole clip.
"""

from __future__ import annotations

import numpy as np


def select_frames(t: np.ndarray, target_fps: float, phase: float = 0.0) -> np.ndarray:
    """Indices of the source frames that a camera at ``target_fps`` would have produced.

    Args:
        t: increasing timestamps of the source frames in seconds, shape (N,).
        target_fps: frame rate of the simulated camera in Hz.
        phase: shift of the target clock as a fraction (0-1) of its period; it varies which
            source frames are selected, for data augmentation.

    Returns:
        Sorted, unique indices into ``t``. Each source frame is used at most once. A tick
        whose nearest frame is more than half a target period away (a gap in the source) is
        skipped. If ``target_fps`` is not below the source rate (from the median frame
        interval, with a margin of 0.1 %), all indices are returned.
    """
    t = np.asarray(t, np.float64)
    if t.size == 0:
        return np.array([], dtype=int)
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    src_fps = 1.0 / np.median(np.diff(t)) if t.size > 1 else target_fps
    if target_fps >= src_fps * 0.999:
        return np.arange(t.size)
    T = 1.0 / target_fps
    ticks = np.arange(t[0] + phase * T, t[-1] + 1e-9, T)
    # The source frames on either side of each tick are t[idx - 1] and t[idx]; the nearer
    # one is taken, and the earlier one if both are equally near.
    idx = np.clip(np.searchsorted(t, ticks), 1, t.size - 1)
    left, right = t[idx - 1], t[idx]
    nearest = np.where(np.abs(ticks - left) <= np.abs(right - ticks), idx - 1, idx)
    ok = np.abs(t[nearest] - ticks) <= T / 2
    sel = nearest[ok]
    return np.unique(sel)


class StreamSelector:
    """``select_frames`` for a frame stream; only the selected frames are kept.

    The selection equals that of ``select_frames`` whenever that function reduces the rate
    (target rate clearly below the source rate), but the whole clip is never held: a 3 min
    source at 640x480 and 30 fps occupies about 5 GB as RGB, the frames selected at 10 fps
    one third of that. After the iteration ``n_src`` is the number of source frames read.
    """

    def __init__(self, target_fps: float, phase: float = 0.0):
        """``target_fps`` in Hz; ``phase`` as in ``select_frames``."""
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.T = 1.0 / target_fps
        self.phase = phase
        self.n_src = 0

    def __call__(self, source):
        """Yield ``(t, frame)`` for the selected frames of ``source``.

        ``source`` is an iterable of ``(t, frame)`` with increasing ``t`` in seconds.
        """
        T = self.T
        prev = None                    # (index, t, frame) of the previous source frame
        t0 = tick = None
        k, last = 0, -1                # tick counter; index of the last frame yielded
        for i, (t, f) in enumerate(source):
            self.n_src = i + 1
            if t0 is None:
                t0 = t
                tick = t0 + self.phase * T
            while tick <= t:           # t is the first frame at or after this tick
                # The candidates are this frame and the previous one; the previous frame
                # is kept if both are equally near, as in select_frames.
                if prev is None or abs(tick - prev[1]) > abs(t - tick):
                    cand = (i, t, f)
                else:
                    cand = prev
                if abs(cand[1] - tick) <= T / 2 and cand[0] != last:
                    last = cand[0]
                    yield cand[1], cand[2]
                # Each tick is computed from the counter k, as np.arange does in
                # select_frames, so that rounding errors do not accumulate.
                k += 1
                tick = t0 + self.phase * T + k * T
            prev = (i, t, f)
