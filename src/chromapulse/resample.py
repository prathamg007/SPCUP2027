"""Timestamp-based resampling of frames and signals onto a uniform time grid.

Frames. ``FrameResampler`` converts a stream of (t, frame) pairs with any frame rate,
jitter or dropped frames into frames on an exact uniform grid (10 Hz by default), which is
the time base of the whole system. Output frame k is the mean, over a box centred on the
grid time t_k, of the piecewise-linear reconstruction through the input frames. The box
width depends on the input rate:

- input at 2 x the grid rate or faster (30 or 25 fps -> 10 fps): the box is one output
  period T. It acts as an anti-alias low-pass (-1.3 dB at 3 Hz, -8.7 dB at 7 Hz, the
  frequency that aliases onto 3 Hz) and averages several input frames, which keeps the
  sqrt(N) noise reduction of averaging;
- input between 1 x and 2 x the grid rate: the box shrinks linearly with the input rate;
- input at or below the grid rate: the box has zero width, which is exact linear
  interpolation between the two neighbouring frames. A stream that is already on the grid
  passes through unchanged;
- a reconstruction segment longer than ``max_gap_s`` inside the box: the grid point is
  emitted with ``valid=False`` and holds the last good frame, so that array shapes stay
  fixed and no data are invented.

The grid starts at the timestamp of the first frame, so that a regular input at the grid
rate is reproduced without a half-period shift.

Output frames are float32 on the 0-255 scale. They are not rounded back to uint8 before
the regions are averaged: the pulse is smaller than one quantisation step per pixel and is
recovered by averaging noisy pixels, a gain that re-quantisation would remove. Only the
landmark detector receives a uint8 copy.

Signals. ``resample_signal`` maps a signal sampled at arbitrary, possibly irregular times
onto given target times, with an anti-alias low-pass when the target rate is lower. It is
used for the reference blood volume pulse (BVP), for example a 60-256 Hz oximeter signal
resampled to 10 Hz.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class ResampledFrame:
    """One frame on the uniform grid."""

    t: float                 # grid time in seconds
    frame: np.ndarray        # float32 image on the 0-255 scale, same shape as the input frames
    valid: bool              # False where the input has a gap longer than max_gap_s
    n_src: int               # number of input frames with non-zero weight


class FrameResampler:
    """Streaming frame resampler: input frames are given to ``push`` in time order and the
    stream is closed with ``flush``; both return the grid frames that have become final.

    Output frame k, at grid time t_k = t_0 + k x T with T = 1 / fs, is the average over
    [t_k - w/2, t_k + w/2] of the piecewise-linear reconstruction through the input frames.
    The box width w is between 0 and T and follows the input rate (``box_width``).

    Args:
        fs: rate of the output grid in Hz.
        max_gap_s: an input interval longer than this (seconds) is not interpolated; grid
            points whose box overlaps it are emitted as invalid.
    """

    def __init__(self, fs: float = 10.0, max_gap_s: float = 0.5):
        if fs <= 0:
            raise ValueError("fs must be positive")
        self.fs = float(fs)
        self.T = 1.0 / self.fs
        self.max_gap_s = float(max_gap_s)
        self._buf: deque[tuple[float, np.ndarray]] = deque()   # input frames still needed
        self._t0: float | None = None     # grid origin: timestamp of the first frame
        self._k = 0                       # index of the next grid point to emit
        self._last_t: float | None = None                 # timestamp of the newest input frame
        self._last_good: np.ndarray | None = None         # last valid output frame, held through gaps
        self._intervals: deque[float] = deque(maxlen=15)  # recent input intervals, for the input rate

    def box_width(self) -> float:
        """Width of the averaging box in seconds.

        The width is T x clip((T - t_in) / (T / 2), 0, 1), with T the output period and
        t_in the median of the last 15 input intervals: one full output period when the
        input is at least twice the output rate (30 or 25 fps -> 10 fps), decreasing
        linearly to zero as the input rate falls to the output rate, so that a stream at
        the output rate is interpolated and not smoothed. Before any interval has been
        observed the width is T.
        """
        if not self._intervals:
            return self.T
        t_in = float(np.median(self._intervals))
        return self.T * float(np.clip((self.T - t_in) / (self.T / 2), 0.0, 1.0))

    def grid_time(self, k: int) -> float:
        """Time of grid point k in seconds (defined once the first frame has been pushed)."""
        return self._t0 + k * self.T

    def push(self, t: float, frame: np.ndarray) -> list[ResampledFrame]:
        """Add the input frame observed at time ``t`` (seconds) and return the grid frames
        that it completes (possibly none). A frame whose timestamp does not exceed the
        previous one is ignored."""
        t = float(t)
        if self._last_t is not None and t <= self._last_t:
            # out-of-order or duplicate timestamp (video decoders occasionally repeat one): dropped
            return []
        if self._last_t is not None:
            self._intervals.append(t - self._last_t)
        self._last_t = t
        if self._t0 is None:
            self._t0 = t
        self._buf.append((t, frame))
        out = []
        # grid point k is final once a frame at or beyond the right edge of its box has arrived
        while self.grid_time(self._k) + self.T / 2 <= t:
            out.append(self._emit(self.grid_time(self._k), final=False))
            self._k += 1
        self._trim()
        return out

    def flush(self) -> list[ResampledFrame]:
        """Close the stream: return the remaining grid frames up to the time of the last
        input frame and clear the buffer."""
        out = []
        if self._t0 is None:
            return out
        while self.grid_time(self._k) <= self._last_t + 1e-9:
            out.append(self._emit(self.grid_time(self._k), final=True))
            self._k += 1
        self._buf.clear()
        return out

    def _trim(self) -> None:
        """Discard buffered input frames that no later grid point needs."""
        # the last frame at or before the left edge of the next box is kept, with all later ones
        lo = self.grid_time(self._k) - self.T / 2
        while len(self._buf) >= 2 and self._buf[1][0] <= lo:
            self._buf.popleft()

    def _emit(self, tk: float, final: bool) -> ResampledFrame:
        """Compute the output frame at grid time ``tk`` from the buffered input frames."""
        times = np.array([b[0] for b in self._buf])
        # At the ends of the stream the box is shrunk symmetrically so that it does not
        # extend beyond the data: holding the end value there would bias the first and
        # the last output frame.
        half = min(self.box_width() / 2, max(tk - times[0], 0.0), max(times[-1] - tk, 0.0))
        c, valid = box_lerp_weights(times, tk - half, tk + half, self.max_gap_s)
        use = np.flatnonzero(c != 0)
        if use.size:
            frame = np.zeros(self._buf[0][1].shape, np.float32)
            for i in use:
                frame += np.float32(c[i]) * self._buf[i][1].astype(np.float32)
        elif self._last_good is not None:
            frame = self._last_good
        else:
            frame = np.zeros(self._buf[0][1].shape, np.float32)
        valid = bool(valid and use.size)
        if valid:
            self._last_good = frame
        return ResampledFrame(tk, frame, valid, int(use.size))


def box_lerp_weights(times: np.ndarray, a: float, b: float, max_gap_s: float = np.inf
                     ) -> tuple[np.ndarray, bool]:
    """Weights that average a piecewise-linear reconstruction over the interval [a, b].

    The returned coefficients c_i satisfy sum(c_i x f_i) = mean over [a, b] of the linear
    interpolation through the points (times_i, f_i), with the end values held constant
    outside the sampled range. For b - a = 0 they are the two linear-interpolation weights
    at a.

    Integrating the linear reconstruction is centred on the grid point by construction,
    whereas a weighted mean of nearby frames is biased when the frames are not symmetric
    around the grid point and is undefined when the input is slower than the grid. The
    kernel reduces to linear interpolation for slow input and to a box anti-alias filter
    for fast input.

    Args:
        times: (n,) increasing sample times in seconds.
        a, b: limits of the averaging interval in seconds, a <= b.
        max_gap_s: longest sample interval (seconds) that may be interpolated.

    Returns:
        (c, valid): c has shape (n,) and sums to 1 (all zero for n = 0). ``valid`` is False
        if a sample interval overlapping [a, b] is longer than ``max_gap_s``, if [a, b]
        lies entirely outside the samples by more than half its width, or if there are no
        samples.
    """
    t = np.asarray(times, np.float64)
    n = t.size
    c = np.zeros(n)
    if n == 0:
        return c, False
    width = b - a
    valid = True
    if width <= 1e-12:
        # point evaluation: plain linear interpolation at a
        x = a
        if x <= t[0] or x >= t[-1]:
            j = 0 if x <= t[0] else n - 1
            c[j] = 1.0
            return c, True
        i = int(np.searchsorted(t, x, side="right") - 1)
        h = t[i + 1] - t[i]
        c[i] = (t[i + 1] - x) / h
        c[i + 1] = (x - t[i]) / h
        return c, h <= max_gap_s
    if b <= t[0] or a >= t[-1]:
        # interval completely outside the samples: the nearest end value is held
        j = 0 if b <= t[0] else n - 1
        c[j] = 1.0
        dist = (t[0] - b) if b <= t[0] else (a - t[-1])
        return c, dist <= width / 2 + 1e-9
    # constant extension before the first and after the last sample
    if a < t[0]:
        c[0] += t[0] - a
    if b > t[-1]:
        c[-1] += b - t[-1]
    for i in range(n - 1):
        t0, t1 = t[i], t[i + 1]
        u, v = max(a, t0), min(b, t1)
        if v <= u:
            continue
        h = t1 - t0
        if h > max_gap_s:
            valid = False
        # integral of (t1 - s)/h and (s - t0)/h over [u, v]
        c[i] += ((t1 - u) ** 2 - (t1 - v) ** 2) / (2 * h)
        c[i + 1] += ((v - t0) ** 2 - (u - t0) ** 2) / (2 * h)
    return c / width, valid


def resample_frames(stream: Iterable[tuple[float, np.ndarray]], fs: float = 10.0,
                    max_gap_s: float = 0.5) -> Iterator[ResampledFrame]:
    """Resample an iterable of (t, frame) pairs onto a uniform grid of rate ``fs`` (Hz) and
    yield the grid frames in time order (generator form of ``FrameResampler``)."""
    rs = FrameResampler(fs, max_gap_s)
    for t, f in stream:
        yield from rs.push(t, f)
    yield from rs.flush()


def uniform_grid(t_start: float, t_end: float, fs: float) -> np.ndarray:
    """Uniform grid t_start + k / fs for all k >= 0 with grid time <= t_end (the end point
    is included within a tolerance of 1e-9 samples)."""
    n = int(np.floor((t_end - t_start) * fs + 1e-9)) + 1
    return t_start + np.arange(max(n, 0)) / fs


def resample_signal(t: np.ndarray, x: np.ndarray, t_new: np.ndarray,
                    max_gap_s: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Resample the signal x(t) onto the times ``t_new`` with anti-aliasing.

    Steps: the samples are sorted by time and repeated timestamps are dropped; the signal
    is interpolated linearly onto a uniform intermediate grid at the median rate of the
    source; if the target rate is lower (and the intermediate grid has more than 30
    samples), a zero-phase fourth-order Butterworth low-pass at 0.8 x the target Nyquist
    frequency is applied; the result is interpolated linearly onto ``t_new``.

    Args:
        t: (n,) source times in seconds, not necessarily uniform or sorted.
        x: (n,) or (n, C) source samples.
        t_new: (m,) target times in seconds.
        max_gap_s: longest source interval (seconds) across which values are interpolated.

    Returns:
        (x_new, valid_new): x_new has shape (m,) or (m, C); valid_new has shape (m,).
        Target points outside the source span, or inside a source gap longer than
        ``max_gap_s``, are invalid and set to NaN.
    """
    t = np.asarray(t, np.float64)
    x = np.asarray(x, np.float64)
    t_new = np.asarray(t_new, np.float64)
    if t.size < 2:
        raise ValueError("need at least two source samples")
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, x = t[keep], x[keep]
    fs_src = 1.0 / np.median(np.diff(t))
    fs_new = 1.0 / np.median(np.diff(t_new)) if t_new.size > 1 else fs_src
    grid = uniform_grid(t[0], t[-1], fs_src)
    xg = np.interp(grid, t, x) if x.ndim == 1 else \
        np.stack([np.interp(grid, t, x[:, c]) for c in range(x.shape[1])], axis=1)
    if fs_new < fs_src and grid.size > 30:
        fc = 0.8 * fs_new / 2
        sos = butter(4, fc / (fs_src / 2), btype="low", output="sos")
        xg = sosfiltfilt(sos, xg, axis=0)
    if xg.ndim == 1:
        out = np.interp(t_new, grid, xg)
    else:
        out = np.stack([np.interp(t_new, grid, xg[:, c]) for c in range(xg.shape[1])], axis=1)
    valid = (t_new >= t[0] - 1e-9) & (t_new <= t[-1] + 1e-9)
    # length of the source interval that contains each target time
    idx = np.clip(np.searchsorted(t, t_new, side="right") - 1, 0, t.size - 2)
    gap = t[idx + 1] - t[idx]
    valid &= gap <= max_gap_s + 1e-9
    out = np.where(valid if out.ndim == 1 else valid[:, None], out, np.nan)
    return out, valid
