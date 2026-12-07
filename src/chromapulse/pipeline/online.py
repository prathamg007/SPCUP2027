"""Streaming pipeline: frames in, one heart-rate (HR) estimate per second out.

    frame -> FrameResampler (10 Hz) -> FrontEnd -> ring buffer of records (traces, crops)
                                                     |  every hop_s of stream time
                                                     v
                chrominance branch on the last window --+
                network branch on the last chunk -------+-> fusion -> Kalman tracker -> gate

Once the buffer holds a full window (``window.win_s``, 10 s), an estimate is emitted every
``window.hop_s`` (1 s) of stream time. Each estimate is computed from the most recent window
with the functions of the offline pipeline: ``run_chrominance`` on the buffered traces,
``run_bvp`` on the last ``network.chunk_frames`` crops as a single chunk, ``window_spectra``
and ``fuse_window``.

HR tracking is causal. The streaming pipeline always uses the Kalman tracker
(``hr_tracker.HRTracker``), which updates window by window, whatever ``tracker.mode`` is.
The Viterbi decoder, including its fixed-lag form (``tracker.viterbi_lag_windows`` > 0), is
available in the offline pipeline. The confidence gate is causal as well and is applied as
in the offline pipeline.

Timing of an estimate. An estimate emitted at stream time t (the time of the newest frame)
describes the window that ends with that frame; its ``hr.t`` is the window centre,
win_s / 2 before the end of the window. The reported HR therefore refers to an instant
about 5 s before the newest frame, independently of the processing time. ``emit_t`` (stream
time at emission) and ``latency_ms`` (wall-clock time spent on the estimate) are reported
separately.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..confidence_gate import ConfidenceGate, network_hr
from ..fusion import fuse_window
from ..chrominance import run_chrominance
from ..resample import FrameResampler
from ..hr_tracker import HRTracker
from ..types import HREstimate
from .frontend import FrontEnd, FrontEndRecord, records_to_output


@dataclass
class OnlineEstimate:
    """One output of the streaming pipeline."""

    hr: HREstimate                # HR estimate; ``hr.t`` is the centre of the analysed window
    emit_t: float                 # stream time (s) of the newest grid frame when the estimate is emitted
    latency_ms: float             # wall-clock time spent on computing this estimate
    weights: dict = field(default_factory=dict)       # fusion weight of each branch
    hr_branches: dict = field(default_factory=dict)   # HR (bpm) of each branch alone


class OnlinePipeline:
    """Streaming HR estimation from a sequence of time-stamped frames.

    Frames are passed to ``push`` in time order; every call returns the estimates that
    became due. ``flush`` processes the frames still held by the resampler at the end of the
    stream.

    Args:
        cfg: configuration.
        landmarker: face landmarker of the front end.
        detector: optional full-range face detector of the front end.
        network_runner: ``network.inference.NetworkRunner``; without it only the chrominance
            branch runs and no face crops are extracted.
    """

    def __init__(self, cfg: Config, landmarker, detector=None, network_runner=None):
        self.cfg = cfg
        self.fe = FrontEnd(cfg, landmarker, with_crops=network_runner is not None, detector=detector)
        self.rs = FrameResampler(cfg.sampling.target_fps, cfg.sampling.max_gap_s)
        fs = cfg.sampling.target_fps
        self.win_n = int(round(cfg.window.win_s * fs))
        # The buffer holds one window (or one network chunk, if longer) plus 2 s of earlier
        # samples, so that the start-up transients of the pulse extraction and of the
        # band-pass filter fall before the analysed window.
        keep = max(self.win_n, cfg.network.chunk_frames) + int(2 * fs)
        self.buf: deque[FrontEndRecord] = deque(maxlen=keep)
        self.runner = network_runner
        self.tracker = HRTracker(cfg.tracker, cfg.band.f_lo, cfg.band.f_hi)
        self.gate = ConfidenceGate(cfg.abstain)
        self.next_emit: float | None = None    # stream time at which the next estimate is due
        self.frame_ms: deque[float] = deque(maxlen=300)   # front-end time of the last 300 grid frames
        self._a_state: dict = {}            # chrominance branch: region-weight smoothing between windows

    def push(self, t: float, frame: np.ndarray) -> list[OnlineEstimate]:
        """Add one input frame.

        Args:
            t: capture time in seconds.
            frame: RGB frame.

        Returns:
            The estimates that became due with this frame (usually none or one).
        """
        out = []
        for rf in self.rs.push(t, frame):
            out += self._on_sample(rf)
        return out

    def flush(self) -> list[OnlineEstimate]:
        """Process the frames that the resampler still holds; call once at the end of the stream."""
        out = []
        for rf in self.rs.flush():
            out += self._on_sample(rf)
        return out

    def _on_sample(self, rf) -> list[OnlineEstimate]:
        """Run the front end on one frame of the 10 Hz grid and emit an estimate if one is due."""
        w0 = time.perf_counter()
        self.buf.append(self.fe.process(rf))
        self.frame_ms.append(1000 * (time.perf_counter() - w0))
        if self.next_emit is None:
            # the first estimate is due with the sample that completes the first window
            self.next_emit = rf.t + self.cfg.window.win_s - 1 / self.cfg.sampling.target_fps
        if rf.t + 1e-9 < self.next_emit or len(self.buf) < self.win_n:
            return []
        self.next_emit += self.cfg.window.hop_s
        return [self._estimate(rf.t)]

    def _estimate(self, t_now: float) -> OnlineEstimate:
        """HR estimate for the window that ends with the sample at ``t_now``."""
        w0 = time.perf_counter()
        cfg = self.cfg
        recs = list(self.buf)
        fs = cfg.sampling.target_fps
        # centre of the window formed by the last win_n samples
        center = t_now + 1 / fs - cfg.window.win_s / 2
        tr = records_to_output(recs, cfg.face.rois, False).traces
        # per-branch spectrum of this window; "A" is the chrominance branch and "B" the network branch
        spectra = {"A": run_chrominance(tr, cfg, centers=np.array([center]), state=self._a_state).windows[0]}
        if self.runner is not None:
            from ..network.inference import no_blur_frames, run_bvp, window_spectra
            n = cfg.network.chunk_frames
            crops = np.stack([r.crop for r in recs[-n:]])
            # the last n frames are run as one chunk (hop = chunk length: no overlap-add)
            bvp = run_bvp(crops, tr.valid[-n:], tr.t[-n:], self.runner, n, n,
                          cfg.network.min_valid_frac, cfg.network.flip_tta, cfg.network.crop_blur_sigma,
                          no_blur_frames(tr, cfg, n), cfg.chrominance.mask_frac)
            spectra["B"] = window_spectra(bvp, cfg, np.array([center]))[0]
        # median face width over the valid frames of the window, for the fusion
        m = tr.t >= center - cfg.window.win_s / 2
        fpx = float(np.nanmedian(tr.face_px[m & tr.valid])) if np.any(m & tr.valid) else float("nan")
        fw = fuse_window(spectra, cfg, fpx)
        if fw.valid:
            est = self.tracker.step(center, fw.f, fw.P, fw.snr_db, "+".join(sorted(fw.weights)))
        else:
            # no usable spectrum: the tracker only predicts
            est = self.tracker.step(center, None, None, float("-inf"))
        est = self.gate.step(est, network_hr(fw))
        return OnlineEstimate(est, t_now, 1000 * (time.perf_counter() - w0), fw.weights, fw.hr_branches)

    def stats(self) -> dict:
        """Median and 95th percentile of the front-end time per grid frame (ms), over the
        last 300 frames."""
        f = np.array(self.frame_ms) if self.frame_ms else np.zeros(1)
        return {"frontend_ms_median": float(np.median(f)), "frontend_ms_p95": float(np.percentile(f, 95))}
