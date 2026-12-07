"""Whole-recording pipeline: front end -> chrominance branch and network branch -> fusion ->
heart-rate (HR) tracking -> confidence gate.

``run_pipeline`` processes a frame source from start to end; ``run_backend`` performs every
step after the front end, so that a stored front-end output can be evaluated again with
other settings. The stages are:

1. the face front end (``pipeline/frontend.py``): region colour traces and face crops on
   the 10 Hz grid;
2. the chrominance branch (``chrominance.py``): one power spectrum and one SNR per window;
3. the network branch (``network/inference.py``), if a network is given: blood volume pulse
   (BVP) from the crops, then one spectrum and one SNR per window on the same window
   centres;
4. fusion (``fusion.py``) of the spectra of the two branches per window;
5. the HR track over the fused spectra (``hr_tracker.py``): the Viterbi decoder or the Kalman
   tracker, as selected by ``tracker.mode``. With the Viterbi decoder,
   ``tracker.viterbi_lag_windows`` = 0 decodes the whole recording at once and a value k > 0
   gives a fixed-lag decoder with a delay of k windows;
6. the confidence gate (``confidence_gate.py``), if enabled.

Windows are ``window.win_s`` seconds long (10 s) and ``window.hop_s`` apart (1 s). The
pipeline is used by ``chromapulse-run`` and by the evaluation tools.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..config import Config
from ..confidence_gate import gate_all
from ..fusion import FusedWindow, fuse_all, fused_bvp
from ..chrominance import ChrominanceResult, run_chrominance
from ..signals.windows import window_centers, window_mask
from ..hr_tracker import track
from ..types import HREstimate, Signal
from .frontend import FrontEndOutput, run_frontend


@dataclass
class PipelineResult:
    """Everything the pipeline computes for one recording; W is the number of windows."""

    fe: FrontEndOutput                   # front-end output (traces, crops, status)
    centers: np.ndarray                  # (W,) window centres in seconds
    chrominance: ChrominanceResult       # chrominance branch: window spectra and BVP
    bvp_b: Signal | None                 # BVP of the network branch; None without a network
    spectra_b: list | None               # window spectra of the network branch; None without a network
    fused: list[FusedWindow]             # fused spectrum, weights and SNR of each window
    hr: list[HREstimate]                 # HR estimate of each window after tracking and gating
    bvp: Signal                          # fused BVP on the 10 Hz grid
    timing: dict = field(default_factory=dict)   # processing time of each stage in seconds

    def hr_array(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The HR track as arrays: window centres (s), HR (bpm) and confidence, each (W,)."""
        return (np.array([h.t for h in self.hr]), np.array([h.bpm for h in self.hr]),
                np.array([h.conf for h in self.hr]))


def window_face_px(fe: FrontEndOutput, centers: np.ndarray, win_s: float) -> np.ndarray:
    """Median face width in pixels over the valid frames of each window.

    Args:
        fe: front-end output.
        centers: (W,) window centres in seconds.
        win_s: window length in seconds.

    Returns:
        (W,) face widths; nan for a window without a valid frame.
    """
    tr = fe.traces
    out = np.full(len(centers), np.nan)
    for i, c in enumerate(centers):
        m = window_mask(tr.t, c, win_s) & tr.valid
        if m.any():
            out[i] = np.nanmedian(tr.face_px[m])
    return out


def run_backend(fe: FrontEndOutput, cfg: Config, network_runner=None,
                centers: np.ndarray | None = None) -> PipelineResult:
    """Run both branches, the fusion, the HR tracking and the gate on a front-end output.

    Args:
        fe: front-end output of one recording.
        cfg: configuration.
        network_runner: ``network.inference.NetworkRunner``, or ``None`` to run the
            chrominance branch alone. The network branch also requires ``fe.crops``.
        centers: window centres in seconds; by default all complete windows of the
            recording.

    Returns:
        ``PipelineResult``; ``timing`` holds ``chrominance_s``, ``network_s`` (if the
        network branch ran) and ``fusion_tracking_s``.
    """
    tr = fe.traces
    win = cfg.window.win_s
    if centers is None:
        fs = cfg.sampling.target_fps
        centers = window_centers(tr.t[0], tr.t[-1] + 1 / fs, win, cfg.window.hop_s)
    timing = {}
    t0 = time.perf_counter()
    pa = run_chrominance(tr, cfg, centers=centers)
    timing["chrominance_s"] = time.perf_counter() - t0
    # per-branch window spectra and BVP signals; "A" is the chrominance branch and "B" the
    # network branch
    spectra = {"A": pa.windows}
    bvps = {"A": pa.bvp}
    bvp_b, spec_b = None, None
    if network_runner is not None and fe.crops is not None:
        from ..network.inference import network_bvp, window_spectra
        t0 = time.perf_counter()
        bvp_b = network_bvp(fe.crops, tr, network_runner, cfg)
        spec_b = window_spectra(bvp_b, cfg, centers)
        timing["network_s"] = time.perf_counter() - t0
        spectra["B"] = spec_b
        bvps["B"] = bvp_b
    t0 = time.perf_counter()
    # the face width of each window lets the fusion penalise the network branch on small faces
    fused = fuse_all(spectra, cfg, window_face_px(fe, centers, win))
    hr = gate_all(track(fused, cfg), fused, cfg)
    timing["fusion_tracking_s"] = time.perf_counter() - t0
    return PipelineResult(fe, centers, pa, bvp_b, spec_b, fused, hr, fused_bvp(bvps, fused, win), timing)


def run_pipeline(source: Iterable[tuple[float, np.ndarray]], cfg: Config, landmarker,
                 detector=None, network_runner=None) -> PipelineResult:
    """Process a whole recording.

    Args:
        source: iterable of (time in seconds, RGB frame) in time order.
        cfg: configuration.
        landmarker: face landmarker of the front end.
        detector: optional full-range face detector of the front end.
        network_runner: ``network.inference.NetworkRunner``; without it only the
            chrominance branch runs and no face crops are extracted.

    Returns:
        ``PipelineResult``; ``timing`` additionally holds ``frontend_s`` and the number of
        frames of the analysis grid, ``frames_10hz``.
    """
    t0 = time.perf_counter()
    fe = run_frontend(source, cfg, landmarker, with_crops=network_runner is not None, detector=detector)
    fe_s = time.perf_counter() - t0
    res = run_backend(fe, cfg, network_runner)
    res.timing["frontend_s"] = fe_s
    res.timing["frames_10hz"] = len(fe.traces)
    return res
