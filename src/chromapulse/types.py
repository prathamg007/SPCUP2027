"""Core data containers exchanged between the modules of the system.

``Signal`` is a sampled signal with its own time axis, ``TraceSet`` holds the per-region
colour traces and quality cues produced by the face front end, and ``HREstimate`` is one
heart-rate (HR) output value.

Every container carries its own timestamps (seconds, float64, strictly increasing) and a
validity mask. Invalid samples (face lost, gap in the input) stay in place so that all
arrays remain aligned in time; the windowing code excludes them. Shapes and timestamps are
checked at construction, so that a malformed array is reported where it is created and not
later inside a filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _check_time(t: np.ndarray, name: str = "t") -> np.ndarray:
    """Return ``t`` as a float64 array after checking that it is one-dimensional, finite
    and strictly increasing; raises ``ValueError`` otherwise."""
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"{name} contains non-finite values")
    if t.size > 1 and np.any(np.diff(t) <= 0):
        bad = int(np.argmax(np.diff(t) <= 0))
        raise ValueError(f"{name} must be strictly increasing (first violation at index {bad})")
    return t


def nominal_fs(t: np.ndarray) -> float:
    """Sampling rate in Hz as the reciprocal of the median sample interval, which is
    robust to a few dropped samples."""
    t = np.asarray(t, dtype=np.float64)
    if t.size < 2:
        raise ValueError("need at least two timestamps to estimate a sampling rate")
    return float(1.0 / np.median(np.diff(t)))


@dataclass
class Signal:
    """A sampled signal: ``x[i]`` observed at time ``t[i]``.

    t      (N,) timestamps in seconds, strictly increasing
    x      (N,) or (N, C) sample values
    valid  (N,) True where the sample carries real data; all True when not given. Invalid
           samples (face lost, gap) are kept in place so that time stays aligned, and are
           excluded by the windowing code.
    """

    t: np.ndarray
    x: np.ndarray
    valid: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.t = _check_time(self.t)
        self.x = np.asarray(self.x, dtype=np.float64)
        if self.x.shape[0] != self.t.shape[0]:
            raise ValueError(f"x has {self.x.shape[0]} samples but t has {self.t.shape[0]}")
        if self.valid is None:
            self.valid = np.ones(self.t.shape[0], dtype=bool)
        else:
            self.valid = np.asarray(self.valid, dtype=bool)
            if self.valid.shape != self.t.shape:
                raise ValueError("valid must have the same shape as t")

    @property
    def fs(self) -> float:
        """Nominal sampling rate in Hz (reciprocal of the median sample interval)."""
        return nominal_fs(self.t)

    @property
    def duration(self) -> float:
        """Time between the first and the last sample in seconds (0 for an empty signal)."""
        return float(self.t[-1] - self.t[0]) if self.t.size else 0.0

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def slice_time(self, t0: float, t1: float) -> "Signal":
        """Return the samples with t0 <= t < t1 as a new ``Signal``."""
        m = (self.t >= t0) & (self.t < t1)
        return Signal(self.t[m], self.x[m], self.valid[m])


@dataclass
class TraceSet:
    """Per-region colour traces from the face front end (N frames, R regions).

    t         (N,) timestamps in seconds
    rgb       (N, R, 3) mean R, G, B over the skin pixels of each region, on the 0-255 scale
              of the frames, with the DC level kept
    n_pix     (N, R) effective number of skin pixels in each mean (sum of the pixel weights)
    occlusion (N, R) skin fraction of the region in [0, 1] (1 = clean skin, 0 = covered)
    face_px   (N,) face width in pixels in the analysed frame
    roi_names names of the R regions, in the order of the region axis
    valid     (N,) True where a face was tracked in the frame; all True when not given
    meta      free-form metadata of the recording
    facing    (N, R) optional: |cos| of the angle between the surface normal of each region
              and the camera axis (1 = facing the camera); NaN where not recorded
    aux       optional quality cues (face/quality.py), name -> (N,) or (N, R) array: luma,
              noise, yaw, pitch, roll, the four expression activations and n_faces per
              frame; motion and expr per region. A cue that was not recorded is absent;
              the chrominance branch then skips the option that needs it.

    The arrays are converted to float64 (``valid`` to bool) and reshaped to the shapes
    above at construction; an ``aux`` array of any other shape raises ``ValueError``.
    """

    t: np.ndarray
    rgb: np.ndarray
    n_pix: np.ndarray
    occlusion: np.ndarray
    face_px: np.ndarray
    roi_names: tuple[str, ...]
    valid: np.ndarray | None = None
    meta: dict = field(default_factory=dict)
    facing: np.ndarray | None = None
    aux: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t = _check_time(self.t)
        n = self.t.shape[0]
        r = len(self.roi_names)
        if self.facing is None:
            self.facing = np.full((n, r), np.nan)
        self.facing = np.asarray(self.facing, dtype=np.float64).reshape(n, r)
        self.rgb = np.asarray(self.rgb, dtype=np.float64).reshape(n, r, 3)
        self.n_pix = np.asarray(self.n_pix, dtype=np.float64).reshape(n, r)
        self.occlusion = np.asarray(self.occlusion, dtype=np.float64).reshape(n, r)
        self.face_px = np.asarray(self.face_px, dtype=np.float64).reshape(n)
        if self.valid is None:
            self.valid = np.ones(n, dtype=bool)
        self.valid = np.asarray(self.valid, dtype=bool).reshape(n)
        # every cue is per frame (N,) or per region (N, R)
        aux = {}
        for k, v in (self.aux or {}).items():
            v = np.asarray(v, dtype=np.float64)
            if v.shape[0] != n or v.ndim > 2 or (v.ndim == 2 and v.shape[1] != r):
                raise ValueError(f"aux[{k!r}] has shape {v.shape}; expected ({n},) or ({n}, {r})")
            aux[k] = v
        self.aux = aux

    def aux_roi(self, name: str) -> np.ndarray | None:
        """Per-region cue ``name`` as an (N, R) array, or None if it was not recorded."""
        v = self.aux.get(name)
        return v if v is not None and v.ndim == 2 else None

    def aux_frame(self, name: str) -> np.ndarray | None:
        """Per-frame cue ``name`` as an (N,) array, or None if it was not recorded."""
        v = self.aux.get(name)
        return v if v is not None and v.ndim == 1 else None

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def roi(self, name: str) -> Signal:
        """Colour trace of one region as a ``Signal`` with x of shape (N, 3); a sample is
        valid where a face was tracked and the region has at least one skin pixel."""
        i = self.roi_names.index(name)
        v = self.valid & (self.n_pix[:, i] > 0)
        return Signal(self.t, self.rgb[:, i, :], v)


@dataclass(frozen=True)
class HREstimate:
    """One heart-rate output value.

    t         window centre in seconds
    bpm       heart rate in beats per minute; NaN when no value is given
    conf      confidence of the tracker in [0, 1]
    sqi_db    SNR of the window's spectrum in dB
    source    names of the branches that contributed to the window, joined by "+"
    score     score of the confidence gate (confidence_gate.py); NaN when the gate is off
              or did not score the window
    abstained True when the confidence gate flagged the window as low confidence
    """

    t: float
    bpm: float
    conf: float
    sqi_db: float = float("nan")
    source: str = ""
    score: float = float("nan")
    abstained: bool = False
