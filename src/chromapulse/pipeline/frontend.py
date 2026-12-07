"""Face front end over a frame stream: resampling to the 10 Hz grid -> face tracking ->
region colour traces and face crops.

``FrontEnd`` processes one resampled frame per call and returns one ``FrontEndRecord``. The
same class serves the offline pipeline, the streaming pipeline and the generation of the
training chunks of the network branch, so that training and inference receive identically
processed input. Per frame it

1. tracks the target face and obtains its 478 landmarks (``face/face_tracker.py``);
2. optionally computes a learned face-skin probability map (``face/skin_segmenter.py``);
3. extracts the mean skin colour, pixel count and occlusion score of each region of interest
   (ROI), the 72x72 face crop and the quality cues (``face/roi_extractor.py``).

Landmark loss. When the tracker returns no landmarks, the last landmarks are reused for up
to ``face.roi_hold_s`` seconds; such a record is valid and has the status ``"held"``. After
that the record is invalid (status ``"lost"``) and is excluded by the windowing code.
A resampled frame that falls into a gap of the input is invalid with the status ``"gap"``.
Regions are never derived from a detector box alone: a face proposed by the optional
full-range detector is accepted only after the landmarker has located it in a zoomed crop.

``run_frontend`` runs a whole stream and collects the records into a ``TraceSet`` with the
crops (``FrontEndOutput``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..config import Config
from ..face import mesh
from ..face.roi_extractor import TraceExtractor
from ..face.face_tracker import FaceTracker, MultiFaceTracker
from ..resample import FrameResampler, ResampledFrame
from ..types import TraceSet


@dataclass
class FrontEndRecord:
    """Front-end result for one frame of the 10 Hz grid; R is the number of regions."""

    t: float                              # grid time in seconds
    valid: bool                           # landmarks of the target face are available (tracked or held)
    status: str                           # tracker status, or "held", "lost", "gap"
    rgb: np.ndarray                       # (R, 3) mean skin colour of each region (nan if invalid)
    n_pix: np.ndarray                     # (R,) skin-pixel count of each region
    occlusion: np.ndarray                 # (R,) skin fraction of each region (1 = clean skin, 0 = covered)
    face_px: float                        # face width in pixels (nan if invalid)
    crop: np.ndarray | None               # (S, S, 3) float32 face crop (zeros if invalid), None if not requested
    facing: np.ndarray | None = None      # (R,) |cos| of the angle between region normal and camera axis
    aux: dict = field(default_factory=dict)   # quality cues of the frame, name -> scalar or (R,) array
    roi_boxes: np.ndarray | None = None   # (R, 4) x0, y0, x1, y1 of each region, source pixels


@dataclass
class FrontEndOutput:
    """Front-end result for a whole stream of N frames."""

    traces: TraceSet                      # region colour traces, validity and quality cues
    crops: np.ndarray | None              # (N, S, S, 3) float32
    status: list = field(default_factory=list)   # status string of each frame
    roi_boxes: np.ndarray | None = None   # (N, R, 4) region bounding boxes, nan where no face


def make_tracker(fc, landmarker, detector=None) -> FaceTracker:
    """Build the face tracker selected by ``fc.tracker``.

    Args:
        fc: the ``face`` section of the configuration.
        landmarker: face landmarker used by the tracker.
        detector: optional full-range face detector that proposes small faces.

    Returns:
        A ``FaceTracker`` (``"single"``: the target face only) or a ``MultiFaceTracker``
        (``"multi"``: one track per face, for C3 multiple faces).
    """
    kw = dict(zoom_face_px=fc.zoom_face_px, zoom_context=fc.zoom_context,
              zoom_threshold_px=fc.zoom_threshold_px, gate=fc.gate,
              reacquire_after_s=fc.reacquire_after_s, policy=fc.target_policy,
              landmark_ema=fc.landmark_ema, detector=detector, landmark_filter=fc.landmark_filter,
              one_euro=(fc.one_euro_min_cutoff_hz, fc.one_euro_beta))
    if fc.tracker == "single":
        return FaceTracker(landmarker, **kw)
    if fc.tracker == "multi":
        return MultiFaceTracker(landmarker, scan_every_s=fc.scan_every_s,
                                max_age_s=fc.track_max_age_s, target_box=fc.target_box or None,
                                strict_reacquire=fc.strict_reacquire, **kw)
    raise ValueError(f"face.tracker must be single or multi, not {fc.tracker!r}")


class FrontEnd:
    """Streaming face front end: one resampled frame in, one ``FrontEndRecord`` out.

    Args:
        cfg: configuration; the ``face`` section selects the tracker, the regions, the crop
            geometry and the skin detector.
        landmarker: face landmarker in image mode.
        with_crops: also produce the face crop of each frame (input of the network branch).
        detector: optional full-range face detector passed to the tracker.
    """

    def __init__(self, cfg: Config, landmarker, with_crops: bool = True, detector=None):
        fc = cfg.face
        self.cfg = cfg
        self.tracker = make_tracker(fc, landmarker, detector)
        self.extractor = TraceExtractor(fc.rois, fc.crop_size, fc.crop_scale, fc.crop_ema, fc.skin_k,
                                        skin_mode=fc.skin_detector,
                                        texture_reject_k=fc.texture_reject_k)
        self.segmenter = None
        if fc.skin_detector != "colour":
            from ..face.skin_segmenter import FaceSkinSegmenter
            self.segmenter = FaceSkinSegmenter(fc.segmenter_model, fc.segment_every)
        self.with_crops = with_crops
        # landmarks and time of the last frame in which the tracker returned landmarks
        self._last_pts = None
        self._last_t = None
        # Diagnostic state of the last processed frame (time, tracker result, landmarks
        # used, status, skin probability, crop box). The pipeline itself does not use it.
        self.last_view: dict = {}
        R = len(fc.rois)
        # region values (rgb, n_pix, occlusion) of a frame without a face
        self._empty = (np.full((R, 3), np.nan), np.zeros(R), np.zeros(R))

    def process(self, rf: ResampledFrame) -> FrontEndRecord:
        """Process one frame of the uniform grid and return its record."""
        S = self.cfg.face.crop_size
        self.last_view = {"t": rf.t}
        if not rf.valid:
            return self._invalid(rf.t, "gap", S)
        # the tracker and the segmenter take 8-bit frames; the colour traces and the crop are
        # extracted from the float frame of the resampler
        frame_u8 = np.clip(np.round(rf.frame), 0, 255).astype(np.uint8)
        tr = self.tracker.update(rf.t, frame_u8)
        self.last_view["track"] = tr
        status = tr.status
        pts = tr.pts
        if pts is None:
            # no landmarks: reuse the last ones for up to roi_hold_s, then report the loss
            if self._last_pts is not None and rf.t - self._last_t <= self.cfg.face.roi_hold_s:
                pts, status = self._last_pts, "held"
            else:
                return self._invalid(rf.t, "lost", S)
        else:
            self._last_pts, self._last_t = pts, rf.t
        if status == "reacquired":                 # the new target may be a different person
            self.extractor.reset_subject()
        prob = self.segmenter.prob(frame_u8, pts) if self.segmenter is not None else None
        ft = self.extractor.process(rf.frame, pts, with_crop=self.with_crops, skin_prob=prob,
                                    t=rf.t, blendshapes=tr.blendshapes if tr.pts is not None else None)
        self.last_view.update(pts=pts, status=status, skin_prob=prob, crop_box=ft.crop_box)
        aux = dict(ft.aux)
        # number of faces in view: the track count of the multi-face tracker, otherwise the
        # number of candidates found in this frame
        aux["n_faces"] = float(tr.n_tracks) if tr.n_tracks else float(tr.n_candidates)
        return FrontEndRecord(rf.t, True, status, ft.rgb, ft.n_pix, ft.occlusion, ft.face_px, ft.crop,
                              ft.facing, aux, region_boxes(pts, self.cfg.face.rois))

    def close(self) -> None:
        """Release the skin segmenter, if one is open. The landmarker and the detector
        belong to the caller."""
        if self.segmenter is not None:
            self.segmenter.close()

    def _invalid(self, t: float, status: str, S: int) -> FrontEndRecord:
        """Record of a frame without a usable face: nan colours, zero counts, zero crop."""
        rgb, n, occ = self._empty
        crop = np.zeros((S, S, 3), np.float32) if self.with_crops else None
        return FrontEndRecord(t, False, status, rgb.copy(), n.copy(), occ.copy(), float("nan"), crop,
                              np.full(len(n), np.nan))


def region_boxes(pts: np.ndarray, roi_names) -> np.ndarray:
    """Axis-aligned bounding box of the landmark polygon of each region.

    Args:
        pts: (478, 2 or 3) landmarks in frame pixels.
        roi_names: region names, keys of ``mesh.ROI_POLYGONS``.

    Returns:
        (R, 4) array with x0, y0, x1, y1 in pixels.
    """
    out = np.empty((len(roi_names), 4))
    for i, name in enumerate(roi_names):
        xy = pts[mesh.ROI_POLYGONS[name], :2]
        out[i, :2], out[i, 2:] = xy.min(axis=0), xy.max(axis=0)
    return out


def run_frontend(source: Iterable[tuple[float, np.ndarray]], cfg: Config, landmarker,
                 with_crops: bool = True, detector=None) -> FrontEndOutput:
    """Run the front end over a whole stream.

    Args:
        source: iterable of (time in seconds, RGB frame) in time order.
        cfg: configuration; ``sampling.target_fps`` and ``sampling.max_gap_s`` set the grid
            of the resampler.
        landmarker: face landmarker in image mode.
        with_crops: also collect the face crops.
        detector: optional full-range face detector.

    Returns:
        ``FrontEndOutput`` with one entry per frame of the uniform grid.

    Raises:
        ValueError: the stream yields no frame of the grid.
    """
    fe = FrontEnd(cfg, landmarker, with_crops, detector)
    rs = FrameResampler(cfg.sampling.target_fps, cfg.sampling.max_gap_s)
    recs: list[FrontEndRecord] = []
    for t, f in source:
        for rf in rs.push(t, f):
            recs.append(fe.process(rf))
    for rf in rs.flush():
        recs.append(fe.process(rf))
    fe.close()
    return records_to_output(recs, cfg.face.rois, with_crops)


def records_to_output(recs: list[FrontEndRecord], roi_names, with_crops: bool) -> FrontEndOutput:
    """Stack per-frame records into arrays.

    Args:
        recs: records in time order (at least one).
        roi_names: region names, in the order of the region axis of the records.
        with_crops: stack the crops; otherwise ``crops`` of the result is ``None``.

    Returns:
        ``FrontEndOutput``. A quality cue that a record lacks (an invalid frame) is nan in
        that frame, as are the region boxes and the facing values.
    """
    if not recs:
        raise ValueError("no frames")
    t = np.array([r.t for r in recs])
    R = len(roi_names)
    keys = sorted({k for r in recs for k in r.aux})
    aux = {}
    for k in keys:
        # a cue is per region if any record holds a 1-D value for it; missing values are nan
        per_roi = any(np.ndim(r.aux.get(k, np.nan)) == 1 for r in recs)
        blank = np.full(R, np.nan) if per_roi else np.nan
        aux[k] = np.array([r.aux.get(k, blank) for r in recs], np.float64)
    traces = TraceSet(t, np.stack([r.rgb for r in recs]), np.stack([r.n_pix for r in recs]),
                      np.stack([r.occlusion for r in recs]), np.array([r.face_px for r in recs]),
                      tuple(roi_names), np.array([r.valid for r in recs]),
                      meta={"status": [r.status for r in recs]},
                      facing=np.stack([r.facing if r.facing is not None else np.full(len(roi_names), np.nan)
                                       for r in recs]),
                      aux=aux)
    crops = np.stack([r.crop for r in recs]) if with_crops else None
    boxes = np.stack([r.roi_boxes if r.roi_boxes is not None else np.full((R, 4), np.nan) for r in recs])
    return FrontEndOutput(traces, crops, [r.status for r in recs], boxes)
