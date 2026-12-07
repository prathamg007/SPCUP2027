"""Tracking of the target face, with zoomed landmarking for small faces.

The heart rate is measured on one person, the target. The trackers of this module follow the
target through the video, return its 478 landmarks for every frame, and prevent other faces
in the scene from being taken for it (constraint C3, multiple faces).

**Zoomed landmarking.** Applied to a full 320 x 240 frame, the MediaPipe face landmarker
does not find faces narrower than about 26-32 px, because it reduces the whole image to the
small input of its detector. Applied to a crop around the face that is enlarged until the
face is about 160 px wide, it returns accurate landmarks for faces as small as 16 px. A frame
is therefore processed as follows.

1. While a target is tracked, the frame is landmarked on a zoomed crop centred on the face
   position predicted by a Kalman filter. The landmarker runs in IMAGE mode, because the
   crop geometry changes with every frame, which the internal tracker of the VIDEO mode does
   not allow for.
2. If the zoomed crop contains no face, or there is no target yet, the full frame is
   searched: first with the landmarker and, if it finds nothing and a detector is given,
   with the BlazeFace full-range detector, whose proposals are verified by zoomed
   landmarking. If the search finds nothing and the face was small, a zoomed crop of twice
   the side around the predicted position is tried.
3. Among the candidates, the target is the one closest to the prediction inside a gate
   proportional to the face size. A candidate outside the gate is never accepted while the
   target is lost only briefly. After ``reacquire_after_s`` seconds without the target a new
   target is selected, with preference for faces similar in size to the lost one.

**Trackers.** ``FaceTracker`` follows a single target and accepts any face inside the gate.
``MultiFaceTracker`` maintains a track for every face in the scene, with a Kalman box
prediction per track, a Hungarian assignment of detections to tracks and an appearance
signature per face, so that a bystander who passes in front of the target is assigned to a
separate track. The configuration value ``face.tracker`` selects "single" or "multi".

**Landmark smoothing.** The landmarks of the target are smoothed lightly with an exponential
moving average (EMA), which reduces the jitter of the region boundaries on small faces. The
smoothing restarts whenever the face moves by more than a fraction of its width between two
frames. With ``landmark_filter="one_euro"`` the One-Euro filter (CHI 2012) is used instead:
strong smoothing while the head is still, little lag when it moves. Its speed is measured in
face widths per second, so that the same settings apply to faces of 20 px and of 200 px.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .landmarker import FaceObservation
from .mesh import face_width_px


@dataclass
class TrackResult:
    """Result of one tracker update: the target face in one frame.

    ``source`` names the search that supplied the candidates: "zoom" (crop at the predicted
    position), "full" (landmarker on the full frame), "detector" (detector proposals verified
    by zoomed landmarking), "wide_zoom" (crop of twice the side); the multi-face tracker
    joins several with "+". It is empty if no search was made.
    """

    t: float                        # timestamp of the frame in seconds
    pts: np.ndarray | None          # (478, 3) landmarks in frame pixels, smoothed; None if lost
    status: str                     # "tracked" | "reacquired" | "acquired" | "lost"
    face_px: float = float("nan")   # face width in pixels
    n_candidates: int = 0           # number of faces found in this frame
    source: str = ""                # search that supplied the candidates (see above)
    n_tracks: int = 0               # faces seen in the last scan period (multi-face tracker only)
    target_id: int = -1             # id of the target track (multi-face tracker only)
    blendshapes: dict | None = None # expression scores of the target, if the landmarker has them


class BoxKalman:
    """Constant-velocity Kalman filter of a face box.

    The state is (cx, cy, w, vx, vy, vw): the centre and the width of the face in pixels and
    their rates of change per second. The measurement is (cx, cy, w). All noise levels are
    proportional to the face width, so that the filter behaves alike for small and large
    faces: the measurement noise has a standard deviation of 0.03 w, and the process noise
    grows with the elapsed time.

    Args:
        cx, cy, w: initial centre and width in pixels.
        t: time of the initial measurement in seconds.
    """

    def __init__(self, cx: float, cy: float, w: float, t: float):
        self.x = np.array([cx, cy, w, 0.0, 0.0, 0.0])
        # initial uncertainty: position and width known to 0.1 w, velocities unknown
        self.P = np.diag([w * 0.1, w * 0.1, w * 0.1, w, w, w * 0.2]) ** 2
        self.t = t

    def predict(self, t: float) -> np.ndarray:
        """Advance the state to time ``t`` (seconds) and return the predicted (cx, cy, w)."""
        dt = max(0.0, t - self.t)
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        # process noise: variances proportional to the elapsed time, standard deviations
        # proportional to the face width (at least 4 px)
        w = max(self.x[2], 4.0)
        q =np.array([0.05 * w, 0.05 * w, 0.02 * w, 0.5 * w, 0.5 * w, 0.1 * w]) ** 2 * max(dt, 1e-3)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag(q)
        self.t = t
        return self.x[:3].copy()

    def update(self, z: np.ndarray) -> None:
        """Correct the state with a measurement ``z`` = (cx, cy, w) in pixels."""
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        w = max(self.x[2], 4.0)
        R = np.diag([0.03 * w, 0.03 * w, 0.03 * w]) ** 2
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P


def _obs_state(f: FaceObservation) -> np.ndarray:
    """Measurement (cx, cy, w) of an observed face: the centre of its landmark bounding box
    and its face width (``mesh.face_width_px``), in pixels."""
    cx, cy = f.center
    return np.array([cx, cy, face_width_px(f.pts)])


class FaceTracker:
    """Track a single target face through a video.

    The first target is chosen by ``policy``. In later frames the target is the candidate
    closest to the Kalman prediction inside the gate; any face inside the gate is accepted.
    ``update`` is called once per frame, in order of time.

    Args:
        landmarker: ``FaceLandmarker`` in IMAGE mode.
        zoom_face_px: width in pixels to which a small face is enlarged for landmarking.
        zoom_context: side of the zoomed crop as a multiple of the face width.
        zoom_threshold_px: faces narrower than this are enlarged, never reduced; wider faces
            are never enlarged.
        gate: association gate, the largest accepted distance between a candidate and the
            prediction as a fraction of the predicted face width. The width of a candidate
            must also lie between 0.6 and 1.6 times the predicted width.
        reacquire_after_s: time without the target after which a new target is selected.
        policy: choice of the target among several faces: "largest", or "largest_central"
            (size discounted by the distance from the image centre).
        landmark_ema: weight of the newest landmarks in the EMA smoothing (1 = no smoothing).
        max_zoom_side: largest side of the zoomed crop in pixels after enlargement.
        detector: optional ``FaceBoxDetector`` that proposes small faces when the landmarker
            finds none on the full frame.
        landmark_filter: "ema" or "one_euro".
        one_euro: (minimum cutoff in Hz, beta) of the One-Euro filter.

    Raises:
        ValueError: unknown ``landmark_filter``.
    """

    def __init__(self, landmarker, zoom_face_px: float = 160.0, zoom_context: float = 2.5,
                 zoom_threshold_px: float = 120.0, gate: float = 0.6, reacquire_after_s: float = 2.0,
                 policy: str = "largest_central", landmark_ema: float = 0.5,
                 max_zoom_side: int = 512, detector=None, landmark_filter: str = "ema",
                 one_euro: tuple[float, float] = (0.5, 0.05)):
        if landmark_filter not in ("ema", "one_euro"):
            raise ValueError(f"landmark_filter must be ema or one_euro, not {landmark_filter!r}")
        self.landmark_filter = landmark_filter
        self.one_euro = one_euro
        self._t_prev: float | None = None
        self._dx: float = 0.0
        self.lm = landmarker
        self.detector = detector
        self.zoom_face_px = zoom_face_px
        self.zoom_context = zoom_context
        self.zoom_threshold_px = zoom_threshold_px
        self.gate = gate
        self.reacquire_after_s = reacquire_after_s
        self.policy = policy
        self.alpha = landmark_ema
        self.max_zoom_side = max_zoom_side
        self.kf: BoxKalman | None = None           # box filter of the target (None: no target)
        self.last_seen: float | None = None        # time at which the target was last found
        self.last_width: float | None = None       # face width of the target when last found
        self._smooth: np.ndarray | None = None     # smoothed landmarks of the previous frame

    # ------------------------------------------------------------------ detection helpers
    def _detect_crop(self, rgb: np.ndarray, cx: float, cy: float, face_w: float,
                     context: float) -> list[FaceObservation]:
        """Landmark a square crop of side ``context`` x ``face_w`` centred at (cx, cy).

        The crop is enlarged for a small face and reduced for a large one before it is passed
        to the landmarker (see the class arguments). The observations are returned in pixel
        coordinates of the full frame.
        """
        h, w = rgb.shape[:2]
        side = max(16.0, context * face_w)
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
        # where the crop extends beyond the frame, the border pixels are replicated
        px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
        crop = rgb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if crop.size == 0:
            return []
        if px0 or py0 or px1 or py1:
            crop = cv2.copyMakeBorder(crop, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
        # Scale that brings the face to zoom_face_px, limited by the largest crop side. A face
        # below the zoom threshold is only ever enlarged, a face above it only ever reduced.
        scale =min(self.zoom_face_px / max(face_w, 1.0), self.max_zoom_side / crop.shape[1])
        scale = max(scale, 1.0) if face_w < self.zoom_threshold_px else min(scale, 1.0)
        if abs(scale - 1.0) > 1e-3:
            interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            crop = cv2.resize(crop, (max(1, int(round(crop.shape[1] * scale))),
                                     max(1, int(round(crop.shape[0] * scale)))), interpolation=interp)
        faces = self.lm.detect(np.ascontiguousarray(crop))
        out = []
        for f in faces:
            # crop coordinates -> frame coordinates; the depth has the scale of x
            p = f.pts.copy()
            p[:, :2] = p[:, :2] / scale + [x0, y0]
            p[:, 2] = p[:, 2] / scale
            out.append(FaceObservation(p, (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()),
                                       f.blendshapes))
        return out

    def _search(self, rgb: np.ndarray) -> tuple[list[FaceObservation], str]:
        """Search the whole frame for faces.

        The landmarker is applied to the full frame. If it finds no face and a detector is
        available, each detector proposal is verified by zoomed landmarking; a false positive
        of the detector is discarded because the landmarker finds no face in its crop.

        Returns:
            (faces, source) with source "full" or "detector".
        """
        cands = self.lm.detect(rgb)
        if cands or self.detector is None:
            return cands, "full"
        out = []
        for x0, y0, x1, y1, _ in self.detector.detect(rgb):
            w = max(x1 - x0, 4.0)
            found = self._detect_crop(rgb, (x0 + x1) / 2, (y0 + y1) / 2, w, self.zoom_context)
            for f in found:
                # keep a face only if its centre is not within 0.3 widths of a face already
                # kept (overlapping proposals find the same face)
                c = f.center
                if all(np.hypot(c[0] - g.center[0], c[1] - g.center[1]) > 0.3 * g.width for g in out):
                    out.append(f)
        return out, "detector"

    def _choose_initial(self, faces: list[FaceObservation], shape) -> FaceObservation:
        """Choose the target among ``faces`` by ``policy``; ``shape`` is the frame shape."""
        h, w = shape[:2]
        if self.policy == "largest":
            return max(faces, key=lambda f: f.width)
        # largest_central: the width is discounted by up to 80 % with the distance of the
        # face from the image centre (in units of the frame size)
        def score(f):
            cx, cy = f.center
            d = np.hypot((cx - w / 2) / w, (cy - h / 2) / h)
            return f.width * (1.0 - 0.8 * min(d / 0.7, 1.0))
        return max(faces, key=score)

    # ------------------------------------------------------------------ main step
    def update(self, t: float, rgb: np.ndarray) -> TrackResult:
        """Process one frame and return the target face.

        Args:
            t: timestamp of the frame in seconds, increasing from call to call.
            rgb: (H, W, 3) RGB frame; values other than uint8 are rounded and clipped to
                0-255.

        Returns:
            A ``TrackResult``. Its status is "acquired" for the first target, "tracked" when
            the target is found inside the gate, "reacquired" when a new target is selected
            after a loss longer than ``reacquire_after_s``, and "lost" (with ``pts`` None)
            otherwise.
        """
        if rgb.dtype != np.uint8:
            rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        chosen, source, n_cand, status = None, "", 0, "lost"
        if self.kf is not None:
            # a target exists: zoomed crop at the prediction, then the full frame, then a
            # wider zoomed crop for a small face
            pred = self.kf.predict(t)
            cands = self._detect_crop(rgb, pred[0], pred[1], pred[2], self.zoom_context)
            source = "zoom"
            if not cands:
                cands, source = self._search(rgb)
            if not cands and (self.last_width or 0) < self.zoom_threshold_px:
                cands = self._detect_crop(rgb, pred[0], pred[1], pred[2], 2 * self.zoom_context)
                source = "wide_zoom"
            n_cand = len(cands)
            chosen = self._associate(cands, pred)
            if chosen is not None:
                status = "tracked"
            elif self.last_seen is not None and t - self.last_seen > self.reacquire_after_s:
                # lost for too long: a face outside the gate may now become the target
                if not cands:
                    cands, source = self._search(rgb)
                if cands:
                    chosen = self._reacquire(cands, rgb.shape)
                    status = "reacquired"
        else:
            cands, source = self._search(rgb)
            n_cand = len(cands)
            if cands:
                chosen = self._choose_initial(cands, rgb.shape)
                status = "acquired"
        if chosen is None:
            return TrackResult(t, None, "lost", n_candidates=n_cand, source=source)
        z = _obs_state(chosen)
        # a new target starts a new box filter and a new landmark smoothing
        if status in ("acquired", "reacquired") or self.kf is None:
            self.kf = BoxKalman(*z, t)
            self._smooth = None
        else:
            self.kf.update(z)
        self.last_seen = t
        self.last_width = float(z[2])
        pts = (self._one_euro(chosen.pts, z[2], t) if self.landmark_filter == "one_euro"
               else self._smooth_pts(chosen.pts, z[2]))
        return TrackResult(t, pts, status, float(z[2]), n_cand, source,
                           blendshapes=chosen.blendshapes)

    def _associate(self, cands: list[FaceObservation], pred: np.ndarray) -> FaceObservation | None:
        """Candidate closest to the prediction ``pred`` = (cx, cy, w) inside the gate.

        A candidate qualifies if its centre lies within ``gate`` predicted face widths of the
        predicted centre and its width is between 0.6 and 1.6 times the predicted width.
        Returns None if no candidate qualifies.
        """
        best, best_d = None, np.inf
        for f in cands:
            z = _obs_state(f)
            d = np.hypot(z[0] - pred[0], z[1] - pred[1]) / max(pred[2], 1.0)
            size_ratio = z[2] / max(pred[2], 1.0)
            if d < self.gate and 0.6 < size_ratio < 1.6 and d < best_d:
                best, best_d = f, d
        return best

    def _reacquire(self, cands: list[FaceObservation], shape) -> FaceObservation:
        """Choose a new target after a long loss.

        Faces whose width is between 0.6 and 1.6 times that of the lost target are preferred;
        if there are none, all candidates are considered. The choice among them follows
        ``policy``.
        """
        if self.last_width:
            similar = [f for f in cands if 0.6 < face_width_px(f.pts) / self.last_width < 1.6]
            if similar:
                cands = similar
        return self._choose_initial(cands, shape)

    def _smooth_pts(self, pts: np.ndarray, face_w: float) -> np.ndarray:
        """EMA smoothing of the landmarks, with weight ``landmark_ema`` for the newest frame.

        The smoothing restarts when the median landmark displacement since the previous
        frame exceeds 0.15 face widths, so that a fast movement is followed without lag.
        """
        if self._smooth is None or self.alpha >= 1.0:
            self._smooth = pts.copy()
            return pts
        jump = np.median(np.linalg.norm(pts[:, :2] - self._smooth[:, :2], axis=1))
        if jump > 0.15 * face_w:
            self._smooth = pts.copy()
        else:
            self._smooth = self.alpha * pts + (1 - self.alpha) * self._smooth
        return self._smooth.copy()

    def _one_euro(self, pts: np.ndarray, face_w: float, t: float) -> np.ndarray:
        """One-Euro filter of the landmarks with a single cutoff frequency for the whole face.

        The cutoff is ``min_cutoff + beta x speed``, where the speed is that of the landmark
        centroid in per cent of the face width per second, itself low-pass filtered at 1 Hz.
        A first-order low-pass with cutoff fc and sampling interval dt has the smoothing
        factor 1 / (1 + tau / dt) with tau = 1 / (2 pi fc). The filter restarts on the first
        frame, when time does not advance, and when the median landmark displacement exceeds
        0.15 face widths.
        """
        prev, t_prev = self._smooth, self._t_prev
        self._t_prev = t
        if prev is None or t_prev is None or t <= t_prev:
            self._smooth, self._dx = pts.copy(), 0.0
            return pts
        jump = np.median(np.linalg.norm(pts[:, :2] - prev[:, :2], axis=1))
        if jump > 0.15 * face_w:
            self._smooth, self._dx = pts.copy(), 0.0
            return pts
        dt = t - t_prev

        def alpha(fc: float) -> float:
            tau = 1.0 / (2 * np.pi * fc)
            return 1.0 / (1.0 + tau / dt)

        # Speed of the landmark centroid. The jitter of single points averages out over the
        # 478 points, so that noise does not raise the cutoff, whereas head motion moves all
        # points together.
        move = float(np.linalg.norm(pts[:, :2].mean(axis=0) - prev[:, :2].mean(axis=0)))
        speed = move / max(face_w, 1.0) / dt
        self._dx = self._dx + alpha(1.0) * (speed - self._dx)
        min_cut, beta = self.one_euro
        a = alpha(min_cut + beta * 100.0 * self._dx)      # speed in % of face width per second
        self._smooth = prev + a * (pts - prev)
        return self._smooth.copy()


# ---------------------------------------------------------------------- multiple faces (C3)
# Landmarks of the appearance signature, which distinguishes the faces in a scene.
# Colour: the median rg chromaticity of small patches at forehead and cheek landmarks, i.e.
# the skin colour of the person. Shape: ratios of 3-D landmark distances to the inter-ocular
# distance, which do not change with the face size or the head rotation and differ between
# people. Neither part requires a face-recognition network, and both remain usable on 20 px
# faces, which are too small for face-embedding networks.
_SIG_COLOUR_PTS = (10, 151, 9, 108, 337, 67, 297, 117, 346, 50, 280, 123, 352, 101, 330)
RIGHT_EYE_C = (33, 133)     # corners of the right eye
LEFT_EYE_C = (263, 362)     # corners of the left eye
# landmark pairs whose distances form the shape ratios
_SIG_PAIRS = ((1, 152), (10, 152), (61, 291), (234, 454), (129, 358), (6, 1), (13, 14), (168, 6))


def appearance_signature(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Appearance signature of a face, an identity cue that needs no recognition network.

    Args:
        rgb: (H, W, 3) RGB frame.
        pts: (478, 2 or 3) landmarks of the face in pixels; without a depth column the shape
            ratios are computed in the image plane.

    Returns:
        (10,) array: the median chromaticity (r, g) of the skin patches, followed by the
        eight shape ratios of ``_SIG_PAIRS``. The chromaticity is nan if no patch lies inside
        the frame or all patch pixels are too dark or clipped.
    """
    h, w = rgb.shape[:2]
    from .mesh import inter_ocular_px
    iod = inter_ocular_px(pts)
    # half-size of the square colour patches: 3 % of the inter-ocular distance, 1 to 4 px
    k = int(np.clip(round(0.03 * max(iod, 1.0)), 1, 4))
    px = []
    for i in _SIG_COLOUR_PTS:
        x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
        if k <= x < w - k and k <= y < h - k:
            px.append(rgb[y - k:y + k + 1, x - k:x + k + 1].reshape(-1, 3))
    colour = np.full(2, np.nan)
    if px:
        p = np.concatenate(px).astype(np.float64)
        s = p.sum(axis=1)
        p = p[(s > 24) & (p.max(axis=1) < 250)]
        if len(p):
            colour = np.median(p[:, :2] / p.sum(axis=1, keepdims=True), axis=0)
    p3 = pts[:, :3] if pts.shape[1] >= 3 else np.c_[pts[:, :2], np.zeros(len(pts))]
    r, l = p3[list(RIGHT_EYE_C)].mean(axis=0), p3[list(LEFT_EYE_C)].mean(axis=0)
    iod3 = float(np.linalg.norm(l - r))
    shape = np.array([np.linalg.norm(p3[a] - p3[b]) / max(iod3, 1e-6) for a, b in _SIG_PAIRS])
    return np.concatenate([colour, shape])


def signature_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Distance between two appearance signatures.

    The chromaticity differences are divided by 0.01 and the shape-ratio differences by 0.04,
    the approximate noise level of each; the distance is the root mean square of the finite
    normalised differences. The same person in different frames typically gives 0.5 to 1.5,
    two different people more than 3.

    Returns nan if a signature is None or the two share no finite component.
    """
    if a is None or b is None:
        return float("nan")
    dc = (a[:2] - b[:2]) / 0.01
    ds = (a[2:] - b[2:]) / 0.04
    d = np.concatenate([dc, ds])
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float("nan")


@dataclass
class FaceTrack:
    """State of one tracked face in the multi-face tracker."""

    id: int                           # identifier, unique within one tracker
    kf: BoxKalman                     # box filter of the face
    first_seen: float                 # time of the first observation in seconds
    last_seen: float                  # time of the latest observation in seconds
    hits: int = 1                     # number of frames in which the face was observed
    sig: np.ndarray | None = None     # appearance signature, averaged over time
    width: float = float("nan")       # face width at the latest observation, in pixels
    matched: bool = False             # observed in the current frame
    obs: FaceObservation | None = None   # observation of the current frame, if matched

    def update_sig(self, sig: np.ndarray, ema: float) -> None:
        """Blend a new signature into the stored one with weight ``ema``.

        Only the finite components of ``sig`` are blended. A stored signature that is
        missing or has a non-finite component is replaced by ``sig``.
        """
        if self.sig is None or not np.all(np.isfinite(self.sig)):
            self.sig = sig.copy()
        else:
            ok = np.isfinite(sig)
            self.sig[ok] = (1 - ema) * self.sig[ok] + ema * sig[ok]


class MultiFaceTracker(FaceTracker):
    """Track every face in the scene and return the landmarks of one locked target.

    The tracker follows the scheme of the SORT tracker (ICIP 2016): one constant-velocity
    Kalman filter per face and a Hungarian assignment of the detections to the tracks in
    every frame. It adds the following.

    - **Target lock.** One track is the target. It is chosen once, by ``policy`` or by
      ``target_box``, among the faces of the first frame in which a suitable face is found.
      Only the landmarks of the target are returned.
    - **Bystander rejection.** Every other face has a track of its own, so that a bystander
      who walks in front of the target is assigned to that track and not taken for the
      target, whereas the single-target tracker accepts any face inside the gate. A track
      that is observed in the same frame as the established target is marked as a bystander
      and can never become the target.
    - **Appearance in the assignment.** Each track carries an appearance signature (skin
      chromaticity and face-shape ratios). The signature distance is part of the assignment
      cost, and a track with an established signature refuses a face whose signature differs
      by more than ``sig_gate``. Position alone does not suffice: a bystander who stops in
      front of the target is as close to the static prediction of the target as to the
      prediction of the bystander track.
    - **Re-acquisition after occlusion.** While the target is hidden, its track continues on
      the Kalman prediction and keeps its signature, so that the target is matched again
      when it reappears near its previous position. After ``reacquire_after_s`` seconds
      without the target, a new target is chosen only among confirmed faces that are not
      known bystanders and whose signature does not differ by more than ``sig_gate`` from
      that of the target; they are ranked by similarity of signature and size.
    - **Cost.** The zoomed crop around the target is landmarked in every frame, as in the
      single-target tracker. The full frame is searched only every ``scan_every_s`` seconds
      to keep the other tracks up to date, or when the target is not found near its
      prediction, so that the additional cost is about one full-frame landmarking per scan
      period.

    Args:
        landmarker: ``FaceLandmarker`` in IMAGE mode.
        scan_every_s: period in seconds of the full-frame search.
        max_age_s: a track other than the target is removed when it has not been observed
            for this long.
        sig_ema: weight of the newest signature in the signature of a track.
        target_box: optional (x0, y0, x1, y1) in pixels that designates the target: the face
            whose bounding box has the largest intersection over union with it, which must
            exceed 0.1.
        strict_reacquire: at re-acquisition, also refuse a face whose signature distance to
            the target cannot be measured.
        sig_max_dist: stored as an attribute; not used by the assignment or re-acquisition
            rules.
        sig_gate: largest signature distance at which a face is accepted by an established
            track or as the new target.
        sig_cost: weight of the signature distance in the assignment cost.
        min_sig_hits: number of observations after which the signature of a track counts as
            established.
        min_hits: number of observations after which a track is confirmed. A confirmed
            target turns the other observed faces into bystanders; only a confirmed track
            can become the new target.
        **kw: arguments of ``FaceTracker``.

    Attributes:
        tracks: the live ``FaceTrack`` objects.
        target: the target track, or None before the first face.
        bystanders: ids of the tracks marked as bystanders.
        target_sig: slowly averaged signature of the target.
        n_switch_refused: number of re-acquisition attempts in which candidate faces were
            present and all of them were refused.
    """

    def __init__(self, landmarker, *, scan_every_s: float = 1.0, max_age_s: float = 3.0,
                 sig_ema: float = 0.1, target_box: tuple | None = None,
                 strict_reacquire: bool = False, sig_max_dist: float = 2.5,
                 sig_gate: float = 2.5, sig_cost: float = 0.25, min_sig_hits: int = 5,
                 min_hits: int = 3, **kw):
        super().__init__(landmarker, **kw)
        self.scan_every_s = scan_every_s
        self.max_age_s = max_age_s
        self.sig_ema = sig_ema
        self.target_box = tuple(target_box) if target_box else None
        self.strict_reacquire = strict_reacquire
        self.sig_max_dist = sig_max_dist
        self.sig_gate = sig_gate
        self.sig_cost = sig_cost
        self.min_sig_hits = min_sig_hits
        self.min_hits = min_hits
        self._target_hits = 0
        self.tracks: list[FaceTrack] = []
        self.target: FaceTrack | None = None
        self.bystanders: set[int] = set()
        self._next_id = 0
        self._last_scan = -np.inf
        self.target_sig: np.ndarray | None = None
        self.n_switch_refused = 0

    # ------------------------------------------------------------------ helpers
    def _new_track(self, f: FaceObservation, t: float, rgb: np.ndarray) -> FaceTrack:
        """Start a track for the observation ``f`` at time ``t`` and add it to ``tracks``."""
        z = _obs_state(f)
        tr = FaceTrack(self._next_id, BoxKalman(*z, t), t, t, 1, appearance_signature(rgb, f.pts),
                       float(z[2]), True, f)
        self._next_id += 1
        self.tracks.append(tr)
        return tr

    @staticmethod
    def _dedupe(cands: list[FaceObservation]) -> list[FaceObservation]:
        """Remove duplicate detections of one face, keeping the first.

        Two candidates are duplicates if their centres are within 0.3 face widths. The
        candidates arrive in the order zoomed crop, full-frame scan, wide zoomed crop, so
        that the zoomed landmarks of the target, which have the higher resolution, take
        precedence over those of the scan. Preferring the larger box would replace the
        landmarks of the target by those of the scan at every scan and displace every region
        periodically.
        """
        out: list[FaceObservation] = []
        for f in cands:
            c = f.center
            if all(np.hypot(c[0] - g.center[0], c[1] - g.center[1]) > 0.3 * g.width for g in out):
                out.append(f)
        return out

    def _assign(self, cands: list[FaceObservation], sigs: list[np.ndarray],
                preds: dict[int, np.ndarray]):
        """Hungarian assignment of the candidates to the tracks.

        A pair (track, candidate) is admissible if the candidate lies inside the gate of the
        track, its width is between 0.6 and 1.6 times the predicted width, and, for a track
        with an established signature (``min_sig_hits`` observations), its signature is not
        further than ``sig_gate`` from that of the track. The cost of an admissible pair is

            d + |log(width ratio)| + sig_cost x min(signature distance, 2 x sig_gate)

        with d the centre distance in predicted face widths; the signature term is omitted
        when the distance cannot be measured. The signature decides when two faces overlap:
        a bystander who stops in front of the target is as close to the static prediction of
        the target as to the prediction of the bystander track.

        Args:
            cands: observations of the current frame.
            sigs: appearance signature of each candidate.
            preds: predicted (cx, cy, w) by track id.

        Returns:
            ({track index: candidate index}, indices of the unassigned candidates).
        """
        from scipy.optimize import linear_sum_assignment
        if not cands or not self.tracks:
            return {}, list(range(len(cands)))
        BIG = 1e6                                   # cost of an inadmissible pair
        C = np.full((len(self.tracks), len(cands)), BIG)
        for i, tr in enumerate(self.tracks):
            p = preds[tr.id]
            # a track that has not been observed for some time has a less certain prediction:
            # its gate widens with the time since the last observation, up to three times
            age = max(0.0, tr.kf.t - tr.last_seen)
            gate = self.gate * (1.0 + min(age, 2.0))
            for j, f in enumerate(cands):
                z = _obs_state(f)
                d = np.hypot(z[0] - p[0], z[1] - p[1]) / max(p[2], 1.0)
                ratio = z[2] / max(p[2], 1.0)
                if not (d < gate and 0.6 < ratio < 1.6):
                    continue
                ds = signature_distance(tr.sig, sigs[j])
                if np.isfinite(ds) and tr.hits >= self.min_sig_hits and ds > self.sig_gate:
                    continue
                C[i, j] = d + abs(np.log(ratio)) + (self.sig_cost * min(ds, 2 * self.sig_gate)
                                                    if np.isfinite(ds) else 0.0)
        rows, cols = linear_sum_assignment(C)
        match = {int(r): int(c) for r, c in zip(rows, cols) if C[r, c] < BIG}
        unmatched = [j for j in range(len(cands)) if j not in match.values()]
        return match, unmatched

    def _initial_target(self, rgb_shape) -> FaceTrack | None:
        """Choose the first target among the tracks observed in the current frame.

        With ``target_box`` the track with the largest intersection over union with the box
        is chosen, or none if that value does not exceed 0.1. Otherwise the choice follows
        ``policy``. Returns None if no face is observed.
        """
        live = [tr for tr in self.tracks if tr.matched]
        if not live:
            return None
        if self.target_box is not None:
            x0, y0, x1, y1 = self.target_box
            def overlap(tr):
                b = tr.obs.box
                ix = max(0.0, min(x1, b[2]) - max(x0, b[0]))
                iy = max(0.0, min(y1, b[3]) - max(y0, b[1]))
                inter = ix * iy
                union = (x1 - x0) * (y1 - y0) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                return inter / max(union, 1e-9)
            best = max(live, key=overlap)
            return best if overlap(best) > 0.1 else None
        f = self._choose_initial([tr.obs for tr in live], rgb_shape)
        return next(tr for tr in live if tr.obs is f)

    def _reacquire_track(self, rgb_shape) -> FaceTrack | None:
        """Choose a new target after a long loss, or None if no face qualifies.

        A candidate is a track observed in the current frame that is confirmed (``min_hits``
        observations) and is not a known bystander. A candidate whose signature is further
        than ``sig_gate`` from that of the target is refused; with ``strict_reacquire`` a
        candidate whose signature distance cannot be measured is refused as well. The
        remaining candidates are ranked by the signature distance (``sig_gate`` if not
        measurable) plus three times |log| of the width ratio to the lost target.
        """
        cands = [tr for tr in self.tracks
                 if tr.matched and tr.id not in self.bystanders and tr.hits >= self.min_hits]
        scored = []
        for tr in cands:
            d = signature_distance(self.target_sig, tr.sig)
            if np.isfinite(d) and d > self.sig_gate:
                continue
            if self.strict_reacquire and not np.isfinite(d):
                continue
            size = abs(np.log(tr.width / self.last_width)) if self.last_width else 0.0
            scored.append(((d if np.isfinite(d) else self.sig_gate) + 3.0 * size, tr))
        if not scored:
            if cands:
                self.n_switch_refused += 1
            return None
        return min(scored, key=lambda x: x[0])[1]

    # ------------------------------------------------------------------ main step
    def update(self, t: float, rgb: np.ndarray) -> TrackResult:
        """Process one frame: update all tracks and return the target face.

        The frame is searched (zoomed crop at the target prediction; full frame every
        ``scan_every_s`` seconds or when the target is not near its prediction; wide zoomed
        crop for a small target that is not found), the candidates are assigned to the tracks,
        unassigned candidates start new tracks, and tracks that are out of date are removed.
        The target is then chosen, kept or re-acquired, and the faces observed together with
        the established target are marked as bystanders.

        Args:
            t: timestamp of the frame in seconds, increasing from call to call.
            rgb: (H, W, 3) RGB frame; values other than uint8 are rounded and clipped to
                0-255.

        Returns:
            A ``TrackResult`` with the same status values as ``FaceTracker.update``.
            ``n_tracks`` is the number of tracks observed within the last scan period and
            ``target_id`` the id of the target track.
        """
        if rgb.dtype != np.uint8:
            rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        preds = {tr.id: tr.kf.predict(t) for tr in self.tracks}
        for tr in self.tracks:
            tr.matched, tr.obs = False, None
        cands: list[FaceObservation] = []
        source = ""
        # 1) candidates: zoomed crop at the target, periodic full-frame scan, wide zoomed crop
        tgt_pred = preds.get(self.target.id) if self.target is not None else None
        if tgt_pred is not None:
            cands = self._detect_crop(rgb, tgt_pred[0], tgt_pred[1], tgt_pred[2], self.zoom_context)
            source = "zoom"
        target_near =tgt_pred is not None and any(
            np.hypot(f.center[0] - tgt_pred[0], f.center[1] - tgt_pred[1]) < self.gate * max(tgt_pred[2], 1)
            for f in cands)
        if self.target is None or not target_near or t - self._last_scan >= self.scan_every_s:
            found, how = self._search(rgb)
            self._last_scan = t
            if found:
                cands = self._dedupe(cands + found)
                source = source + "+" + how if source else how
        if tgt_pred is not None and not target_near and (self.last_width or 0) < self.zoom_threshold_px:
            wide = self._detect_crop(rgb, tgt_pred[0], tgt_pred[1], tgt_pred[2], 2 * self.zoom_context)
            if wide:
                cands = self._dedupe(cands + wide)
                source = source + "+wide_zoom" if source else "wide_zoom"
        # 2) assignment of the candidates to the tracks; unassigned candidates start tracks
        sigs = [appearance_signature(rgb, f.pts) for f in cands]
        match, unmatched = self._assign(cands, sigs, preds)
        for i, j in match.items():
            tr, f = self.tracks[i], cands[j]
            z = _obs_state(f)
            tr.kf.update(z)
            tr.last_seen, tr.hits, tr.width, tr.matched, tr.obs = t, tr.hits + 1, float(z[2]), True, f
            tr.update_sig(sigs[j], self.sig_ema)
        for j in unmatched:
            self._new_track(cands[j], t, rgb)
        # tracks not observed for max_age_s are removed; the target track is kept, since the
        # target may still reappear
        self.tracks = [tr for tr in self.tracks
                       if tr.matched or t - tr.last_seen <= self.max_age_s or tr is self.target]
        # 3) target: first choice, re-acquisition after a long loss, or the existing track
        status = "lost"
        if self.target is None:
            self.target = self._initial_target(rgb.shape)
            status = "acquired" if self.target is not None else "lost"
        elif not self.target.matched and t - self.target.last_seen > self.reacquire_after_s:
            new = self._reacquire_track(rgb.shape)
            if new is not None:
                old = self.target
                self.target = new
                self.tracks = [tr for tr in self.tracks if tr is not old]
                status = "reacquired"
        elif self.target.matched:
            status = "tracked"
        n_cand = len(cands)
        if self.target is None or not self.target.matched:
            return TrackResult(t, None, "lost", n_candidates=n_cand, source=source)
        tgt = self.target
        self._target_hits = 1 if status in ("acquired", "reacquired") else self._target_hits + 1
        # every other face observed together with the established target is a bystander
        if self._target_hits >= self.min_hits:
            for tr in self.tracks:
                if tr is not tgt and tr.matched:
                    self.bystanders.add(tr.id)
        # A new target restarts the landmark smoothing and the target signature. Otherwise
        # the target signature follows the track signature slowly (weight 0.02 per frame), so
        # that it still describes the target after a long occlusion.
        if status in ("acquired", "reacquired"):
            self._smooth = None
            self._t_prev = None
            self.target_sig = None if tgt.sig is None else tgt.sig.copy()
        elif tgt.sig is not None:
            if self.target_sig is None:
                self.target_sig = tgt.sig.copy()
            else:
                ok = np.isfinite(tgt.sig)
                self.target_sig[ok] = 0.98 * self.target_sig[ok] + 0.02 * tgt.sig[ok]
        # attributes of the single-target tracker, kept consistent for the inherited methods
        self.kf = tgt.kf
        self.last_seen = t
        self.last_width = tgt.width
        pts = (self._one_euro(tgt.obs.pts, tgt.width, t) if self.landmark_filter == "one_euro"
               else self._smooth_pts(tgt.obs.pts, tgt.width))
        return TrackResult(t, pts, status, tgt.width, n_cand, source,
                           sum(t - tr.last_seen <= self.scan_every_s + 1e-6 for tr in self.tracks),
                           tgt.id, tgt.obs.blendshapes)
