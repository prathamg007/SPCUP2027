"""Colour traces of the regions of interest and the face crop, frame by frame.

For one frame (float32 RGB, 0-255) and the tracked landmarks of the target face,
``TraceExtractor.process`` returns a ``FrameTraces`` record that contains:

- for each region of interest (ROI): the mean R, G and B over its skin pixels, with the DC
  level kept; the effective number of skin pixels; and the occlusion score, defined as the
  fraction of the area of the ROI polygon that is classified as skin (1 = fully visible);
- the face width in pixels;
- a square face crop resized to ``crop_size`` (72) pixels by area averaging, the input of the
  network branch;
- a facing score for each ROI and the per-frame quality cues of ``face/quality.py``.

**Skin classification.** The colour rule works on the normalised chromaticity
r = R / (R + G + B), g = G / (R + G + B), which is invariant to changes in brightness. The
reference is taken from the face of the subject: the median chromaticity of the pooled
glabella, forehead and malar pixels, updated slowly with an exponential moving average. A
pixel is skin if its chromaticity lies within ``k`` robust standard deviations of the
reference and the pixel is neither too dark nor clipped (a clipped channel carries no pulse).
The reference is confined to a broad prior range of skin chromaticity, so that a mask or hair
covering most of the pooled area cannot redefine the skin colour. The ROI polygons are
rasterised with anti-aliased edges (``regions.polygon_weights``), and the skin decision is a
soft weight, so that the ROI means are continuous functions of the landmark positions.

**Options.** The first two are disabled by default.

- Texture rejection (``texture_reject_k`` > 0; constraint C6, ageing skin). Pixels whose
  local contrast, the response of the noise-estimation mask of ``quality.py``, exceeds about
  k times the noise level of the frame are removed from the ROI means. Wrinkles, age spots,
  moles and stray brow hairs are such pixels: when a region edge moves by a fraction of a
  pixel, their high contrast enters the mean as noise.
- Learned skin probability (``skin_mode`` "segmenter" or "both"). The face-skin probability
  of ``face/skin_segmenter.py`` replaces the colour rule or is multiplied with it.
- Facing score, always recorded. A plane is fitted to the 3-D landmarks of the ROI; the
  score is |cos| of the angle between the plane normal and the camera axis (1 = the region
  faces the camera). Skin seen at a grazing angle carries less pulse and more specular
  reflection. The chrominance branch multiplies the score into the ROI prior only when
  ``chrominance.facing_weight`` is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import mesh
from . import quality as fq
from .regions import polygon_weights

# broad prior range of the skin chromaticity r and g (all Fitzpatrick types under
# approximately white light)
_PRIOR_R = (0.33, 0.62)
_PRIOR_G = (0.24, 0.40)
# central ROIs whose pixels are pooled for the skin reference and for the luma and noise cues
_POOL_ROIS = ("glabella", "medial_forehead", "right_malar", "left_malar")


@dataclass
class FrameTraces:
    """Result of ``TraceExtractor.process`` for one frame; R is the number of ROIs."""

    rgb: np.ndarray          # (R, 3) weighted mean over skin pixels (nan if none)
    n_pix: np.ndarray        # (R,) effective skin-pixel count (sum of area x skin weights)
    occlusion: np.ndarray    # (R,) skin fraction of the ROI polygon area
    face_px: float           # face width in pixels
    crop: np.ndarray | None  # (S, S, 3) float32 face crop, None if not requested
    crop_box: tuple[float, float, float] | None = None   # (cx, cy, side) of the crop, pixels
    facing: np.ndarray | None = None                      # (R,) |cos| ROI normal vs camera axis
    aux: dict = field(default_factory=dict)               # per-frame quality cues (quality.py)


@dataclass
class SkinModel:
    """Adaptive skin-colour model in rg chromaticity.

    The reference chromaticity ``ref`` and its robust spread ``sigma`` follow the pooled
    skin pixels of the subject with an exponential moving average.
    """

    k: float = 3.0                           # decision threshold in robust std units
    ema: float = 0.1                         # weight of the newest frame in ref and sigma
    min_sigma: float = 0.006                 # lower limit of the spread, chromaticity units
    ref: np.ndarray | None = None            # (2,) reference r, g
    sigma: np.ndarray | None = None          # (2,) robust standard deviation of r, g
    history: list = field(default_factory=list)   # not used by update or classify

    def update(self, rg: np.ndarray) -> None:
        """Update the reference from the (N, 2) chromaticities of the pooled skin pixels.

        The median is confined to the prior skin range and the spread (1.4826 x the median
        absolute deviation) is bounded below by ``min_sigma``. Fewer than 20 pixels leave the
        model unchanged.
        """
        if rg.shape[0] < 20:
            return
        med = np.median(rg, axis=0)
        mad = np.median(np.abs(rg - med), axis=0) * 1.4826
        med = np.array([np.clip(med[0], *_PRIOR_R), np.clip(med[1], *_PRIOR_G)])
        mad = np.maximum(mad, self.min_sigma)
        if self.ref is None:
            self.ref, self.sigma = med, mad
        else:
            self.ref = (1 - self.ema) * self.ref + self.ema * med
            self.sigma = (1 - self.ema) * self.sigma + self.ema * mad

    def classify(self, px: np.ndarray) -> np.ndarray:
        """Soft skin weight in [0, 1] of (N, 3) float RGB pixels (0-255).

        The weight is 0 for a pixel that is too dark (mean of the channels <= 8) or clipped
        (a channel >= 250). Otherwise it falls linearly from 1 at ``k - 1`` to 0 at ``k + 1``
        robust standard deviations from the reference, measured in the worse of the two
        chromaticity coordinates. The ramp prevents a pixel near the decision boundary from
        switching in and out of the ROI mean between frames. Before the first update only
        the brightness test applies.
        """
        s = px.sum(axis=1)
        ok = ((s > 3 * 8.0) & (px.max(axis=1) < 250.0)).astype(np.float32)
        if self.ref is None:
            return ok
        rg = px[:, :2] / np.maximum(s, 1e-6)[:, None]
        d = np.max(np.abs(rg - self.ref) / self.sigma, axis=1)
        return ok * np.clip((self.k + 1.0 - d) / 2.0, 0.0, 1.0).astype(np.float32)


def plane_facing(p3: np.ndarray) -> float:
    """|cos| of the angle between the normal of the best-fit plane of (K, 3) points and the
    camera axis (z): 1 for a plane that faces the camera, 0 for one seen edge-on. nan for
    fewer than three points or non-finite coordinates."""
    p3 = np.asarray(p3, np.float64)
    if p3.shape[0] < 3 or not np.all(np.isfinite(p3)):
        return float("nan")
    # the plane normal is the right singular vector of the smallest singular value
    _, _, vt = np.linalg.svd(p3 - p3.mean(axis=0), full_matrices=False)
    n = vt[-1]
    return float(abs(n[2]) / (np.linalg.norm(n) + 1e-12))


def roi_facing(pts: np.ndarray, names) -> np.ndarray:
    """Facing score (``plane_facing``) of each named ROI from (478, 3) landmarks; all nan if
    the landmarks have no depth column."""
    if pts.shape[1] < 3:
        return np.full(len(names), np.nan)
    return np.array([plane_facing(pts[mesh.ROI_POLYGONS[n]]) for n in names])


def _chromaticity(px: np.ndarray) -> np.ndarray:
    """(M, 2) chromaticities r, g of the (N, 3) RGB pixels that are neither too dark nor
    clipped."""
    s = px.sum(axis=1)
    keep = (s > 24.0) & (px.max(axis=1) < 250.0)
    return px[keep, :2] / s[keep, None]


class TraceExtractor:
    """Extract the ROI colour traces, the face crop and the quality cues of each frame.

    The extractor keeps state between frames: the skin-colour model, the smoothed crop box,
    the expression baseline and the previous landmarks for the motion cue.

    Args:
        roi_names: names of the ROIs to extract, keys of ``mesh.ROI_POLYGONS``.
        crop_size: side S of the output face crop in pixels.
        crop_scale: side of the crop box as a multiple of the width of the landmark bounding
            box.
        crop_ema: weight of the newest box in the smoothing of the crop box (1 = none).
        skin_k: threshold of the colour rule in robust standard deviations.
        skin_mode: "colour" (colour rule), "segmenter" (learned skin probability) or "both"
            (product of the two).
        texture_reject_k: texture-rejection threshold in multiples of the noise level of the
            frame; 0 disables the rejection.

    Raises:
        ValueError: unknown ``skin_mode`` or ROI name.
    """

    def __init__(self, roi_names: tuple[str, ...] = tuple(mesh.ROI_POLYGONS),
                 crop_size: int = 72, crop_scale: float = 1.5, crop_ema: float = 0.3,
                 skin_k: float = 3.0, skin_mode: str = "colour", texture_reject_k: float = 0.0):
        if skin_mode not in ("colour", "segmenter", "both"):
            raise ValueError(f"skin_mode must be colour, segmenter or both, not {skin_mode!r}")
        self.skin_mode = skin_mode
        self.texture_reject_k = float(texture_reject_k)
        unknown = set(roi_names) - set(mesh.ROI_POLYGONS)
        if unknown:
            raise ValueError(f"unknown ROI(s) {sorted(unknown)}")
        self.roi_names = tuple(roi_names)
        self.crop_size = crop_size
        self.crop_scale = crop_scale
        self.crop_ema = crop_ema
        self.skin = SkinModel(k=skin_k)
        self._box: np.ndarray | None = None
        self.expression = fq.ExpressionMeter()
        self._prev_pts: np.ndarray | None = None
        self._prev_t: float | None = None

    def reset(self) -> None:
        """Discard the smoothed crop box and the per-subject state of ``reset_subject``. The
        skin-colour model is kept."""
        self._box = None
        self.reset_subject()

    def reset_subject(self) -> None:
        """Restart the per-subject state that does not affect the colour traces: the
        expression baseline and the motion reference. It is called when the tracker has
        re-acquired a target, which may be a different person."""
        self.expression.reset()
        self._prev_pts, self._prev_t = None, None

    def process(self, frame: np.ndarray, pts: np.ndarray, with_crop: bool = True,
                skin_prob=None, t: float | None = None, blendshapes: dict | None = None
                ) -> FrameTraces:
        """Extract the traces of one frame.

        Args:
            frame: (H, W, 3) RGB frame, values 0-255.
            pts: (478, 2 or 3) landmarks of the target face in pixels of ``frame``.
            with_crop: also produce the face crop.
            skin_prob: (x0, y0, P) from ``FaceSkinSegmenter.prob``; required when
                ``skin_mode`` is "segmenter" or "both".
            t: timestamp in seconds; enables the region-motion cue.
            blendshapes: blendshape scores from the landmarker; when given, they replace the
                expression measure based on landmark distances.

        Returns:
            The ``FrameTraces`` of the frame.
        """
        from .skin_segmenter import sample
        if self.skin_mode != "colour" and skin_prob is None:
            raise ValueError(f"skin_mode {self.skin_mode!r} needs skin_prob")
        frame = frame.astype(np.float32, copy=False)
        shape = frame.shape[:2]
        # 1) Collect the pixels of every ROI (those with a polygon weight > 0) and update the
        #    skin reference from the central ROIs. Only pixels that lie mostly inside a
        #    polygon (weight > 0.5) enter the reference.
        pooled = []
        roi_px = {}
        for name in set(self.roi_names) | set(_POOL_ROIS):
            y0, x0, wts = polygon_weights(pts, mesh.ROI_POLYGONS[name], shape)
            if wts.size:
                sub = frame[y0:y0 + wts.shape[0], x0:x0 + wts.shape[1]].reshape(-1, 3)
                ww = wts.reshape(-1)
                keep = ww > 0
                seg = (sample(skin_prob, y0, x0, wts.shape).reshape(-1)[keep]
                       if skin_prob is not None else None)
                roi_px[name] = (sub[keep], ww[keep], seg)
            else:
                roi_px[name] = (np.zeros((0, 3), np.float32), np.zeros(0, np.float32), None)
            if name in _POOL_ROIS and roi_px[name][0].shape[0]:
                px, ww, _ = roi_px[name]
                pooled.append(px[ww > 0.5])
        if pooled:
            self.skin.update(_chromaticity(np.concatenate(pooled)))
        resp_cache: dict = {}
        tex_sigma = float("nan")
        if self.texture_reject_k > 0:
            # noise level of this frame, from the pooled central ROIs
            r = [self._response(frame, pts, n, resp_cache)[roi_px[n][1] > 0.5]
                 for n in _POOL_ROIS if roi_px[n][0].shape[0]]
            tex_sigma = fq.noise_sigma(np.concatenate(r)) if r else float("nan")
        # 2) Mean colour of each ROI, each pixel weighted by (polygon coverage) x (skin weight)
        R = len(self.roi_names)
        rgb = np.full((R, 3), np.nan)
        n_pix = np.zeros(R)
        occ = np.zeros(R)
        for i, name in enumerate(self.roi_names):
            px, ww, seg = roi_px[name]
            area = float(ww.sum())
            if area <= 0:
                continue
            if self.skin_mode == "colour":
                sk = self.skin.classify(px)
            elif self.skin_mode == "segmenter":
                # learned probability, with the brightness test of the colour rule
                s_ = px.sum(axis=1)
                sk = ((s_ > 24.0) & (px.max(axis=1) < 250.0)).astype(np.float32) * seg
            else:
                sk = self.skin.classify(px) * seg
            if self.texture_reject_k > 0 and np.isfinite(tex_sigma) and tex_sigma > 0:
                # Wrinkles, age spots, moles and brow hairs are pixels whose local contrast is
                # far above the noise level of the frame. Their weight falls linearly from 1
                # at k - 1 to 0 at k + 1 noise levels, as in the colour rule.
                z = self._response(frame, pts, name, resp_cache) / tex_sigma
                sk = sk * np.clip((self.texture_reject_k + 1.0 - z) / 2.0, 0.0, 1.0).astype(np.float32)
            wk = ww * sk
            n = float(wk.sum())
            occ[i] = n / area
            n_pix[i] = n
            if n > 1e-6:
                rgb[i] = (px * wk[:, None]).sum(axis=0) / n
        fw = mesh.face_width_px(pts)
        crop, box = (self._crop(frame, pts) if with_crop else (None, None))
        aux = self._quality(frame, pts, roi_px, t, blendshapes, resp_cache)
        return FrameTraces(rgb, n_pix, occ, fw, crop, box, roi_facing(pts, self.roi_names), aux)

    def _response(self, frame: np.ndarray, pts: np.ndarray, name: str, cache: dict) -> np.ndarray:
        """Response |N * I| / 6 of the noise-estimation mask (``quality.noise_response``) at
        the pixels of one ROI.

        The values are in the pixel order of ``roi_px`` in ``process`` (pixels with a polygon
        weight > 0). ``cache`` holds the result per ROI name for the current frame.
        """
        if name not in cache:
            shape = frame.shape[:2]
            y0, x0, wts = polygon_weights(pts, mesh.ROI_POLYGONS[name], shape)
            if not wts.size:
                cache[name] = np.zeros(0, np.float32)
                return cache[name]
            h, w = wts.shape
            # the mask is applied to the bounding box enlarged by one pixel, so that the
            # response at the box border uses true neighbours where the frame provides them
            ya, xa = max(0, y0 - 1), max(0, x0 - 1)
            yb, xb = min(shape[0], y0 + h + 1), min(shape[1], x0 + w + 1)
            g = fq.luma(frame[ya:yb, xa:xb].reshape(-1, 3)).reshape(yb - ya, xb - xa)
            r = fq.noise_response(g)[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w].reshape(-1)
            cache[name] = r[wts.reshape(-1) > 0]
        return cache[name]

    def _quality(self, frame: np.ndarray, pts: np.ndarray, roi_px: dict, t, blendshapes,
                 resp_cache: dict) -> dict:
        """Quality cues of one frame (``face/quality.py``) as a dictionary.

        Keys: ``luma`` and ``noise`` (mean luma and noise standard deviation of the skin
        pixels of the central ROIs, 0-255 units), ``yaw``, ``pitch``, ``roll`` (degrees),
        ``motion`` and ``expr`` (one value per ROI) and the four expression activations by
        name. The cues are recorded for every frame; the chrominance branch uses them only
        when the corresponding options are enabled.
        """
        lum, resp = [], []
        for name in _POOL_ROIS:
            px, ww, _ = roi_px[name]
            if not px.shape[0]:
                continue
            sk = self.skin.classify(px)
            keep = (ww > 0.5) & (sk > 0.5)
            if keep.sum() < 4:
                continue
            lum.append(fq.luma(px[keep]))
            resp.append(self._response(frame, pts, name, resp_cache)[keep])
        L = float(np.mean(np.concatenate(lum))) if lum else float("nan")
        sig = fq.noise_sigma(np.concatenate(resp)) if resp else float("nan")
        yaw, pitch, roll = fq.head_pose(pts)
        act = self.expression(pts, blendshapes)
        motion = (fq.roi_motion(pts, self._prev_pts, t - self._prev_t, self.roi_names)
                  if t is not None and self._prev_t is not None else np.full(len(self.roi_names), np.nan))
        if t is not None:
            self._prev_pts, self._prev_t = pts.copy(), t
        aux = {"luma": L, "noise": sig, "yaw": yaw, "pitch": pitch, "roll": roll,
               "motion": motion, "expr": fq.roi_expression(act, self.roi_names)}
        aux.update(zip(fq.EXPRESSIONS, (float(a) for a in act)))
        return aux

    def _crop(self, frame: np.ndarray, pts: np.ndarray):
        """Face crop of size (S, S, 3) and its box (cx, cy, side) in frame pixels.

        The box is centred on the landmark bounding box, with a side of ``crop_scale`` times
        its width, and is smoothed between frames with an exponential moving average. The
        smoothing restarts when the centre moves by more than a quarter of the box side.
        """
        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        box = np.array([(x0 + x1) / 2, (y0 + y1) / 2, self.crop_scale * (x1 - x0)])
        if self._box is None or np.hypot(*(box[:2] - self._box[:2])) > 0.25 * self._box[2]:
            self._box = box
        else:
            self._box = (1 - self.crop_ema) * self._box + self.crop_ema * box
        cx, cy, side = self._box
        return crop_square(frame, cx, cy, side, self.crop_size), tuple(float(v) for v in self._box)


def crop_square(frame: np.ndarray, cx: float, cy: float, side: float, out: int) -> np.ndarray:
    """Square crop of a frame, resized to ``out`` x ``out`` pixels.

    The crop is centred at (cx, cy) with the given ``side`` in pixels (at least 2). Parts of
    the crop outside the frame are filled by replicating the border pixels. Area averaging is
    used when the crop is reduced and bilinear interpolation when it is enlarged.

    Returns:
        (out, out, C) float32 array; zeros if the crop lies entirely outside the frame.
    """
    h, w = frame.shape[:2]
    side = max(2, int(round(side)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
    sub = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if sub.size == 0:
        return np.zeros((out, out, frame.shape[2]), np.float32)
    if px0 or py0 or px1 or py1:
        sub = cv2.copyMakeBorder(sub, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if side >= out else cv2.INTER_LINEAR
    return cv2.resize(sub, (out, out), interpolation=interp).astype(np.float32)
