"""Optional learned segmentation of the facial skin.

``FaceSkinSegmenter`` gives, for the face crop of one frame, the probability that each pixel
is facial skin. The probability is the confidence of the "face skin" class of the MediaPipe
multiclass selfie segmenter. ``face/roi_extractor.py`` can use it in place of the
colour-based skin model or multiplied with it; the configuration value
``face.skin_detector`` selects ``colour`` (default), ``segmenter`` or ``both``.

The submitted configuration uses the colour-based skin model; the segmenter is then neither
created nor is its model file needed. The learned segmentation requires considerably more
computation per frame than the colour rule, and it is not validated for faces of 16-30 px.

Processing:

- The face crop, a square around the landmark bounding box with a margin of 25 % per side,
  is resized to the 256 x 256 input of the model before segmentation. A 20 px face is thus
  presented to the model at the same resolution as a 200 px face.
- The soft confidence of the face-skin class is kept, not the hard label map, so that the
  means of the regions of interest remain continuous functions of the image, as they do with
  the anti-aliased region edges.
- With ``every`` > 1 the model runs on every k-th call only. On the other calls the last
  probability map is carried to the current frame with a similarity transform fitted to a
  set of nearly rigid landmarks. The procedure is deterministic, so that repeated offline
  runs give identical results.

The model file ``models/selfie_multiclass_256x256.tflite`` is looked up relative to the
current working directory and then relative to the repository root, and is downloaded on
first use if it is missing.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .landmarker import find_repo_root

SEGMENTER_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                 "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")
# class ids of the model: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other
FACE_SKIN = 3
INPUT = 256              # side of the square model input in pixels
MARGIN = 0.25            # margin of the face crop per side, as a fraction of the face box
# nearly rigid landmarks (nose bridge, eye corners, forehead, cheekbones) to which the
# transform that carries a probability map to a later frame is fitted
ANCHORS = [1, 4, 6, 9, 10, 33, 50, 67, 109, 117, 133, 151, 168, 197, 263, 280, 297, 338, 346, 362]


def resolve_segmenter(path: str | Path, download: bool = True) -> Path:
    """Locate the segmenter model file, downloading it if it is missing.

    An absolute ``path`` is used as given. A relative ``path`` is looked up relative to the
    current working directory and then relative to the repository root; if it exists in
    neither place and ``download`` is true, it is downloaded from ``SEGMENTER_URL`` to the
    path under the repository root.

    Raises:
        FileNotFoundError: the file is missing and ``download`` is false.
    """
    p = Path(path)
    cands = [p] if p.is_absolute() else [Path.cwd() / p, find_repo_root() / p]
    for c in cands:
        if c.exists():
            return c
    if not download:
        raise FileNotFoundError(f"segmenter model not found at {path}")
    target = cands[-1]
    target.parent.mkdir(parents=True, exist_ok=True)
    # The download goes to a temporary name that contains the process id and is then moved
    # into place, so that several processes may fetch the model at the same time.
    tmp = target.with_suffix(f".{os.getpid()}.part")
    urllib.request.urlretrieve(SEGMENTER_URL, tmp)
    tmp.replace(target)
    return target


def crop_rect(pts: np.ndarray, shape: tuple[int, int], margin: float = MARGIN
              ) -> tuple[int, int, int, int]:
    """Square crop rectangle around the landmarks.

    The side is the larger dimension of the landmark bounding box, enlarged by ``margin`` on
    each side and at least 8 px. The rectangle may extend beyond the frame.

    Returns:
        (x0, y0, width, height) in integer pixels, with width = height.
    """
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(8, int(np.ceil(side)))
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side, side


class FaceSkinSegmenter:
    """Face-skin probability of the face crop of each frame.

    Args:
        model_path: segmenter model file (see ``resolve_segmenter``).
        every: the model runs on every ``every``-th call of ``prob``; on the other calls the
            last probability map is warped to the current landmarks.

    ``close`` releases the MediaPipe object.
    """

    def __init__(self, model_path: str | Path = "models/selfie_multiclass_256x256.tflite",
                 every: int = 1):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_segmenter(model_path))),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=False, output_confidence_masks=True))
        self.every = max(1, int(every))
        self._n = 0
        self._ref: tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None = None

    def close(self) -> None:
        """Release the MediaPipe segmenter."""
        if self._seg is not None:
            self._seg.close()
            self._seg = None

    def reset(self) -> None:
        """Forget the stored probability map; the next call of ``prob`` runs the model."""
        self._n, self._ref = 0, None

    def _segment(self, rgb: np.ndarray, rect) -> np.ndarray:
        """Run the model on the crop ``rect`` = (x0, y0, w, h) of a uint8 RGB frame.

        Parts of the crop outside the frame are filled by replicating the border pixels. The
        crop is resized to the model input and the face-skin confidence is resized back.

        Returns:
            (h, w) float32 probability map; zeros if the crop lies outside the frame.
        """
        x0, y0, w, h = rect
        H, W = rgb.shape[:2]
        sub = rgb[max(0, y0):min(H, y0 + h), max(0, x0):min(W, x0 + w)]
        pads = (max(0, -y0), max(0, y0 + h - H), max(0, -x0), max(0, x0 + w - W))
        if sub.size == 0:
            return np.zeros((h, w), np.float32)
        if any(pads):
            sub = cv2.copyMakeBorder(sub, *pads, cv2.BORDER_REPLICATE)
        interp = cv2.INTER_CUBIC if w < INPUT else cv2.INTER_AREA
        inp = np.ascontiguousarray(cv2.resize(sub, (INPUT, INPUT), interpolation=interp))
        res = self._seg.segment(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=inp))
        p = np.asarray(res.confidence_masks[FACE_SKIN].numpy_view(), np.float32).reshape(INPUT, INPUT)
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA if w < INPUT else cv2.INTER_LINEAR)

    def prob(self, rgb: np.ndarray, pts: np.ndarray) -> tuple[int, int, np.ndarray]:
        """Face-skin probability of the face crop of one frame.

        Args:
            rgb: (H, W, 3) RGB frame; values other than uint8 are rounded and clipped to
                0-255.
            pts: (478, 2+) landmarks of the face in pixels.

        Returns:
            (x0, y0, P): the top-left corner of the crop in frame pixels, which may be
            negative, and the float32 probability map P of the crop.
        """
        rgb = rgb if rgb.dtype == np.uint8 else np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        rect = crop_rect(pts, rgb.shape[:2])
        if self._ref is None or self._n % self.every == 0:
            P = self._segment(rgb, rect)
            self._ref = (P, pts[ANCHORS, :2].astype(np.float32), rect)
            self._n += 1
            return rect[0], rect[1], P
        self._n += 1
        # similarity transform (rotation, uniform scale, translation) from the anchor
        # landmarks of the segmented frame to those of the current frame, in frame pixels
        P0, a0, r0 = self._ref
        M, _ = cv2.estimateAffinePartial2D(a0, pts[ANCHORS, :2].astype(np.float32))
        if M is None:
            return rect[0], rect[1], self._segment(rgb, rect)
        # A maps coordinates of the stored crop to coordinates of the current crop:
        # stored crop -> frame (T0), frame -> frame (M), frame -> current crop (T1)
        T0 = np.array([[1, 0, r0[0]], [0, 1, r0[1]], [0, 0, 1]], np.float64)
        T1 = np.array([[1, 0, -rect[0]], [0, 1, -rect[1]], [0, 0, 1]], np.float64)
        A = (T1 @ np.vstack([M, [0, 0, 1]]) @ T0)[:2]
        P = cv2.warpAffine(P0, A, (rect[2], rect[3]), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return rect[0], rect[1], P


def sample(prob: tuple[int, int, np.ndarray], y0: int, x0: int, shape: tuple[int, int]) -> np.ndarray:
    """Read a probability map over a box of the frame.

    Args:
        prob: (x0, y0, P) as returned by ``FaceSkinSegmenter.prob``.
        y0, x0: top-left corner of the box in frame pixels.
        shape: (h, w) of the box.

    Returns:
        (h, w) float32 probabilities over [y0, y0 + h) x [x0, x0 + w); 0 outside the
        segmented crop.
    """
    px, py, P = prob
    h, w = shape
    out = np.zeros((h, w), np.float32)
    ys, xs = y0 - py, x0 - px
    a0, a1 = max(0, ys), min(P.shape[0], ys + h)
    b0, b1 = max(0, xs), min(P.shape[1], xs + w)
    if a1 > a0 and b1 > b0:
        out[a0 - ys:a1 - ys, b0 - xs:b1 - xs] = P[a0:a1, b0:b1]
    return out
