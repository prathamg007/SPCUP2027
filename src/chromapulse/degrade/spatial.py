"""Resolution reduction (C4 low resolution) and simulation of the camera distance.

``fit_size`` and ``resize`` scale a frame to fit a resolution limit with the aspect ratio
kept. Two interpolation methods are used for down-scaling: ``area`` averages the source
pixels that fall into each output pixel, which lowers the pixel noise by the square root of
their number; ``bicubic`` is bicubic interpolation (OpenCV ``INTER_CUBIC``), the
interpolation named in the competition document for this constraint.

``shrink_about`` simulates a larger camera distance: the scene is shrunk about a point and
the frame size is kept, so the face covers fewer pixels while the resolution of the frame
is unchanged. Face size and frame resolution can thus be varied independently.
"""

from __future__ import annotations

import cv2
import numpy as np

_INTERP = {"area": cv2.INTER_AREA, "bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR}


def fit_size(w: int, h: int, max_w: int, max_h: int, even: bool = True) -> tuple[int, int]:
    """Largest size (W, H) with the aspect ratio of (w, h) inside (max_w, max_h).

    The size is never larger than (w, h). With ``even`` both dimensions are rounded down to
    even numbers (minimum 2), as H.264 with 4:2:0 chroma sub-sampling requires.
    """
    s = min(1.0, max_w / w, max_h / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    if even:
        nw, nh = max(2, nw - nw % 2), max(2, nh - nh % 2)
    return nw, nh


def resize(frame: np.ndarray, size: tuple[int, int], method: str = "area") -> np.ndarray:
    """Resize a frame to ``size`` = (W, H) in pixels.

    ``method`` is ``area`` (average of the source pixels under each output pixel),
    ``bicubic`` or ``bilinear``. Area averaging is used for down-scaling only; when either
    dimension grows, ``area`` is replaced by bicubic interpolation. A frame that already
    has the requested size is returned unchanged, without a copy.
    """
    if (frame.shape[1], frame.shape[0]) == tuple(size):
        return frame
    interp = _INTERP[method]
    if method == "area" and (size[0] > frame.shape[1] or size[1] > frame.shape[0]):
        interp = cv2.INTER_CUBIC
    return cv2.resize(frame, tuple(size), interpolation=interp)


def shrink_about(frame: np.ndarray, scale: float, center: tuple[float, float],
                 fill: np.ndarray | None = None) -> np.ndarray:
    """Simulate a more distant camera by shrinking the scene inside an unchanged frame.

    Args:
        frame: image array (H x W x C).
        scale: linear scale factor; values >= 1 return the frame unchanged.
        center: point (x, y) in pixels that keeps its position, typically the face centre.
        fill: colour of the border that the shrunk scene leaves uncovered; the mean colour
            of the frame by default.

    The border is filled with a constant colour and not with a mirrored copy of the
    scene, because mirroring would create additional faces that a face detector would find.
    """
    if scale >= 1.0:
        return frame
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                       interpolation=cv2.INTER_AREA)
    if fill is None:
        fill = frame.reshape(-1, frame.shape[2]).mean(axis=0)
    out = np.empty_like(frame)
    out[:] = np.asarray(fill, dtype=frame.dtype)
    cx, cy = center
    # Top-left corner of the shrunk image for which `center` maps onto itself.
    x0 = int(round(cx - cx * scale))
    y0 = int(round(cy - cy * scale))
    # Paste the part of the shrunk image that lies inside the frame.
    sh, sw = small.shape[:2]
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(w, x0 + sw), min(h, y0 + sh)
    out[ys:ye, xs:xe] = small[ys - y0: ye - y0, xs - x0: xe - x0]
    return out
