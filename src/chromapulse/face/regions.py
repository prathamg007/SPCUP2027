"""Rasterisation of landmark polygons into pixel masks.

A polygon is given by a list of landmark indices into the (478, 2+) landmark array of a face,
in pixels of the frame.

- ``polygon_mask`` and ``polygon_weights`` rasterise one polygon inside its bounding box only
  and return (y0, x0, mask), so that the caller indexes the frame with a small slice. A
  full-frame mask per region and per frame would dominate the cost of the front end.
  ``polygon_weights`` is the anti-aliased form used for the colour traces of the regions of
  interest (ROIs) in ``face/roi_extractor.py``.
- ``skin_region_mask`` gives the full-frame skin area of a face (face oval without eyes,
  brows, lips and nostrils) and is used by the ageing-skin simulation.
- ``face_mask_polygon`` gives the outline of the simulated face mask (constraint C7, masks)
  used by ``degrade/mask.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import mesh

# non-skin outlines removed from the face oval by skin_region_mask
_EXCLUDE = (mesh.RIGHT_EYE_AREA, mesh.LEFT_EYE_AREA, mesh.RIGHT_BROW, mesh.LEFT_BROW,
            mesh.LIPS_OUTER, mesh.NOSTRILS)


def _poly(pts: np.ndarray, idx: list[int]) -> np.ndarray:
    """(K, 2) int32 pixel coordinates (x, y) of the landmarks ``idx``, rounded."""
    return np.round(pts[idx, :2]).astype(np.int32)


def polygon_mask(pts: np.ndarray, idx: list[int], shape: tuple[int, int]
                 ) -> tuple[int, int, np.ndarray]:
    """Binary mask of one landmark polygon, cropped to its bounding box.

    Args:
        pts: (478, 2+) landmarks in pixels.
        idx: landmark indices of the polygon, in order.
        shape: (height, width) of the frame; the bounding box is clipped to it.

    Returns:
        (y0, x0, mask): the top-left corner of the bounding box in the frame and a bool mask
        of the box. The mask is empty, shape (0, 0), if the polygon lies outside the frame.
    """
    h, w = shape
    poly = _poly(pts, idx)
    x0, y0 = np.clip(poly.min(axis=0), 0, [w, h])
    x1, y1 = np.clip(poly.max(axis=0) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return int(y0), int(x0), np.zeros((0, 0), dtype=bool)
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(m, [poly - [x0, y0]], 1)
    return int(y0), int(x0), m.astype(bool)


def polygon_weights(pts: np.ndarray, idx: list[int], shape: tuple[int, int], ss: int = 4
                    ) -> tuple[int, int, np.ndarray]:
    """Anti-aliased mask of one landmark polygon, cropped to its bounding box.

    The weight of a pixel is the fraction of its area that lies inside the polygon, estimated
    on a grid of ``ss`` x ``ss`` samples per pixel. The polygon vertices keep their sub-pixel
    positions.

    With a binary mask the mean colour of a region jumps whenever sub-pixel head motion moves
    a boundary pixel into or out of the region; on a 20 px face this noise exceeds the pulse.
    With fractional weights the mean is a continuous function of the landmark positions.

    Args:
        pts: (478, 2+) landmarks in pixels.
        idx: landmark indices of the polygon, in order.
        shape: (height, width) of the frame; the bounding box is clipped to it.
        ss: supersampling factor per axis.

    Returns:
        (y0, x0, weights): the top-left corner of the bounding box in the frame and a float32
        array of weights in [0, 1]. The array is empty, shape (0, 0), if the polygon lies
        outside the frame.
    """
    h, w = shape
    poly = pts[idx, :2]
    x0, y0 = np.clip(np.floor(poly.min(axis=0)).astype(int), 0, [w, h])
    x1, y1 = np.clip(np.ceil(poly.max(axis=0)).astype(int) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return int(y0), int(x0), np.zeros((0, 0), dtype=np.float32)
    big = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    # Vertex coordinates on the supersampled grid, in fixed point with 3 fractional bits
    # (factor 8, matching shift=3). Pixel (i, j) covers [j, j+1) x [i, i+1) in frame
    # coordinates.
    v = np.round((poly - [x0, y0]) * ss * 8).astype(np.int32)
    cv2.fillPoly(big, [v], 1, lineType=cv2.LINE_8, shift=3)
    # average each ss x ss block of samples to obtain the coverage of one pixel
    wts = big.reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3)).astype(np.float32)
    return int(y0), int(x0), wts


def skin_region_mask(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Full-frame bool mask of the facial skin: face oval without eyes, brows, lips and
    nostrils. ``shape`` is (height, width) of the frame."""
    m = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(m, [_poly(pts, mesh.FACE_OVAL)], 1)
    for idx in _EXCLUDE:
        cv2.fillPoly(m, [_poly(pts, idx)], 0)
    return m.astype(bool)


def face_mask_polygon(pts: np.ndarray, drop: float = 0.0) -> np.ndarray:
    """Outline of a simulated face mask as a (K, 2) polygon in pixels.

    The upper edge is ``mesh.MASK_TOP``, shifted down along the vertical axis of the face by
    ``drop`` inter-ocular distances: 0 gives a high edge directly under the eyes, as of a
    respirator mask; about 0.5 gives a low surgical mask that rests on the tip of the nose.
    The lower edge follows the face oval (``mesh.MASK_BOTTOM`` without its two end points,
    which coincide with the ends of the upper edge).
    """
    r = pts[list(mesh.RIGHT_EYE_CORNERS), :2].mean(axis=0)
    l = pts[list(mesh.LEFT_EYE_CORNERS), :2].mean(axis=0)
    horiz = (l - r) / max(np.hypot(*(l - r)), 1e-6)
    # unit vector perpendicular to the eye axis, oriented from the nose bridge to the chin
    down = np.array([-horiz[1], horiz[0]])
    if down @ (pts[mesh.CHIN, :2] - pts[mesh.NOSE_BRIDGE, :2]) < 0:
        down = -down
    iod = np.hypot(*(l - r))
    top = pts[mesh.MASK_TOP, :2] + down * drop * iod
    bottom = pts[mesh.MASK_BOTTOM[1:-1], :2]
    return np.vstack([top, bottom])
