"""Synthetic face masks drawn from the landmark mesh (C7 masks).

Geometry. The outline of the mask is ``face.regions.face_mask_polygon``: its top edge runs
under the eyes and over the nose bridge, lowered by ``drop`` x inter-ocular distance, and
its lower edge follows the jaw line. The polygon is filled and its border is softened with
a Gaussian of sigma = max(0.5, 0.02 x inter-ocular distance) pixels. The result is the
opacity with which the mask replaces the frame.

Appearance. A style (surgical, cloth or N95) sets the colour and the texture. The texture
is generated in face coordinates (origin at the nose bridge, unit = inter-ocular distance,
axes along and perpendicular to the eye line), so it moves and scales with the head. A
texture fixed in image coordinates would slide over the moving mask, an artefact that the
front end could exploit.

Randomness. All random parameters of a mask (colour, height of the top edge, texture
frequency and phase) are fixed once per clip by ``MaskStyle.sample``, so the mask looks the
same in every frame of a clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..face import mesh
from ..face.regions import face_mask_polygon

STYLES = ("surgical", "cloth", "n95")

# RGB colours from which a surgical mask and an N95 mask take theirs.
_SURGICAL_COLOURS = [(160, 200, 230), (235, 240, 245), (120, 170, 210), (40, 45, 50),
                     (230, 180, 200)]
_N95_COLOURS = [(235, 235, 230), (220, 215, 205)]


@dataclass(frozen=True)
class MaskStyle:
    """Appearance of one mask, constant over a clip."""

    kind: str                   # one of STYLES
    colour: tuple[int, int, int]  # base colour (RGB, 0-255)
    drop: float                 # lowering of the top edge in inter-ocular distances
    pleats: int                 # surgical: number of horizontal folds
    texture_amp: float          # relative brightness modulation of the texture
    texture_freq: float         # cloth and N95: texture frequency (cycles per inter-ocular distance)
    seed: int                   # seed of the texture phases

    @classmethod
    def sample(cls, kind: str, rng: np.random.Generator, drop: float | None = None) -> "MaskStyle":
        """Draw the style of a mask of the given kind.

        ``drop`` fixes the lowering of the top edge; with ``None`` it is drawn uniformly
        from the range of the kind. The parameters per kind are:

        - ``surgical``: one of five colours, drop 0.05-0.35, 3 or 4 pleats, texture
          amplitude 0.10;
        - ``n95``: one of two off-white colours, drop 0-0.15, texture amplitude 0.05 at
          6 cycles per inter-ocular distance;
        - ``cloth``: a random colour (each channel 20-234), drop 0.05-0.4, texture
          amplitude 0.18 at 2-8 cycles per inter-ocular distance.
        """
        if kind not in STYLES:
            raise ValueError(f"unknown mask style {kind}; choose from {STYLES}")
        if kind == "surgical":
            colour = _SURGICAL_COLOURS[rng.integers(len(_SURGICAL_COLOURS))]
            d = rng.uniform(0.05, 0.35) if drop is None else drop
            return cls(kind, colour, d, int(rng.integers(3, 5)), 0.10, 0.0, int(rng.integers(1 << 30)))
        if kind == "n95":
            colour = _N95_COLOURS[rng.integers(len(_N95_COLOURS))]
            d = rng.uniform(0.0, 0.15) if drop is None else drop
            return cls(kind, colour, d, 0, 0.05, 6.0, int(rng.integers(1 << 30)))
        colour = tuple(int(c) for c in rng.integers(20, 235, 3))
        d = rng.uniform(0.05, 0.4) if drop is None else drop
        return cls(kind, colour, d, 0, 0.18, float(rng.uniform(2, 8)), int(rng.integers(1 << 30)))


def _face_frame(pts: np.ndarray):
    """Face coordinate frame from the landmarks ``pts`` (pixel coordinates).

    Returns ``(origin, ex, ey, iod)``: the nose bridge, the unit vector along the eye line
    (from the subject's right eye to the left eye), the unit vector perpendicular to it
    that points towards the chin, and the inter-ocular distance in pixels.
    """
    r = pts[list(mesh.RIGHT_EYE_CORNERS), :2].mean(axis=0)
    l = pts[list(mesh.LEFT_EYE_CORNERS), :2].mean(axis=0)
    iod = max(float(np.hypot(*(l - r))), 1e-6)
    ex = (l - r) / iod
    ey = np.array([-ex[1], ex[0]])
    if ey @ (pts[mesh.CHIN, :2] - pts[mesh.NOSE_BRIDGE, :2]) < 0:
        ey = -ey
    origin = pts[mesh.NOSE_BRIDGE, :2]
    return origin, ex, ey, iod


def mask_alpha(pts: np.ndarray, shape: tuple[int, int], style: MaskStyle) -> np.ndarray:
    """Opacity of the mask (float32, 0-1, H x W) in a frame of ``shape`` = (H, W)."""
    poly = np.round(face_mask_polygon(pts, style.drop)).astype(np.int32)
    a = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [poly], 255)
    _, _, _, iod = _face_frame(pts)
    # The width of the soft border scales with the face.
    sigma = max(0.5, 0.02 * iod)
    return cv2.GaussianBlur(a.astype(np.float32) / 255.0, (0, 0), sigma)


def render_mask(frame: np.ndarray, pts: np.ndarray, style: MaskStyle) -> np.ndarray:
    """Draw the mask onto an RGB uint8 frame (H x W x 3) and return a new frame.

    ``pts`` are the face landmarks of the frame in pixel coordinates. The input frame is
    not modified.
    """
    h, w = frame.shape[:2]
    alpha = mask_alpha(pts, (h, w), style)
    ys, xs = np.nonzero(alpha > 1e-3)
    if ys.size == 0:
        return frame.copy()
    # The texture is computed only inside the bounding box of the mask.
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    origin, ex, ey, iod = _face_frame(pts)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - origin[0], yy - origin[1]
    u = (dx * ex[0] + dy * ex[1]) / iod          # across the face
    v = (dx * ey[0] + dy * ey[1]) / iod          # down the face
    tex = np.ones_like(u)
    # The generator is seeded by the style, so the phases are the same in every frame.
    rng = np.random.default_rng(style.seed)
    if style.kind == "surgical":
        # horizontal pleats: `pleats` periods over 1.6 inter-ocular distances down the face
        tex += style.texture_amp * np.sin(2 * np.pi * v * style.pleats / 1.6 + rng.uniform(0, 6.3))
    elif style.kind == "cloth":
        # weave: product of a sinusoid across the face and one down the face
        ph1, ph2 = rng.uniform(0, 6.3, 2)
        tex += style.texture_amp * (np.sin(2 * np.pi * style.texture_freq * u + ph1)
                                    * np.sin(2 * np.pi * style.texture_freq * v + ph2))
    else:  # n95: fine diagonal texture and a faint darker seam down the middle
        tex += style.texture_amp * np.sin(2 * np.pi * style.texture_freq * (u + v))
        tex -= 0.08 * np.exp(-(u / 0.05) ** 2)
    # Soft shading of the curved surface: darker towards the jaw and towards the sides.
    tex *= 1.0 - 0.15 * np.clip(v - 0.6, 0, 1.5) - 0.12 * np.clip(np.abs(u) - 0.8, 0, 1.0)
    colour = np.asarray(style.colour, np.float32)
    mask_rgb = np.clip(tex[..., None] * colour[None, None, :], 0, 255)
    out = frame.astype(np.float32)
    a = alpha[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = (1 - a) * out[y0:y1, x0:x1] + a * mask_rgb
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def lower_face_coverage(pts: np.ndarray, shape: tuple[int, int], style: MaskStyle) -> float:
    """Fraction (0-1) of the lower face that the mask covers in a frame of ``shape``.

    The lower face is the part of the face oval below the line through the nose bridge
    parallel to the eye line. A pixel counts as covered where the opacity of the mask
    exceeds 0.5. The competition document asks for a coverage of at least 40 % under C7.
    """
    oval = np.zeros(shape, np.uint8)
    cv2.fillPoly(oval, [np.round(pts[mesh.FACE_OVAL, :2]).astype(np.int32)], 1)
    origin, ex, ey, iod = _face_frame(pts)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    below = ((xx - origin[0]) * ey[0] + (yy - origin[1]) * ey[1]) > 0
    lower = (oval > 0) & below
    covered = mask_alpha(pts, shape, style) > 0.5
    n = lower.sum()
    return float((covered & lower).sum() / n) if n else 0.0
