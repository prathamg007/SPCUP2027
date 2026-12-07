"""Synthetic ageing-skin perturbation (C6 ageing skin; supplementary only).

The competition document permits synthetic perturbations by image filtering for ageing
skin, as a supplement to recordings of real subjects aged 60 to 70 and above. This module
renders the visible traits of aged skin that affect a camera-based pulse measurement:

- wrinkles: thin dark lines at typical sites (horizontal forehead lines, lines at the
  inner ends of the brows, lines at the outer eye corners, nasolabial folds), drawn along
  curves anchored on landmarks and smoothed with a Gaussian filter, together with a fine
  anisotropic skin texture (white noise filtered with an elongated kernel);
- lower saturation and yellowing of the skin (aged skin shows less haemoglobin colour and
  is more yellow);
- age spots: a few small blotches that are darker and browner than the surrounding skin.

The texture maps are built once, in the geometry of the first frame, and are then carried
with the face by a similarity transform fitted on rigid landmarks, so that the wrinkles
move with the skin. A front end whose region borders move by a fraction of a pixel relative
to the skin then sees the wrinkle contrast as noise in its colour traces; exposing this
sensitivity is the purpose of the perturbation.

The physiological changes of ageing (stiffer arteries, a smaller and differently shaped
pulse) are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..face import mesh
from ..face.regions import skin_region_mask

# Landmarks on rigid parts of the face (nose, forehead, eye corners, cheekbones). The
# similarity transform that carries the texture with the face is fitted on them.
_ANCHORS = [1, 4, 6, 9, 10, 33, 50, 67, 109, 117, 133, 151, 168, 197, 263, 280, 297, 338, 346, 362]

# Wrinkle sites as landmark chains or landmark pairs (right and left of the subject as in
# face/mesh.py). Forehead lines are interpolated between two chains: the row above the
# brows and the row at the hairline.
_FOREHEAD_ROWS = [
    ([70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300], [54, 103, 67, 109, 10, 338, 297, 332, 284]),
]
_GLABELLA = [(55, 8), (285, 8)]          # (inner end of a brow, point between the brows)
_CROWS_FEET = [(33, 130), (263, 359)]    # (eye corner, neighbouring landmark that sets the direction)
_NASOLABIAL = [[129, 203, 206, 216, 212], [358, 423, 426, 436, 432]]


@dataclass(frozen=True)
class AgingStyle:
    """Parameters of the ageing perturbation; every effect scales with ``strength``."""

    strength: float = 1.0          # 0 = none, 1 = pronounced
    wrinkle_depth: float = 0.18    # relative darkening at the centre of a wrinkle line
    texture: float = 0.05          # relative amplitude of the fine skin texture
    desaturate: float = 0.35       # fraction of chroma removed from skin
    yellow: float = 0.04           # blue reduction (relative) for yellowing
    n_spots: int = 6               # number of age spots
    spot_depth: float = 0.12       # relative darkening at the centre of a spot


def _chain(pts: np.ndarray, a: list[int], b: list[int], frac: float, n: int = 40) -> np.ndarray:
    """Polyline (n, 2) interpolated between two landmark chains.

    Each chain is resampled to ``n`` points equally spaced along its length; ``frac`` = 0
    gives chain ``a`` and ``frac`` = 1 chain ``b``.
    """
    def resample(idx):
        p = pts[idx, :2]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.linspace(0, d[-1], n)
        return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]
    return (1 - frac) * resample(a) + frac * resample(b)


def aging_texture(pts: np.ndarray, shape: tuple[int, int], style: AgingStyle,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Texture maps of the ageing perturbation in the geometry of ``pts``.

    Args:
        pts: face landmarks in pixel coordinates.
        shape: frame size (H, W).
        style: perturbation parameters.
        rng: random generator (line jitter, texture noise, spot positions and sizes).

    Returns:
        ``(D, S)``, two float32 maps of shape (H, W) that vanish outside the skin. ``D`` is
        the relative darkening by wrinkles and fine texture (the image is multiplied by
        1 - D; the texture term takes both signs) and ``S`` the darkening by age spots.
        Line widths and filter sizes scale with the inter-ocular distance.
    """
    h, w = shape
    iod = max(mesh.inter_ocular_px(pts), 2.0)
    s = style.strength
    lines = np.zeros((h, w), np.float32)
    thick = max(1, int(round(0.025 * iod)))
    sub = 8                                               # draw with 3 fractional bits
    # Forehead: three lines at 0.25, 0.45 and 0.65 of the way from the brow row to the
    # hairline row, each point displaced at random by 1 % of the inter-ocular distance.
    for a, b in _FOREHEAD_ROWS:
        for frac in (0.25, 0.45, 0.65):
            c = _chain(pts, a, b, frac) + rng.normal(0, 0.01 * iod, (40, 2))
            cv2.polylines(lines, [np.round(c * sub).astype(np.int32)], False, 1.0, thick, cv2.LINE_AA, 3)
    # Glabella: from the inner end of each brow, 60 % of the way to the point between the brows.
    for i, j in _GLABELLA:
        p0, p1 = pts[i, :2], pts[j, :2]
        c = np.linspace(p0, p0 + 0.6 * (p1 - p0), 12)
        cv2.polylines(lines, [np.round(c * sub).astype(np.int32)], False, 0.8, thick, cv2.LINE_AA, 3)
    # Eye corners: three lines fanned at -25, 0 and +25 deg about the direction from the
    # second landmark of the pair to the first, reaching from 0.05 to 0.35 inter-ocular
    # distances from the eye corner.
    for i, j in _CROWS_FEET:
        corner, inner = pts[i, :2], pts[j, :2]
        out = corner - inner
        out /= np.linalg.norm(out) + 1e-9
        for ang in (-25, 0, 25):
            r = np.radians(ang)
            d = np.array([out[0] * np.cos(r) - out[1] * np.sin(r), out[0] * np.sin(r) + out[1] * np.cos(r)])
            c = np.linspace(corner + 0.05 * iod * d, corner + 0.35 * iod * d, 10)
            cv2.polylines(lines, [np.round(c * sub).astype(np.int32)], False, 0.8, thick, cv2.LINE_AA, 3)
    # Nasolabial folds: one line per side along its landmark chain, one pixel thicker.
    for chain in _NASOLABIAL:
        c = pts[chain, :2]
        cv2.polylines(lines, [np.round(c * sub).astype(np.int32)], False, 1.0, thick + 1, cv2.LINE_AA, 3)
    # Soften the lines and normalise the map to a peak of 1.
    lines = cv2.GaussianBlur(lines, (0, 0), sigmaX=max(0.6, 0.012 * iod))
    lines /= max(lines.max(), 1e-6)
    # Fine oriented texture: white noise filtered with a kernel that is k pixels long
    # (8 % of the inter-ocular distance, odd, at least 3) along the image rows and 3 pixels
    # across, normalised to unit standard deviation.
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    k = max(3, int(round(0.08 * iod)) | 1)
    kern = cv2.getGaussianKernel(k, k / 3.0) @ np.ones((1, 3), np.float32) / 3.0
    tex = cv2.filter2D(noise, -1, kern.T)
    tex /= max(tex.std(), 1e-6)
    # Skin mask with a border softened by a Gaussian of 1 pixel. The texture is clipped at
    # 2.5 standard deviations and scaled to [-1, 1] before it is weighted.
    skin = cv2.GaussianBlur(skin_region_mask(pts, shape).astype(np.float32), (0, 0), 1.0)
    D = skin * s * (style.wrinkle_depth * lines + style.texture * np.clip(tex, -2.5, 2.5) / 2.5)
    # Age spots: discs with a radius of 3-7 % of the inter-ocular distance, centred near
    # randomly chosen landmarks of the forehead and malar regions, with softened borders.
    S = np.zeros((h, w), np.float32)
    cand = sum((mesh.ROI_POLYGONS[n] for n in ("medial_forehead", "left_malar", "right_malar",
                                               "left_lateral_forehead", "right_lateral_forehead")), [])
    for _ in range(style.n_spots):
        c = pts[rng.choice(cand), :2] + rng.normal(0, 0.05 * iod, 2)
        r = rng.uniform(0.03, 0.07) * iod
        cv2.circle(S, (int(round(c[0] * sub)), int(round(c[1] * sub))), int(round(r * sub)), 1.0,
                   -1, cv2.LINE_AA, 3)
    S = cv2.GaussianBlur(S, (0, 0), sigmaX=max(0.5, 0.01 * iod)) * skin * s * style.spot_depth
    return D, S


class SkinAger:
    """Applies an ``AgingStyle`` to the frames of a clip, given the landmarks of each frame.

    The first call builds the texture maps in the geometry of that frame. Each later call
    fits a similarity transform (translation, rotation, uniform scale) from the reference
    positions of the rigid landmarks to their current positions and warps the maps with it;
    if the fit fails, the maps are used unwarped. Desaturation and yellowing follow the
    skin mask of the current frame.
    """

    def __init__(self, style: AgingStyle, seed: int = 0):
        self.style = style
        self.rng = np.random.default_rng(seed)
        self._ref: np.ndarray | None = None
        self._D = self._S = None

    def __call__(self, frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Return the aged copy of an RGB uint8 frame (H x W x 3) with landmarks ``pts``."""
        h, w = frame.shape[:2]
        if self._ref is None:
            self._ref = pts[:, :2].copy()
            self._D, self._S = aging_texture(pts, (h, w), self.style, self.rng)
            D, S = self._D, self._S
        else:
            M, _ = cv2.estimateAffinePartial2D(self._ref[_ANCHORS].astype(np.float32),
                                               pts[_ANCHORS, :2].astype(np.float32))
            if M is None:
                D, S = self._D, self._S
            else:
                D = cv2.warpAffine(self._D, M, (w, h), flags=cv2.INTER_LINEAR)
                S = cv2.warpAffine(self._S, M, (w, h), flags=cv2.INTER_LINEAR)
        st = self.style
        img = frame.astype(np.float32)
        skin = cv2.GaussianBlur(skin_region_mask(pts, (h, w)).astype(np.float32), (0, 0), 1.0)
        a = st.strength * skin[..., None]
        # Luminance with the Rec. 709 weights; each channel is moved towards it.
        lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        img = img + a * st.desaturate * (lum[..., None] - img)          # less chroma
        img[..., 2] *= 1 - st.strength * st.yellow * skin              # yellowing
        img *= (1 - D)[..., None]
        # Spots attenuate red least and blue most, which makes them brown.
        img *= 1 - S[..., None] * np.array([0.8, 1.0, 1.3], np.float32)  # brownish spots
        return np.clip(np.round(img), 0, 255).astype(np.uint8)


def age_clip(frames, pts_list, style: AgingStyle | None = None, seed: int = 0) -> list:
    """Apply the ageing perturbation to a clip.

    ``frames`` are RGB uint8 frames and ``pts_list`` the landmarks of each frame;
    ``style`` defaults to ``AgingStyle()``. Returns the list of aged frames.
    """
    ager = SkinAger(style or AgingStyle(), seed)
    return [ager(f, p) for f, p in zip(frames, pts_list)]

