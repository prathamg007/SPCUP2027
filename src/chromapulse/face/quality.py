"""Per-frame quality cues of the face, used to weight the regions of interest (ROIs).

All cues are computed from the frame and the tracked 478-point landmarks, without an
additional model, at a cost that is small compared with landmarking. ``roi_extractor.py``
evaluates them for every frame and stores them with the colour traces.

- **Illumination and noise (constraint C1, low light).** ``luma`` is the mean Rec. 709 luma
  (0-255) of the pooled forehead and malar skin pixels. ``noise`` is the standard deviation
  of the pixel noise (0-255 units), obtained with a Laplacian-based noise estimator: the
  3 x 3 mask N = [1 -2 1; -2 4 -2; 1 -2 1] cancels smooth shading and passes white noise
  with a gain of sqrt(36) = 6, so that sigma = 1.4826 x median(|N * I|) / 6 over the skin
  pixels. The median prevents wrinkles, brow edges and mask borders from inflating the
  estimate. Low light raises the noise relative to the luma (shot noise and amplified read
  noise); the ratio noise / luma is therefore the low-light cue of the chrominance branch.
- **Head pose.** Yaw, pitch and roll in degrees, from an orthonormal frame built on the 3-D
  landmarks (the eye axis and the chin-forehead axis).
- **Expression.** Activations in [0, 1] for mouth opening, smile, brow raise and brow furrow.
  They are derived from landmark distances, in units of the inter-ocular distance, relative
  to a slowly adapting baseline of the subject, so that a change (as in talking) is measured
  and not a face that rests with an open mouth or a wide smile. When the landmarker provides
  blendshape scores, these are used instead. ``roi_expression`` maps the activations onto
  the regions that each expression disturbs.
- **Region motion.** The mean frame-to-frame displacement of the polygon vertices of each
  region, in face widths per second. Talking moves the lower cheeks, a landmark error moves
  a single region, and a head turn moves the lateral regions most.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import mesh

# noise-estimation mask N: the difference of two Laplacian masks; the sum of its squared
# coefficients is 36
_LAPLACE_DIFF = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
# Rec. 709 luma coefficients for R, G, B
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of RGB values: an array of shape (..., 3) gives one of shape (...)."""
    return np.asarray(rgb, np.float64) @ _LUMA


def noise_response(gray: np.ndarray) -> np.ndarray:
    """Normalised response |N * I| / 6 of the noise-estimation mask on a grey-level image.

    For white noise of standard deviation sigma the response has the distribution of the
    absolute value of that noise, with median sigma / 1.4826. The result has the shape of
    ``gray`` (reflected border).
    """
    return np.abs(cv2.filter2D(gray.astype(np.float32), -1, _LAPLACE_DIFF,
                               borderType=cv2.BORDER_REFLECT)) / 6.0


def noise_sigma(resp: np.ndarray) -> float:
    """Noise standard deviation from response values of ``noise_response``.

    Returns 1.4826 x the median of the finite values, or nan for fewer than 16 values.
    """
    resp = resp[np.isfinite(resp)]
    return float(1.4826 * np.median(resp)) if resp.size >= 16 else float("nan")


def laplacian_noise_sigma(gray: np.ndarray) -> float:
    """Noise standard deviation of a whole grey-level image.

    Median variant of the Laplacian-based noise estimator; the outermost rows and columns
    are left out.
    """
    return noise_sigma(noise_response(gray)[1:-1, 1:-1].ravel())


# ----------------------------------------------------------------------------- head pose
def _face_axes(p3: np.ndarray) -> np.ndarray:
    """Orthonormal axes of the face from (478, 3) landmarks, as the rows of a (3, 3) array.

    Row 0 is the face x axis (from the subject's right eye to the left eye), row 1 the y axis
    (from the chin to the forehead, made orthogonal to x) and row 2 the z axis x cross y,
    the face normal. The components are in image coordinates: x to the right, y downwards,
    z away from the camera, as MediaPipe gives it.
    """
    r = p3[list(mesh.RIGHT_EYE_CORNERS)].mean(axis=0)
    l = p3[list(mesh.LEFT_EYE_CORNERS)].mean(axis=0)
    x = l - r
    x /= np.linalg.norm(x) + 1e-12
    up = p3[mesh.FOREHEAD_TOP] - p3[mesh.CHIN]
    y = up - x * (up @ x)
    y /= np.linalg.norm(y) + 1e-12
    z = np.cross(x, y)
    return np.stack([x, y, z])


# Pitch of a frontal, level face in this construction; it is subtracted from the measured
# pitch. The value 0 applies no offset.
_PITCH0_DEG = 0.0


def head_pose(pts: np.ndarray) -> tuple[float, float, float]:
    """Head pose (yaw, pitch, roll) in degrees from (478, 3) landmarks.

    All three angles are zero for a frontal, upright face. With the depth convention of
    MediaPipe (z increases away from the camera), the signs are:

    - yaw > 0: the face normal turns towards the left side of the image (the subject's
      right);
    - pitch > 0: the face normal turns towards the bottom of the image (chin towards the
      chest);
    - roll > 0: the eye line tilts clockwise in the image.

    Returns (nan, nan, nan) if the landmarks have no depth column or are not finite.
    """
    if pts.shape[1] < 3 or not np.all(np.isfinite(pts[:, :3])):
        return (float("nan"),) * 3
    A = _face_axes(np.asarray(pts[:, :3], np.float64))
    x, y, z = A
    # z is the face normal; for a frontal face it points along -z of the image coordinates,
    # i.e. towards the camera
    yaw = float(np.degrees(np.arctan2(-z[0], -z[2])))
    pitch = float(np.degrees(np.arctan2(z[1], np.hypot(z[0], z[2])))) - _PITCH0_DEG
    roll = float(np.degrees(np.arctan2(x[1], x[0])))
    return yaw, pitch, roll


# ----------------------------------------------------------------------------- expression
EXPRESSIONS = ("mouth_open", "smile", "brow_raise", "brow_furrow")
# Change of each geometric feature (_geom_features) that gives an activation of 1: an
# absolute change of 0.25 inter-ocular distances for the mouth opening, and a relative
# change of 10 %, 10 % and 8 % of the baseline for mouth width, brow height and brow
# separation.
_GEOM_SCALE = {"mouth_open": 0.25, "smile": 0.10, "brow_raise": 0.10, "brow_furrow": 0.08}

# Region -> {expression: weight}: the expressions that disturb each region and the weight of
# their activation. A region that is not listed receives no penalty.
ROI_EXPRESSION_MAP: dict[str, dict[str, float]] = {
    "glabella": {"brow_furrow": 1.0, "brow_raise": 0.5},
    "medial_forehead": {"brow_raise": 1.0, "brow_furrow": 0.5},
    "right_lateral_forehead": {"brow_raise": 1.0},
    "left_lateral_forehead": {"brow_raise": 1.0},
    "right_malar": {"smile": 1.0, "mouth_open": 0.5},
    "left_malar": {"smile": 1.0, "mouth_open": 0.5},
    "right_lower_cheek": {"mouth_open": 1.0, "smile": 1.0},
    "left_lower_cheek": {"mouth_open": 1.0, "smile": 1.0},
}

# Expression -> (MediaPipe blendshape names, gain): the activation is the gain times the
# largest of the listed scores, limited to 1.
_BLENDSHAPE_MAP = {
    "mouth_open": (("jawOpen",), 1.0),
    "smile": (("mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight"), 1.0),
    "brow_raise": (("browInnerUp", "browOuterUpLeft", "browOuterUpRight"), 1.0),
    "brow_furrow": (("browDownLeft", "browDownRight"), 1.0),
}


def _geom_features(pts: np.ndarray) -> np.ndarray:
    """Four landmark distances in units of the inter-ocular distance.

    In order: mouth opening (inner lips 13-14), mouth width (corners 61-291), brow height
    (brow tops 105 and 334 above the upper lids 159 and 386, mean of both sides) and brow
    separation (inner brow ends 55-285).
    """
    iod = max(mesh.inter_ocular_px(pts), 1e-6)
    p = pts[:, :2]
    d = lambda a, b: float(np.hypot(*(p[a] - p[b]))) / iod   # noqa: E731
    return np.array([d(13, 14), d(61, 291), 0.5 * (d(105, 159) + d(334, 386)), d(55, 285)])


class ExpressionMeter:
    """Expression activations of one subject, frame by frame.

    Without blendshapes, the landmark distances of ``_geom_features`` are compared with a
    baseline of the subject, an exponential moving average with a time constant of about
    ``baseline_s`` seconds. A resting face with a wide mouth or high brows therefore gives no
    activation. With blendshapes the scores of MediaPipe are used directly and the baseline
    is not updated.

    Args:
        fps: frame rate in Hz at which the meter is called.
        baseline_s: time constant of the baseline in seconds.
    """

    def __init__(self, fps: float = 10.0, baseline_s: float = 30.0):
        self.a = 1.0 / max(1.0, baseline_s * fps)
        self.base: np.ndarray | None = None

    def reset(self) -> None:
        """Discard the baseline (new subject)."""
        self.base = None

    def __call__(self, pts: np.ndarray, blendshapes: dict | None = None) -> np.ndarray:
        """Activations of one frame.

        Args:
            pts: (478, 2+) landmarks in pixels.
            blendshapes: blendshape scores by name from the landmarker, or None.

        Returns:
            (4,) activations in [0, 1], in the order of ``EXPRESSIONS``.
        """
        if blendshapes:
            out = []
            for name in EXPRESSIONS:
                keys, gain = _BLENDSHAPE_MAP[name]
                out.append(min(1.0, gain * max(float(blendshapes.get(k, 0.0)) for k in keys)))
            return np.array(out)
        g = _geom_features(pts)
        if self.base is None:
            self.base = g.copy()
        self.base = (1 - self.a) * self.base + self.a * g
        # Mouth: a change in either direction from the usual opening of the subject counts,
        # since talking opens and closes the mouth. A mouth that is held open does not move
        # the cheeks and is absorbed by the baseline. The other three features count in one
        # direction only: wider mouth, higher brows, brows closer together.
        mouth_open = abs(g[0] - self.base[0]) / _GEOM_SCALE["mouth_open"]
        smile = (g[1] / self.base[1] - 1.0) / _GEOM_SCALE["smile"]
        raise_ = (g[2] / self.base[2] - 1.0) / _GEOM_SCALE["brow_raise"]
        furrow = (1.0 - g[3] / self.base[3]) / _GEOM_SCALE["brow_furrow"]
        return np.clip(np.array([mouth_open, smile, raise_, furrow]), 0.0, 1.0)


def roi_expression(act: np.ndarray, names) -> np.ndarray:
    """Disturbance of each region by the facial expression.

    Args:
        act: (4,) activations in the order of ``EXPRESSIONS``.
        names: region names.

    Returns:
        (len(names),) values in [0, 1]: for each region the largest weighted activation of
        ``ROI_EXPRESSION_MAP``, and 0 for a region that is not listed there.
    """
    a = dict(zip(EXPRESSIONS, act))
    out = np.zeros(len(names))
    for i, n in enumerate(names):
        m = ROI_EXPRESSION_MAP.get(n, {})
        out[i] = min(1.0, max((w * a[k] for k, w in m.items()), default=0.0))
    return out


# ----------------------------------------------------------------------------- motion
def roi_motion(pts: np.ndarray, prev: np.ndarray | None, dt: float, names) -> np.ndarray:
    """Speed of each region between two frames, in face widths per second.

    Args:
        pts: (478, 2+) landmarks of the current frame in pixels.
        prev: landmarks of the previous frame, or None.
        dt: time between the two frames in seconds.
        names: region names.

    Returns:
        (len(names),) mean displacement of the polygon vertices of each region, divided by
        the face width and by ``dt``. All values are nan if there is no previous frame or
        ``dt`` is not positive; the value of an unknown region name is nan.
    """
    if prev is None or dt <= 0 or prev.shape != pts.shape:
        return np.full(len(names), np.nan)
    fw = max(mesh.face_width_px(pts), 1.0)
    d = np.linalg.norm(pts[:, :2] - prev[:, :2], axis=1)
    return np.array([d[mesh.ROI_POLYGONS[n]].mean() if n in mesh.ROI_POLYGONS else np.nan
                     for n in names]) / fw / dt
