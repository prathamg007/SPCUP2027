"""Individual typology angle (ITA) from skin colour, for reporting by skin-tone group.

Constraint C2 of the competition (skin tone) requires accuracy to be reported per skin-tone
group, with the group derived from CIELAB colour. The module converts a mean sRGB skin
colour to CIELAB with the D65 white point (the conversion of MATLAB ``rgb2lab``) and
computes

    ITA = atan((L* - 50) / b*)   in degrees.

The angle is evaluated with the two-argument arctangent, which gives the same value for
b* > 0, the case of skin colours. ITA is mapped to six categories with the thresholds in
common use in dermatology (55, 41, 28, 10 and -30 deg), each paired with the approximate
Fitzpatrick type.

The colour comes from the forehead regions of the subject (``face/skin_tone.py``). Camera
white balance and illumination shift ITA; it is therefore a proxy for skin tone within one
recording set-up, not a dermatological measurement.
"""

from __future__ import annotations

import numpy as np

from ..degrade.lowlight import srgb_to_linear

# Linear sRGB -> CIE XYZ matrix and the D65 reference white.
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])

CATEGORIES = [  # (lower bound in deg, exclusive; name; approximate Fitzpatrick type)
    (55.0, "very light", "I"),
    (41.0, "light", "II"),
    (28.0, "intermediate", "III"),
    (10.0, "tan", "IV"),
    (-30.0, "brown", "V"),
    (-np.inf, "dark", "VI"),
]


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB to CIELAB with the D65 white point.

    ``rgb`` has shape (..., 3) with values in 0-255. Returns an array of the same shape
    holding (L*, a*, b*).
    """
    lin = srgb_to_linear(np.asarray(rgb, np.float64) / 255.0)
    xyz = lin @ _M.T / _WHITE
    # CIE constants of the piecewise cube-root function: linear below eps, cube root above.
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ita_degrees(rgb_mean: np.ndarray) -> float:
    """Return the ITA in degrees of one sRGB colour ``rgb_mean`` (shape (3,), 0-255)."""
    L, _, b = rgb_to_lab(np.asarray(rgb_mean, np.float64))
    return float(np.degrees(np.arctan2(L - 50.0, b)))


def ita_category(ita: float) -> tuple[str, str]:
    """Map an ITA in degrees to (category name, approximate Fitzpatrick type).

    A category applies when the angle is strictly above its lower bound. A non-finite
    angle gives ("unknown", "?").
    """
    if not np.isfinite(ita):
        return "unknown", "?"
    for lo, name, fitz in CATEGORIES:
        if ita > lo:
            return name, fitz
    return CATEGORIES[-1][1], CATEGORIES[-1][2]
