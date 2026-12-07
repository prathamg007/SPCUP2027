"""Low-light simulation (C1 low light), with two models.

Sensor model (``low_light``; ``lux_model='camera'``). The frame is converted from sRGB to
linear light and expressed as an electron count, so that the noise level is a physical
parameter (the electrons collected for a white pixel) and not an arbitrary variance:

    e    = linear(frame) x attenuation x full_well_e      expected electrons per pixel
    n    = Poisson(e) + Normal(0, read_noise_e)           photon shot noise and read noise
    gain = attenuation ^ (-ae_compensation)               partial auto-exposure
    out  = sRGB(n / full_well_e x gain)                   clipped and quantised to 8 bits

The gain is applied after the noise, so auto-exposure amplifies the noise as it does in a
camera. With ``ae_compensation`` = 0 the image only becomes darker; with 1 the mean
brightness is restored and the noise is amplified most.

Suggested recipe (``low_light_rules``; ``lux_model='rules_poisson'`` or
``'rules_gaussian'``). This is the low-light simulation suggested in the competition
document: the 8-bit values are multiplied by the gain ``attenuation`` and noise is then
added in the 8-bit domain, either Poisson noise (each value is taken as a photon count) or
Gaussian noise of fixed variance. Neither a gamma conversion nor a camera gain is applied,
so the image stays dark.

Both functions draw from the random generator passed to them, which makes a rendering
reproducible from its seed.
"""

from __future__ import annotations

import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB decoding: encoded values in [0, 1] (clipped) to linear light in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """sRGB encoding: linear light in [0, 1] (clipped) to encoded values in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def low_light(frame: np.ndarray, attenuation: float, rng: np.random.Generator,
              full_well_e: float = 4000.0, read_noise_e: float = 4.0,
              ae_compensation: float = 0.7) -> np.ndarray:
    """Apply the sensor model of low light to an RGB uint8 frame.

    Args:
        frame: RGB uint8 array (H x W x 3).
        attenuation: scene light factor in (0, 1], e.g. 50/300 for 300 -> 50 lux.
        rng: random generator for the noise.
        full_well_e: electrons collected for a white pixel at the original light level.
        read_noise_e: standard deviation of the Gaussian read noise in electrons.
        ae_compensation: fraction, on a logarithmic scale, of the light loss that the
            camera gain undoes: 0 = no gain (darker image), 1 = brightness fully restored.

    Returns:
        The degraded RGB uint8 frame of the same shape.
    """
    if not (0 < attenuation <= 1):
        raise ValueError("attenuation must be in (0, 1]")
    lin = srgb_to_linear(frame.astype(np.float32) / 255.0)
    electrons = lin * attenuation * full_well_e
    # Shot noise is Poisson in the electron count; read noise is additive and Gaussian.
    noisy = rng.poisson(np.maximum(electrons, 0)).astype(np.float32)
    noisy += rng.normal(0.0, read_noise_e, noisy.shape).astype(np.float32)
    # The gain acts on the noisy signal, so the noise is amplified together with the image.
    gain = attenuation ** (-ae_compensation)
    lin_out = noisy / full_well_e * gain
    return np.clip(np.round(linear_to_srgb(lin_out) * 255.0), 0, 255).astype(np.uint8)


def low_light_rules(frame: np.ndarray, attenuation: float, rng: np.random.Generator,
                    noise: str = "poisson", gaussian_var: float = 0.01) -> np.ndarray:
    """Apply the low-light simulation suggested in the competition document.

    The operations correspond to the MATLAB calls
    ``I = im2uint8(im2double(frame) * attenuation)`` followed by ``imnoise(I, 'poisson')``
    or ``imnoise(I, 'gaussian', 0, gaussian_var)``.

    Args:
        frame: RGB uint8 array (H x W x 3).
        attenuation: multiplicative gain in (0, 1], e.g. 50/300.
        rng: random generator for the noise.
        noise: ``'poisson'``: each attenuated 8-bit value is the mean of a Poisson
            count, so the noise standard deviation is sqrt(value) grey levels;
            ``'gaussian'``: additive zero-mean Gaussian noise.
        gaussian_var: variance of the Gaussian noise on the 0-1 intensity scale; the
            default 0.01 is a standard deviation of 25.5 grey levels.

    Returns:
        The degraded RGB uint8 frame. No camera gain is applied, so the image stays dark;
        ``low_light`` is the model with linear light and auto-exposure.
    """
    if not (0 < attenuation <= 1):
        raise ValueError("attenuation must be in (0, 1]")
    dim = np.round(frame.astype(np.float64) * attenuation)
    if noise == "poisson":
        out = rng.poisson(dim).astype(np.float64)
    elif noise == "gaussian":
        out = dim + rng.normal(0.0, np.sqrt(gaussian_var) * 255.0, dim.shape)
    else:
        raise ValueError(f"noise must be poisson or gaussian, not {noise!r}")
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
