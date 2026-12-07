"""Signal generators shared by the test modules.

Every signal is computed in closed form from a seeded random generator, so that the tests
need no video, no dataset and no model file.
"""

import numpy as np

from chromapulse.chrominance import WindowSpectrum
from chromapulse.signals.spectral import periodogram
from chromapulse.signals.sqi import peak_sharpness, snr_db
from chromapulse.types import TraceSet

# Keys under which the fusion stage stores the chrominance branch and the network branch.
CHROMINANCE = "A"
NETWORK = "B"

# Relative pulsatile amplitude of the R, G and B channels of skin under white light: the
# blood-volume pulse signature reported for the PBV method (Physiol. Meas., 2014).
PULSE_RGB = np.array([0.33, 0.77, 0.53])

# Mean skin colour (R, G, B) on the 0-255 scale used by the generated traces.
SKIN_RGB = np.array([180.0, 120.0, 95.0])

REGIONS = ("glabella", "medial_forehead", "right_lateral_forehead", "left_lateral_forehead",
           "right_malar", "left_malar", "right_lower_cheek", "left_lower_cheek")

SPECTRUM_FS = 10.0


def pulse_waveform(phase):
    """Pulse wave as a function of the cardiac phase in cycles.

    The wave is a fundamental plus an in-phase second harmonic of 30 % amplitude, which
    gives the fast systolic rise and the slower diastolic decay of a photoplethysmogram.
    """
    phase = np.asarray(phase, dtype=np.float64)
    return np.sin(2 * np.pi * phase) + 0.3 * np.sin(4 * np.pi * phase)


def skin_traces(fs, duration_s, bpm, amp=0.004, illum=0.05, noise=0.0005, seed=0):
    """RGB traces of one skin region: mean skin colour x (1 + pulse) x illumination.

    The pulse has relative amplitude ``amp`` in the green channel. The illumination varies
    by ``illum`` at 0.3 Hz and by ``illum`` / 2 at 1.9 Hz, equally in the three channels.
    Multiplicative white noise of standard deviation ``noise`` is added to each channel.

    Returns:
        The time stamps (N,) in seconds and the traces (N, 3).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, 1 / fs)
    pulse = pulse_waveform(t * bpm / 60)
    signature = PULSE_RGB / PULSE_RGB[1]
    light = 1 + illum * np.sin(2 * np.pi * 0.3 * t) + illum / 2 * np.sin(2 * np.pi * 1.9 * t)
    rgb = SKIN_RGB * (1 + amp * pulse[:, None] * signature) * light[:, None]
    rgb *= 1 + rng.normal(0, noise, rgb.shape)
    return t, rgb


def region_traces(bpm=78.0, fs=10.0, duration_s=30.0, masked=(), tiny=(), seed=0):
    """Colour traces of the eight skin regions of a face with a pulse at ``bpm``.

    Regions named in ``masked`` carry no pulse, a 1.6 Hz motion component, broadband noise
    and an unoccluded fraction of 0.05, as a region covered by a face mask does. Regions
    named in ``tiny`` have six skin pixels and correspondingly stronger noise.
    """
    rng = np.random.default_rng(seed)
    t, base = skin_traces(fs, duration_s, bpm, seed=seed)
    n, n_regions = len(t), len(REGIONS)
    rgb = np.zeros((n, n_regions, 3))
    n_pix = np.full((n, n_regions), 500.0)
    occlusion = np.ones((n, n_regions))
    for r, name in enumerate(REGIONS):
        if name in masked:
            _, fabric = skin_traces(fs, duration_s, 96.0, amp=0.0, seed=seed + r)
            rgb[:, r] = fabric * (1 + 0.004 * np.sin(2 * np.pi * 1.6 * t))[:, None]
            rgb[:, r] *= 1 + rng.normal(0, 0.003, (n, 3))
            occlusion[:, r] = 0.05
        else:
            rgb[:, r] = base * (1 + rng.normal(0, 0.0015, (n, 3)))
        if name in tiny:
            n_pix[:, r] = 6.0
            rgb[:, r] *= 1 + rng.normal(0, 0.01, (n, 3))
    return TraceSet(t, rgb, n_pix, occlusion, np.full(n, 120.0), REGIONS)


def window_spectrum(bpm, noise=0.3, harmonic=0.0, extra_tone=None, seed=0, t=0.0):
    """Spectrum of a 10 s window that holds a unit sine at ``bpm`` in white noise.

    Args:
        bpm: pulse rate of the sine.
        noise: standard deviation of the white noise.
        harmonic: amplitude of an added second harmonic.
        extra_tone: optional (bpm, amplitude) of one more sine.
        seed: seed of the noise generator.
        t: centre time of the window in seconds.
    """
    rng = np.random.default_rng(seed)
    time = np.arange(100) / SPECTRUM_FS
    x = np.sin(2 * np.pi * bpm / 60 * time)
    x = x + harmonic * np.sin(2 * np.pi * 2 * bpm / 60 * time + 0.3)
    if extra_tone:
        x += extra_tone[1] * np.sin(2 * np.pi * extra_tone[0] / 60 * time)
    x += noise * rng.normal(size=time.size)
    f, P = periodogram(x, SPECTRUM_FS)
    band = (f >= 0.7) & (f <= 3.0)
    P = P / P[band].sum()
    f_peak = f[band][np.argmax(P[band])]
    return WindowSpectrum(t, f, P, 60 * f_peak,
                          snr_db(f, P, f_peak, 0.7, max(3.0, 2 * f_peak + 0.3)),
                          peak_sharpness(f, P, 0.7, 3.0), True)
