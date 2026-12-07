"""Quality-gated spectral fusion of the chrominance branch and the network branch.

For every analysis window each branch supplies a power spectrum normalised to unit sum over
the heart-rate (HR) band and the signal-to-noise ratio (SNR) of that spectrum at its own
peak (``WindowSpectrum``). In the dictionaries of this module the chrominance branch has
the key ``"A"`` and the network branch the key ``"B"``. The fusion of one window has three
steps.

1. Branch quality z (dB). The quality is the SNR of the branch (the SNR measure of the
   CHROM paper) plus offsets for conditions that the spectrum itself cannot show:
   - ``network_bias_db`` is added to the network branch. It is a constant calibrated on
     validation data: a network can produce a sharp peak at a wrong HR, which its own SNR
     does not reveal;
   - on faces narrower than ``small_face_px`` the network branch is penalised, because its
     72 x 72 crop is then an upscaled image outside the training range. The penalty grows
     linearly from zero at ``small_face_px`` to ``small_face_penalty_db`` at half that
     width;
   - ``mask_network_bonus_db`` is added to the network branch in windows that the mask
     rule of the chrominance branch flags as masked, where the chrominance branch has only
     the upper face available;
   - ``low_light_network_bonus_db`` is added to the network branch in windows that the
     chrominance branch flags as low light;
   - ``disagree_a_penalty_db`` (0 = off) is subtracted from the chrominance branch when
     the window HRs of the two branches differ by more than ``disagree_bpm``.
   A branch whose window is invalid (too few valid samples) is not used.
2. Gate and weights. Branches with z >= ``min_sqi_db`` pass the gate and receive the
   softmax weights

       w_k = exp(z_k / T) / sum_j exp(z_j / T),   T = ``sqi_temperature`` (dB),

   so that a branch that is T dB better has e times the weight. If no branch passes the
   gate, the branch of highest quality is used alone and the window is flagged
   ``low_quality``.
3. Fused spectrum P = sum_k w_k x P_k on the frequency grid of the chrominance branch (the
   other spectrum is interpolated onto it when the grids differ). Summing the spectra,
   instead of selecting one branch, lets two weak but consistent branches reinforce the
   common peak while their independent noise peaks are averaged down.

The fused window keeps the HR of each branch alone (``hr_branches``), its own peak, SNR
and peak sharpness, and the flags used above. The tracker (``hr_tracker.py``) operates on
the fused spectra.

``fused_bvp`` gives the fused blood volume pulse (BVP): in each window the weighted sum of
the standardised branch BVPs, Hann overlap-added across windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .chrominance import WindowSpectrum
from .signals.spectral import band_peak
from .signals.sqi import peak_sharpness, snr_db
from .signals.windows import window_mask
from .types import Signal


@dataclass
class FusedWindow:
    """Result of the fusion for one analysis window.

    Branch names are ``"A"`` (chrominance branch) and ``"B"`` (network branch). A window
    without any usable branch has empty ``f`` and ``P``, ``valid`` = False and
    ``low_quality`` = True.
    """

    t: float                           # window centre, s
    f: np.ndarray                      # frequency axis, Hz
    P: np.ndarray                      # fused power spectrum (weighted sum of the branch spectra)
    weights: dict                      # branch name -> fusion weight (the weights sum to 1)
    quality_db: dict                   # branch name -> quality z (dB): SNR plus offsets
    hr_branches: dict                  # branch name -> HR (bpm) of that branch alone
    hr_bpm: float                      # peak of the fused spectrum, bpm (before tracking)
    snr_db: float                      # SNR of the fused spectrum at its peak, dB
    sharpness: float                   # ratio of the highest to the second-highest peak of P
    valid: bool                        # True when at least one branch is usable
    low_quality: bool = False          # True when no branch passed the quality gate
    face_px: float = float("nan")      # face width in the window, pixels
    extra: dict = field(default_factory=dict)   # flags: masked, low_light, disagree


def branch_quality(ws: WindowSpectrum, name: str, cfg: Config, face_px: float) -> float:
    """Quality z (dB) of one branch in one window, before the mask, low-light and
    disagreement terms that ``fuse_window`` adds.

    Args:
        ws: window spectrum of the branch.
        name: ``"A"`` (chrominance branch) or ``"B"`` (network branch).
        cfg: configuration (section ``fusion``).
        face_px: face width in pixels; NaN disables the small-face penalty.

    Returns:
        The SNR of the spectrum; for the network branch plus ``network_bias_db`` and minus
        the small-face penalty. -inf for an invalid window or a non-finite SNR.
    """
    if not ws.valid or not np.isfinite(ws.snr_db):
        return float("-inf")
    q = float(ws.snr_db)
    fc = cfg.fusion
    if name == "B":
        q += fc.network_bias_db
    if name == "B" and np.isfinite(face_px) and face_px < fc.small_face_px:
        # linear ramp: 0 at small_face_px, 1 at half of it and below
        frac = np.clip((fc.small_face_px - face_px) / (0.5 * fc.small_face_px), 0.0, 1.0)
        q -= fc.small_face_penalty_db * frac
    return q


def fuse_window(spectra: dict[str, WindowSpectrum], cfg: Config, face_px: float = float("nan")
                ) -> FusedWindow:
    """Fuse the branch spectra of one window.

    Args:
        spectra: branch name (``"A"``, ``"B"``) -> ``WindowSpectrum`` of the same window;
            a value may be None when a branch is absent.
        cfg: configuration (sections ``fusion`` and ``band``).
        face_px: face width in pixels in this window (NaN when unknown).

    Returns:
        The ``FusedWindow``: quality-gated softmax weights and the weighted sum of the
        normalised branch spectra (see the module docstring).
    """
    fc = cfg.fusion
    f_lo, f_hi = cfg.band.f_lo, cfg.band.f_hi
    usable = {k: s for k, s in spectra.items() if s is not None and s.valid and s.f.size}
    t = next(iter(spectra.values())).t
    if not usable:
        return FusedWindow(t, np.zeros(0), np.zeros(0), {}, {}, {}, np.nan, -np.inf, 1.0,
                           False, True, face_px)
    q = {k: branch_quality(s, k, cfg, face_px) for k, s in usable.items()}
    # the mask and low-light flags are set by the chrominance branch for this window
    masked = bool(spectra.get("A") is not None and spectra["A"].extra.get("masked", False))
    if masked and "B" in q and np.isfinite(q["B"]):
        q["B"] += fc.mask_network_bonus_db
    low_light = bool(spectra.get("A") is not None and spectra["A"].extra.get("low_light", False))
    if low_light and "B" in q and np.isfinite(q["B"]):
        q["B"] += fc.low_light_network_bonus_db
    disagree = False
    if fc.disagree_a_penalty_db and "A" in q and "B" in q and np.isfinite(q["A"]) and np.isfinite(q["B"]):
        disagree = bool(abs(usable["A"].hr_bpm - usable["B"].hr_bpm) > fc.disagree_bpm)
        if disagree:
            q["A"] -= fc.disagree_a_penalty_db
    # quality gate; if no branch passes, the best branch is used alone with weight 1
    passing = {k: v for k, v in q.items() if v >= fc.min_sqi_db}
    low = not passing
    if low:
        best = max(q, key=q.get)
        passing = {best: 0.0}
    # softmax over quality with temperature; the maximum is subtracted for numerical stability
    m = max(passing.values())
    w = {k: float(np.exp((v - m) / fc.sqi_temperature)) for k, v in passing.items()}
    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    # the spectra are summed on the frequency grid of the chrominance branch when it is usable
    ref_name = "A" if "A" in usable else next(iter(usable))
    f = usable[ref_name].f
    P = np.zeros_like(f)
    for k, wk in w.items():
        s = usable[k]
        Pk = s.P if s.f.shape == f.shape and np.allclose(s.f, f) else np.interp(f, s.f, s.P)
        P += wk * Pk
    hr_f, _ = band_peak(f, P, f_lo, f_hi)
    return FusedWindow(t, f, P, w, q, {k: s.hr_bpm for k, s in usable.items()}, 60 * hr_f,
                       snr_db(f, P, hr_f, f_lo, max(f_hi, 2 * hr_f + 0.3)),
                       peak_sharpness(f, P, f_lo, f_hi), True, low, face_px,
                       {"masked": masked, "low_light": low_light, "disagree": disagree})


def fuse_all(windows: dict[str, list[WindowSpectrum]], cfg: Config,
             face_px: np.ndarray | None = None) -> list[FusedWindow]:
    """Fuse every window of a recording.

    Args:
        windows: branch name -> list of ``WindowSpectrum``; all lists must refer to the
            same window centres, in the same order.
        cfg: configuration.
        face_px: optional face width in pixels per window.

    Returns:
        One ``FusedWindow`` per window centre.
    """
    names = list(windows)
    n = len(windows[names[0]])
    if any(len(v) != n for v in windows.values()):
        raise ValueError("branches must be evaluated on the same window centres")
    out = []
    for i in range(n):
        fp = float(face_px[i]) if face_px is not None else float("nan")
        out.append(fuse_window({k: windows[k][i] for k in names}, cfg, fp))
    return out


def fused_bvp(bvps: dict[str, Signal], fused: list[FusedWindow], win_s: float) -> Signal:
    """Fused BVP of a recording.

    In each valid fused window the branch BVPs are standardised over the window (zero
    mean, unit variance) and summed with the fusion weights of that window; the window
    segments are overlap-added with a strictly positive Hann taper and normalised by the
    summed taper.

    Args:
        bvps: branch name -> BVP ``Signal``; all on the same time grid.
        fused: fused windows of the recording.
        win_s: window length in seconds.

    Returns:
        ``Signal`` on the common time grid; samples not covered by any valid window are
        zero and invalid.
    """
    t = next(iter(bvps.values())).t
    acc, wsum = np.zeros(len(t)), np.zeros(len(t))
    for fw in fused:
        if not fw.valid or not fw.weights:
            continue
        m = np.flatnonzero(window_mask(t, fw.t, win_s))
        if m.size < 4:
            continue
        seg = np.zeros(m.size)
        for k, wk in fw.weights.items():
            x = bvps[k].x[m]
            sd = x.std()
            if sd > 0:
                seg += wk * (x - x.mean()) / sd
        h = np.hanning(m.size + 2)[1:-1]      # Hann taper without its zero end points
        acc[m] += h * seg
        wsum[m] += h
    ok = wsum > 1e-9
    return Signal(t, np.where(ok, acc / np.maximum(wsum, 1e-9), 0.0), ok)
