"""Chrominance branch: a pulse signal per skin region from a chrominance projection, and a
quality-weighted combination of the regions in every analysis window.

Per region of interest (ROI), over the whole recording: gaps of at most
``sampling.max_gap_s`` in the colour trace are interpolated; the trace is projected onto a
pulse signal with the CHROM method (IEEE Trans. Biomed. Eng., 2013; the default) or the POS
method (IEEE Trans. Biomed. Eng., 2017), with a temporal normalisation window of
``pos.window_s``; the pulse is band-passed to the heart-rate (HR) band and scaled to unit
variance.

Per HR window (``window.win_s`` = 10 s, one window every ``window.hop_s`` = 1 s):

1. The power spectrum of every region is computed (Hann-windowed periodogram, zero-padded
   to at least 4096 points) and normalised to unit sum over the HR band. A region with
   less than a fraction ``window.min_valid_frac`` of valid samples in the window is left
   out.
2. Every region receives a prior weight that does not depend on its spectrum:

       prior = o x min(1, N / N_ref) x v

   with o the mean skin (unoccluded) fraction of the region in the window, N its median
   skin-pixel count, N_ref = ``n_ref_pixels`` and v its fraction of valid samples. The
   pixel-count factor prevents a region of a few pixels from dominating through a
   favourable SNR estimate. The prior is zero for a region with o below
   ``min_occlusion_score`` and for the lower cheeks in a masked window.
3. A consensus spectrum is formed with the prior weights alone, and its peak f0 is the
   provisional HR. The SNR of every region is measured at this common f0 and not at the
   region's own peak, which would favour regions whose noise happens to have a sharp peak.
4. The signal-to-noise ratio (SNR) of a region is the SNR measure of the CHROM paper:
   power within +/-0.1 Hz of f0 and +/-0.2 Hz of 2 x f0 over the remaining power in the
   band, whose upper edge is raised to 2 x f0 + 0.3 Hz where needed so that the second
   harmonic is inside it. The region weight is the maximum-ratio-combining weight (signal
   power over noise power, as in the DistancePPG method, Biomed. Opt. Express, 2015)
   times the prior:

       w = prior x 10^(max(SNR, snr_floor_db) / 10),   normalised to sum to 1.

5. The window spectrum is the weighted sum of the normalised region spectra; its peak is
   the window HR and its SNR at that peak is the window quality passed to the fusion.
   The window blood volume pulse (BVP) is the weighted sum of the unit-variance region
   pulses.

Outputs (``ChrominanceResult``): one ``WindowSpectrum`` per window, used by ``fusion.py``,
and a continuous BVP obtained by Hann overlap-add of the window pulses. The region weights,
region SNRs and window cues are kept with every window for analysis.

Region selection and mask rule (section ``chrominance`` of the configuration):
- ``rois``: restrict the branch to a subset of the regions;
- ``weighting``: ``snr`` (the rule above), ``equal`` (every usable region has the same
  weight) or ``pooled`` (one trace from all skin pixels of the chosen regions, i.e. a skin
  average over the face);
- ``facing_weight``: the prior is multiplied by the facing score of the region, the |cos|
  of the angle between its surface normal and the camera axis;
- ``mask_mode`` (C7, masks): with ``auto`` a window is masked when the lower cheeks are
  covered (mean skin fraction below ``mask_occlusion``) in at least ``mask_frac`` of its
  valid frames, i.e. for at least 5 s of a 10 s window at the default. A masked window
  uses only the forehead, glabella and malar regions; the lower cheeks are dropped even
  where partly visible, because pixels at the edge of a mask move with speech and
  breathing. The window carries ``extra["masked"] = True``, which the fusion can use to
  favour the network branch (``fusion.mask_network_bonus_db``). ``on`` applies the rule
  to every window and ``off`` disables it;
- ``weight_smoothing`` = a > 0: between consecutive windows the weights become
  a x w_new + (1 - a) x w_prev, and a region that still has skin keeps at least
  ``weight_min_keep`` x its previous weight, so that a noisy SNR estimate cannot move a
  region from full weight to zero within one hop. A region with zero prior (covered)
  still drops to zero at once;
- ``mask_weighting = "pooled"``: a masked window takes the spectrum of one pooled trace
  over the upper-face regions instead of their SNR-weighted combination. SNR estimates
  are unreliable when only a few small regions remain.

Optional factors based on the quality cues in ``traces.aux`` (``face/quality.py``); a
factor is skipped when its cue was not recorded:
- ``noise_weight`` (C1, low light): prior x a^2 / (a^2 + e^2), where
  e = sigma / sqrt(N) / luma is the expected noise of the mean colour of the region
  relative to its brightness (sigma = per-pixel noise, N = skin pixels) and
  a = ``pulse_rel_amp`` is the typical relative pulse amplitude. The factor is close to 1
  in good light and falls towards 0 for a small face in low light;
- ``expression_weight``: prior x max(``expression_floor``, 1 - ``expression_k`` x d), with
  d the window mean of the expression activations that move the region (mouth opening
  and smile for the cheeks, brow raise and furrow for the forehead and glabella);
- ``motion_weight``: prior x 1 / (1 + (v / ``motion_ref``)^2), with v the mean landmark
  speed of the region in face widths per second over the window. Speech or a landmark
  error moves one region more than the others and lowers its weight;
- ``low_light_weighting = "pooled"``: a window flagged as low light takes the spectrum of
  one pooled trace over all regions (the upper-face regions if it is also masked).

Every window also records in ``extra`` its face luma, noise, relative noise, yaw and
pitch, the per-region expression and motion values, and a ``low_light`` flag (luma below
``low_light_luma``, or noise / luma above ``low_light_rel_noise`` when that threshold is
set), which the fusion can use in the same way as the mask flag.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .signals.filters import bandpass
from .signals.rppg import METHODS
from .signals.spectral import band_peak, periodogram
from .signals.sqi import peak_sharpness, snr_db
from .signals.windows import window_centers, window_mask
from .face.quality import luma as _luma
from .types import Signal, TraceSet


@dataclass
class WindowSpectrum:
    """Spectrum and quality of one analysis window of one branch.

    The network branch produces the same structure (``network/inference.py``), so that the
    fusion can compare and combine the two branches directly. An invalid window has empty
    ``f`` and ``P``, ``hr_bpm`` = NaN and ``snr_db`` = -inf.
    """

    t: float                     # window centre, s
    f: np.ndarray                # frequency axis of the periodogram, Hz
    P: np.ndarray                # combined power spectrum, normalised to unit sum over the HR band
    hr_bpm: float                # frequency of the highest peak of P in the HR band, bpm
    snr_db: float                # SNR of P at its own peak, dB
    sharpness: float             # ratio of the highest to the second-highest peak of P in the band
    valid: bool                  # False when the window has too few valid samples or no usable region
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))     # (R,) region weights (sum 1 in a valid window)
    roi_snr_db: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (R,) region SNR at the consensus peak, dB
    extra: dict = field(default_factory=dict)   # window flags and cues (masked, low_light, prior, ...)


@dataclass
class ChrominanceResult:
    """Output of the chrominance branch for one recording."""

    windows: list[WindowSpectrum]   # one entry per window centre
    bvp: Signal                  # combined pulse on the time grid of the traces
    roi_bvp: np.ndarray          # (N, R) band-passed, unit-variance pulse of every region
    roi_names: tuple[str, ...]   # regions used: all, a subset, or ("pooled",)


def fill_gaps(x: np.ndarray, valid: np.ndarray, fs: float, max_gap_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate invalid samples linearly and report which samples are usable afterwards.

    Args:
        x: (N,) or (N, C) samples.
        valid: (N,) validity of the samples; non-finite samples also count as invalid.
        fs: sampling rate in Hz.
        max_gap_s: longest gap in seconds that is accepted as filled.

    Returns:
        (x_filled, ok): every invalid sample is replaced by the linear interpolation of
        its valid neighbours (the nearest valid value before the first and after the last
        valid sample), so that the filters receive no NaN. ``ok`` is True for the valid
        samples and for interior gaps of at most ``max_gap_s``; longer gaps and gaps at
        either end stay False. With fewer than two valid samples the result is all zeros
        and all False.
    """
    x = np.array(x, np.float64, copy=True)
    ok = valid & np.all(np.isfinite(x.reshape(len(x), -1)), axis=1)
    if ok.sum() < 2:
        return np.zeros_like(x), np.zeros(len(x), bool)
    idx = np.arange(len(x))
    good = idx[ok]
    filled_ok = ok.copy()
    for c in range(x.shape[1] if x.ndim > 1 else 1):
        col = x[:, c] if x.ndim > 1 else x
        col[~ok] = np.interp(idx[~ok], good, col[ok])
    # runs of invalid samples: short interior runs are accepted as filled
    bad = ~ok
    if bad.any():
        edges = np.diff(np.r_[0, bad.astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        for s, e in zip(starts, ends):
            if (e - s) / fs <= max_gap_s and s > 0 and e < len(x):
                filled_ok[s:e] = True
    return x, filled_ok


def roi_pulses(traces: TraceSet, cfg: Config, method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pulse signal of every region over the whole recording.

    Each colour trace is gap-filled (``fill_gaps``), projected with ``method`` (a key of
    ``signals.rppg.METHODS``; default ``cfg.chrominance.method``), band-passed to the HR
    band and divided by its standard deviation over the usable samples.

    Returns:
        (pulses, ok): (N, R) pulses and (N, R) validity. A region with less than 2 s of
        usable samples has a zero pulse and is invalid throughout.
    """
    fs = traces.roi(traces.roi_names[0]).fs
    method = method or cfg.chrominance.method
    fn = METHODS[method]
    N, R = len(traces), len(traces.roi_names)
    out = np.zeros((N, R))
    ok = np.zeros((N, R), bool)
    for r in range(R):
        v = traces.valid & (traces.n_pix[:, r] > 0)
        x, v2 = fill_gaps(traces.rgb[:, r, :], v, fs, cfg.sampling.max_gap_s)
        if v2.sum() < fs * 2:
            continue
        kw = {"window_s": cfg.pos.window_s} if method in ("pos", "chrom") else {}
        # the projections divide by the temporal mean: colour values are kept strictly positive
        h = fn(np.maximum(x, 1e-3), fs, **kw)
        h = bandpass(h, fs, cfg.band.f_lo, cfg.band.f_hi)
        sd = h[v2].std()
        out[:, r] = h / sd if sd > 0 else 0.0
        ok[:, r] = v2
    return out, ok


def _norm_spec(x: np.ndarray, fs: float, f_lo: float, f_hi: float, nfft: int):
    """Periodogram (f in Hz, P) of ``x`` with P scaled to unit sum over [f_lo, f_hi]; P is
    all zero when the band holds no power."""
    f, P = periodogram(x, fs, min_nfft=nfft)
    band = (f >= f_lo) & (f <= f_hi)
    tot = P[band].sum()
    return f, (P / tot if tot > 0 else P * 0)


# regions that a face mask covers; they are dropped in masked windows
LOWER_ROIS = ("left_lower_cheek", "right_lower_cheek")


def select_rois(traces: TraceSet, names: tuple[str, ...]) -> TraceSet:
    """Return a ``TraceSet`` restricted to the named regions, in the given order; raises
    ``ValueError`` for a name that the traces do not contain."""
    missing = [n for n in names if n not in traces.roi_names]
    if missing:
        raise ValueError(f"ROI(s) {missing} not in the traces ({traces.roi_names})")
    idx = [traces.roi_names.index(n) for n in names]
    aux = {k: (v[:, idx] if v.ndim == 2 else v) for k, v in traces.aux.items()}
    return TraceSet(traces.t, traces.rgb[:, idx], traces.n_pix[:, idx], traces.occlusion[:, idx],
                    traces.face_px, tuple(names), traces.valid, dict(traces.meta),
                    traces.facing[:, idx], aux)


def pool_rois(traces: TraceSet) -> TraceSet:
    """Merge all regions into a single region named ``"pooled"``.

    The pooled colour is the mean of the region colours weighted by their skin-pixel
    counts, i.e. the average over every skin pixel that the regions contain. The pooled
    pixel count is the sum of the counts, the pooled skin fraction is the total skin-pixel
    count over the total region area, and the facing score and the per-region cues are
    skin-pixel-weighted means. Frames without any skin pixel have a NaN colour.
    """
    n = np.nan_to_num(traces.n_pix)
    rgb = np.nan_to_num(traces.rgb)
    tot = n.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (rgb * n[:, :, None]).sum(axis=1) / tot[:, None]
        # region area = skin pixels / skin fraction; regions without skin contribute no area
        area = np.where(traces.occlusion > 0, n / np.maximum(traces.occlusion, 1e-9), 0.0).sum(axis=1)
        occ = np.where(area > 0, tot / area, 0.0)
        fac = np.nansum(traces.facing * n, axis=1) / tot
    mean[tot <= 0] = np.nan
    aux = {}
    for k, v in traces.aux.items():
        if v.ndim == 2:            # per-region cue: skin-pixel-weighted mean over the finite values
            with np.errstate(invalid="ignore", divide="ignore"):
                ok = np.isfinite(v)
                aux[k] = (np.where(ok, v, 0) * n).sum(axis=1, keepdims=True) / \
                    np.where(ok, n, 0).sum(axis=1, keepdims=True)
        else:
            aux[k] = v
    return TraceSet(traces.t, mean[:, None], tot[:, None], occ[:, None], traces.face_px, ("pooled",),
                    traces.valid, dict(traces.meta), fac[:, None], aux)


def prepare_traces(traces: TraceSet, cfg: Config) -> TraceSet:
    """Apply the region options of the configuration to the traces: the subset
    ``chrominance.rois`` (if given), then pooling when ``chrominance.weighting`` is
    ``pooled``. Raises ``ValueError`` for an unknown ``weighting`` or ``mask_mode``."""
    pc = cfg.chrominance
    if pc.weighting not in ("snr", "equal", "pooled"):
        raise ValueError(f"chrominance.weighting must be snr, equal or pooled, not {pc.weighting!r}")
    if pc.mask_mode not in ("off", "auto", "on"):
        raise ValueError(f"chrominance.mask_mode must be off, auto or on, not {pc.mask_mode!r}")
    if pc.rois:
        traces = select_rois(traces, tuple(pc.rois))
    if pc.weighting == "pooled":
        traces = pool_rois(traces)
    return traces


def window_masked(traces: TraceSet, idx: np.ndarray, cfg: Config) -> bool:
    """Mask rule for one window.

    Args:
        traces: traces of the recording.
        idx: indices of the frames in the window.
        cfg: configuration (``chrominance.mask_mode``, ``mask_occlusion``, ``mask_frac``).

    Returns:
        True with mask_mode ``on``; False with ``off``, without lower-cheek regions or
        without valid frames; with ``auto``, True when the mean skin fraction of the lower
        cheeks is below ``mask_occlusion`` in at least ``mask_frac`` of the valid frames.
    """
    pc = cfg.chrominance
    if pc.mask_mode == "on":
        return True
    if pc.mask_mode == "off":
        return False
    lo = [traces.roi_names.index(n) for n in LOWER_ROIS if n in traces.roi_names]
    if not lo:
        return False
    v = idx[traces.valid[idx]]
    if v.size == 0:
        return False
    covered = np.nanmean(traces.occlusion[np.ix_(v, lo)], axis=1) < pc.mask_occlusion
    return bool(covered.mean() >= pc.mask_frac)


def lower_face_covered(traces: TraceSet, cfg: Config) -> np.ndarray:
    """Per-frame part of the mask rule: (N,) bool, True where the mean skin fraction of the
    lower cheeks is below ``chrominance.mask_occlusion``. All True with mask_mode ``on``;
    all False with ``off`` or without lower-cheek regions. The network branch uses these
    flags to decide which chunks are blurred (``network.crop_blur_unmasked_only``)."""
    pc = cfg.chrominance
    n = len(traces.t)
    if pc.mask_mode == "on":
        return np.ones(n, bool)
    lo = [traces.roi_names.index(n_) for n_ in LOWER_ROIS if n_ in traces.roi_names]
    if pc.mask_mode == "off" or not lo:
        return np.zeros(n, bool)
    with np.errstate(all="ignore"):
        return np.nanmean(traces.occlusion[:, lo], axis=1) < pc.mask_occlusion


def run_chrominance(traces: TraceSet, cfg: Config, method: str | None = None,
                    centers: np.ndarray | None = None, state: dict | None = None) -> ChrominanceResult:
    """Run the chrominance branch on the traces of one recording.

    Args:
        traces: per-region colour traces on the uniform grid.
        cfg: configuration; the sections ``chrominance``, ``pos``, ``window``, ``band`` and
            ``sampling`` are used.
        method: projection method (a key of ``signals.rppg.METHODS``); None selects
            ``cfg.chrominance.method``.
        centers: window centres in seconds; None places full windows of ``window.win_s``
            every ``window.hop_s`` over the recording.
        state: optional dict that carries the previous region weights between calls, so
            that weight smoothing continues across successive calls of a streaming
            pipeline.

    Returns:
        ``ChrominanceResult`` with one ``WindowSpectrum`` per centre, the overlap-added
        BVP, the region pulses and the names of the regions used.
    """
    pc = cfg.chrominance
    if pc.mask_weighting not in ("snr", "pooled"):
        raise ValueError(f"chrominance.mask_weighting must be snr or pooled, not {pc.mask_weighting!r}")
    if pc.low_light_weighting not in ("snr", "pooled"):
        raise ValueError(f"chrominance.low_light_weighting must be snr or pooled, not {pc.low_light_weighting!r}")
    raw_traces = traces
    traces = prepare_traces(traces, cfg)
    fs = 1.0 / np.median(np.diff(traces.t))
    pulses, ok = roi_pulses(traces, cfg, method)
    R = pulses.shape[1]
    win, hop = cfg.window.win_s, cfg.window.hop_s
    f_lo, f_hi = cfg.band.f_lo, cfg.band.f_hi
    if centers is None:
        centers = window_centers(traces.t[0], traces.t[-1] + 1 / fs, win, hop)
    n_ref = pc.n_ref_pixels
    nfft = 4096                  # minimum FFT length: a frequency grid of about 0.15 bpm at 10 Hz
    lower = np.array([n in LOWER_ROIS for n in traces.roi_names])
    cues = _window_cues_setup(traces)
    state = {} if state is None else state
    windows: list[WindowSpectrum] = []
    bvp = np.zeros(len(traces))      # overlap-add accumulator of the window pulses
    wsum = np.zeros(len(traces))     # sum of the Hann tapers, for normalisation
    for c in centers:
        m = window_mask(traces.t, c, win)
        idx = np.flatnonzero(m)
        if idx.size < 4:
            windows.append(WindowSpectrum(c, np.zeros(0), np.zeros(0), np.nan, -np.inf, 1.0, False))
            continue
        masked = window_masked(traces, idx, cfg)
        specs, prior = [], np.zeros(R)
        occ_w, fac_w = np.full(R, np.nan), np.full(R, np.nan)
        f = None
        for r in range(R):
            frac = ok[idx, r].mean()
            occ_w[r] = float(np.nanmean(traces.occlusion[idx, r])) if idx.size else np.nan
            vf = traces.facing[idx, r][traces.valid[idx]]
            fac_w[r] = float(np.nanmean(vf)) if np.any(np.isfinite(vf)) else np.nan
            if frac < cfg.window.min_valid_frac:
                specs.append(None)
                continue
            f, P = _norm_spec(pulses[idx, r], fs, f_lo, f_hi, nfft)
            specs.append(P)
            npx = float(np.nanmedian(traces.n_pix[idx, r]))
            # prior = skin fraction x pixel-count factor x valid fraction; zero for a covered
            # region and for the lower cheeks of a masked window
            if occ_w[r] >= pc.min_occlusion_score and not (masked and lower[r]):
                prior[r] = occ_w[r] * min(1.0, npx / n_ref) * frac
                if pc.facing_weight and np.isfinite(fac_w[r]):
                    prior[r] *= fac_w[r]
        extra = {"masked": masked, "occlusion": occ_w, "facing": fac_w}
        # window cues; the enabled noise, expression and motion factors scale the prior in place
        extra.update(_window_cues(traces, idx, cues, prior, pc))
        extra["prior"] = prior.copy()
        if f is None or prior.sum() <= 0:
            windows.append(WindowSpectrum(c, np.zeros(0), np.zeros(0), np.nan, -np.inf, 1.0, False,
                                          np.zeros(R), np.full(R, -np.inf), extra))
            continue
        # consensus spectrum from the prior weights; its peak f0 is the provisional HR
        cons = sum(prior[r] * specs[r] for r in range(R) if specs[r] is not None and prior[r] > 0)
        f0, _ = band_peak(f, cons, f_lo, f_hi)
        roi_snr = np.full(R, -np.inf)
        w = np.zeros(R)
        for r in range(R):
            if specs[r] is None or prior[r] <= 0:
                continue
            # the SNR band is extended upwards where needed so that it contains 2 x f0
            roi_snr[r] = snr_db(f, specs[r], f0, f_lo, max(f_hi, 2 * f0 + 0.3))
            if pc.weighting == "equal":
                w[r] = 1.0
            else:
                # maximum-ratio combining: weight proportional to the linear SNR, times the prior
                snr = max(roi_snr[r], pc.snr_floor_db)
                w[r] = prior[r] * 10 ** (snr / 10)
        if w.sum() <= 0:
            w = prior.copy()
        w = w / w.sum()
        extra["weights_raw"] = w.copy()
        if pc.weight_smoothing > 0:
            w = _smooth_weights(w, prior, c, hop, state, pc.weight_smoothing, pc.weight_min_keep)
        P = sum(w[r] * specs[r] for r in range(R) if w[r] > 0)
        hr_f, _ = band_peak(f, P, f_lo, f_hi)
        snr_c = snr_db(f, P, hr_f, f_lo, max(f_hi, 2 * hr_f + 0.3))
        sharp = peak_sharpness(f, P, f_lo, f_hi)
        # window BVP: weighted sum of the unit-variance region pulses, Hann overlap-added
        seg = (pulses[idx] * w[None, :]).sum(axis=1)
        hann = np.hanning(idx.size)
        bvp[idx] += hann * seg
        wsum[idx] += hann
        extra["consensus_bpm"] = 60 * f0
        windows.append(WindowSpectrum(c, f, P, 60 * hr_f, snr_c, sharp, True, w, roi_snr, extra))
    bvp = np.where(wsum > 1e-6, bvp / np.maximum(wsum, 1e-6), 0.0)
    valid = (wsum > 1e-6) & traces.valid
    # masked and low-light windows optionally take the spectrum of a pooled trace instead
    if pc.mask_weighting == "pooled" and pc.weighting != "pooled" and any(
            w.extra.get("masked") for w in windows if w.extra):
        windows = _pooled_when_masked(raw_traces, cfg, method, np.asarray(centers), windows, traces.roi_names)
    if pc.low_light_weighting == "pooled" and pc.weighting != "pooled" and any(
            w.extra.get("low_light") and not w.extra.get("pooled_mask") for w in windows if w.extra):
        windows = _pooled_when_low_light(raw_traces, cfg, method, np.asarray(centers), windows,
                                         traces.roi_names)
    return ChrominanceResult(windows, Signal(traces.t, bvp, valid), pulses, traces.roi_names)


def _pooled_when_masked(raw: TraceSet, cfg: Config, method, centers, windows, names):
    """Replace the spectrum of every masked window by that of one pooled trace over the
    upper-face regions.

    With the lower cheeks dropped only a few small regions remain, and their SNR estimates
    are too noisy to weight them reliably; pooling their pixels is the more robust
    combination there. Unmasked windows keep the SNR-weighted spectrum. The branch is run
    a second time on the pooled upper-face trace (``raw`` = the original traces, ``names``
    = the regions of the first run); a replaced window keeps its region weights and region
    SNRs and is marked with ``extra["pooled_mask"] = True``. The BVP output keeps the
    region-weighted pulse.
    """
    upper = tuple(n for n in names if n not in LOWER_ROIS)
    if not upper:
        return windows
    pa = dataclasses.replace(cfg.chrominance, rois=upper, weighting="pooled", mask_mode="off",
                             mask_weighting="snr", weight_smoothing=0.0)
    pooled = run_chrominance(raw, dataclasses.replace(cfg, chrominance=pa), method, centers).windows
    out = []
    for w, q in zip(windows, pooled):
        if w.extra.get("masked") and q.valid:
            ex = dict(w.extra)
            ex["pooled_mask"] = True
            out.append(dataclasses.replace(q, weights=w.weights, roi_snr_db=w.roi_snr_db, extra=ex))
        else:
            out.append(w)
    return out


def _window_cues_setup(traces: TraceSet) -> dict:
    """Collect the quality cues used by the optional weighting factors.

    Returns a dict of per-frame (N,) and per-region (N, R) arrays: ``luma``, ``noise``,
    ``yaw`` and ``pitch`` per frame; ``expr``, ``motion`` and ``roi_rel_noise`` per region.
    An entry is None where the traces do not carry the cue.
    """
    noise = traces.aux_frame("noise")
    rel = None
    if noise is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            roi_luma = _luma(np.nan_to_num(traces.rgb, nan=np.nan))
            # expected noise of each region mean relative to its brightness: sigma / sqrt(N) / luma
            rel = noise[:, None] / np.sqrt(np.maximum(traces.n_pix, 1.0)) / np.maximum(roi_luma, 1.0)
    return {"luma": traces.aux_frame("luma"), "noise": noise, "roi_rel_noise": rel,
            "expr": traces.aux_roi("expr"), "motion": traces.aux_roi("motion"),
            "yaw": traces.aux_frame("yaw"), "pitch": traces.aux_frame("pitch")}


def _nanmed(x) -> float:
    """Median of the finite values of ``x``; NaN when there are none."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _window_cues(traces: TraceSet, idx: np.ndarray, cues: dict, prior: np.ndarray, pc) -> dict:
    """Summarise the quality cues over one window and apply the enabled factors.

    Args:
        traces: traces of the recording.
        idx: indices of the frames in the window; only its valid frames are used.
        cues: output of ``_window_cues_setup``.
        prior: (R,) prior region weights, multiplied in place by the noise, expression and
            motion factors that are enabled in ``pc``.
        pc: the ``ChrominanceConfig``.

    Returns:
        dict with the entries available for the window: ``luma``, ``noise``, ``rel_noise``
        (medians over the window) and the ``low_light`` flag; ``yaw_deg`` and ``pitch_deg``
        (medians); ``noise_factor``, ``expr`` and ``motion`` as (R,) arrays.
    """
    v = idx[traces.valid[idx]]
    out: dict = {}
    if cues["luma"] is not None and v.size:
        L, sig = _nanmed(cues["luma"][v]), _nanmed(cues["noise"][v])
        rel = sig / L if np.isfinite(sig) and L > 0 else float("nan")
        out.update(luma=L, noise=sig, rel_noise=rel,
                   low_light=bool((np.isfinite(L) and L < pc.low_light_luma)
                                  or (pc.low_light_rel_noise > 0 and np.isfinite(rel)
                                      and rel > pc.low_light_rel_noise)))
    for k in ("yaw", "pitch"):
        if cues[k] is not None and v.size:
            out[f"{k}_deg"] = _nanmed(cues[k][v])
    R = prior.size
    if cues["roi_rel_noise"] is not None and v.size:
        e = np.array([_nanmed(cues["roi_rel_noise"][v, r]) for r in range(R)])
        a2 = pc.pulse_rel_amp ** 2
        fac = np.where(np.isfinite(e), a2 / (a2 + e ** 2), 1.0)
        out["noise_factor"] = fac
        if pc.noise_weight:
            prior *= fac
    if cues["expr"] is not None and v.size:
        with np.errstate(invalid="ignore"):
            ex = np.array([np.nanmean(cues["expr"][v, r]) if np.any(np.isfinite(cues["expr"][v, r]))
                           else np.nan for r in range(R)])
        out["expr"] = ex
        if pc.expression_weight:
            prior *= np.where(np.isfinite(ex), np.maximum(pc.expression_floor, 1 - pc.expression_k * ex), 1.0)
    if cues["motion"] is not None and v.size:
        with np.errstate(invalid="ignore"):
            mv = np.array([np.nanmean(cues["motion"][v, r]) if np.any(np.isfinite(cues["motion"][v, r]))
                           else np.nan for r in range(R)])
        out["motion"] = mv
        if pc.motion_weight:
            prior *= np.where(np.isfinite(mv), 1.0 / (1.0 + (mv / pc.motion_ref) ** 2), 1.0)
    return out


def _pooled_when_low_light(raw: TraceSet, cfg: Config, method, centers, windows, names):
    """Replace the spectrum of every low-light window by that of one pooled trace.

    In low light every region is limited by sensor noise, so the per-region SNR estimates
    are unreliable and weighting by them favours noise. Pooling all skin pixels before the
    projection reduces the noise by sqrt(N) instead. A window that is also masked pools
    only the upper-face regions; a window already replaced by the mask rule
    (``pooled_mask``) is left unchanged. A replaced window keeps its region weights and
    region SNRs and is marked with ``extra["pooled_low_light"] = True``. The BVP output
    keeps the region-weighted pulse.
    """
    pa = dataclasses.replace(cfg.chrominance, rois=tuple(names), weighting="pooled", mask_mode="off",
                             mask_weighting="snr", low_light_weighting="snr", weight_smoothing=0.0)
    pooled = run_chrominance(raw, dataclasses.replace(cfg, chrominance=pa), method, centers).windows
    upper = tuple(n for n in names if n not in LOWER_ROIS)
    pooled_up = None
    out = []
    for i, (w, q) in enumerate(zip(windows, pooled)):
        if not (w.extra.get("low_light") and not w.extra.get("pooled_mask")):
            out.append(w)
            continue
        if w.extra.get("masked") and upper:
            if pooled_up is None:
                pu = dataclasses.replace(pa, rois=upper)
                pooled_up = run_chrominance(raw, dataclasses.replace(cfg, chrominance=pu), method, centers).windows
            q = pooled_up[i]
        if q.valid:
            ex = dict(w.extra)
            ex["pooled_low_light"] = True
            out.append(dataclasses.replace(q, weights=w.weights, roi_snr_db=w.roi_snr_db, extra=ex))
        else:
            out.append(w)
    return out


def _smooth_weights(w: np.ndarray, prior: np.ndarray, t: float, hop: float, state: dict,
                    a: float, keep: float) -> np.ndarray:
    """Exponential smoothing of the region weights between consecutive windows.

    The smoothed weights are a x w + (1 - a) x w_prev, limited from below by
    ``keep`` x w_prev for regions with a positive prior, set to zero for regions with zero
    prior, and renormalised to sum to 1. Smoothing applies only when the previous window
    is at most 1.5 hops earlier and has the same number of regions; otherwise ``w`` is
    returned unchanged. ``state`` holds the weights and the centre time of the previous
    window and is updated in place.
    """
    prev, t_prev = state.get("w"), state.get("t")
    if prev is not None and prev.shape == w.shape and t_prev is not None and 0 < t - t_prev <= 1.5 * hop:
        s = a * w + (1 - a) * prev
        s = np.where(prior > 0, np.maximum(s, keep * prev), 0.0)
        if s.sum() > 0:
            w = s / s.sum()
    state["w"], state["t"] = w.copy(), t
    return w
