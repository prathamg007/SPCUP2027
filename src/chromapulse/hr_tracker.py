"""Heart-rate tracking over the sequence of window spectra: a Kalman tracker and a Viterbi
decoder.

Both trackers turn the per-window spectra (normally the fused spectra of ``fusion.py``, one
per second) into one heart-rate (HR) value and one confidence per window. ``track`` selects
between them with ``tracker.mode``.

Kalman tracker (``HRTracker``, mode ``kalman``; also used window by window by the streaming
pipeline)
------------------------------------------------------------------------------------------
Each window offers several candidate frequencies: the ``n_candidates`` strongest local
maxima of the spectrum in the HR band, plus half and double the frequency of the strongest
peak. The harmonic candidates address the two typical errors of a spectral HR estimate, a
lock on the second harmonic and a lock on a sub-harmonic. Candidates with less than
``min_rel_power`` of the power of the strongest peak are discarded, so that continuity can
only choose between peaks that the spectrum supports. The tracker takes the candidate c
(bpm, relative power p) of lowest cost

    cost(c) = -ln(p) + prior_weight x 0.5 x (c - x)^2 / (var + r^2),

where x and var are the predicted state and its variance and r is the measurement standard
deviation of the window.

The filter is one-dimensional (HR in bpm) with a random-walk model:
- process noise: the variance grows by ``process_std_bpm_per_s``^2 x dt between windows;
- measurement noise from the window SNR: r = ``meas_std_bpm`` x 10^(-SNR / 20), limited to
  [``min_meas_std_bpm``, ``max_meas_std_bpm``]. With the defaults r is 4 bpm at 0 dB,
  2 bpm at +6 dB and 8 bpm at -6 dB;
- initialisation: the first window with SNR >= ``init_min_sqi_db``, or, when none occurs
  within ``init_wait_windows`` windows, the best window so far, so that the tracker also
  starts on heavily degraded video. The initial HR is the strongest peak, unless a peak at
  half its frequency has at least ``init_half_min_power`` of its power: the fundamental of
  a pulse is normally the stronger component, so a strong peak at f / 2 indicates that f is
  the harmonic;
- gating: an innovation larger than max(``max_jump_bpm``, 3 x sqrt(var + r^2)) is not
  applied. If the strongest peaks of the last ``confirm_windows`` rejected windows agree
  within 8 bpm, the filter is re-initialised at their median, which follows a real fast
  change of HR;
- escape from a half-rate lock (``harmonic_escape_windows`` > 0): when the strongest peak
  has stayed near twice the state for that many consecutive updates while continuity
  selected another candidate, the filter is re-initialised at the strongest peak;
- a window without a measurement only predicts, so the uncertainty grows through gaps.

Confidence = exp(-sd / 5 bpm) with sd the posterior standard deviation: 0.82 at 1 bpm and
0.37 at 5 bpm.

Viterbi decoder (``viterbi_track``, mode ``viterbi``)
-----------------------------------------------------
The decoder finds the maximum a posteriori HR path through all windows jointly, with the
Viterbi algorithm on a hidden Markov model:
- states: the HR grid from ``band.hr_min_bpm`` to ``band.hr_max_bpm`` in steps of
  ``viterbi_grid_bpm`` (42-180 bpm in 0.5 bpm steps, 277 states, with the defaults);
- evidence of window i for grid value g:

      E_i(g) = s_i x log(max(P_i(g) / max_g P_i(g), floor)),

  with P_i the spectrum interpolated onto the grid and floor = ``viterbi_floor``. A
  window without a valid spectrum has E_i = 0 for every g and contributes no evidence;
- SNR scale s_i: 1 when ``viterbi_snr_hi_db`` <= ``viterbi_snr_lo_db`` (scaling off).
  Otherwise s_i rises linearly in dB from ``viterbi_snr_min_scale`` at an SNR of
  ``viterbi_snr_lo_db`` or below to 1 at ``viterbi_snr_hi_db`` or above, so that windows of
  low SNR rely more on their neighbours;
- transition: a Gaussian random walk, log T(g' -> g) = -(g - g')^2 / (2 x sigma^2 x dt)
  up to normalisation, with sigma = ``viterbi_sigma_bpm_per_s`` in bpm per sqrt(second)
  and dt the time between consecutive windows;
- the prior over the first state is uniform.
The posterior standard deviation of each window is obtained with the forward-backward
algorithm on the same model and gives the confidence exp(-sd / 5 bpm), as for the Kalman
tracker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config, TrackerConfig
from .types import HREstimate


def candidates(f: np.ndarray, P: np.ndarray, f_lo: float, f_hi: float, n: int = 4
               ) -> list[tuple[float, float]]:
    """Candidate HR values of one window spectrum.

    Args:
        f: frequency axis in Hz (uniform spacing).
        P: power spectrum on ``f``.
        f_lo, f_hi: limits of the HR band in Hz.
        n: number of local maxima to return.

    Returns:
        List of (bpm, relative power) pairs. The first entries are the ``n`` strongest
        local maxima in the band, strongest first, with the peak frequency refined by
        parabolic interpolation and the power relative to the strongest peak. They are
        followed by half and double the frequency of the strongest peak when these lie in
        the band and are more than 0.08 Hz from every candidate already listed. The list
        is empty when the band has fewer than three bins or no local maximum.
    """
    band = np.flatnonzero((f >= f_lo) & (f <= f_hi))
    if band.size < 3:
        return []
    p = P[band]
    is_max = np.r_[p[0] > p[1], (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]), p[-1] > p[-2]]
    idx = band[np.flatnonzero(is_max)]
    if idx.size == 0:
        return []
    idx = idx[np.argsort(P[idx])[::-1]][:n]
    pmax = P[idx[0]]
    out = [(60.0 * _refine(f, P, i), float(P[i] / pmax)) for i in idx]
    f1 = f[idx[0]]
    for g in (f1 / 2, 2 * f1):
        if f_lo <= g <= f_hi and all(abs(c / 60 - g) > 0.08 for c, _ in out):
            # the strongest local maximum within +/-0.05 Hz of g if there is one; otherwise g
            # itself, with the power of the nearest bin
            near = band[np.flatnonzero(is_max & (np.abs(f[band] - g) <= 0.05))]
            if near.size:
                j = near[np.argmax(P[near])]
                out.append((60.0 * _refine(f, P, j), float(max(P[j], 1e-12) / pmax)))
            else:
                j = int(np.argmin(np.abs(f - g)))
                out.append((60.0 * g, float(max(P[j], 1e-12) / pmax)))
    return out


def _refine(f, P, i):
    """Frequency (Hz) of the peak at bin ``i``, refined by parabolic interpolation of the
    log power over the three bins around it; the shift is limited to half a bin. The bin
    frequency is returned at the edges of the spectrum or where the power is not positive."""
    if 0 < i < len(P) - 1 and P[i - 1] > 0 and P[i] > 0 and P[i + 1] > 0:
        a, b, c = np.log(P[i - 1]), np.log(P[i]), np.log(P[i + 1])
        den = a - 2 * b + c
        if den < 0:
            return float(f[i] + np.clip(0.5 * (a - c) / den, -0.5, 0.5) * (f[1] - f[0]))
    return float(f[i])


def meas_std(snr_db: float, tc: TrackerConfig) -> float:
    """Measurement standard deviation (bpm) of a window with the given SNR (dB):
    ``meas_std_bpm`` x 10^(-SNR / 20), limited to [``min_meas_std_bpm``,
    ``max_meas_std_bpm``]; the upper limit for a non-finite SNR."""
    if not np.isfinite(snr_db):
        return tc.max_meas_std_bpm
    return float(np.clip(tc.meas_std_bpm * 10 ** (-snr_db / 20), tc.min_meas_std_bpm,
                         tc.max_meas_std_bpm))


def pick_initial(cands: list[tuple[float, float]], half_min_power: float = 0.5) -> float:
    """Initial HR (bpm) from the candidates of one window (strongest first).

    The strongest candidate is returned, unless another candidate lies within 4 bpm of
    half its value and has a relative power of at least ``half_min_power``; that candidate
    is then taken as the fundamental.
    """
    best, _ = cands[0]
    for c, p in cands[1:]:
        if abs(c - best / 2) < 4.0 and p >= half_min_power:
            return c
    return best


@dataclass
class HRTracker:
    """Kalman tracker of the HR with harmonic-aware selection of the spectral peak.

    One instance tracks one recording or stream; ``step`` is called once per window in
    time order. The model and the selection rule are described in the module docstring.
    """

    tc: TrackerConfig                                # tracker options
    f_lo: float = 0.7                                # lower edge of the HR band, Hz
    f_hi: float = 3.0                                # upper edge of the HR band, Hz
    x: float | None = None                           # state: HR in bpm; None before initialisation
    var: float = 0.0                                 # variance of the state, bpm^2
    t: float | None = None                           # time of the last step, s
    pending: list = field(default_factory=list)      # strongest peaks (bpm) of the rejected windows since the last update
    _up: int = 0                                     # consecutive updates whose strongest peak is near twice the state
    _pre: list = field(default_factory=list)         # (SNR, candidates) of the windows before initialisation
    log: list = field(default_factory=list)          # (t, event) of every step

    def predict(self, t: float) -> None:
        """Advance the filter to time ``t`` (seconds): the state variance grows by
        ``process_std_bpm_per_s``^2 x (t - previous time); the state is unchanged."""
        if self.x is not None and self.t is not None:
            self.var += self.tc.process_std_bpm_per_s ** 2 * max(t - self.t, 0.0)
        self.t = t

    def step(self, t: float, f: np.ndarray | None, P: np.ndarray | None, snr: float,
             source: str = "") -> HREstimate:
        """Process one window and return the HR estimate at its centre.

        Args:
            t: window centre in seconds.
            f: frequency axis of the window spectrum in Hz; None or empty when the window
                has no measurement.
            P: power spectrum on ``f``.
            snr: SNR of the spectrum in dB; it sets the measurement noise.
            source: label copied into the estimate (the contributing branches).

        Returns:
            ``HREstimate`` with the state after this window and the confidence
            exp(-sd / 5 bpm); bpm = NaN and confidence 0 before initialisation. The event
            of the step is appended to ``log``: ``predict``, ``init``, ``init_timeout``,
            ``update``, ``rejected``, ``reinit`` or ``escape_up``.
        """
        self.predict(t)
        tc = self.tc
        cands = candidates(f, P, self.f_lo, self.f_hi, tc.n_candidates) if f is not None and f.size else []
        # A candidate must have spectral support of its own; otherwise the continuity term
        # alone could select a sub-harmonic that carries no power.
        cands = [(c, p) for c, p in cands if p >= tc.min_rel_power]
        r = meas_std(snr, tc)
        event = "predict"
        if cands:
            if self.x is None:
                self._pre.append((snr, cands))
                if snr >= tc.init_min_sqi_db:
                    self.x, self.var, event = pick_initial(cands, tc.init_half_min_power), r ** 2, "init"
                elif len(self._pre) >= tc.init_wait_windows:
                    # no window has reached the required SNR: the filter starts from the best
                    # window so far, with the (large) measurement variance of that window
                    s_best, c_best = max(self._pre, key=lambda p: p[0])
                    self.x, self.var, event = pick_initial(c_best, tc.init_half_min_power), meas_std(s_best, tc) ** 2, "init_timeout"
            else:
                s2 = self.var + r ** 2          # innovation variance
                # spectral evidence (-ln relative power) plus the weighted continuity term
                cost = [-np.log(max(p, 1e-12)) + tc.prior_weight * 0.5 * (c - self.x) ** 2 / s2
                        for c, p in cands]
                z = cands[int(np.argmin(cost))][0] if tc.harmonic_check else cands[0][0]
                innov = z - self.x
                if abs(innov) > max(tc.max_jump_bpm, 3 * np.sqrt(s2)):
                    # gated: the measurement is not applied. The strongest peak is recorded;
                    # consistent rejected peaks re-initialise the filter at their median.
                    top = cands[0][0]
                    self.pending.append(top)
                    event = "rejected"
                    recent = self.pending[-tc.confirm_windows:]
                    if len(recent) >= tc.confirm_windows and np.ptp(recent) <= 8.0:
                        self.x, self.var, event = float(np.median(recent)), r ** 2, "reinit"
                        self.pending.clear()
                else:
                    k = self.var / s2           # Kalman gain
                    self.x += k * innov
                    self.var *= (1 - k)
                    self.pending.clear()
                    event = "update"
                    # Escape from a half-rate lock: continuity keeps selecting the peak near
                    # the state while the strongest peak lies at twice the state. After
                    # harmonic_escape_windows such updates the state moves to that peak.
                    top = cands[0][0]
                    self._up = self._up + 1 if abs(top / self.x - 2.0) < 0.16 and abs(z - top) > 8.0 else 0
                    if tc.harmonic_escape_windows and self._up >= tc.harmonic_escape_windows:
                        self.x, self.var, event, self._up = top, r ** 2, "escape_up", 0
        self.log.append((t, event))
        if self.x is None:
            return HREstimate(t, float("nan"), 0.0, snr, source)
        sd = float(np.sqrt(max(self.var, 0.0)))
        return HREstimate(t, float(self.x), float(np.exp(-sd / 5.0)), snr, source)


def track(fused, cfg: Config) -> list[HREstimate]:
    """Track the HR over the windows of one recording.

    Args:
        fused: list of ``FusedWindow`` (or ``WindowSpectrum``) in time order.
        cfg: configuration; ``tracker.mode`` selects the Kalman tracker (``kalman``,
            window by window) or the Viterbi decoder (``viterbi``, ``viterbi_track``).

    Returns:
        One ``HREstimate`` per window. An invalid window is given to the Kalman tracker
        as a window without measurement.
    """
    if cfg.tracker.mode == "viterbi":
        return viterbi_track(fused, cfg)
    if cfg.tracker.mode != "kalman":
        raise ValueError(f"tracker.mode must be kalman or viterbi, got {cfg.tracker.mode!r}")
    tr = HRTracker(cfg.tracker, cfg.band.f_lo, cfg.band.f_hi)
    out = []
    for w in fused:
        wts = getattr(w, "weights", None)
        src = "+".join(sorted(wts)) if isinstance(wts, dict) else ""
        if w.valid:
            out.append(tr.step(w.t, w.f, w.P, w.snr_db, src))
        else:
            out.append(tr.step(w.t, None, None, float("-inf"), src))
    return out


# ------------------------------------------------------------------------- Viterbi decoder
def _emissions(fused, grid_bpm: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Log evidence of every window for every HR grid value (before the SNR scale).

    For a valid window i the spectrum is interpolated onto the grid, divided by its
    maximum over the grid, limited from below by ``floor`` and converted to a logarithm:
    E_i(g) = log(max(P_i(g) / max_g P_i(g), floor)), which is the log likelihood of the
    window given HR = g up to a constant. A window that is invalid or has no positive
    power keeps the flat row E_i = 0 (no evidence).

    Returns:
        (E, ok): E has shape (n_windows, n_grid); ok is True for the windows with
        evidence.
    """
    E = np.zeros((len(fused), grid_bpm.size))
    ok = np.zeros(len(fused), dtype=bool)
    for i, w in enumerate(fused):
        if getattr(w, "valid", False) and w.P.size and np.any(w.P > 0):
            p = np.interp(grid_bpm / 60.0, w.f, w.P)
            p = p / max(p.max(), 1e-300)
            E[i] = np.log(np.maximum(p, floor))
            ok[i] = True
    return E, ok


def _snr_scale(fused, tc) -> np.ndarray:
    """Evidence scale s_i of every window from its SNR.

    s_i = s_min + (1 - s_min) x clip((SNR_i - lo) / (hi - lo), 0, 1), with
    s_min = ``viterbi_snr_min_scale``, lo = ``viterbi_snr_lo_db`` and hi =
    ``viterbi_snr_hi_db``: s_min at or below lo, 1 at or above hi, linear in dB between.
    An invalid window or a non-finite SNR is treated as SNR = lo. The caller applies the
    scale only when hi > lo. Returns an array of shape (n_windows,).
    """
    snr = np.array([float(w.snr_db) if getattr(w, "valid", False) and np.isfinite(w.snr_db)
                    else tc.viterbi_snr_lo_db for w in fused])
    u = np.clip((snr - tc.viterbi_snr_lo_db) / (tc.viterbi_snr_hi_db - tc.viterbi_snr_lo_db), 0.0, 1.0)
    return tc.viterbi_snr_min_scale + (1.0 - tc.viterbi_snr_min_scale) * u


def _decode(E: np.ndarray, t: np.ndarray, grid: np.ndarray, sigma: float
            ) -> tuple[np.ndarray, np.ndarray]:
    """Decode a Gaussian random walk on the HR grid given the window evidence.

    Model: uniform prior over the first state; transition between consecutive windows
    log T(g' -> g) = -(g - g')^2 / (2 x sigma^2 x dt), normalised over the destination g
    for every origin g', with dt the time between the two windows (at least 1 ms).

    Args:
        E: (n, m) log evidence of n windows on m grid values.
        t: (n,) window centres in seconds.
        grid: (m,) HR grid in bpm.
        sigma: standard deviation of the random walk in bpm per sqrt(second).

    Returns:
        (path, sd): path (n,) holds the grid indices of the maximum a posteriori state
        sequence (Viterbi algorithm); sd (n,) is the standard deviation in bpm of the
        posterior marginal of each window (forward-backward algorithm).
    """
    n, m = E.shape
    d2 = (grid[:, None] - grid[None, :]) ** 2
    dts = np.maximum(np.diff(t), 1e-3) if n > 1 else np.zeros(0)

    def lse(a, axis):
        """log(sum(exp(a))) along ``axis``, computed without overflow."""
        mx = np.max(a, axis=axis, keepdims=True)
        return np.squeeze(mx, axis) + np.log(np.sum(np.exp(a - mx), axis=axis))

    logT = [None] * n                                 # logT[i][to, from], normalised over "to"
    for i in range(1, n):
        lt = -0.5 * d2 / (sigma ** 2 * dts[i - 1])
        logT[i] = lt - lse(lt, 0)[None, :]
    # Viterbi recursion (max-product) with back-pointers, then backtracking
    score = E[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    for i in range(1, n):
        s = score[None, :] + logT[i]
        back[i] = np.argmax(s, axis=1)
        score = s[np.arange(m), back[i]] + E[i]
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    # forward-backward recursion (sum-product) in the log domain, normalised at every step;
    # the posterior marginal of window i is proportional to exp(la[i] + lb[i])
    la = np.zeros((n, m))
    la[0] = E[0] - lse(E[0], 0)
    for i in range(1, n):
        la[i] = E[i] + lse(logT[i] + la[i - 1][None, :], 1)
        la[i] -= lse(la[i], 0)
    lb = np.zeros((n, m))
    for i in range(n - 2, -1, -1):
        lb[i] = lse(logT[i + 1] + (E[i + 1] + lb[i + 1])[:, None], 0)
        lb[i] -= lse(lb[i], 0)
    post = la + lb
    post = np.exp(post - post.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    mean = post @ grid
    sd = np.sqrt(np.maximum(post @ grid ** 2 - mean ** 2, 0.0))
    return path, sd


def viterbi_track(fused, cfg: Config) -> list[HREstimate]:
    """Viterbi decoder: the most probable HR path through the window spectra of a recording.

    The Kalman tracker commits to one peak per window, so a wrong peak that is the
    strongest in a few consecutive windows can pull the state away, after which gating
    holds it there. Decoding all windows jointly lets the pulse peak, which persists from
    window to window, prevail over noise peaks that move, also in windows where it is only
    the second or third strongest peak.

    Model (see the module docstring): the HR takes values on the grid from
    ``band.hr_min_bpm`` to ``band.hr_max_bpm`` in steps of ``viterbi_grid_bpm`` and
    follows a Gaussian random walk with standard deviation ``viterbi_sigma_bpm_per_s`` in
    bpm per sqrt(second). The evidence of window i is
    E_i(g) = s_i x log(max(P_i(g) / max P_i, ``viterbi_floor``)), with the SNR scale s_i of
    ``_snr_scale`` when ``viterbi_snr_hi_db`` > ``viterbi_snr_lo_db`` and s_i = 1 otherwise.

    ``viterbi_lag_windows`` = 0 decodes the whole recording at once. With k > 0 the value
    of each window is taken from the path decoded over the preceding
    ``viterbi_history_windows`` windows and the k following ones, which gives a fixed
    delay of k hops and suits streaming use. Decoding starts at the first window with
    evidence; earlier windows have bpm = NaN and confidence 0.

    Args:
        fused: list of ``FusedWindow`` (or ``WindowSpectrum``) in time order.
        cfg: configuration (sections ``tracker`` and ``band``).

    Returns:
        One ``HREstimate`` per window, with confidence exp(-sd / 5 bpm), sd being the
        posterior standard deviation of the window over the decoded span.
    """
    tc = cfg.tracker
    grid = np.arange(cfg.band.hr_min_bpm, cfg.band.hr_max_bpm + 1e-9, tc.viterbi_grid_bpm)
    n = len(fused)
    if n == 0:
        return []
    E, ok = _emissions(fused, grid, tc.viterbi_floor)
    if tc.viterbi_snr_hi_db > tc.viterbi_snr_lo_db:
        E = E * _snr_scale(fused, tc)[:, None]
    t = np.array([w.t for w in fused], dtype=float)
    src = []
    for w in fused:
        wts = getattr(w, "weights", None)
        src.append("+".join(sorted(wts)) if isinstance(wts, dict) else "")
    snr = [float(w.snr_db) if getattr(w, "valid", False) else float("-inf") for w in fused]
    bpm = np.full(n, np.nan)
    sd = np.full(n, np.inf)
    if ok.any():
        first = int(np.argmax(ok))                     # first window with evidence; none is output before it
        if tc.viterbi_lag_windows <= 0:
            p, s = _decode(E[first:], t[first:], grid, tc.viterbi_sigma_bpm_per_s)
            bpm[first:], sd[first:] = grid[p], s
        else:
            hist = max(int(tc.viterbi_history_windows), 1)
            for i in range(first, n):
                a, b = max(first, i - hist), min(n, i + tc.viterbi_lag_windows + 1)
                p, s = _decode(E[a:b], t[a:b], grid, tc.viterbi_sigma_bpm_per_s)
                bpm[i], sd[i] = grid[p[i - a]], s[i - a]
    return [HREstimate(t[i], float(bpm[i]), float(np.exp(-sd[i] / 5.0)) if np.isfinite(bpm[i]) else 0.0,
                       snr[i], src[i]) for i in range(n)]
