"""Evaluation of the registered methods over a frozen test set.

For each entry of the test-set manifest (``eval/testset.py``) the runner

1. decodes the frozen video file, with the frame times shifted by the entry's ``t0`` onto
   the source clock of the reference;
2. runs the face front end, whose output is cached on disk under a key derived from the
   SHA-256 hash of the file and the front-end configuration;
3. applies every requested method, which returns one heart rate (HR) value per analysis
   window;
4. pairs each estimate with the reference HR of the same window.

Registered methods:

=================  ====================================================================
``pos``            chrominance branch with the POS projection; HR is the spectral peak
                   of each window
``chrom``          the same with the CHROM projection
``green``          the same with the green channel
``network``        network branch alone; HR is the spectral peak of each window
``chrom_tracked``  chrominance branch through fusion and HR tracking
``fused``          the complete system: both branches, fusion and HR tracking
=================  ====================================================================

Window grid: the window centres are multiples of the hop (1 s by default) on the source clock,
restricted to the span covered by both the video and the reference. All conditions of one
recording therefore share their window centres where the spans overlap, so comparisons
between conditions are paired.

A run directory receives ``windows.csv`` (one row per method, condition and window),
``timing.csv``, ``summary.csv``, ``summary.md`` and, optionally, Bland-Altman plots.
The summary reports, per condition and method:

- window-level MAE, RMSE, MAPE, Pearson r with its 95 % interval, Bland-Altman bias and
  limits of agreement and the share of windows within 5 bpm (``eval/metrics.py``),
  computed over the windows in which both the estimate and the reference are valid;
- *coverage*, the fraction of reference-valid windows that have an estimate. A method that
  abstains on difficult windows obtains a lower MAE, so coverage is reported beside it;
- video-level metrics (median estimate against mean reference per recording), the
  convention of the rPPG-Toolbox, for comparison with published results;
- the window-level metrics per skin-tone group (category of the individual typology angle
  (ITA) of the recording, measured on its clean condition where one is available) and per
  face size (median face width in the window, in pixels).
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config, to_dict
from ..chrominance import run_chrominance
from ..pipeline.frontend import FrontEndOutput
from ..signals.windows import window_mask
from ..types import TraceSet
from .ita import ita_category
from .metrics import agreement, bland_altman_plot
from .testset import Entry, load_manifest, load_reference, resolve

# Face-width strata in pixels, each closed at its lower and open at its upper limit.
FACE_BINS = [(0, 24), (24, 40), (40, 64), (64, 120), (120, np.inf)]
# Regions whose colour defines the skin tone of a recording.
_ITA_ROIS = ("glabella", "medial_forehead")


@dataclass
class MethodOutput:
    """Result of one method on one recording, aligned with the window centres."""

    hr: np.ndarray                  # (n_windows,) bpm, nan = no estimate
    quality: np.ndarray             # (n_windows,) quality index of the method (SNR in dB or
                                    # a confidence score), nan if none
    extra: dict = field(default_factory=dict)


# A method maps (front-end output, configuration, window centres in s) to a MethodOutput.
MethodFn = Callable[[FrontEndOutput, Config, np.ndarray], MethodOutput]
METHODS: dict[str, MethodFn] = {}


def register(name: str):
    """Decorator that adds a method to ``METHODS`` under ``name``."""
    def deco(fn: MethodFn) -> MethodFn:
        METHODS[name] = fn
        return fn
    return deco


def _chrominance_method(method: str) -> MethodFn:
    """Build the method that runs the chrominance branch with the projection ``method``.

    The HR of a window is the peak of its pooled spectrum and the quality is its
    signal-to-noise ratio (SNR) in dB; both are nan for an invalid window.
    """
    def run(fe: FrontEndOutput, cfg: Config, centers: np.ndarray) -> MethodOutput:
        res = run_chrominance(fe.traces, cfg, method=method, centers=centers)
        hr = np.array([w.hr_bpm if w.valid else np.nan for w in res.windows])
        q = np.array([w.snr_db if w.valid else np.nan for w in res.windows])
        return MethodOutput(hr, q)
    return run


for _m in ("pos", "chrom", "green"):
    register(_m)(_chrominance_method(_m))


# Methods that need the face crops of the front end in addition to the colour traces.
NEEDS_CROPS = {"network"}
# Loaded networks keyed by the weights string, so that each model is loaded once per process.
_NETWORK_CACHE: dict = {}


@register("network")
def _network_method(fe: FrontEndOutput, cfg: Config, centers: np.ndarray) -> MethodOutput:
    """Run the network branch alone with the weights named in ``cfg.network.weights``.

    The weights are a PyTorch checkpoint or an ONNX file, or several separated by commas
    for an ensemble. The HR of a window is the peak of the spectrum of the predicted blood
    volume pulse (BVP) and the quality is its SNR in dB; both are nan for an invalid window.
    """
    from ..network.inference import NetworkRunner, network_bvp, window_spectra
    pb = cfg.network
    if not pb.weights:
        raise ValueError("network needs network.weights (use --set network.weights=...)")
    if fe.crops is None:
        raise ValueError("network needs face crops; the runner must be run with crops")
    runner = _NETWORK_CACHE.get(pb.weights)
    if runner is None:
        runner = _NETWORK_CACHE[pb.weights] = NetworkRunner(pb.weights, pb.device, pb.threads or None)
    tr = fe.traces
    bvp = network_bvp(fe.crops, tr, runner, cfg)
    ws = window_spectra(bvp, cfg, centers)
    return MethodOutput(np.array([w.hr_bpm if w.valid else np.nan for w in ws]),
                        np.array([w.snr_db if w.valid else np.nan for w in ws]))


def _tracked(use_b: bool) -> MethodFn:
    """Build a method that runs the back end of the offline pipeline.

    The back end (``pipeline/offline.py``) computes the window spectra of the chrominance
    branch and, with ``use_b``, of the network branch; fuses them; and passes the fused
    spectra through the HR tracker selected by ``cfg.tracker.mode`` (Viterbi decoder or
    Kalman tracker) and the confidence gate. The output holds the tracked HR, its
    confidence as the quality, and the per-window ``low_quality`` and ``abstained`` flags
    in ``extra``.
    """
    def run(fe: FrontEndOutput, cfg: Config, centers: np.ndarray) -> MethodOutput:
        from ..pipeline.offline import run_backend
        runner = None
        if use_b:
            from ..network.inference import NetworkRunner
            if not cfg.network.weights or fe.crops is None:
                raise ValueError("fused needs network.weights and face crops")
            runner = _NETWORK_CACHE.get(cfg.network.weights)
            if runner is None:
                runner = _NETWORK_CACHE[cfg.network.weights] = NetworkRunner(cfg.network.weights, cfg.network.device,
                                                                             cfg.network.threads or None)
        res = run_backend(fe, cfg, runner, centers)
        return MethodOutput(np.array([h.bpm for h in res.hr]), np.array([h.conf for h in res.hr]),
                            {"low_quality": [w.low_quality for w in res.fused],
                             "abstained": [h.abstained for h in res.hr]})
    return run


register("chrom_tracked")(_tracked(False))    # chrominance branch, fusion stage and HR tracker
register("fused")(_tracked(True))             # both branches, fusion and HR tracker
NEEDS_CROPS.add("fused")


# ---------------------------------------------------------------------------- front-end cache
# Face options that do not enter the cache key while they hold the default value listed here.
_OPTIONAL_FACE_DEFAULTS = {"skin_detector": "colour", "segmenter_model": "models/selfie_multiclass_256x256.tflite",
                       "segment_every": 1, "landmark_filter": "ema", "one_euro_min_cutoff_hz": 0.5,
                       "one_euro_beta": 0.05,
                       "tracker": "single", "scan_every_s": 1.0, "track_max_age_s": 3.0,
                       "target_box": [], "strict_reacquire": False, "blendshapes": False,
                       "texture_reject_k": 0.0}


def frontend_key(sha256: str, cfg: Config, with_crops: bool) -> str:
    """Return the cache key of a front-end output.

    The key is the first 16 hexadecimal digits of the file hash ``sha256``, followed by a
    12-digit hash of the face and sampling configuration and of ``with_crops``. Options at
    their default value do not enter the key, and neither do the options of a component
    that is not selected (segmenter, One-Euro filter, multi-face tracker), since they have
    no effect on the output.
    """
    face = to_dict(cfg.face)
    for k, v in _OPTIONAL_FACE_DEFAULTS.items():
        if face.get(k) == v:
            face.pop(k)
    if face.get("skin_detector", "colour") == "colour":
        face.pop("segmenter_model", None)
        face.pop("segment_every", None)
    if face.get("landmark_filter", "ema") == "ema":
        face.pop("one_euro_min_cutoff_hz", None)
        face.pop("one_euro_beta", None)
    if face.get("tracker", "single") == "single":
        for k in ("scan_every_s", "track_max_age_s", "target_box", "strict_reacquire"):
            face.pop(k, None)
    fe_cfg = {"face": face, "sampling": to_dict(cfg.sampling), "crops": with_crops,
              "v": 1}
    h = hashlib.sha256(json.dumps(fe_cfg, sort_keys=True).encode()).hexdigest()[:12]
    return f"{sha256[:16]}_{h}"


def save_frontend(path: Path, fe: FrontEndOutput, seconds: float) -> None:
    """Write a front-end output and its run time ``seconds`` to the ``.npz`` file ``path``.

    Face crops are stored as float16 to limit the file size. The file is written under a
    temporary name and renamed, so that an interrupted run leaves no partial cache file.
    """
    tr = fe.traces
    arrays = dict(t=tr.t, rgb=tr.rgb, n_pix=tr.n_pix, occlusion=tr.occlusion, face_px=tr.face_px,
                  valid=tr.valid, roi_names=np.array(tr.roi_names), status=np.array(fe.status),
                  seconds=np.array(seconds), facing=tr.facing,
                  **{f"aux_{k}": v for k, v in tr.aux.items()})
    if fe.crops is not None:
        arrays["crops"] = fe.crops.astype(np.float16)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_frontend(path: Path) -> tuple[FrontEndOutput, float]:
    """Read a cached front-end output; returns it with the run time in seconds that was
    measured when it was computed."""
    z = np.load(path, allow_pickle=False)
    tr = TraceSet(z["t"], z["rgb"], z["n_pix"], z["occlusion"], z["face_px"],
                  tuple(str(s) for s in z["roi_names"]), z["valid"],
                  facing=z["facing"] if "facing" in z else None,
                  aux={k[4:]: z[k] for k in z.files if k.startswith("aux_")})
    crops = z["crops"].astype(np.float32) if "crops" in z else None
    status = [str(s) for s in z["status"]]
    tr.meta["status"] = status
    return FrontEndOutput(tr, crops, status), float(z["seconds"])


def run_frontend_file(video: Path, t0: float, cfg: Config, with_crops: bool,
                      landmarker_factory, detector_factory=None, time_scale: float = 1.0
                      ) -> tuple[FrontEndOutput, float]:
    """Run the face front end on one video file.

    Each frame time t of the file is mapped to ``t * time_scale + t0``, the source clock of
    the reference. ``landmarker_factory`` and ``detector_factory`` return a new face-mesh
    model and a new face detector; both are closed before the function returns. Returns
    the front-end output and the processing time in seconds.
    """
    from ..io.video import VideoFileSource
    from ..pipeline.frontend import run_frontend
    src = VideoFileSource(video)
    shifted = ((t * time_scale + t0, f) for t, f in src)
    lm = landmarker_factory()
    det = detector_factory() if detector_factory else None
    try:
        start = time.perf_counter()
        fe = run_frontend(shifted, cfg, lm, with_crops=with_crops, detector=det)
        return fe, time.perf_counter() - start
    finally:
        lm.close()
        if det is not None:
            det.close()


def get_frontend(entry: Entry, root: Path, cfg: Config, cache_dir: Path | None,
                 with_crops: bool, landmarker_factory, detector_factory=None
                 ) -> tuple[FrontEndOutput, float, bool]:
    """Return the front-end output of a manifest entry, from the cache when present.

    ``root`` is the test-set root and ``cache_dir`` the cache directory (None disables the
    cache). Returns (output, front-end time in seconds, whether the output came from the
    cache); for a cached output the time is the one stored with it.
    """
    path = None
    scale = float(entry.meta.get("time_scale", 1.0))
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # A rescaled clock gives a different front-end output from the same file, so the
        # scale is made part of the key.
        sha = entry.sha256 if scale == 1.0 else f"{entry.sha256}@t{scale:.9f}"
        path = cache_dir / f"{frontend_key(sha, cfg, with_crops)}.npz"
        if path.exists():
            fe, sec = load_frontend(path)
            return fe, sec, True
    fe, sec = run_frontend_file(resolve(root, entry.video), entry.t0, cfg, with_crops,
                                landmarker_factory, detector_factory, scale)
    if path is not None:
        save_frontend(path, fe, sec)
    return fe, sec, False


# ---------------------------------------------------------------------------- windows, strata
def window_grid(t_video: np.ndarray, ref_span: tuple[float, float], win_s: float,
                hop_s: float) -> np.ndarray:
    """Return the window centres of one recording, in seconds on the source clock.

    The centres are the multiples of ``hop_s`` whose whole window of ``win_s`` seconds lies
    inside both the video span (``t_video``, frame times) and ``ref_span`` (first and last
    reference time). The array is empty when the spans overlap by less than one window.
    """
    lo = max(t_video[0], ref_span[0]) + win_s / 2
    hi = min(t_video[-1], ref_span[1]) - win_s / 2
    if hi < lo:
        return np.zeros(0)
    # The tolerance of 1e-9 keeps a centre that lies on a limit up to rounding error.
    k0, k1 = int(np.ceil(lo / hop_s - 1e-9)), int(np.floor(hi / hop_s + 1e-9))
    return hop_s * np.arange(k0, k1 + 1)


def ref_span(ref) -> tuple[float, float]:
    """Return the first and last time (s) of a reference: of its BVP when present,
    otherwise of its device HR series."""
    s = ref.bvp if ref.bvp is not None else ref.hr
    return float(s.t[0]), float(s.t[-1])


def recording_ita(traces: TraceSet) -> float:
    """Return the ITA in degrees of one recording.

    The value is computed by ``face/skin_tone.py`` from the median colour of the glabella
    and medial-forehead regions over the tracked frames, restricted to the well-lit frames
    when the front end recorded the light level.
    """
    from ..face.skin_tone import subject_skin_tone
    return subject_skin_tone(traces, _ITA_ROIS).ita


def face_bin(px: float) -> str:
    """Return the label of the face-size stratum (``FACE_BINS``) of a face width in pixels."""
    if not np.isfinite(px):
        return "unknown"
    for lo, hi in FACE_BINS:
        if lo <= px < hi:
            return f"{lo}-{hi:g}px" if np.isfinite(hi) else f">={lo}px"
    return "unknown"


# ---------------------------------------------------------------------------- main loop
@dataclass
class EvalConfig:
    """Options of one evaluation run."""

    methods: tuple[str, ...] = ("pos",)            # names registered in METHODS
    conditions: tuple[str, ...] | None = None      # None = all in the manifest
    ref_method: str = "fft"                        # reference HR: fft | peaks | device
    with_crops: bool = False                       # keep face crops even if no method needs them
    cache_dir: str | None = "cache/frontend"       # front-end cache; None = no cache
    plots: bool = True                             # write Bland-Altman plots
    shard: tuple[int, int] = (0, 1)                # (i, n): only subjects i, i+n, ... in sorted order
    ita_from: tuple[str, ...] = ()                 # windows.csv files with clean rows that supply the ITA


def load_ita_map(paths) -> dict[str, float]:
    """Read the ITA of each recording from the clean rows of existing ``windows.csv`` files.

    ``paths`` is one path or a sequence of paths. Returns a dictionary from recording key
    to ITA in degrees; the first file that lists a recording takes precedence. The map
    serves test sets that hold no clean condition: without it the ITA of a recording would
    be measured on a degraded condition, and conditions that shift colour bias it.
    """
    import csv
    out: dict[str, float] = {}
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("condition") == "clean" and row.get("ita") not in (None, ""):
                    out.setdefault(row["key"], float(row["ita"]))
    return out


def evaluate(root: str | Path, out_dir: str | Path, cfg: Config, ecfg: EvalConfig,
             landmarker_factory, detector_factory=None, entries: list[Entry] | None = None,
             log: Callable[[str], None] = print) -> list[dict]:
    """Evaluate the methods of ``ecfg`` over a frozen test set and write the run directory.

    Args:
        root: root directory of the test set (holds the manifest).
        out_dir: run directory; receives ``windows.csv``, ``timing.csv``, ``summary.csv``,
            ``summary.md`` and, with ``ecfg.plots``, the directory ``bland_altman``.
        cfg: system configuration (front end, branches, windows, tracker).
        ecfg: evaluation options.
        landmarker_factory: callable that returns a new face-mesh model.
        detector_factory: optional callable that returns a new face detector.
        entries: manifest entries to use instead of the manifest under ``root``.
        log: receives one progress line per entry.

    Returns:
        The summary rows (see ``summarise``).
    """
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = entries if entries is not None else load_manifest(root)
    if ecfg.conditions is not None:
        entries = [e for e in entries if e.condition in ecfg.conditions]
    entries = shard_entries(entries, *ecfg.shard)
    missing = [m for m in ecfg.methods if m not in METHODS]
    if missing:
        raise ValueError(f"unknown method(s) {missing}; registered: {sorted(METHODS)}")
    cache = Path(ecfg.cache_dir) if ecfg.cache_dir else None
    with_crops = ecfg.with_crops or any(m in NEEDS_CROPS for m in ecfg.methods)
    win, hop = cfg.window.win_s, cfg.window.hop_s
    rows: list[dict] = []
    timing: list[dict] = []
    ita_by_key: dict[str, float] = load_ita_map(ecfg.ita_from) if ecfg.ita_from else {}
    # The clean condition is processed first, so that the ITA of every recording is measured
    # on its clean file before the degraded conditions of that recording are scored.
    for e in sorted(entries, key=lambda e: (e.condition != "clean", e.key, e.condition)):
        fe, sec, cached = get_frontend(e, root, cfg, cache, with_crops,
                                       landmarker_factory, detector_factory)
        tr = fe.traces
        if e.key not in ita_by_key:
            if e.condition != "clean":
                log(f"[eval] {e.key}: no clean condition and no --ita-from entry; ITA taken "
                    f"from {e.condition}, which colour-shifting conditions bias")
            ita_by_key[e.key] = recording_ita(tr)
        ita = ita_by_key[e.key]
        ita_name, fitz = ita_category(ita)
        ref = load_reference(resolve(root, e.reference))
        centers = window_grid(tr.t, ref_span(ref), win, hop)
        if centers.size == 0:
            log(f"[eval] {e.condition} {e.key}: no overlapping windows, skipped")
            continue
        ref_hr, ref_ok = ref.hr_windows(centers, win, cfg.band.f_lo, cfg.band.f_hi, ecfg.ref_method)
        # Median face width (pixels) over the tracked frames of each window; nan without any.
        fpx = np.array([np.nanmedian(tr.face_px[window_mask(tr.t, c, win) & tr.valid])
                        if np.any(window_mask(tr.t, c, win) & tr.valid) else np.nan
                        for c in centers])
        timing.append({"key": e.key, "condition": e.condition, "frames": len(tr),
                       "frontend_s": sec, "ms_per_frame": 1000 * sec / max(len(tr), 1),
                       "cached": cached, "tracked_frac": float(tr.valid.mean())})
        for m in ecfg.methods:
            t1 = time.perf_counter()
            out = METHODS[m](fe, cfg, centers)
            dt = time.perf_counter() - t1
            if out.hr.shape != centers.shape:
                raise RuntimeError(f"method {m} returned {out.hr.shape} for {centers.shape} windows")
            timing.append({"key": e.key, "condition": e.condition, "method": m,
                           "method_s": dt, "ms_per_window": 1000 * dt / centers.size})
            for i, c in enumerate(centers):
                rows.append({"dataset": e.dataset, "record": e.record_id, "subject": e.subject_id,
                             "key": e.key, "condition": e.condition, "method": m, "t": float(c),
                             "est": float(out.hr[i]), "ref": float(ref_hr[i]) if ref_ok[i] else np.nan,
                             "quality": float(out.quality[i]), "face_px": float(fpx[i]),
                             "face_bin": face_bin(fpx[i]), "ita": ita, "ita_cat": ita_name,
                             "fitzpatrick": fitz})
        log(f"[eval] {e.condition:10s} {e.key}: {centers.size} windows, "
            f"tracked {tr.valid.mean():.0%}, front end {1000 * sec / max(len(tr), 1):.1f} ms/frame"
            f"{' (cached)' if cached else ''}")
    _write_csv(out_dir / "windows.csv", rows)
    _write_csv(out_dir / "timing.csv", timing)
    summary = summarise(rows)
    _write_csv(out_dir / "summary.csv", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    if ecfg.plots:
        _plots(rows, out_dir / "bland_altman")
    return summary


def shard_entries(entries: list[Entry], i: int, n: int) -> list[Entry]:
    """Return the entries of every ``n``-th subject, in sorted order of subject id, from ``i``.

    All conditions of a subject stay in the same shard, so the clean recording of a
    subject still supplies the ITA of its degraded recordings.
    """
    if n <= 1:
        return entries
    subjects = sorted({e.subject_id for e in entries})
    mine = {s for k, s in enumerate(subjects) if k % n == i}
    return [e for e in entries if e.subject_id in mine]


_FLOAT_COLS = ("t", "est", "ref", "quality", "face_px", "ita")


def read_windows(path: str | Path) -> list[dict]:
    """Read a ``windows.csv`` file; the numeric columns are converted to float, with an
    empty field read as nan."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in _FLOAT_COLS:
            if k in r:
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
    return rows


def merge_runs(parts: list[str | Path], out_dir: str | Path, plots: bool = False) -> list[dict]:
    """Join the run directories of a sharded evaluation into one run directory.

    The window and timing rows of ``parts`` are concatenated and the summary is recomputed
    from the joined windows; ``plots`` also writes the Bland-Altman plots. Returns the
    summary rows.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, timing = [], []
    for p in parts:
        p = Path(p)
        if (p / "windows.csv").stat().st_size:
            rows += read_windows(p / "windows.csv")
        if (p / "timing.csv").exists() and (p / "timing.csv").stat().st_size:
            with open(p / "timing.csv", newline="", encoding="utf-8") as fh:
                timing += list(csv.DictReader(fh))
    _write_csv(out_dir / "windows.csv", rows)
    _write_csv(out_dir / "timing.csv", timing)
    summary = summarise(rows)
    _write_csv(out_dir / "summary.csv", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    if plots:
        _plots(rows, out_dir / "bland_altman")
    return summary


def _group(rows, keys):
    """Group rows by the tuple of their values in ``keys``, in order of first occurrence."""
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def summarise(rows: list[dict]) -> list[dict]:
    """Compute the summary rows from the window rows of a run.

    For each (condition, method) the summary holds: the window-level metrics over all
    windows (level "window", stratum "all"); the video-level metrics (level "video"); and
    the window-level metrics per skin-tone group (stratum "ita:<category>") and per face
    size (stratum "face:<bin>"). Each row carries the coverage, the number of recordings
    and the fields of ``metrics.Agreement``.
    """
    out = []

    def add(cond, method, level, stratum, rs):
        """Append the summary row of the rows ``rs``."""
        est = np.array([r["est"] for r in rs], float)
        ref = np.array([r["ref"] for r in rs], float)
        has_ref = np.isfinite(ref)
        # Coverage: fraction of the windows with a valid reference that have an estimate.
        cov = float(np.isfinite(est[has_ref]).mean()) if has_ref.any() else float("nan")
        a = agreement(est, ref)
        out.append({"condition": cond, "method": method, "level": level, "stratum": stratum,
                    "coverage": cov, "n_records": len({r["key"] for r in rs}), **a.as_dict()})

    for (cond, method), rs in _group(rows, ("condition", "method")).items():
        add(cond, method, "window", "all", rs)
        # Video level: one pair per recording, the median estimate against the mean reference.
        vids = []
        for key, vr in _group(rs, ("key",)).items():
            est = np.array([r["est"] for r in vr], float)
            ref = np.array([r["ref"] for r in vr], float)
            if np.isfinite(ref).any():
                vids.append({"key": key[0], "est": float(np.nanmedian(est)) if np.isfinite(est).any()
                             else np.nan, "ref": float(np.nanmean(ref))})
        if vids:
            add(cond, method, "video", "all", vids)
        for (cat,), sr in _group(rs, ("ita_cat",)).items():
            add(cond, method, "window", f"ita:{cat}", sr)
        for (fb,), sr in _group(rs, ("face_bin",)).items():
            add(cond, method, "window", f"face:{fb}", sr)
    order = {"window": 0, "video": 1}
    out.sort(key=lambda d: (d["condition"], d["method"], order[d["level"]], d["stratum"] != "all",
                            d["stratum"]))
    return out


def summary_markdown(summary: list[dict]) -> str:
    """Format the summary rows as one Markdown table (errors in bpm)."""
    lines = ["| condition | method | level | stratum | n | coverage | MAE | RMSE | r | BA bias [LoA] | <=5 bpm |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(
            f"| {s['condition']} | {s['method']} | {s['level']} | {s['stratum']} | {s['n']} | "
            f"{s['coverage']:.0%} | {s['mae']:.2f} | {s['rmse']:.2f} | {s['pearson_r']:.3f} | "
            f"{s['ba_bias']:+.2f} [{s['ba_loa_lo']:+.1f}, {s['ba_loa_hi']:+.1f}] | {s['within5']:.0%} |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows to a CSV file whose columns are the union of the row keys, in order of
    first occurrence. An empty list gives an empty file."""
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _plots(rows: list[dict], out: Path) -> None:
    """Write one Bland-Altman plot per (condition, method) with at least three valid pairs
    to the directory ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for (cond, method), rs in _group(rows, ("condition", "method")).items():
        est = np.array([r["est"] for r in rs], float)
        ref = np.array([r["ref"] for r in rs], float)
        if (np.isfinite(est) & np.isfinite(ref)).sum() >= 3:
            bland_altman_plot(est, ref, f"{method} / {cond}", str(out / f"{cond}__{method}.png"))
