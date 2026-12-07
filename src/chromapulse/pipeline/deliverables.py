"""Round 1 deliverables of the IEEE Signal Processing Cup 2027 (FaceVitals).

One call writes, into a single folder, the files named by the official competition document.

``Round1_Baseline_None.mat`` holds six MATLAB structures:

    facial_video      file name, frame size, nominal frame rate, frame count, duration and
                      codec of the source video; the analysis rate and frame count; and, on
                      request, the 72 x 72 face crops on the 10 Hz analysis grid (uint8)
    roi_data          time stamps; per-region mean RGB, skin-pixel count, unoccluded fraction
                      and bounding box; face width; validity flag; region names
    reference_signal  reference BVP and device heart rate with their time stamps
    processed_signal  fused BVP and the BVP of each branch; heart-rate track with confidence;
                      heart rate of each branch; fusion weight of the network branch; SNR
    metrics           MAE, RMSE, MAPE, Pearson r with its 95 % interval, Bland-Altman bias and
                      limits of agreement, share of windows within 5 bpm, coverage, reference
                      heart rate per window and processing time
    params            camera resolution, frame rate, illuminance, camera-to-subject distance,
                      Fitzpatrick skin type, subject age and constraints applied, followed by
                      the complete configuration and the software versions

``processed_output.csv`` has one row per heart-rate window, ``reference_signal.csv`` holds the
reference as read, ``target_video.mp4`` is the input video (written on request) and
``summary.json`` repeats the scalar metrics.

MATLAB has no null value: a missing scalar is stored as NaN and a missing array as empty.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np

from ..config import Config, to_dict
from ..eval.metrics import agreement
from ..face.skin_tone import subject_skin_tone
from ..reference import Reference
from .offline import PipelineResult

TARGET_VIDEO = "target_video.mp4"

# Keys of the acquisition metadata that map onto the fields required in ``params``.
REQUIRED_METADATA = ("illuminance_lux", "camera_distance_m", "fitzpatrick_skin_type",
                     "subject_age_years", "constraints_applied")


def _nan(x):
    return np.nan if x is None else x


def _mat_safe(obj):
    """Convert nested Python containers into values that ``scipy.io.savemat`` can store."""
    if isinstance(obj, dict):
        return {str(k): _mat_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if all(isinstance(v, str) for v in obj):
            return np.array(obj, dtype=object)
        return np.array([_mat_safe(v) for v in obj], dtype=object) if any(
            isinstance(v, (dict, list, tuple)) for v in obj) else np.asarray(obj, dtype=float)
    if obj is None:
        return np.nan
    return obj


def _json_safe(obj):
    """Replace non-finite numbers by ``None`` so that the JSON output is strictly valid."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def versions() -> dict:
    """Versions of the packages that determine the numerical result."""
    out = {}
    for name, module in (("numpy", "numpy"), ("scipy", "scipy"), ("opencv", "cv2"),
                         ("mediapipe", "mediapipe"), ("onnxruntime", "onnxruntime"),
                         ("torch", "torch")):
        try:
            out[name] = str(getattr(__import__(module), "__version__", "unknown"))
        except Exception:
            out[name] = "not installed"
    from .. import __version__
    out["chromapulse"] = __version__
    return out


def compute_metrics(res: PipelineResult, ref: Reference | None, cfg: Config,
                    ref_method: str | None = None) -> dict:
    """Agreement between the heart-rate track and the reference on the same windows.

    The reference heart rate of a window is the dominant frequency of the reference BVP
    (``fft``); a reference that carries only a device heart-rate series is averaged over the
    window instead (``device``).
    """
    t, hr, _ = res.hr_array()
    m: dict = {"timing": res.timing}
    if ref is None:
        return m
    if ref_method is None:
        ref_method = "fft" if ref.bvp is not None else "device"
    rh, ok = ref.hr_windows(t, cfg.window.win_s, cfg.band.f_lo, cfg.band.f_hi, ref_method)
    m.update(agreement(hr, np.where(ok, rh, np.nan)).as_dict())
    m["coverage"] = float(np.isfinite(hr[ok]).mean()) if ok.any() else float("nan")
    m["reference_method"] = ref_method
    m["ref_hr"] = rh
    return m


def read_metadata(path: str | Path | None) -> dict:
    """Acquisition metadata from a YAML or JSON file (a mapping); empty when no file is given."""
    if not path:
        return {}
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the metadata file must contain a mapping")
    return data


def acquisition_params(video: dict, res: PipelineResult, metadata: dict | None) -> dict:
    """The acquisition fields that the competition requires in ``params``.

    Resolution and frame rate are read from the video. Illuminance, camera distance, subject
    age and the constraints applied cannot be derived from the video and are taken from the
    metadata; a value that is not known is stored as NaN. The Fitzpatrick type is the reported
    one when the metadata gives it; otherwise it is estimated from the skin colour of the
    forehead (individual typology angle) and ``fitzpatrick_source`` says so.
    """
    meta = dict(metadata or {})
    tone = subject_skin_tone(res.fe.traces)
    reported = meta.pop("fitzpatrick_skin_type", None)
    out = {
        "camera_resolution": [video.get("width", np.nan), video.get("height", np.nan)],
        "frame_rate_fps": video.get("fps_nominal", np.nan),
        "illuminance_lux": _nan(meta.pop("illuminance_lux", None)),
        "camera_distance_m": _nan(meta.pop("camera_distance_m", None)),
        "fitzpatrick_skin_type": str(reported) if reported is not None else tone.fitzpatrick,
        "fitzpatrick_source": ("reported with the recording" if reported is not None else
                               "estimated from skin colour (individual typology angle)"),
        "subject_age_years": _nan(meta.pop("subject_age_years", None)),
        "constraints_applied": str(meta.pop("constraints_applied", "None")),
        "skin_tone_estimate": tone.as_dict(),
    }
    out.update(meta)                      # dataset, subject, camera and free-text notes
    return out


def write_round1(out_dir: str | Path, res: PipelineResult, cfg: Config,
                 video_path: str | None = None, reference: Reference | None = None,
                 embed_crops: bool = False, copy_video: bool = False,
                 name: str = "Round1_Baseline_None", metadata: dict | None = None) -> dict:
    """Write the Round 1 files for one processed video and return the scalar metrics."""
    from scipy.io import savemat
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr = res.fe.traces
    t, hr, conf = res.hr_array()
    metrics = compute_metrics(res, reference, cfg)
    hr_a = np.array([fw.hr_branches.get("A", np.nan) for fw in res.fused])
    hr_b = np.array([fw.hr_branches.get("B", np.nan) for fw in res.fused])
    w_b = np.array([fw.weights.get("B", 0.0) for fw in res.fused])
    snr = np.array([fw.snr_db for fw in res.fused])
    fpx = np.array([fw.face_px for fw in res.fused])

    stored_name = TARGET_VIDEO if (copy_video and video_path) else Path(video_path or "").name
    video = {"file": stored_name, "analysis_fps": cfg.sampling.target_fps,
             "n_frames_analysis": len(tr)}
    if video_path:
        try:
            from ..io.video import probe
            info = probe(video_path)
            video.update(width=info.width, height=info.height, fps_nominal=info.fps_nominal,
                         n_frames=_nan(info.n_frames), duration_s=_nan(info.duration),
                         source_codec=info.codec)
        except Exception:
            pass
    if embed_crops and res.fe.crops is not None:
        video["face_crops"] = np.clip(np.round(res.fe.crops), 0, 255).astype(np.uint8)
        video["face_crops_fps"] = cfg.sampling.target_fps
    boxes = res.fe.roi_boxes if res.fe.roi_boxes is not None else np.zeros((0, len(tr.roi_names), 4))
    roi = {"t": tr.t, "rgb": tr.rgb, "n_pix": tr.n_pix, "occlusion": tr.occlusion,
           "boxes_xyxy": boxes, "face_px": tr.face_px, "valid": tr.valid.astype(np.uint8),
           "roi_names": np.array(tr.roi_names, dtype=object)}
    refd = {"t_bvp": np.zeros(0), "bvp": np.zeros(0), "t_hr": np.zeros(0), "hr": np.zeros(0)}
    if reference is not None:
        if reference.bvp is not None:
            refd.update(t_bvp=reference.bvp.t, bvp=reference.bvp.x)
        if reference.hr is not None:
            refd.update(t_hr=reference.hr.t, hr=reference.hr.x)
    proc = {"t": res.bvp.t, "bvp": res.bvp.x, "bvp_valid": res.bvp.valid.astype(np.uint8),
            "bvp_chrominance": res.chrominance.bvp.x,
            "bvp_network": res.bvp_b.x if res.bvp_b is not None else np.zeros(0),
            "hr_t": t, "hr_bpm": hr, "hr_confidence": conf, "hr_chrominance": hr_a,
            "hr_network": hr_b, "weight_network": w_b, "snr_db": snr}
    met = {k: (_nan(v) if not isinstance(v, (dict, np.ndarray)) else v)
           for k, v in metrics.items() if k != "timing"}
    met["timing"] = {k: float(v) for k, v in res.timing.items()}

    config = to_dict(cfg)
    weight_files = [Path(w.strip()).name for w in str(cfg.network.weights).split(",") if w.strip()]
    config["network"]["weights"] = ",".join(weight_files)      # file names only, no local paths
    params = acquisition_params(video, res, metadata)
    params.update(network_branch_used=bool(res.bvp_b is not None),
                  network_ensemble_size=len(weight_files) if res.bvp_b is not None else 0,
                  config=config, versions=versions())
    savemat(out / f"{name}.mat", {"facial_video": _mat_safe(video), "roi_data": roi,
                                   "reference_signal": refd, "processed_signal": proc,
                                   "metrics": _mat_safe(met), "params": _mat_safe(params)},
            do_compression=True, long_field_names=True)

    with open(out / "processed_output.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "hr_bpm", "confidence", "hr_chrominance_bpm", "hr_network_bpm",
                    "weight_network", "snr_db", "face_px", "ref_hr_bpm"])
        rh = metrics.get("ref_hr", np.full(len(t), np.nan))
        for row in zip(t, hr, conf, hr_a, hr_b, w_b, snr, fpx, rh):
            w.writerow([f"{v:.4f}" if np.isfinite(v) else "" for v in row])
    if reference is not None:
        write_reference_csv(out / "reference_signal.csv", reference)
    if copy_video and video_path:
        copy_target_video(video_path, out / TARGET_VIDEO)
    summary = {k: v for k, v in metrics.items() if k != "ref_hr"}
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), indent=1))
    return summary


def write_reference_csv(path: Path, reference: Reference) -> None:
    """The reference as read: time and BVP, with the device heart rate when both share one
    time base; time and heart rate when the reference has no BVP."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        if reference.bvp is not None:
            same = (reference.hr is not None and reference.hr.t.shape == reference.bvp.t.shape
                    and np.allclose(reference.hr.t, reference.bvp.t))
            w.writerow(["time_s", "bvp"] + (["hr_bpm"] if same else []))
            for k, (a, b) in enumerate(zip(reference.bvp.t, reference.bvp.x)):
                extra = []
                if same:
                    h = reference.hr.x[k]
                    extra = [f"{h:.4f}" if reference.hr.valid[k] else ""]
                w.writerow([f"{a:.4f}", f"{b:.6g}"] + extra)
        else:
            w.writerow(["time_s", "hr_bpm"])
            for a, b in zip(reference.hr.t, reference.hr.x):
                w.writerow([f"{a:.4f}", f"{b:.4f}"])


def copy_target_video(src: str | Path, dst: Path) -> None:
    """Write ``target_video.mp4``: an MP4 input is copied unchanged; any other container is
    re-encoded once to H.264 at constant rate factor 10 with the original frame timing, which
    stays far above the 5 Mbit/s that the competition asks for a baseline recording."""
    src = Path(src)
    if dst.exists() and src.resolve() == dst.resolve():
        return                            # the input already is the target video of this folder
    if src.suffix.lower() == ".mp4":
        shutil.copy(src, dst)
        return
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-map", "0:v:0",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "10", "-pix_fmt", "yuv420p",
                    "-fps_mode", "passthrough", str(dst)], check=True)


def read_reference(path: str | Path) -> Reference:
    """Reference from a CSV file (``read_reference_csv``), a UBFC-rPPG DATASET_2
    ``ground_truth.txt`` or a UBFC-rPPG DATASET_1 ``gtdump.xmp``."""
    p = Path(path)
    if p.suffix.lower() == ".xmp":
        from ..data.ubfc import read_gtdump
        return read_gtdump(p)
    if p.suffix.lower() == ".txt":
        from ..data.ubfc import read_ground_truth_txt
        return read_ground_truth_txt(p)
    return read_reference_csv(p)


def read_reference_csv(path: str | Path) -> Reference:
    """CSV with a header row: a time column in seconds (``time_s``, ``t``, ``time`` or
    ``timestamp``) and a BVP column (``bvp``, ``ppg`` or ``signal``) and/or a heart-rate column
    in beats per minute (``hr``, ``hr_bpm`` or ``heart_rate``)."""
    from ..types import Signal
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} is empty")
    keys = {k.lower().strip(): k for k in rows[0]}
    tk = next((keys[k] for k in ("time_s", "t", "time", "timestamp") if k in keys), None)
    if tk is None:
        raise ValueError(f"{path}: no time column (time_s, t, time, timestamp)")
    t = np.array([float(r[tk]) for r in rows])
    bvp = hr = None
    for name in ("bvp", "ppg", "signal"):
        if name in keys:
            bvp = Signal(t, np.array([float(r[keys[name]]) for r in rows]))
            break
    for name in ("hr", "hr_bpm", "heart_rate"):
        if name in keys:
            x = np.array([float(r[keys[name]]) for r in rows])
            hr = Signal(t, x, np.isfinite(x) & (x > 20))
            break
    if bvp is None and hr is None:
        raise ValueError(f"{path}: a bvp/ppg column or an hr column is required")
    return Reference(bvp, hr)
