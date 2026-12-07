"""Command-line entry point ``chromapulse-run``: heart rate from a video file or a camera.

    chromapulse-run video.mp4 --config configs/submission.yaml --weights <networks> \\
        --reference reference.csv --out results/
    chromapulse-run --camera 0 --config configs/submission.yaml --weights <networks>

File mode processes the whole recording and writes the Round 1 deliverables
(``Round1_Baseline_None.mat``, ``processed_output.csv``, ``reference_signal.csv`` and
``summary.json``; see ``pipeline/deliverables.py``). Camera mode prints one estimate per
second and can log the estimates to a CSV file.

``--weights`` takes one network file or a comma-separated list (an ensemble). Without it only
the chrominance branch runs; its spectra pass through the same fusion and tracking stages.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time

import numpy as np

from ..config import load_config


def _open_face_models(cfg, mode):
    """The face landmarker and the full-range face detector used by the front end."""
    from ..face.landmarker import FaceBoxDetector, FaceLandmarker
    return (FaceLandmarker(cfg.face.model_path, max_faces=cfg.face.max_faces, mode=mode,
                           blendshapes=cfg.face.blendshapes),
            FaceBoxDetector())


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of ``chromapulse-run``."""
    ap = argparse.ArgumentParser(prog="chromapulse-run", description=__doc__.split("\n")[0])
    ap.add_argument("video", nargs="?", help="video file to process")
    ap.add_argument("--camera", type=int, default=None, help="camera index for live operation")
    ap.add_argument("--out", default="outputs/run", help="output folder (file mode)")
    ap.add_argument("--reference", default=None,
                    help="reference signal: CSV (time_s with bvp and/or hr), UBFC-rPPG "
                         "ground_truth.txt or gtdump.xmp")
    ap.add_argument("--weights", default=None,
                    help="network file (.onnx, .pt or .pth) or a comma-separated list")
    ap.add_argument("--metadata", default=None,
                    help="YAML or JSON file with the acquisition metadata stored in params")
    ap.add_argument("--name", default="Round1_Baseline_None",
                    help="name of the .mat file, Round<X>_<Condition>_<Constraint>")
    ap.add_argument("--embed-crops", action="store_true",
                    help="store the 72 x 72 face crops in facial_video")
    ap.add_argument("--copy-video", action="store_true",
                    help="write the input video as target_video.mp4")
    ap.add_argument("--seconds", type=float, default=0.0, help="camera mode: stop after this long")
    ap.add_argument("--log", default=None, help="camera mode: CSV log of the estimates")
    ap.add_argument("--config", default=None, help="YAML configuration file")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE",
                    help="configuration overrides applied after the file")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Load the configuration and the networks, then process a file or a camera stream."""
    ap = build_parser()
    a = ap.parse_args(argv)
    overrides = list(a.set) + ([f"network.weights={a.weights}"] if a.weights else [])
    cfg = load_config(a.config, overrides)
    runner = None
    if cfg.network.weights:
        from ..network.inference import NetworkRunner
        runner = NetworkRunner(cfg.network.weights, cfg.network.device, cfg.network.threads or None)

    if a.camera is not None:
        return _run_camera(a, cfg, runner)
    if not a.video:
        ap.error("give a video file or --camera")
    return _run_file(a, cfg, runner)


def _run_file(a, cfg, runner) -> int:
    """Process one recorded video and write the Round 1 deliverables."""
    from ..io.video import VideoFileSource
    from .deliverables import read_metadata, read_reference, write_round1
    from .offline import run_pipeline
    ref = read_reference(a.reference) if a.reference else None
    metadata = read_metadata(a.metadata)
    lm, det = _open_face_models(cfg, "image")
    try:
        res = run_pipeline(VideoFileSource(a.video), cfg, lm, det, runner)
    finally:
        lm.close()
        det.close()
    summary = write_round1(a.out, res, cfg, a.video, ref, a.embed_crops, a.copy_video,
                           name=a.name, metadata=metadata)
    t, hr, _ = res.hr_array()
    median = float(np.nanmedian(hr)) if np.isfinite(hr).any() else float("nan")
    print(f"{len(t)} HR windows, median HR {median:.1f} bpm; outputs in {a.out}")
    if "mae" in summary:
        print(f"against the reference: MAE {summary['mae']:.2f} bpm, RMSE {summary['rmse']:.2f} bpm, "
              f"Pearson r {summary['pearson_r']:.3f}")
    return 0


def _run_camera(a, cfg, runner) -> int:
    """Process a camera stream, printing (and optionally logging) one estimate per second."""
    from ..io.video import CameraSource
    from .online import OnlinePipeline
    lm, det = _open_face_models(cfg, "image")
    pipe = OnlinePipeline(cfg, lm, det, runner)
    log = open(a.log, "w", newline="") if a.log else None
    wr = csv.writer(log) if log else None
    if wr:
        wr.writerow(["emit_t", "window_center_t", "hr_bpm", "confidence", "snr_db", "latency_ms"])
    start = time.time()
    try:
        for t, frame in CameraSource(a.camera):
            for e in pipe.push(t, frame):
                h = e.hr
                print(f"{e.emit_t:7.1f}s  HR {h.bpm:6.1f} bpm  conf {h.conf:.2f}  "
                      f"SNR {h.sqi_db:5.1f} dB  {e.latency_ms:5.0f} ms", flush=True)
                if wr:
                    wr.writerow([f"{e.emit_t:.3f}", f"{h.t:.3f}", f"{h.bpm:.2f}",
                                 f"{h.conf:.3f}", f"{h.sqi_db:.2f}", f"{e.latency_ms:.1f}"])
            if a.seconds and time.time() - start > a.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        lm.close()
        det.close()
        if log:
            log.close()
    print(pipe.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
