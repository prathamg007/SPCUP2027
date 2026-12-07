"""``chromapulse-degrade``: render one degraded copy of a video with a JSON sidecar.

The command applies one constraint simulation (a ``DegradeSpec``, ``degrade/apply.py``) to
a video file. The steps are, in this order: frame selection to a low frame rate (--fps), a
synthetic face mask (--mask), a smaller face (--face-px), a resolution limit (--res), low
light (--lux, --lux-model) and H.264 encoding at a bitrate cap (--kbps) or at constant
quality (--crf). A step whose option is not given is left out. The video is written to
OUTPUT and the parameters used, with the achieved bitrate, to OUTPUT.json. The face
landmark model (--model) is loaded only when a mask or a face size is requested.

Examples:
    chromapulse-degrade in.avi out.mp4 --fps 10 --kbps 500
    chromapulse-degrade in.avi out.mp4 --res 320x240 --res-method bicubic --crf 0
    chromapulse-degrade in.avi out.mp4 --lux 0.17 --lux-model rules_poisson --seed 3
    chromapulse-degrade in.avi out.mp4 --mask surgical --face-px 40 --start 10 --duration 60
"""

from __future__ import annotations

import argparse
import json
import sys


def _res(text: str) -> tuple[int, int]:
    """Parse a resolution argument of the form ``WxH`` into ``(W, H)`` in pixels."""
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError as e:
        raise argparse.ArgumentTypeError("resolution must look like 320x240") from e


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the command; the module docstring is its description."""
    p = argparse.ArgumentParser(prog="chromapulse-degrade", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--fps", type=float)
    p.add_argument("--fps-phase", type=float, default=0.0)
    p.add_argument("--kbps", type=float)
    p.add_argument("--res", type=_res, help="bounding box WxH, aspect ratio kept")
    p.add_argument("--res-method", choices=["area", "bicubic"], default="area")
    p.add_argument("--mask", choices=["surgical", "cloth", "n95"])
    p.add_argument("--mask-drop", type=float)
    p.add_argument("--face-px", type=float, help="target face width in the output frame")
    p.add_argument("--lux", type=float, help="light attenuation factor, e.g. 0.17 for 300 -> 50 lux")
    p.add_argument("--lux-model", choices=["camera", "rules_poisson", "rules_gaussian"],
                   default="camera", help="camera: linear light + auto-exposure gain; rules_*: "
                   "the low-light simulation suggested in the competition document (attenuate, then Poisson or Gaussian noise)")
    p.add_argument("--crf", type=float, help="CRF when --kbps is not given (0 = lossless)")
    p.add_argument("--gop", type=int, default=30)
    p.add_argument("--preset", default="veryfast")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="models/face_landmarker.task")
    p.add_argument("--start", type=float, default=0.0, help="start time (s)")
    p.add_argument("--duration", type=float, help="seconds to process")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the command and return the exit status (0 on success).

    A summary (output size, number of frames, effective frame rate) is printed as JSON,
    followed by the achieved bitrate.
    """
    args = build_parser().parse_args(argv)
    from ..io.video import VideoFileSource
    from .apply import DegradeSpec, degrade_to_file

    spec = DegradeSpec(fps=args.fps, fps_phase=args.fps_phase, mask=args.mask,
                       mask_drop=args.mask_drop, face_px=args.face_px, max_res=args.res,
                       res_method=args.res_method, lux_factor=args.lux, kbps=args.kbps,
                       lux_model=args.lux_model, crf=args.crf, gop=args.gop, preset=args.preset, seed=args.seed)
    src = VideoFileSource(args.input, start_s=args.start, duration_s=args.duration)
    # The landmark model is loaded only if the specification uses the face mesh.
    lm = None
    if spec.needs_landmarks():
        from ..face.landmarker import FaceLandmarker
        lm = FaceLandmarker(args.model, max_faces=1, mode="video")
    try:
        meta = degrade_to_file(src, spec, args.output, landmarker=lm,
                               src_fps=src.fps_nominal, extra_meta={"source": args.input})
    finally:
        if lm is not None:
            lm.close()
    json.dump({k: meta[k] for k in ("out_size", "n_frames", "fps_effective") if k in meta},
              sys.stdout)
    print(f"\nachieved {meta['encode']['achieved_kbps']:.0f} kbps -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
