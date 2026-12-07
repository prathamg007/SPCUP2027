"""H.264 encoding at a bitrate cap with exact per-frame timestamps (C5 low bandwidth).

Timestamps. Frames selected by a simulated 10 fps camera from, for example, a 29.97 fps
source do not lie on an exact 100 ms grid. Their true capture times are written as the
presentation timestamps (PTS) of the stream, with a time base of 1 ms, and a reader
recovers them from the file. The encoder is driven through PyAV for this reason: a
raw-video pipe into ffmpeg cannot carry per-frame timestamps. The timestamps are stored
relative to the first frame.

Rate control. With a bitrate target, x264 runs in average-bitrate mode under a VBV
constraint (maxrate = target, buffer = one second at the target rate). Single-pass
average-bitrate coding can overshoot on short or very static clips. The achieved bitrate is
therefore measured from the packet sizes, and if it exceeds the target by more than
``tolerance`` the clip is encoded again with the encoder target lowered in proportion to
the overshoot and by a further 3 %. The achieved bitrate is returned and recorded in the
sidecar file. Without a bitrate target the encoder runs at constant quality (CRF mode).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

from ..io.video import measured_bitrate


@dataclass
class EncodeResult:
    """Outcome of ``encode_h264``.

    ``target_kbps`` is the requested bitrate (NaN in CRF mode), ``achieved_kbps`` the
    measured average bitrate of the video stream (both in kbit/s) and ``attempts`` the
    number of encodings that were needed.
    """

    path: str
    target_kbps: float
    achieved_kbps: float
    attempts: int
    gop: int
    preset: str


def _encode_once(frames: Sequence[np.ndarray], times: Sequence[float], path: str,
                 kbps: float | None, gop: int, preset: str, crf: float | None) -> None:
    """Encode the frames once with libx264 in yuv420p.

    ``kbps`` selects average-bitrate mode with the VBV cap and ``crf`` constant-quality
    mode. The frame width and height must be even.
    """
    import av

    h, w = frames[0].shape[:2]
    if w % 2 or h % 2:
        raise ValueError(f"frame size {w}x{h} must be even for yuv420p")
    tb = Fraction(1, 1000)
    with av.open(path, "w") as container:
        # The nominal rate only initialises the rate control of x264; the timing of the
        # frames is given by their PTS.
        dur = max(times[-1] - times[0], 1e-3)
        nominal = max(1, int(round((len(times) - 1) / dur))) if len(times) > 1 else 10
        stream = container.add_stream("libx264", rate=nominal)
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.codec_context.time_base = tb
        stream.codec_context.gop_size = int(gop)
        opts = {"preset": preset}
        if kbps is not None:
            # maxrate = bufsize = target: the VBV buffer holds one second at the target rate.
            b = int(kbps * 1000)
            stream.bit_rate = b
            opts.update({"maxrate": str(b), "bufsize": str(b)})
        if crf is not None:
            opts["crf"] = str(crf)
        stream.options = opts
        last_pts = -1
        for f, t in zip(frames, times):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
            # PTS in milliseconds from the first frame. A value that does not exceed the
            # previous one after rounding is advanced by 1 ms, because the PTS of a stream
            # must increase strictly.
            pts = int(round((t - times[0]) * 1000))
            if pts <= last_pts:
                pts = last_pts + 1
            last_pts = pts
            vf.pts = pts
            vf.time_base = tb
            for pkt in stream.encode(vf):
                container.mux(pkt)
        # Flush the frames still buffered in the encoder.
        for pkt in stream.encode():
            container.mux(pkt)


def encode_h264(frames: Sequence[np.ndarray], times: Sequence[float], path: str | Path,
                kbps: float | None = None, gop: int = 30, preset: str = "veryfast",
                crf: float | None = None, tolerance: float = 0.03, max_attempts: int = 4
                ) -> EncodeResult:
    """Encode RGB uint8 frames with their timestamps to an H.264 video file.

    Args:
        frames: at least two RGB uint8 arrays (H x W x 3) of equal size, with even W and H.
        times: capture time of each frame in seconds.
        path: output file, e.g. an MP4 file; its directory is created if it is missing.
        kbps: target average bitrate of the video stream in kbit/s; ``None`` selects CRF
            mode.
        gop: key-frame interval in frames.
        preset: x264 speed preset.
        crf: constant rate factor for CRF mode (default 18, 0 = lossless); not used when
            ``kbps`` is given.
        tolerance: permitted relative excess of the achieved over the target bitrate.
        max_attempts: maximum number of encodings in bitrate mode.

    Returns:
        An ``EncodeResult``. In bitrate mode the achieved bitrate is at most
        ``kbps`` x (1 + ``tolerance``).

    Raises:
        ValueError: fewer than two frames, or a different number of frames and timestamps.
        RuntimeError: the bitrate limit is not met after ``max_attempts`` encodings.
    """
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if len(frames) != len(times) or len(frames) < 2:
        raise ValueError("need >= 2 frames and one timestamp per frame")
    if kbps is None:
        _encode_once(frames, times, path, None, gop, preset, 18 if crf is None else crf)
        br = measured_bitrate(path) / 1000
        return EncodeResult(path, float("nan"), br, 1, gop, preset)
    target = float(kbps)
    for attempt in range(1, max_attempts + 1):
        _encode_once(frames, times, path, target, gop, preset, None)
        br = measured_bitrate(path) / 1000
        if br <= kbps * (1 + tolerance):
            return EncodeResult(path, float(kbps), br, attempt, gop, preset)
        # Lower the encoder target by the measured overshoot and by a further 3 %.
        target *= 0.97 * kbps / br
    raise RuntimeError(f"could not reach {kbps} kbps (last {br:.0f} kbps) for {path}")
