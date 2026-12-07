"""Video input and output with the presentation timestamp of every frame.

Heart-rate estimation depends on the true sampling instants of the frames, which are not
uniformly spaced in many phone and webcam recordings. This module keeps the timestamp of
every frame and never converts a video to a nominal frame rate.

- **Decoding.** ``VideoFileSource`` runs an ``ffmpeg`` subprocess that writes raw RGB24
  frames to a pipe, with ``-fps_mode passthrough`` so that every coded frame is output
  exactly once; frames are neither duplicated nor dropped to match a nominal rate.
- **Timestamps.** The presentation timestamps (PTS) of the video packets are read with
  ``ffprobe`` and sorted, because streams with B-frames store packets out of presentation
  order. Decoded frame i receives sorted timestamp i, measured from the first frame. If the
  stream has no usable timestamps, frame i is assigned i / fps at the nominal rate. If more
  frames are decoded than timestamps were found, a warning is issued and the remaining
  frames are extrapolated at the nominal rate; a warning is also issued if fewer frames are
  decoded than packets were found.
- **Rotation.** Phone videos often carry a rotation in the stream side data. ffmpeg applies
  it on decoding, so width and height are exchanged for rotations of 90 and 270 deg before
  the frame size of the pipe is computed.
- **Colour order.** All frames are RGB. The conversion from the BGR order of OpenCV takes
  place only in ``CameraSource``.

The frame sources ``VideoFileSource``, ``ArraySource`` and ``CameraSource`` follow the
``FrameSource`` protocol: iterating over a source yields pairs (timestamp in seconds, uint8
RGB frame of shape (H, W, 3)) in presentation order. ``VideoWriter`` writes frames at a
constant frame rate. The ``ffmpeg`` and ``ffprobe`` executables must be on the PATH.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np


class VideoError(RuntimeError):
    """A video cannot be read or written, or ffmpeg/ffprobe is missing or failed."""
    pass


def _require(tool: str) -> str:
    """Path of the executable ``tool`` on the PATH; VideoError if it is not installed."""
    exe = shutil.which(tool)
    if exe is None:
        raise VideoError(f"{tool} not found on PATH; install ffmpeg")
    return exe


def _parse_rate(text: str | None) -> float:
    """Frame rate in Hz from an ffprobe rate string ("30000/1001" or "25"); nan if unknown."""
    if not text or text in ("0/0", "N/A"):
        return float("nan")
    if "/" in text:
        n, d = text.split("/")
        return float(n) / float(d) if float(d) != 0 else float("nan")
    return float(text)


@dataclass
class VideoInfo:
    """Properties of the first video stream of a file, as reported by ffprobe."""

    path: str
    width: int                 # display width in pixels, after rotation
    height: int                # display height in pixels, after rotation
    fps_nominal: float         # avg_frame_rate (falls back to r_frame_rate), in Hz
    n_frames: int | None       # frame count stated in the stream header (None if absent)
    duration: float | None     # duration in seconds of the stream, else of the container
    codec: str                 # codec name, "?" if unknown
    bit_rate: float | None     # bits per second of the video stream (None if unknown)
    rotation: int = 0          # rotation in degrees (modulo 360) from side data or tags
    extra: dict = field(default_factory=dict)   # optional additional metadata


def probe(path: str | Path) -> VideoInfo:
    """Read the properties of the first video stream of ``path`` with ffprobe.

    Raises VideoError if the file does not exist, ffprobe fails or the file has no video
    stream.
    """
    path = str(path)
    if not Path(path).exists():
        raise VideoError(f"no such file: {path}")
    cmd = [_require("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_streams",
           "-show_format", "-of", "json", path]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise VideoError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    meta = json.loads(out.stdout)
    if not meta.get("streams"):
        raise VideoError(f"{path} has no video stream")
    s = meta["streams"][0]
    fmt = meta.get("format", {})
    rotation = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"]))) % 360
    if "rotate" in (s.get("tags") or {}):
        rotation = int(s["tags"]["rotate"]) % 360
    w, h = int(s["width"]), int(s["height"])
    # ffmpeg rotates the frames on decoding: report the size of the frames as decoded
    if rotation in (90, 270):
        w, h = h, w
    fps = _parse_rate(s.get("avg_frame_rate"))
    if not np.isfinite(fps) or fps <= 0:
        fps = _parse_rate(s.get("r_frame_rate"))
    nb = s.get("nb_frames")
    dur = s.get("duration") or fmt.get("duration")
    br = s.get("bit_rate") or None
    return VideoInfo(path=path, width=w, height=h, fps_nominal=float(fps),
                     n_frames=int(nb) if nb not in (None, "N/A") else None,
                     duration=float(dur) if dur not in (None, "N/A") else None,
                     codec=s.get("codec_name", "?"),
                     bit_rate=float(br) if br not in (None, "N/A") else None,
                     rotation=rotation)


def packet_timestamps(path: str | Path) -> np.ndarray:
    """Presentation timestamps of all video packets in seconds, sorted in ascending order.

    The decoding timestamp is used for a packet without a presentation timestamp. An empty
    array is returned if a packet has neither; the caller then uses nominal timing.
    """
    cmd = [_require("ffprobe"), "-v", "error", "-select_streams", "v:0",
           "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise VideoError(f"ffprobe failed: {out.stderr.strip()}")
    ts = []
    for line in out.stdout.splitlines():
        parts = [p for p in line.strip().split(",") if p]
        if not parts:
            continue
        val = parts[0] if parts[0] != "N/A" else (parts[1] if len(parts) > 1 else "N/A")
        if val == "N/A":
            return np.array([], dtype=np.float64)   # the caller uses nominal timing
        ts.append(float(val))
    return np.sort(np.asarray(ts, dtype=np.float64))


def measured_bitrate(path: str | Path) -> float:
    """Average bitrate of the video stream in bit/s, measured from the packet sizes.

    The container overhead is excluded. Raises VideoError if fewer than two packets carry a
    timestamp.
    """
    cmd = [_require("ffprobe"), "-v", "error", "-select_streams", "v:0",
           "-show_entries", "packet=size,pts_time", "-of", "csv=p=0", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    sizes, times = [], []
    for line in out.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2 and parts[0] != "N/A" and parts[1] != "N/A":
            times.append(float(parts[0]))
            sizes.append(int(parts[1]))
    if len(times) < 2:
        raise VideoError("cannot measure bitrate: too few packets")
    times = np.sort(times)
    # n timestamps span n - 1 frame periods; the duration of n frames is one period longer
    dur = (times[-1] - times[0]) * len(times) / (len(times) - 1)
    return float(np.sum(sizes) * 8 / dur)


class FrameSource(Protocol):
    """Protocol of a frame source: iteration yields (timestamp in seconds, uint8 RGB frame of
    shape (H, W, 3)) pairs in presentation order."""

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]: ...


class VideoFileSource:
    """Decode a video file to RGB frames with their presentation timestamps.

    Args:
        path: video file.
        max_side: if the longer side of the video exceeds this number of pixels, the frames
            are reduced on decoding with the area-averaging scaler of ffmpeg, to even width
            and height. This bounds the memory needed for high-resolution video.
        start_s, duration_s: only frames with start_s <= t < start_s + duration_s are
            yielded; timestamps remain relative to the first frame of the file.

    Attributes:
        info: ``VideoInfo`` of the file.
        size: (width, height) of the yielded frames.
        timestamp_source: "pts" if packet timestamps are available, otherwise "nominal".

    Each yielded frame is a read-only array of shape (height, width, 3).
    """

    def __init__(self, path: str | Path, max_side: int | None = None, start_s: float = 0.0,
                 duration_s: float | None = None):
        self.path = str(path)
        self.info = probe(self.path)
        w, h = self.info.width, self.info.height
        if max_side is not None and max(w, h) > max_side:
            s = max_side / max(w, h)
            w, h = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
        self.size = (w, h)
        self.start_s = start_s
        self.duration_s = duration_s
        ts = packet_timestamps(self.path)
        self._timestamps = ts - ts[0] if ts.size else ts
        self.timestamp_source = "pts" if ts.size else "nominal"

    @property
    def fps_nominal(self) -> float:
        """Nominal frame rate of the file in Hz (nan if ffprobe does not report one)."""
        return self.info.fps_nominal

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        """Decode the file once and yield (timestamp in seconds, frame) pairs.

        Raises VideoError if ffmpeg exits with an error before any frame is decoded.
        """
        w, h = self.size
        cmd = [_require("ffmpeg"), "-v", "error", "-nostdin"]
        cmd += ["-i", self.path, "-map", "0:v:0", "-fps_mode", "passthrough"]
        if (w, h) != (self.info.width, self.info.height):
            cmd += ["-vf", f"scale={w}:{h}:flags=area"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        # stderr is written to a temporary file: a pipe that is not read could fill and block
        # ffmpeg
        errf = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
        nbytes = w * h * 3
        ts = self._timestamps
        # rate used only where packet timestamps are missing; 30 Hz if none is reported
        fps = self.fps_nominal if np.isfinite(self.fps_nominal) and self.fps_nominal > 0 else 30.0
        i = 0
        warned = False
        t_end = None if self.duration_s is None else self.start_s + self.duration_s
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:           # end of stream (or a truncated last frame)
                    break
                if i < ts.size:
                    t = float(ts[i])
                else:
                    if ts.size and not warned:
                        warnings.warn(f"{self.path}: more decoded frames than packet timestamps; "
                                      "extrapolating at the nominal rate")
                        warned = True
                    t = (float(ts[-1]) + (i - ts.size + 1) / fps) if ts.size else i / fps
                i += 1
                if t < self.start_s:
                    continue
                if t_end is not None and t >= t_end:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                yield t, frame
        finally:
            # also reached when the consumer stops iterating early: ffmpeg is then terminated,
            # and its exit status is meaningful only if it had already finished by itself
            proc.stdout.close()
            finished = proc.poll() is not None
            proc.kill()
            rc = proc.wait()
            errf.seek(0)
            err = errf.read().decode(errors="replace").strip()
            errf.close()
        if finished and rc != 0 and i == 0:
            raise VideoError(f"ffmpeg could not decode {self.path}: {err}")
        if ts.size and i < ts.size - 1 and t_end is None:
            warnings.warn(f"{self.path}: decoded {i} frames but found {ts.size} packets")


class ArraySource:
    """Frames held in memory, for example a decoded image sequence.

    Args:
        frames: array (N, H, W, 3) or list of N frames.
        t: (N,) timestamps in seconds.

    Raises ValueError if the two lengths differ.
    """

    def __init__(self, frames: np.ndarray | list, t: np.ndarray):
        self.frames = frames
        self.t = np.asarray(t, dtype=np.float64)
        if len(self.frames) != self.t.size:
            raise ValueError("frames and timestamps differ in length")

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        for t, f in zip(self.t, self.frames):
            yield float(t), f


class CameraSource:
    """Live camera read through OpenCV, with timestamps from a monotonic clock.

    The timestamp of a frame is the time, in seconds since the first frame, at which
    ``read()`` returns. It includes the latency of the driver, since a generic camera
    interface does not expose capture times; the resulting jitter is absorbed by the
    resampling onto the uniform grid.

    Args:
        index: OpenCV camera index.
        width, height, fps: requested capture format; the driver may select another one.

    Iteration ends when a frame cannot be read. ``release`` closes the device.
    """

    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None,
                 fps: float | None = None):
        import cv2
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise VideoError(f"cannot open camera {index}")
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        t0 = None
        while True:
            ok, bgr = self.cap.read()
            now = time.monotonic()
            if not ok:
                break
            t0 = now if t0 is None else t0
            yield now - t0, self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)

    def release(self) -> None:
        """Close the camera device."""
        self.cap.release()


class VideoWriter:
    """Write RGB frames to a video file through an ffmpeg subprocess.

    Args:
        path: output file; its directory is created if necessary.
        fps: frame rate of the output in Hz.
        size: (width, height) of the frames in pixels.
        mode: "lossless" encodes with libx264rgb at CRF 0, which preserves the RGB values
            exactly; "x264" encodes with libx264 in yuv420p at the quality ``crf`` and
            requires even width and height.
        crf: constant rate factor of the "x264" mode.

    The output has a constant frame rate. Frame timestamps that are not uniformly spaced
    cannot be stored by this class; ``degrade/codec.py`` writes files with an exact timestamp
    per frame. Used as a context manager, the writer finishes the file on exit and terminates
    ffmpeg if an exception occurred.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int],
                 mode: str = "lossless", crf: int = 18):
        w, h = size
        self.path = str(path)
        self.size = (w, h)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        cmd = [_require("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
        if mode == "lossless":
            cmd += ["-c:v", "libx264rgb", "-crf", "0", "-preset", "veryfast"]
        elif mode == "x264":
            if w % 2 or h % 2:
                raise ValueError("x264 yuv420p needs even width and height")
            cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                    "-pix_fmt", "yuv420p"]
        else:
            raise ValueError(f"unknown mode {mode}")
        cmd += [self.path]
        self._errf = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._errf)
        self.n = 0

    def write(self, rgb: np.ndarray) -> None:
        """Append one frame, a uint8 RGB array of shape (height, width, 3)."""
        w, h = self.size
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 {(h, w, 3)}, got {rgb.dtype} {rgb.shape}")
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.n += 1

    def close(self) -> None:
        """Finish the file and wait for ffmpeg; VideoError if the encoding failed."""
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        self._errf.seek(0)
        err = self._errf.read().decode(errors="replace")
        self._errf.close()
        if rc != 0:
            raise VideoError(f"ffmpeg failed writing {self.path}: {err}")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, *rest) -> None:
        if exc_type is None:
            self.close()
        else:
            self.proc.kill()
            self.proc.wait()
