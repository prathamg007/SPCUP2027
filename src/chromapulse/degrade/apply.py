"""Composition of the constraint simulations into one reproducible operation.

``DegradeSpec`` describes one degraded rendering completely. ``degrade`` applies it to a
frame source and returns the frames, their true capture times and a metadata dictionary.
``degrade_to_file`` additionally encodes the result and writes ``<out>.json`` with every
parameter used and every quantity measured on the way (achieved bitrate, face width, mask
coverage), so that each file of the evaluation set can be regenerated and audited.

Order of operations. Effects in the scene precede effects in the camera, and the codec
comes last:

1. Frame selection (C5 low bandwidth): the source frame nearest to each tick of a clock at
   ``fps`` is kept with its own timestamp (``fps.py``).
2. Landmarks: when a later step needs the face mesh, it is located on the selected frames
   at the source resolution.
3. Ageing skin (C6 ageing skin, synthetic): wrinkle, texture and colour changes on the skin
   (``aging.py``).
4. Mask (C7 masks): a mask over the lower face, drawn from the landmark mesh (``mask.py``).
5. Distance: the scene is shrunk about the face centre so that the face is ``face_px``
   pixels wide in the output frame (``spatial.shrink_about``).
6. Resolution (C4 low resolution): the frame is resized to fit ``max_res`` with the aspect
   ratio kept (``spatial.resize``).
7. Low light (C1 low light): attenuation and noise at the output resolution
   (``lowlight.py``).
8. Encoding (C5; ``degrade_to_file`` only): H.264 at the bitrate cap ``kbps`` or at
   constant quality (``codec.py``).

The mask style and the sensor noise are drawn from one random generator seeded with
``spec.seed``; the ageing texture uses a separate generator with the same seed. A
rendering can therefore be reproduced from its specification.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import fps as fps_mod
from .lowlight import low_light, low_light_rules
from .mask import MaskStyle, lower_face_coverage, render_mask
from .spatial import fit_size, resize, shrink_about
from .disk_frames import DiskFrames


@dataclass(frozen=True)
class DegradeSpec:
    """Complete description of one degraded rendering.

    A field left at ``None`` disables the corresponding step. The default specification
    leaves the frames unchanged, except that odd frame dimensions are reduced by one pixel
    for the encoder.
    """

    fps: float | None = None                  # C5: frame rate of the simulated camera (Hz)
    fps_phase: float = 0.0                    # offset of the camera clock, in target periods (0-1)
    mask: str | None = None                   # C7: surgical | cloth | n95
    mask_drop: float | None = None            # lowering of the top edge of the mask, in
                                              # inter-ocular distances; None = drawn per style
    aging: float | None = None                # C6 (synthetic, supplementary): strength 0-1
    face_px: float | None = None              # target face width (pixels) in the output frame
    max_res: tuple[int, int] | None = None    # C4: (W, H) bounding box in pixels, aspect kept
    res_method: str = "area"                  # area | bicubic
    lux_factor: float | None = None           # C1: scene light factor in (0, 1], e.g. 50/300
    ae_compensation: float = 0.7              # camera model: share of the light loss undone by gain
    lux_model: str = "camera"                 # camera: sensor model in linear light with
                                              # auto-exposure gain; rules_poisson, rules_gaussian:
                                              # the low-light simulation suggested in the
                                              # competition document (gain, then noise)
    kbps: float | None = None                 # C5: bitrate cap (kbit/s); None = constant quality
    crf: float | None = None                  # CRF when kbps is None; None = 18, 0 = lossless
    gop: int = 30                             # key-frame interval (frames)
    preset: str = "veryfast"                  # x264 speed preset
    seed: int = 0                             # seed of every random draw

    def needs_landmarks(self) -> bool:
        """True if a step of this specification uses the face mesh (mask, face size, ageing)."""
        return self.mask is not None or self.face_px is not None or bool(self.aging)

    def tag(self) -> str:
        """Short name built from the active fields, e.g. ``10fps_500kbps_320x240``.

        A specification without any active field gives ``clean``.
        """
        parts = []
        if self.fps:
            parts.append(f"{self.fps:g}fps")
        if self.kbps:
            parts.append(f"{self.kbps:g}kbps")
        if self.max_res:
            parts.append(f"{self.max_res[0]}x{self.max_res[1]}")
        if self.face_px:
            parts.append(f"face{self.face_px:g}px")
        if self.mask:
            parts.append(f"mask-{self.mask}")
        if self.aging:
            parts.append(f"aging{self.aging:g}")
        if self.lux_factor:
            parts.append(f"lux{self.lux_factor:.2f}")
            if self.lux_model != "camera":
                parts.append(self.lux_model)
        return "_".join(parts) or "clean"


@dataclass
class DegradeResult:
    """Output of ``degrade``.

    ``frames`` is a list or a ``DiskFrames`` store of RGB uint8 arrays (H x W x 3),
    ``times`` holds the capture time of each frame in seconds on the clock of the source
    (shape (N,)), and ``meta`` is the metadata dictionary.
    """

    frames: list
    times: np.ndarray
    meta: dict = field(default_factory=dict)


def degrade(source: Iterable[tuple[float, np.ndarray]], spec: DegradeSpec,
            landmarker=None, src_fps: float | None = None,
            spill_dir: str | Path | None = None) -> DegradeResult:
    """Apply ``spec`` to a frame source; every step except the encoding is carried out.

    Args:
        source: iterable of ``(t, frame)``, with ``t`` in seconds and ``frame`` an RGB
            uint8 array (H x W x 3).
        spec: the rendering to produce.
        landmarker: a ``FaceLandmarker`` in video mode; required when
            ``spec.needs_landmarks()`` is true.
        src_fps: nominal frame rate of the source (Hz). When ``spec.fps`` is below
            0.9 x ``src_fps``, the frames are selected while the source is read, so that
            only the selected frames are held (10 fps at 640x480 is about 550 MB per
            minute). Later steps replace the frames in place.
        spill_dir: directory for a disk-backed frame store (``DiskFrames``). The store is
            used when the frames are selected while reading and when no frame-rate
            reduction is requested. In the remaining case (``spec.fps`` set, ``src_fps``
            unknown or not clearly above it) the whole source is read into memory first.

    Returns:
        A ``DegradeResult``. The metadata contain the specification, the size, rate and
        frame count of the source, the output size, the number of frames, the effective
        frame rate and the quantities measured by each active step.

    Raises:
        ValueError: the source is empty, a required landmarker is missing, no face is
            found in the clip, or ``spec.lux_model`` is unknown.
    """
    rng = np.random.default_rng(spec.seed)
    meta: dict = {"spec": asdict(spec)}
    if spec.fps and src_fps and spec.fps < 0.9 * src_fps:
        # Frames are selected while the source is read, so only the selected ones are held.
        sel = fps_mod.StreamSelector(spec.fps, spec.fps_phase)
        if spill_dir is not None:
            # Each selected frame is written to the memory-mapped file as it arrives, so
            # that the memory used by the process does not grow with the clip length.
            frames = DiskFrames(spill_dir, "selected")
            ts = []
            for t, f in sel(source):
                ts.append(t)
                frames.append(f)
            if not ts:
                frames.close()
                raise ValueError("empty source")
            frames.finalize()
            times = np.array(ts)
        else:
            picked = list(sel(source))
            if not picked:
                raise ValueError("empty source")
            times = np.array([t for t, _ in picked])
            frames = [f for _, f in picked]
            del picked
        meta["src_frames"] = sel.n_src
        meta["src_fps"] = float(src_fps)
    elif spill_dir is not None and not spec.fps:
        # No frame-rate reduction: every frame goes directly to the memory-mapped file.
        frames = DiskFrames(spill_dir, "selected")
        ts = []
        for t, f in source:
            ts.append(t)
            frames.append(f)
        if not ts:
            frames.close()
            raise ValueError("empty source")
        frames.finalize()
        times = np.array(ts)
        meta["src_frames"] = len(ts)
        meta["src_fps"] = float(src_fps) if src_fps else float(1 / np.median(np.diff(times)))
    else:
        # The whole source is read into memory; the frames are then selected by index.
        items = list(source)
        if not items:
            raise ValueError("empty source")
        t_all = np.array([t for t, _ in items])
        meta["src_frames"] = len(items)
        if spec.fps:
            sel_idx = fps_mod.select_frames(t_all, spec.fps, spec.fps_phase)
        else:
            sel_idx = np.arange(len(items))
        times = t_all[sel_idx]
        frames = [items[i][1] for i in sel_idx]
        del items
        meta["src_fps"] = float(src_fps) if src_fps else float(1 / np.median(np.diff(t_all)))
    h0, w0 = frames[0].shape[:2]
    meta["src_size"] = [w0, h0]

    # Landmarks are located on the frames at the source resolution, where the face mesh is
    # most reliable. A frame without a detection reuses the most recent detection.
    pts_list: list[np.ndarray | None] = [None] * len(frames)
    if spec.needs_landmarks():
        if landmarker is None:
            raise ValueError("this spec needs a FaceLandmarker (mask or face_px)")
        last = None
        misses = 0
        for i, (t, f) in enumerate(zip(times, frames)):
            faces = landmarker.detect(f, float(t))
            if faces:
                last = faces[0].pts
            else:
                misses += 1
            pts_list[i] = last
        first = next((p for p in pts_list if p is not None), None)
        if first is None:
            raise ValueError("no face found in the clip; cannot apply mask/face_px")
        # Frames before the first detection take the landmarks of the first detection.
        pts_list = [p if p is not None else first for p in pts_list]
        meta["landmark_misses"] = misses

    # C6: synthetic ageing (wrinkles, texture, desaturation, spots). It changes the skin
    # itself and therefore precedes the mask, which covers part of it.
    if spec.aging:
        from .aging import AgingStyle, SkinAger
        ager = SkinAger(AgingStyle(strength=float(spec.aging)), seed=spec.seed)
        meta["aging"] = float(spec.aging)
        for i, p in enumerate(pts_list):
            frames[i] = ager(frames[i], p)

    # C7: the mask is part of the scene and is drawn before any effect of the camera. The
    # style is drawn once per clip; the coverage is measured on the first frame.
    if spec.mask:
        style = MaskStyle.sample(spec.mask, rng, spec.mask_drop)
        meta["mask_style"] = asdict(style)
        meta["mask_coverage"] = lower_face_coverage(pts_list[0], (h0, w0), style)
        for i, p in enumerate(pts_list):
            frames[i] = render_mask(frames[i], p, style)

    # Output size: the resolution limit if one is given, otherwise the source size with odd
    # dimensions reduced by one pixel (4:2:0 chroma sub-sampling needs even dimensions).
    out_w, out_h = (fit_size(w0, h0, *spec.max_res) if spec.max_res else (w0 - w0 % 2, h0 - h0 % 2))
    res_scale = out_w / w0

    # Distance: the scene is shrunk by `pre` so that the face is face_px wide after the
    # resize by res_scale. The face width is the median over the clip. A face that is
    # already narrower than requested is not enlarged.
    if spec.face_px:
        from ..face.mesh import face_width_px
        widths = np.array([face_width_px(p) for p in pts_list])
        fw = float(np.median(widths))
        pre = spec.face_px / (fw * res_scale)
        meta["face_px_src"] = fw
        if pre > 1.0:
            meta["face_px_warning"] = (f"face is {fw * res_scale:.0f}px at the output size, "
                                       f"smaller than the requested {spec.face_px}px; not enlarged")
            pre = 1.0
        meta["distance_scale"] = pre
        # The fixed point of the shrink is the mean landmark position of each frame, so the
        # face stays where it is in the frame.
        centres = [p[:, :2].mean(axis=0) for p in pts_list]
        for i, c in enumerate(centres):
            frames[i] = shrink_about(frames[i], pre, tuple(c))
        meta["face_px_out"] = fw * pre * res_scale

    # C4: resize to the output size. A memory map has a fixed frame shape, so a change of
    # size on a disk-backed store is written to a second store and the first is deleted.
    if isinstance(frames, DiskFrames) and (out_w, out_h) != (w0, h0):
        resized = DiskFrames(frames.path.parent, "resized")
        for i in range(len(frames)):
            resized.append(resize(frames[i], (out_w, out_h), spec.res_method))
        frames.close()
        frames = resized.finalize()
    else:
        for i in range(len(frames)):
            frames[i] = resize(frames[i], (out_w, out_h), spec.res_method)
    meta["out_size"] = [out_w, out_h]

    # C1: low light is the last step before the encoder and acts at the output resolution,
    # so the noise is independent per output pixel and is not averaged by the resize.
    if spec.lux_factor:
        if spec.lux_model not in ("camera", "rules_poisson", "rules_gaussian"):
            raise ValueError(f"lux_model must be camera, rules_poisson or rules_gaussian, "
                             f"not {spec.lux_model!r}")
        for i in range(len(frames)):
            if spec.lux_model == "camera":
                frames[i] = low_light(frames[i], spec.lux_factor, rng,
                                      ae_compensation=spec.ae_compensation)
            else:
                # "rules_poisson" -> noise="poisson", "rules_gaussian" -> noise="gaussian"
                frames[i] = low_light_rules(frames[i], spec.lux_factor, rng,
                                            noise=spec.lux_model.split("_", 1)[1])
    meta["n_frames"] = len(frames)
    # Mean frame rate over the clip: (N - 1) intervals over the time from first to last frame.
    meta["fps_effective"] = float((len(times) - 1) / (times[-1] - times[0])) if len(times) > 1 else 0.0
    return DegradeResult(frames, times, meta)


def degrade_to_file(source: Iterable[tuple[float, np.ndarray]], spec: DegradeSpec,
                    out_path: str | Path, landmarker=None, src_fps: float | None = None,
                    extra_meta: dict | None = None, spill_dir: str | Path | None = None) -> dict:
    """Apply ``spec``, encode the result as H.264 and write the JSON sidecar.

    ``source``, ``spec``, ``landmarker``, ``src_fps`` and ``spill_dir`` are those of
    ``degrade``. The video is written to ``out_path`` and the metadata to
    ``<out_path>.json``. The metadata of ``degrade`` are extended by ``encode`` (the
    fields of ``EncodeResult``, including the achieved bitrate), by ``t0`` (capture time of
    the first frame in seconds; the timestamps in the file start at zero) and by the
    entries of ``extra_meta``. A disk-backed frame store (``degrade/disk_frames.py``) is
    deleted after the encoding.

    Returns the metadata dictionary.
    """
    from .codec import encode_h264
    res = degrade(source, spec, landmarker, src_fps, spill_dir=spill_dir)
    try:
        enc = encode_h264(res.frames, res.times, out_path, kbps=spec.kbps, gop=spec.gop,
                          preset=spec.preset, crf=spec.crf)
    finally:
        if isinstance(res.frames, DiskFrames):
            res.frames.close()
    meta = dict(res.meta)
    meta["encode"] = asdict(enc)
    meta["t0"] = float(res.times[0])
    if extra_meta:
        meta.update(extra_meta)
    Path(str(out_path) + ".json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    return meta


def _jsonable(x):
    """``json.dumps`` fallback that converts NumPy scalars, arrays and tuples."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return list(x)
    raise TypeError(type(x))
