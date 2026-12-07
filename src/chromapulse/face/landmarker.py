"""MediaPipe face landmarker and BlazeFace face detector behind a NumPy interface.

``FaceLandmarker`` wraps the MediaPipe Tasks face landmarker, which returns the 478-point
face mesh of every face it finds. ``FaceBoxDetector`` wraps the BlazeFace full-range
detector, which proposes the small faces that the landmarker does not find on a full frame
(``face/face_tracker.py`` then verifies each proposal with the landmarker on a zoomed crop).

The wrappers take care of four properties of the MediaPipe interface:

- The VIDEO mode requires strictly increasing timestamps in integer milliseconds. Two frames
  less than 1 ms apart round to the same value, which MediaPipe rejects; the wrapper
  therefore advances the timestamp by at least 1 ms per call.
- A Tasks object has to be closed explicitly. Both classes are context managers and provide
  ``close``.
- Results are returned as NumPy arrays in pixels of the analysed frame, not as normalised
  protobuf lists.
- MediaPipe is an optional dependency. It is imported when a class is instantiated, so this
  module can be imported without it.

**Model files.** The landmarker uses ``models/face_landmarker.task`` and the detector
``models/blaze_face_full_range.tflite``; the repository ships both files in ``models/``. A
relative model path is looked up first relative to the current working directory and then
relative to the repository root (the nearest parent directory that contains
``pyproject.toml``). A file that is found in neither place is downloaded from the MediaPipe
model storage: the landmarker model to the path under the repository root, the detector model
to the path as given. The downloaded landmarker model is compared with a SHA-256 checksum.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
# SHA-256 checksum of the landmarker model with which this code was validated. A downloaded
# file with another checksum is accepted with a warning, because the file behind the "latest"
# URL can be replaced by a newer version.
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


@dataclass
class FaceObservation:
    """One detected face in one frame.

    Attributes:
        pts: (478, 3) landmarks. x and y are in pixels of the analysed frame; z is the
            relative depth of MediaPipe, scaled like x (smaller values are closer to the
            camera).
        box: (x0, y0, x1, y1), the tight bounding box of the landmarks in pixels.
        blendshapes: expression scores by blendshape name, or None if the landmarker does not
            output them.
    """

    pts: np.ndarray
    box: tuple[float, float, float, float]
    blendshapes: dict | None = None     # name -> score, when the landmarker outputs them

    @property
    def center(self) -> tuple[float, float]:
        """Centre (x, y) of the bounding box in pixels."""
        x0, y0, x1, y1 = self.box
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    @property
    def width(self) -> float:
        """Width of the bounding box in pixels."""
        return self.box[2] - self.box[0]


def find_repo_root(start: Path | None = None) -> Path:
    """Repository root: the nearest directory at or above ``start`` (default: this file)
    that contains ``pyproject.toml``; the current working directory if there is none."""
    p = (start or Path(__file__)).resolve()
    for parent in [p, *p.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def resolve_model_path(path: str | Path, download: bool = True) -> Path:
    """Locate the face landmarker model file, downloading it if it is missing.

    An absolute ``path`` is used as given. A relative ``path`` is looked up relative to the
    current working directory and then relative to the repository root. If the file exists in
    neither place and ``download`` is true, it is downloaded from ``MODEL_URL`` to the last
    of these locations and its SHA-256 checksum is compared with ``MODEL_SHA256``; a mismatch
    produces a warning.

    Returns:
        The path of the existing or downloaded file.

    Raises:
        FileNotFoundError: the file is missing and ``download`` is false.
    """
    p = Path(path)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, find_repo_root() / p]
    for c in candidates:
        if c.exists():
            return c
    if not download:
        raise FileNotFoundError(f"face landmarker model not found at {path}")
    target = candidates[-1]
    target.parent.mkdir(parents=True, exist_ok=True)
    # The download goes to a temporary name that contains the process id and is then moved
    # into place, so that several processes may fetch the model at the same time.
    tmp = target.with_suffix(f".{os.getpid()}.part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        import warnings
        warnings.warn(f"downloaded face_landmarker.task has sha256 {digest}, "
                      f"validated version was {MODEL_SHA256}")
    tmp.replace(target)
    return target


class FaceLandmarker:
    """MediaPipe face landmarker in IMAGE or VIDEO mode.

    In VIDEO mode MediaPipe tracks the faces from frame to frame and needs the timestamp of
    every frame. In IMAGE mode every call is independent; the face trackers of
    ``face/face_tracker.py`` require this mode, because they pass a different crop on every
    call. The object is used as a context manager or closed with ``close``.

    Args:
        model_path: landmarker model file (see ``resolve_model_path``).
        max_faces: maximum number of faces returned per call.
        mode: "video" or "image".
        min_detection_confidence, min_tracking_confidence, min_presence_confidence:
            MediaPipe thresholds in [0, 1].
        blendshapes: also output the expression blendshape scores of every face.

    Raises:
        ImportError: MediaPipe is not installed.
        ValueError: ``mode`` is neither "image" nor "video".
    """

    def __init__(self, model_path: str | Path = "models/face_landmarker.task", max_faces: int = 4,
                 mode: str = "video", min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5, min_presence_confidence: float = 0.5,
                 blendshapes: bool = False):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("mediapipe is required for the face front end: "
                              "pip install 'chromapulse[face]'") from e
        if mode not in ("image", "video"):
            raise ValueError("mode must be 'image' or 'video'")
        self._mp = mp
        self.mode = mode
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolve_model_path(model_path))),
            running_mode=running,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=bool(blendshapes),
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ms = -1

    def __enter__(self) -> "FaceLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Release the MediaPipe object; further calls of ``detect`` raise RuntimeError."""
        if self._lm is not None:
            self._lm.close()
            self._lm = None

    def detect(self, rgb: np.ndarray, t: float = 0.0) -> list[FaceObservation]:
        """Find the faces of one frame and return their landmarks.

        Args:
            rgb: (H, W, 3) uint8 RGB image.
            t: timestamp of the frame in seconds; used in VIDEO mode only.

        Returns:
            One ``FaceObservation`` per face, in order of decreasing bounding-box width.
        """
        if self._lm is None:
            raise RuntimeError("FaceLandmarker is closed")
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected an RGB uint8 image of shape (H, W, 3)")
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        if self.mode == "video":
            # MediaPipe requires strictly increasing integer milliseconds
            ms = int(round(t * 1000.0))
            if ms <= self._last_ms:
                ms = self._last_ms + 1
            self._last_ms = ms
            res = self._lm.detect_for_video(image, ms)
        else:
            res = self._lm.detect(image)
        faces = []
        shapes = getattr(res, "face_blendshapes", None) or []
        for k, lms in enumerate(res.face_landmarks):
            # normalised coordinates -> pixels; the depth z has the scale of x
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float64)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            bs = ({c.category_name: float(c.score) for c in shapes[k]} if k < len(shapes) else None)
            faces.append(FaceObservation(pts, (x0, y0, x1, y1), bs))
        faces.sort(key=lambda f: -f.width)
        return faces


DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite")


class FaceBoxDetector:
    """MediaPipe BlazeFace full-range face detector, used to propose small faces.

    On a 320 x 240 frame the short-range detector built into the landmarker does not find
    faces narrower than about 26-32 px, whereas the full-range model still responds to faces
    of 12-16 px. Its false positives are removed by the face tracker, which accepts a proposal
    only if the landmarker finds a face in the zoomed crop around it.

    Args:
        model_path: detector model file. A relative path is looked up relative to the current
            working directory and then relative to the repository root; a file that does not
            exist is downloaded from ``DETECTOR_URL`` to the path as given.
        min_confidence: minimum detection score in [0, 1].

    The object is used as a context manager or closed with ``close``.
    """

    def __init__(self, model_path: str | Path = "models/blaze_face_full_range.tflite",
                 min_confidence: float = 0.3):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        p = Path(model_path)
        if not p.is_absolute():
            for c in (Path.cwd() / p, find_repo_root() / p):
                if c.exists():
                    p = c
                    break
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DETECTOR_URL, p)
        self._mp = mp
        self._det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(p)),
            min_detection_confidence=min_confidence))

    def detect(self, rgb: np.ndarray, max_boxes: int = 5) -> list[tuple[float, float, float, float, float]]:
        """Detect faces in an (H, W, 3) uint8 RGB image.

        Returns:
            At most ``max_boxes`` tuples (x0, y0, x1, y1, score) with the box in pixels, in
            order of decreasing score.
        """
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                              data=np.ascontiguousarray(rgb)))
        out = []
        for d in res.detections:
            b = d.bounding_box
            score = d.categories[0].score if d.categories else 0.0
            out.append((float(b.origin_x), float(b.origin_y), float(b.origin_x + b.width),
                        float(b.origin_y + b.height), float(score)))
        out.sort(key=lambda x: -x[4])
        return out[:max_boxes]

    def close(self) -> None:
        """Release the MediaPipe object."""
        if self._det is not None:
            self._det.close()
            self._det = None

    def __enter__(self) -> "FaceBoxDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
