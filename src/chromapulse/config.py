"""Typed configuration of the ChromaPulse system.

Every tunable option is a field of one of the frozen dataclasses below, with its default
value. A YAML file (for example ``configs/submission.yaml``) and ``section.key=value``
command-line overrides replace individual defaults. Each module receives the section it
needs instead of reading global state, so that a configuration can be built in one line and
a run can record exactly the values it used (``to_dict``).

Sections: ``sampling`` (uniform processing grid), ``band`` (heart-rate band), ``window``
(analysis windows), ``face`` (face front end), ``pos`` (temporal normalisation window of the
chrominance projection), ``chrominance`` (chrominance branch), ``network`` (network branch),
``fusion`` (spectral fusion of the two branches), ``tracker`` (Kalman tracker and Viterbi
decoder) and ``abstain`` (confidence gate).

Loading rules:
- an unknown key raises ``ConfigError``, so that a misspelt option cannot fall back
  silently to its default;
- every value is coerced to the annotated type (int, float, bool, str or tuple) and raises
  ``ConfigError`` when that is not possible;
- ``section.key=value`` overrides are applied after the YAML file, with the same validation.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for unknown keys or values that cannot be coerced to the declared type."""


@dataclass(frozen=True)
class SamplingConfig:
    """Uniform time grid onto which frames and colour traces are resampled."""

    target_fps: float = 10.0          # rate of the uniform processing grid, Hz
    max_gap_s: float = 0.5            # input gaps longer than this (s) are marked invalid instead of interpolated


@dataclass(frozen=True)
class BandConfig:
    """Heart-rate (HR) band searched by every estimator."""

    hr_min_bpm: float = 42.0          # lower edge of the HR band, bpm (0.7 Hz)
    hr_max_bpm: float = 180.0         # upper edge of the HR band, bpm (3.0 Hz)

    @property
    def f_lo(self) -> float:
        """Lower edge of the HR band in Hz."""
        return self.hr_min_bpm / 60.0

    @property
    def f_hi(self) -> float:
        """Upper edge of the HR band in Hz."""
        return self.hr_max_bpm / 60.0


@dataclass(frozen=True)
class WindowConfig:
    """Analysis windows shared by both branches, the fusion and the reference."""

    win_s: float = 10.0               # length of one HR analysis window, s
    hop_s: float = 1.0                # spacing of consecutive windows, s (one HR value per hop)
    min_valid_frac: float = 0.8       # minimum fraction of valid samples for a window to be used, 0-1


@dataclass(frozen=True)
class FaceConfig:
    """Face front end: landmarking, target tracking, skin regions and the network crop."""

    model_path: str = "models/face_landmarker.task"   # MediaPipe face-landmarker model file
    max_faces: int = 4                # maximum number of faces returned by the landmarker per frame
    min_detection_confidence: float = 0.5   # face-detection confidence threshold of the landmarker, 0-1
    min_tracking_confidence: float = 0.5    # tracking confidence threshold of the landmarker, 0-1
    roi_hold_s: float = 1.0           # the last good regions are reused for this long (s) after landmark loss
    crop_size: int = 72               # side of the square face crop given to the network branch, pixels
    crop_scale: float = 1.5           # side of the network crop as a multiple of the landmark-box width
    crop_ema: float = 0.3             # weight of the newest crop box in its exponential smoothing (1 = no smoothing)
    zoom_face_px: float = 160.0       # face width (pixels) aimed for in the zoomed landmarking crop
    zoom_context: float = 2.5         # side of the landmarking crop as a multiple of the face width
    zoom_threshold_px: float = 120.0  # faces narrower than this (pixels) are upscaled for landmarking
    gate: float = 0.6                 # association gate: maximum centre distance to the prediction, in face widths
    reacquire_after_s: float = 2.0    # a new target is chosen only after this long (s) without the current one
    landmark_ema: float = 0.5         # weight of the newest landmarks in their exponential smoothing (1 = no smoothing)
    skin_k: float = 3.0               # skin chromaticity threshold, in robust standard deviations of the skin model
    # skin regions for which colour traces are extracted (names defined in face/mesh.py)
    rois: tuple[str, ...] = (
        "glabella", "medial_forehead", "left_lateral_forehead", "right_lateral_forehead",
        "left_malar", "right_malar", "left_lower_cheek", "right_lower_cheek",
    )
    target_policy: str = "largest_central"   # choice of the subject among several faces: largest_central | largest
    # Optional skin detector and landmark filter
    skin_detector: str = "colour"     # colour | segmenter | both: chromaticity rule, learned face-skin mask, or their product
    segmenter_model: str = "models/selfie_multiclass_256x256.tflite"   # segmentation model file of the learned skin mask
    segment_every: int = 1            # the segmenter runs on every k-th frame; the mask is carried in between
    landmark_filter: str = "ema"      # ema | one_euro: exponential or speed-adaptive (One-Euro) landmark smoothing
    one_euro_min_cutoff_hz: float = 0.5   # One-Euro filter: cutoff frequency for a still face, Hz
    one_euro_beta: float = 0.05           # One-Euro filter: cutoff increase (Hz) per % of face width per second of landmark speed
    # Optional multi-face tracking, texture rejection and blendshapes
    tracker: str = "single"           # single | multi: track the target only, or keep a track for every face (C3 multiple faces)
    scan_every_s: float = 1.0         # multi: period (s) of the full-frame search that refreshes bystander tracks
    track_max_age_s: float = 3.0      # multi: a bystander track not seen for this long (s) is dropped
    target_box: tuple[float, ...] = ()  # multi: (x0, y0, x1, y1) in frame pixels designating the target face; empty = use target_policy
    strict_reacquire: bool = False    # multi: a lost target is never replaced by a face that does not resemble it
    texture_reject_k: float = 0.0     # C6 ageing skin: pixels whose local contrast exceeds about k x the noise level are excluded (0 = off)
    blendshapes: bool = False         # request blendshapes (expression scores) from the landmarker;
                                      # when off, expression is derived from landmark distances


@dataclass(frozen=True)
class PosConfig:
    """Temporal normalisation window of the chrominance projection (CHROM and POS)."""

    window_s: float = 1.6             # length (s) of the sliding window over which CHROM and POS normalise and project


@dataclass(frozen=True)
class ChrominanceConfig:
    """Chrominance branch: projection method, region weighting and its optional factors."""

    method: str = "chrom"             # projection applied to each region: chrom | pos
    n_ref_pixels: float = 400.0       # skin-pixel count at which a region reaches full weight; below it the weight is N / n_ref_pixels
    min_occlusion_score: float = 0.35 # a region whose mean skin fraction is below this value (0-1) is treated as covered
    snr_floor_db: float = -10.0       # lower limit applied to a region's SNR (dB) before it is converted to a weight
    # Region selection, weighting and mask rule
    rois: tuple[str, ...] = ()        # subset of face.rois used by the branch (empty = all)
    weighting: str = "snr"            # snr | equal | pooled (one trace from all skin pixels of the regions)
    facing_weight: bool = False       # multiply each region prior by its facing score (|cos| of the angle to the camera axis)
    mask_mode: str = "off"            # off | auto | on: drop the lower cheeks when the lower face is covered (C7 masks)
    mask_occlusion: float = 0.35      # the lower cheeks count as covered below this mean skin fraction (0-1)
    mask_frac: float = 0.5            # a window is masked when they are covered in at least this fraction of its valid frames
    weight_smoothing: float = 0.0     # weight of the new region weights in their exponential smoothing between windows (0 = off)
    weight_min_keep: float = 0.5      # a region with skin keeps at least this fraction of its previous weight (with smoothing)
    mask_weighting: str = "snr"       # snr | pooled: combination of the upper-face regions in masked windows
    # Optional noise, low-light, expression and motion factors
    noise_weight: bool = False        # C1 low light: multiply each region prior by a^2 / (a^2 + e^2), e = expected relative
                                      # noise of the region mean (sigma / sqrt(N) / luma), a = pulse_rel_amp
    pulse_rel_amp: float = 0.003      # typical relative pulse amplitude (AC/DC) on skin, used by noise_weight
    low_light_luma: float = 40.0      # a window is flagged low light when its face luma (0-255) is below this value
    low_light_rel_noise: float = 0.0    # or when per-pixel noise / luma exceeds this value (0 = criterion off)
    low_light_weighting: str = "snr"  # snr | pooled: low-light windows use region weights or one pooled trace
    expression_weight: bool = False   # multiply each region prior by max(expression_floor, 1 - expression_k x disturbance)
    expression_k: float = 0.8         # slope of the expression factor per unit of expression disturbance (0-1)
    expression_floor: float = 0.2     # lower limit of the expression factor
    motion_weight: bool = False       # multiply each region prior by 1 / (1 + (speed / motion_ref)^2)
    motion_ref: float = 0.2           # region speed (face widths per second) at which the motion factor is 0.5


@dataclass(frozen=True)
class NetworkConfig:
    """Network branch: model files, chunking and inference options."""

    weights: str = ""                 # network file (.pt, .pth or .onnx); several files separated by commas form an ensemble
    chunk_frames: int = 100           # input length of the network in frames (10 s at 10 Hz, one HR window)
    hop_frames: int = 50              # spacing of consecutive chunks in frames; chunks are Hann overlap-added
    min_valid_frac: float = 0.9       # a chunk with a smaller fraction of valid frames is not run, 0-1
    device: str = "cpu"               # PyTorch device for checkpoint inference
    threads: int = 1                  # CPU threads per inference session; 0 = library default. One thread per
                                      # session avoids contention between ensemble members
    flip_tta: bool = False            # also run each chunk mirrored left-right and average the two outputs (doubles the cost)
    crop_blur_sigma: float = 0.0      # standard deviation (pixels) of a Gaussian blur of each crop before the network (0 = off)
    crop_blur_unmasked_only: bool = False  # no blur in chunks whose lower face is covered (mask rule of the chrominance branch)


@dataclass(frozen=True)
class FusionConfig:
    """Fusion of the branch spectra by a softmax over their quality (SNR plus offsets)."""

    sqi_temperature: float = 3.0      # temperature of the softmax over branch quality, dB
    min_sqi_db: float = -3.0          # a branch whose quality is below this value (dB) receives zero weight; about the median SNR of pure noise
    small_face_px: float = 50.0       # below this face width (pixels) the network branch is penalised
    small_face_penalty_db: float = 6.0  # penalty (dB) reached at half of small_face_px, growing linearly from zero at small_face_px
    network_bias_db: float = 0.0       # constant added to the quality of the network branch, dB (calibrated on validation data)
    mask_network_bonus_db: float = 0.0 # added to the quality of the network branch (dB) in windows flagged as masked
    low_light_network_bonus_db: float = 0.0  # added to the quality of the network branch (dB) in windows flagged as low light
    disagree_bpm: float = 10.0        # the branches disagree when their window HRs differ by more than this, bpm
    disagree_a_penalty_db: float = 0.0  # subtracted from the quality of the chrominance branch (dB) when the branches disagree; 0 = off


@dataclass(frozen=True)
class TrackerConfig:
    """Heart-rate tracking: the Kalman tracker and the Viterbi decoder (hr_tracker.py)."""

    # Kalman tracker (mode = "kalman", and the streaming pipeline)
    process_std_bpm_per_s: float = 2.0   # random-walk process noise: HR standard deviation in bpm per sqrt(second)
    meas_std_bpm: float = 4.0            # measurement standard deviation (bpm) of a window with an SNR of 0 dB
    min_meas_std_bpm: float = 1.0        # lower limit of the measurement standard deviation, bpm
    max_meas_std_bpm: float = 30.0       # upper limit of the measurement standard deviation, bpm
    harmonic_check: bool = True          # choose among the candidate peaks by evidence and continuity; off = strongest peak
    n_candidates: int = 4                # number of spectral peaks considered per window
    min_rel_power: float = 0.1           # candidates below this fraction of the strongest peak's power are ignored
    prior_weight: float = 1.0            # weight of the continuity term in the candidate cost
    max_jump_bpm: float = 25.0           # an innovation beyond max(this, 3 standard deviations) is rejected, bpm
    confirm_windows: int = 4             # number of mutually consistent rejected measurements that re-initialise the filter
    init_min_sqi_db: float = 0.0         # SNR (dB) required of the initialising window; about the 95th percentile of pure noise
    init_wait_windows: int = 5           # after this many windows without one, the best window so far initialises the filter
    init_half_min_power: float = 0.5     # at initialisation a peak at half the frequency wins with this fraction of the top power (> 1 = never)
    harmonic_escape_windows: int = 0     # re-initialise at twice the state after this many windows with the top peak there (0 = off)
    # Tracker selection
    mode: str = "kalman"                 # kalman (window by window) | viterbi (joint decoding of the recording)
    # Viterbi decoder (mode = "viterbi")
    viterbi_sigma_bpm_per_s: float = 2.0    # random-walk transition: HR standard deviation in bpm per sqrt(second)
    viterbi_grid_bpm: float = 0.5           # spacing of the HR state grid, bpm
    viterbi_floor: float = 0.01             # evidence floor as a fraction of the window's peak power
    viterbi_lag_windows: int = 0            # 0 = decode the whole recording; k > 0 = fixed lag of k windows
    viterbi_history_windows: int = 60       # fixed-lag mode: number of past windows decoded at each step
    # SNR-scaled evidence (active only when viterbi_snr_hi_db > viterbi_snr_lo_db): the log evidence of a
    # window is multiplied by a factor that rises linearly from viterbi_snr_min_scale at viterbi_snr_lo_db
    # to 1 at viterbi_snr_hi_db (fused SNR), so that weak windows rely more on their neighbours
    viterbi_snr_lo_db: float = 0.0          # fused SNR (dB) at or below which the factor is viterbi_snr_min_scale
    viterbi_snr_hi_db: float = 0.0          # fused SNR (dB) at or above which the factor is 1
    viterbi_snr_min_scale: float = 0.3      # minimum evidence factor, 0-1


@dataclass(frozen=True)
class AbstainConfig:
    """Confidence gate applied after the tracker (confidence_gate.py). Off by default."""

    mode: str = "off"                    # off | abstain (no value) | hold (last confident value)
    min_score: float = 0.18              # windows with score = conf x exp(-|HR - HR_network| / scale) below this are gated
    disagree_scale_bpm: float = 10.0     # scale (bpm) of the disagreement between the tracked HR and the network branch's window peak
    missing_disagree_bpm: float = 10.0   # disagreement (bpm) assumed when the network branch gives no estimate
    max_hold_s: float = 0.0              # hold mode: a value is held for at most this long (s); 0 = no limit


@dataclass(frozen=True)
class Config:
    """Complete configuration: one instance of every section."""

    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    band: BandConfig = field(default_factory=BandConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    pos: PosConfig = field(default_factory=PosConfig)
    chrominance: ChrominanceConfig = field(default_factory=ChrominanceConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    abstain: AbstainConfig = field(default_factory=AbstainConfig)


# ---------------------------------------------------------------------------------------
# Loading and validation

def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Convert ``value`` to the annotated type ``tp``.

    Nested dataclasses are built from mappings, tuples from lists (element by element), and
    scalars are converted with strict checks: a bool is not accepted as a number, and an int
    must have no fractional part. ``where`` is the dotted key used in error messages.
    Raises ``ConfigError`` when the value does not fit the type.
    """
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        return _build(tp, value, where)
    if origin is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        # tuple[T, ...]: any length, every element of type T
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(_coerce(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(args, value)))
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "yes", "no"):
            return value.lower() in ("true", "1", "yes")
        raise ConfigError(f"{where}: expected bool, got {value!r}")
    if tp is int:
        # bool is a subclass of int and is rejected explicitly
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected int, got bool")
        try:
            f = float(value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{where}: expected int, got {value!r}") from e
        if f != int(f):
            raise ConfigError(f"{where}: expected int, got {value!r}")
        return int(f)
    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"{where}: expected float, got bool")
        try:
            return float(value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{where}: expected float, got {value!r}") from e
    if tp is str:
        if not isinstance(value, (str, int, float)):
            raise ConfigError(f"{where}: expected str, got {value!r}")
        return str(value)
    raise ConfigError(f"{where}: unsupported type {tp}")


def _build(cls: type, data: dict, where: str = "config") -> Any:
    """Build the dataclass ``cls`` from the mapping ``data``.

    Keys that are not fields of ``cls`` raise ``ConfigError``; fields absent from ``data``
    keep their defaults; every given value is coerced to the type of its field.
    """
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(names)}")
    kwargs = {k: _coerce(v, hints[k], f"{where}.{k}") for k, v in data.items()}
    return cls(**kwargs)


def to_dict(cfg: Any) -> dict:
    """Return a configuration as a plain nested dict (tuples become lists), suitable for a
    YAML or JSON record of a run."""
    def conv(x: Any) -> Any:
        if dataclasses.is_dataclass(x):
            return {f.name: conv(getattr(x, f.name)) for f in dataclasses.fields(x)}
        if isinstance(x, tuple):
            return [conv(v) for v in x]
        return x
    return conv(cfg)


def _parse_override(text: str) -> tuple[list[str], Any]:
    """Split an override ``section.key=value`` into its key path and its value.

    The value is parsed as YAML, so numbers, booleans and lists are written as in the
    configuration file; an empty value gives the empty string.
    """
    if "=" not in text:
        raise ConfigError(f"override {text!r} must look like section.key=value")
    key, raw = text.split("=", 1)
    path = [p for p in key.strip().split(".") if p]
    if not path:
        raise ConfigError(f"override {text!r} has an empty key")
    return path, yaml.safe_load(raw) if raw.strip() else ""


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Build a ``Config`` from the defaults, an optional YAML file and optional overrides.

    Args:
        path: YAML file whose top level maps section names to option mappings; None uses
            the defaults only.
        overrides: strings of the form ``section.key=value``, applied in order after the
            file.

    Returns:
        The validated configuration. Raises ``ConfigError`` for an unknown key or a value
        of the wrong type.
    """
    data: dict = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path}: top level must be a mapping")
        data = loaded
    for ov in overrides or []:
        keys, value = _parse_override(ov)
        node = data
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {ov!r}: {k} is not a section")
        node[keys[-1]] = value
    return _build(Config, data)
