"""Tests of the typed configuration: defaults, YAML loading, overrides and validation."""

from pathlib import Path

import pytest

from chromapulse.config import Config, ConfigError, load_config, to_dict

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_load():
    """Without a file the configuration holds the documented default values."""
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.sampling.target_fps == 10.0
    assert cfg.band.f_lo == pytest.approx(0.7)
    assert cfg.band.f_hi == pytest.approx(3.0)


def test_submission_yaml_is_valid():
    """The configuration file of the submitted system loads with the expected options."""
    cfg = load_config(CONFIG_DIR / "submission.yaml")
    assert cfg.chrominance.method == "chrom"
    assert cfg.chrominance.mask_mode == "auto" and cfg.chrominance.mask_weighting == "pooled"
    assert cfg.chrominance.weight_smoothing == 0.5
    assert cfg.fusion.network_bias_db == 8.0 and cfg.fusion.small_face_penalty_db == 0.0
    assert cfg.fusion.sqi_temperature == 1.5 and cfg.fusion.disagree_a_penalty_db == 0.0
    assert cfg.network.crop_blur_sigma == 1.5 and cfg.network.crop_blur_unmasked_only


def test_unknown_key_rejected(tmp_path):
    """A key that the configuration does not define raises an error."""
    path = tmp_path / "config.yaml"
    path.write_text("window:\n  win_sec: 8\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_overrides_typed():
    """Overrides are converted to the declared type of the option."""
    cfg = load_config(overrides=["window.win_s=8", "face.max_faces=2",
                                 "tracker.harmonic_check=false"])
    assert cfg.window.win_s == 8.0 and isinstance(cfg.window.win_s, float)
    assert cfg.face.max_faces == 2 and isinstance(cfg.face.max_faces, int)
    assert cfg.tracker.harmonic_check is False


def test_bad_type_rejected():
    """A value that cannot be converted to the declared type raises an error."""
    with pytest.raises(ConfigError):
        load_config(overrides=["face.max_faces=2.5"])
    with pytest.raises(ConfigError):
        load_config(overrides=["window.win_s=abc"])


def test_tuple_override_and_roundtrip():
    """A list override becomes a tuple and is written back as a list by ``to_dict``."""
    cfg = load_config(overrides=["face.rois=[glabella, medial_forehead]"])
    assert cfg.face.rois == ("glabella", "medial_forehead")
    exported = to_dict(cfg)
    assert exported["face"]["rois"] == ["glabella", "medial_forehead"]
