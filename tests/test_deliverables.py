"""Tests of the Round 1 deliverables: reference readers and the files written per video."""

import numpy as np
import pytest
from scipy.io import loadmat

from chromapulse.config import load_config
from chromapulse.pipeline.deliverables import read_reference, write_round1
from chromapulse.pipeline.frontend import FrontEndOutput
from chromapulse.pipeline.offline import run_backend
from chromapulse.reference import Reference
from chromapulse.types import Signal
from helpers import pulse_waveform, region_traces

MAT_STRUCTURES = ("facial_video", "roi_data", "reference_signal", "processed_signal", "metrics",
                  "params")
CSV_HEADER = ("time_s,hr_bpm,confidence,hr_chrominance_bpm,hr_network_bpm,weight_network,"
              "snr_db,face_px,ref_hr_bpm")


def test_read_reference_dispatch(tmp_path):
    """The reference reader is chosen by the file extension: .txt, .xmp or .csv."""
    t = np.arange(300) / 30.0
    ppg = np.sin(2 * np.pi * 1.2 * t)
    hr = np.full_like(t, 72.0)
    (tmp_path / "ground_truth.txt").write_text(
        "\n".join(" ".join(f"{v:.6e}" for v in row) for row in (ppg, hr, t)) + "\n")
    reference = read_reference(tmp_path / "ground_truth.txt")
    assert reference.bvp.x.shape == (300,) and np.allclose(reference.hr.x, 72.0)
    (tmp_path / "gtdump.xmp").write_text(
        "\n".join(f"{1000 * a:.1f},72,98,{b:.4f}" for a, b in zip(t, ppg)) + "\n")
    reference = read_reference(tmp_path / "gtdump.xmp")
    assert reference.bvp.t[-1] == pytest.approx(t[-1], abs=1e-3)
    (tmp_path / "ref.csv").write_text("time_s,hr\n0,70\n1,71\n")
    assert read_reference(tmp_path / "ref.csv").hr.x.tolist() == [70.0, 71.0]


def test_write_round1_files(tmp_path):
    """``write_round1`` writes the MATLAB file, the two CSV files and the summary.

    The front end is replaced by generated region traces with a pulse at 88 bpm, so that
    only the chrominance branch contributes; the reference is a contact signal at the
    same rate, sampled at 60 Hz.
    """
    bpm = 88.0
    cfg = load_config()
    result = run_backend(FrontEndOutput(region_traces(bpm), None), cfg)
    t_ref = np.arange(0, 30, 1 / 60)
    reference = Reference(Signal(t_ref, pulse_waveform(t_ref * bpm / 60)),
                          Signal(np.arange(30.0), np.full(30, bpm)))
    summary = write_round1(tmp_path, result, cfg, None, reference, name="Round1_Test",
                           metadata={"illuminance_lux": 300, "subject_age_years": 25})
    t, hr, _ = result.hr_array()
    assert summary["mae"] < 2.0 and summary["coverage"] == 1.0

    mat = loadmat(tmp_path / "Round1_Test.mat", squeeze_me=True, struct_as_record=False)
    for structure in MAT_STRUCTURES:
        assert structure in mat
    processed = mat["processed_signal"]
    assert processed.hr_bpm.shape == hr.shape
    assert processed.hr_chrominance.shape == hr.shape
    # Without a network branch its heart rate is undefined and its fusion weight is zero.
    assert np.isnan(processed.hr_network).all() and not processed.weight_network.any()
    assert processed.bvp_chrominance.shape == processed.bvp.shape
    assert processed.bvp_network.size == 0
    assert mat["params"].illuminance_lux == 300 and mat["params"].subject_age_years == 25
    assert np.isnan(mat["params"].camera_distance_m)

    rows = (tmp_path / "processed_output.csv").read_text().splitlines()
    assert rows[0] == CSV_HEADER and len(rows) == len(t) + 1
    assert (tmp_path / "reference_signal.csv").exists()
    assert (tmp_path / "summary.json").exists()
