"""Round 1 processing script (``process_round1`` in the competition document).

    python scripts/process_round1.py <video> --reference <ground_truth> \
        [--metadata configs/metadata_ubfc_subject1.yaml] [--out Round1_Baseline]

The script runs the complete ChromaPulse pipeline on one video and writes the Round 1 files
into the output folder:

    Round1_Baseline_None.mat   facial_video, roi_data, reference_signal, processed_signal,
                               metrics and params (MATLAB structures)
    target_video.mp4           the input video (re-encoded to H.264 if it is not an MP4 file)
    reference_signal.csv       the synchronised reference signal
    processed_output.csv       one row per 10-second window: heart rate, confidence, heart rate
                               of each branch, fusion weight, SNR and reference heart rate
    summary.json               the scalar metrics

<ground_truth> is a CSV file (a ``time_s`` column with ``bvp`` and/or ``hr``), a UBFC-rPPG
``ground_truth.txt`` or a UBFC-rPPG ``gtdump.xmp``.

Unless given explicitly, ``--config`` is ``configs/submission.yaml`` and ``--weights`` is the
ensemble of six networks in ``weights/``, which together define the submitted system. Every
option of ``chromapulse-run`` is accepted (see ``src/chromapulse/pipeline/cli.py``).
"""

import sys
from pathlib import Path



def find_code_root() -> Path:
    """Folder that holds ``src/chromapulse``, ``configs`` and ``weights``.

    In the repository the script lies in ``scripts/``. In the submission package a copy lies in
    ``Round1_Baseline/`` next to the ``code/`` folder that holds the repository.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here.parent, here.parent / "code", here, here / "code"):
        if (candidate / "src" / "chromapulse").is_dir():
            return candidate
    raise SystemExit("the chromapulse source folder was not found next to this script")


ROOT = find_code_root()
sys.path.insert(0, str(ROOT / "src"))

from chromapulse.pipeline.cli import main  # noqa: E402


def with_defaults(args: list[str]) -> list[str]:
    """Add the submitted configuration, the six-network ensemble and the Round 1 output
    options to the arguments that were not given on the command line."""
    args = list(args)
    if "--config" not in args:
        args += ["--config", str(ROOT / "configs" / "submission.yaml")]
    if "--weights" not in args:
        networks = sorted((ROOT / "weights").glob("chromapulse_seed*.onnx"))
        if not networks:
            raise SystemExit(f"no network files found in {ROOT / 'weights'}")
        args += ["--weights", ",".join(str(p) for p in networks)]
    if "--out" not in args:
        args += ["--out", "Round1_Baseline"]
    for flag in ("--copy-video", "--embed-crops"):
        if flag not in args:
            args.append(flag)
    return args


if __name__ == "__main__":
    sys.exit(main(with_defaults(sys.argv[1:])))
