"""The ``chromapulse-eval`` command: frozen test sets, evaluation runs and their comparison.

Sub-commands:

``build``           generate a frozen test set from one subject-wise split of a dataset
                    (``eval/testset.py``);
``merge-testsets``  join part sets built with ``--shard`` into one frozen set;
``verify``          re-compute the SHA-256 hash of every file of a set (exit status 1 on
                    a mismatch or a missing file);
``run``             evaluate the registered methods over a set (``eval/runner.py``);
``merge``           join the run directories of a sharded ``run``;
``compare``         MAE per condition with bootstrap intervals over subjects, and paired
                    differences between groups of runs (``eval/compare.py``).

``build`` and ``run`` accept ``--config FILE`` and ``--set section.key=value ...`` for the
system configuration. Examples::

    chromapulse-eval build --dataset ubfc --data-root data/UBFC --out testset/ \\
        [--split test] [--conditions clean c5_full c4_spec] [--overwrite]
    chromapulse-eval build --dataset mcd --data-root data/MCD --records test_records.json \\
        --copy-originals --shard 0/4 --out testset_p0/
    chromapulse-eval merge-testsets --out testset/ --parts testset_p0/ testset_p1/
    chromapulse-eval verify --root testset/
    chromapulse-eval run --root testset/ --out runs/eval --methods chrom network fused \\
        --set network.weights=weights/chromapulse_seed0.onnx \\
        [--conditions clean c5_full] [--ref-method fft] [--cache cache/frontend] [--no-plots]
    chromapulse-eval run --root testset/ --out runs/eval_p0 --methods chrom --shard 0/2
    chromapulse-eval merge --out runs/eval --parts runs/eval_p0 runs/eval_p1 [--plots]
    chromapulse-eval compare --group fused=runs/eval@fused --group chrom=runs/eval@chrom \\
        [--conditions clean c5_full] [--boot 2000] [--seed 0] [--out runs/compare.md]

The methods ``network`` and ``fused`` require ``network.weights``. ``run --ita-from FILE ...``
takes the skin tone of each recording from the ``windows.csv`` of runs that include the
clean condition, for a test set that has none. A group of ``compare`` is written
``label=run_dir[,run_dir...][@method]``.
"""

from __future__ import annotations

import argparse
import sys

from ..config import load_config


def _landmarker_factory(cfg, mode):
    """Return a callable that creates a face-mesh model in the given running mode
    (``"video"`` or ``"image"``) with the face options of ``cfg``."""
    from ..face.landmarker import FaceLandmarker

    def make():
        return FaceLandmarker(cfg.face.model_path, max_faces=cfg.face.max_faces, mode=mode,
                           blendshapes=cfg.face.blendshapes)
    return make


def _detector_factory():
    """Create the face detector used by the front end."""
    from ..face.landmarker import FaceBoxDetector
    return FaceBoxDetector()


def main(argv: list[str] | None = None) -> int:
    """Parse the command line (``argv``, default ``sys.argv[1:]``), execute the sub-command
    and return the process exit status."""
    ap = argparse.ArgumentParser(prog="chromapulse-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dataset", required=True)
    b.add_argument("--data-root", required=True)
    b.add_argument("--split", default="test", help="which subject-wise split to freeze")
    b.add_argument("--out", required=True)
    b.add_argument("--conditions", nargs="*", default=None)
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--records", default=None,
                   help="JSON list of {split, key}: build exactly the listed records of --split, "
                        "trusting the list for split membership (for a machine that holds only "
                        "those recordings, so the split cannot be recomputed there)")
    b.add_argument("--shard", default="0/1", help="i/n: every n-th record from i (merge-testsets after)")
    b.add_argument("--copy-originals", action="store_true",
                   help="copy the clean recordings into the set instead of pointing at them")
    mt = sub.add_parser("merge-testsets", help="join part sets built with --shard into one")
    mt.add_argument("--out", required=True)
    mt.add_argument("--parts", nargs="+", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--methods", nargs="+", default=["pos"])
    r.add_argument("--conditions", nargs="*", default=None)
    r.add_argument("--ref-method", default="fft", choices=["fft", "peaks", "device"])
    r.add_argument("--cache", default="cache/frontend")
    r.add_argument("--no-plots", action="store_true")
    r.add_argument("--shard", default="0/1", help="i/n: every n-th subject from i (merge after)")
    r.add_argument("--ita-from", nargs="*", default=[],
                   help="windows.csv of earlier runs with the clean condition: skin tone (ITA) "
                        "per recording comes from there when this test set has no clean")
    m = sub.add_parser("merge", help="join the run directories of a sharded run")
    m.add_argument("--out", required=True)
    m.add_argument("--parts", nargs="+", required=True)
    m.add_argument("--plots", action="store_true")
    c = sub.add_parser("compare", help="MAE per condition with subject-bootstrap intervals")
    c.add_argument("--group", action="append", required=True,
                   help="label=run_dir[,run_dir...][@method]; repeat for each group")
    c.add_argument("--conditions", nargs="*", default=None)
    c.add_argument("--boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=None, help="also write the Markdown here")
    for p in (b, r):
        p.add_argument("--config", default=None)
        p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = ap.parse_args(argv)

    if a.cmd == "verify":
        from .testset import verify
        problems = verify(a.root)
        for p in problems:
            print(p)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    if a.cmd == "merge-testsets":
        from .testset import merge_testsets
        merge_testsets(a.parts, a.out)
        return 0

    if a.cmd == "merge":
        from .runner import merge_runs
        merge_runs(a.parts, a.out, a.plots)
        return 0

    if a.cmd == "compare":
        from .compare import main_compare
        print(main_compare(a.group, a.out, a.boot, a.seed, a.conditions), end="")
        return 0

    cfg = load_config(a.config, a.set)
    if a.cmd == "build":
        from ..data import load_dataset
        from .testset import CORE, build_testset
        if a.records:
            # The listed keys define the split; every listed record must be present.
            import json
            keys = sorted({e["key"] for e in json.loads(open(a.records).read()) if e["split"] == a.split})
            by_key = {r.key: r for r in load_dataset(a.dataset, a.data_root)}
            missing = [k for k in keys if k not in by_key]
            if missing:
                raise SystemExit(f"{len(missing)} listed records are not under {a.data_root}: {missing[:5]}")
            records = [by_key[k] for k in keys]
        else:
            records = sorted(load_dataset(a.dataset, a.data_root, split=a.split), key=lambda r: r.key)
        # Shard i/n takes every n-th record of the sorted list, starting at index i.
        si, sn = (int(x) for x in a.shard.split("/"))
        records = records[si::sn]
        build_testset(records, a.out, a.conditions or CORE,
                      landmarker_factory=_landmarker_factory(cfg, "video"), overwrite=a.overwrite,
                      copy_originals=a.copy_originals)
        return 0

    # Sub-command "run". The face tracker of the front end passes a different crop to the
    # face-mesh model on every call, which requires the image mode of that model.
    from .runner import EvalConfig, evaluate
    si, sn = (int(x) for x in a.shard.split("/"))
    ecfg = EvalConfig(tuple(a.methods), tuple(a.conditions) if a.conditions else None,
                      a.ref_method, False, a.cache or None, not a.no_plots, (si, sn),
                      tuple(a.ita_from))
    evaluate(a.root, a.out, cfg, ecfg, _landmarker_factory(cfg, "image"), _detector_factory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
