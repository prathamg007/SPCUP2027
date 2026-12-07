"""Comparison of evaluation runs by a paired bootstrap over subjects.

Every run directory written by ``chromapulse-eval run`` holds ``windows.csv``, with one row
per method, condition and 10-second analysis window. This module reads several such files
and reports, for each condition, the mean absolute error (MAE) of each group of runs with
a 95 % confidence interval, and the difference in MAE between each pair of groups with a
95 % confidence interval of that difference. A difference whose interval excludes zero is
significant at the 5 % level.

- A *group* is one or more run directories, for example the same network trained with
  different seeds. Its error on a condition pools the windows of all its runs; this equals
  the mean of the per-run MAEs when the runs score the same windows, which holds on a
  frozen test set.
- The intervals are percentile intervals of a bootstrap that resamples **subjects** with
  replacement (2,000 draws by default). Windows of one subject are strongly correlated,
  so resampling windows would give intervals that are too narrow. Only the conditions and
  subjects present in every group enter the comparison, and all groups share the same
  draws, so the interval of a difference is paired.
- The column "degraded mean" is the unweighted mean of the per-condition MAEs over every
  condition except ``clean``.

Usage::

    chromapulse-eval compare \\
        --group separable=runs/sep_seed0,runs/sep_seed1@network \\
        --group standard=runs/std_seed0,runs/std_seed1@network \\
        --group chrom=runs/baseline@chrom \\
        --out runs/compare.md

``@method`` selects the rows of one method when a run scored several methods; without it
the run must contain exactly one method.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLEAN = "clean"


@dataclass
class Group:
    """One side of a comparison: the runs that are pooled under one label."""

    label: str
    runs: list[Path]
    method: str | None = None
    # (condition, subject) -> [sum of |error| in bpm, number of windows, number within 5 bpm],
    # summed over the runs of the group
    cells: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    # one dictionary per run: condition -> MAE, to show the spread between runs
    per_run: list[dict[str, float]] = field(default_factory=list)


def parse_group(spec: str) -> Group:
    """Parse a group specification ``label=dir1,dir2[@method]`` into an empty ``Group``.

    Raises ValueError when the label or the list of run directories is missing.
    """
    if "=" not in spec:
        raise ValueError(f"group spec {spec!r} must look like label=dir1,dir2[@method]")
    label, rest = spec.split("=", 1)
    method = None
    if "@" in rest:
        rest, method = rest.rsplit("@", 1)
    runs = [Path(p) for p in rest.split(",") if p]
    if not label or not runs:
        raise ValueError(f"group spec {spec!r} has no label or no run directory")
    return Group(label, runs, method or None)


def _read_windows(run: Path, method: str | None) -> list[dict]:
    """Read the rows of one method from a run directory or from a ``windows.csv`` path.

    With ``method`` None the file must hold exactly one method; otherwise ValueError is
    raised, as it is when the requested method has no rows.
    """
    path = run / "windows.csv" if run.is_dir() else run
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    methods = sorted({r["method"] for r in rows})
    if method is None:
        if len(methods) != 1:
            raise ValueError(f"{path} has methods {methods}; pick one with @method")
        method = methods[0]
    elif method not in methods:
        raise ValueError(f"{path} has no rows for method {method!r} (has {methods})")
    return [r for r in rows if r["method"] == method]


def _f(x: str) -> float:
    """Convert a CSV field to float; an empty or malformed field gives nan."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_group(g: Group) -> Group:
    """Read the runs of ``g`` and fill ``g.cells`` and ``g.per_run``; returns ``g``.

    Windows without a finite estimate or a finite reference are skipped. The subject is
    taken from the ``subject`` column, with ``record`` and then ``key`` as fall-backs.
    """
    for run in g.runs:
        sums: dict[tuple[str, str], np.ndarray] = {}
        for r in _read_windows(run, g.method):
            est, ref = _f(r["est"]), _f(r["ref"])
            if not (math.isfinite(est) and math.isfinite(ref)):
                continue
            e = abs(est - ref)
            subj = r.get("subject") or r.get("record") or r["key"]
            cell = sums.setdefault((r["condition"], subj), np.zeros(3))
            cell += (e, 1.0, float(e <= 5.0))
        for k, v in sums.items():
            g.cells[k] = g.cells.get(k, np.zeros(3)) + v
        conds = sorted({c for c, _ in sums})
        g.per_run.append({c: _mae(sums, c) for c in conds})
    return g


def _mae(cells: dict[tuple[str, str], np.ndarray], cond: str) -> float:
    """MAE in bpm of one condition over all subjects of ``cells`` (nan without windows)."""
    tot = sum((v for (c, _), v in cells.items() if c == cond), np.zeros(3))
    return float(tot[0] / tot[1]) if tot[1] else math.nan


@dataclass
class Comparison:
    """Result of ``compare``.

    ``conditions`` lists the columns: the shared conditions, followed by "degraded mean"
    when at least one condition other than ``clean`` is present. All errors are in bpm.
    """

    conditions: list[str]
    labels: list[str]
    point: dict[str, dict[str, float]]                   # label -> column -> MAE
    within5: dict[str, dict[str, float]]                 # label -> condition -> share within 5 bpm
    ci: dict[str, dict[str, tuple[float, float]]]        # label -> column -> 95 % interval
    diff: dict[tuple[str, str], dict[str, tuple[float, float, float]]]  # (a, b) -> column -> (d, lo, hi)
    per_run: dict[str, list[dict[str, float]]]
    n_subjects: int
    n_boot: int


def compare(groups: list[Group], n_boot: int = 2000, seed: int = 0,
            conditions: list[str] | None = None) -> Comparison:
    """Compute MAEs, bootstrap intervals and paired differences for loaded groups.

    ``groups`` have been filled by ``load_group``. ``n_boot`` is the number of bootstrap
    draws and ``seed`` the seed of the random generator. ``conditions`` restricts and orders
    the conditions; by default every condition present in all groups is used, in sorted
    order. For each pair of groups (a, b), in the order given, the difference is MAE(a)
    minus MAE(b); its interval comes from the same draws of subjects for both groups.
    Raises ValueError when the groups share no condition or no subject.
    """
    conds = sorted(set.intersection(*[{c for c, _ in g.cells} for g in groups]))
    if conditions:
        conds = [c for c in conditions if c in conds]
    if not conds:
        raise ValueError("the groups share no condition")
    subjects = sorted(set.intersection(*[{s for _, s in g.cells} for g in groups]))
    if not subjects:
        raise ValueError("the groups share no subject")
    degraded = [c for c in conds if c != CLEAN]
    cols = conds + (["degraded mean"] if degraded else [])

    # arr[group, condition, subject] = [sum of |error|, windows, windows within 5 bpm]
    arr = np.zeros((len(groups), len(conds), len(subjects), 3))
    for gi, g in enumerate(groups):
        for ci, c in enumerate(conds):
            for si, s in enumerate(subjects):
                arr[gi, ci, si] = g.cells.get((c, s), np.zeros(3))

    def stats(weights: np.ndarray) -> np.ndarray:
        """MAE per (group, column) when subject s is counted ``weights[s]`` times."""
        tot = np.einsum("gcsk,s->gck", arr, weights)
        with np.errstate(invalid="ignore", divide="ignore"):
            mae = tot[..., 0] / tot[..., 1]
        if degraded:
            idx = [conds.index(c) for c in degraded]
            mae = np.concatenate([mae, mae[:, idx].mean(axis=1, keepdims=True)], axis=1)
        return mae

    ones = np.ones(len(subjects))
    point = stats(ones)
    tot = arr.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        w5 = tot[..., 2] / tot[..., 1]
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot,) + point.shape)
    for b in range(n_boot):
        # A draw of len(subjects) subjects with replacement, expressed as a count per subject.
        w = np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects))
        boots[b] = stats(w.astype(float))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)

    labels = [g.label for g in groups]
    out_point = {l: dict(zip(cols, point[i].tolist())) for i, l in enumerate(labels)}
    out_w5 = {l: dict(zip(conds, w5[i].tolist())) for i, l in enumerate(labels)}
    out_ci = {l: {c: (float(lo[i, j]), float(hi[i, j])) for j, c in enumerate(cols)}
              for i, l in enumerate(labels)}
    diff = {}
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            # Both groups are evaluated on the same draw, so the difference is paired.
            d = boots[:, i] - boots[:, j]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5], axis=0)
            diff[(labels[i], labels[j])] = {
                c: (float(point[i, k] - point[j, k]), float(dlo[k]), float(dhi[k]))
                for k, c in enumerate(cols)}
    return Comparison(cols, labels, out_point, out_w5, out_ci, diff,
                      {g.label: g.per_run for g in groups}, len(subjects), n_boot)


def to_markdown(cmp: Comparison) -> str:
    """Format a ``Comparison`` as Markdown tables.

    The first table gives, per condition and group, the MAE with its 95 % interval and the
    share of windows within 5 bpm. One table per pair of groups gives the difference with
    its interval, marked with an asterisk when the interval excludes zero. A last table
    lists the MAE of each run for the groups that hold more than one run.
    """
    L = [f"Window MAE in bpm with subject-bootstrap 95 % intervals "
         f"({cmp.n_subjects} subjects, {cmp.n_boot} draws).", ""]
    L.append("| condition | " + " | ".join(cmp.labels) + " |")
    L.append("|---|" + "---|" * len(cmp.labels))
    for c in cmp.conditions:
        cells = []
        for l in cmp.labels:
            m, (lo, hi) = cmp.point[l][c], cmp.ci[l][c]
            w5 = cmp.within5[l].get(c)
            extra = f", {w5:.0%} <=5" if w5 is not None and math.isfinite(w5) else ""
            cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]{extra}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    for (a, b), d in cmp.diff.items():
        L += ["", f"**{a} - {b}** (negative = {a} better; * = interval excludes 0)", "",
              "| condition | difference [95 %] |", "|---|---|"]
        for c in cmp.conditions:
            v, lo, hi = d[c]
            star = " *" if (lo > 0 or hi < 0) else ""
            L.append(f"| {c} | {v:+.1f} [{lo:+.1f}, {hi:+.1f}]{star} |")
    spread = {l: r for l, r in cmp.per_run.items() if len(r) > 1}
    if spread:
        L += ["", "Per-run MAE (seed spread):", "",
              "| condition | " + " | ".join(f"{l} run {i}" for l, rs in spread.items()
                                         for i in range(len(rs))) + " |",
              "|---|" + "---|" * sum(len(r) for r in spread.values())]
        for c in [c for c in cmp.conditions if c != "degraded mean"]:
            vals = [rs[i].get(c, math.nan) for rs in spread.values() for i in range(len(rs))]
            L.append(f"| {c} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    return "\n".join(L) + "\n"


def main_compare(specs: list[str], out: str | None, n_boot: int, seed: int,
                 conditions: list[str] | None) -> str:
    """Run a comparison from group specifications and return the Markdown report.

    ``specs`` are ``label=dir1,dir2[@method]`` strings. When ``out`` is given the report is
    also written to that path. This is the entry point of ``chromapulse-eval compare``.
    """
    groups = [load_group(parse_group(s)) for s in specs]
    md = to_markdown(compare(groups, n_boot=n_boot, seed=seed, conditions=conditions))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(md, encoding="utf-8")
    return md
