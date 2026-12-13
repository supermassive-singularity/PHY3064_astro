"""Minimal verification & validation (V&V) framework.

Definitions (Oberkampf & Roy 2010; AIAA G-077-1998):
* **Verification**: are the equations solved correctly? This covers analytic
  identities, comparison with independent proven implementations, and the
  method of manufactured solutions (Roache 2002).
* **Validation**: are they the right equations for physical reality? This
  means comparison with measurements: the literature, an independent
  dataset, and physical consistency.

Status rules (written into every report):
* exact identities: relative tolerance about 1e-10 (float64);
* quadrature / sampling / discretisation: a stated, justified tolerance;
* noisy manufactured solutions: |pull| = |fit - truth| / sigma <= 3, plus
  coverage tests of the reported uncertainties;
* validation: z = |ours - lit| / sqrt(sum of variances). PASS if z <= 2,
  WARN if 2 < z <= 3, FAIL if z > 3. INFO marks a reported comparison with
  no physical expectation strong enough to test.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .references import REFERENCES

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


@dataclass
class Check:
    id: str
    kind: str  # "verification" | "validation"
    title: str
    status: str
    value: object = None
    expected: object = None
    tolerance: object = None
    refs: list = field(default_factory=list)
    notes: str = ""
    seconds: float = 0.0


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items() if x is not None)
    return str(v)


def _cell(v) -> str:
    """Markdown-table-safe cell text."""
    return _fmt(v).replace("|", "\\|").replace("\n", " ")


def z_status(z: float, warn: float = 2.0, fail: float = 3.0) -> str:
    if not np.isfinite(z):
        return FAIL
    return PASS if z <= warn else (WARN if z <= fail else FAIL)


def z_score(ours: float, lit: float, *sigmas: float) -> float:
    s = math.sqrt(sum(float(x) ** 2 for x in sigmas))
    return abs(ours - lit) / s if s > 0 else float("inf")


class Registry:
    def __init__(self, name: str):
        self.name = name
        self.checks: list[Check] = []
        self._t0 = None

    # -- recording ---------------------------------------------------------------
    def add(self, id, kind, title, status, value=None, expected=None, tolerance=None,
            refs=(), notes=""):
        unknown = [r for r in refs if r not in REFERENCES]
        if unknown:
            raise KeyError(f"{id}: unknown reference keys {unknown}")
        c = Check(id, kind, title, status, _jsonable(value), _jsonable(expected),
                  _jsonable(tolerance), list(refs), notes,
                  round(time.time() - self._t0, 2) if self._t0 else 0.0)
        self.checks.append(c)
        mark = {"PASS": "ok  ", "WARN": "warn", "FAIL": "FAIL", "INFO": "info"}[status]
        print(f"[{mark}] {id} {title}: {_fmt(value)}  (expected {_fmt(expected)}; tol {_fmt(tolerance)})")
        return c

    def close(self, id, kind, title, value, expected, rtol=None, atol=None, refs=(), notes=""):
        """PASS if all |value - expected| <= atol + rtol * |expected| (numpy semantics)."""
        v, e = np.asarray(value, float), np.asarray(expected, float)
        ok = bool(np.allclose(v, e, rtol=rtol or 0.0, atol=atol or 0.0, equal_nan=False))
        tol = {"rtol": rtol, "atol": atol}
        return self.add(id, kind, title, PASS if ok else FAIL, value, expected, tol, refs, notes)

    def run(self, fn, *args, **kw):
        """Run a check function. An exception becomes a FAIL row instead of a crash."""
        self._t0 = time.time()
        try:
            fn(self, *args, **kw)
        except Exception as exc:  # noqa: BLE001
            cid = getattr(fn, "check_id", fn.__name__)
            kind = getattr(fn, "kind", "verification")
            self.add(cid, kind, f"{fn.__name__} raised", FAIL, notes=
                     f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")
        finally:
            self._t0 = None

    # -- output --------------------------------------------------------------------
    @property
    def n_fail(self):
        return sum(c.status == FAIL for c in self.checks)

    def to_json(self):
        return [asdict(c) for c in self.checks]


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


HEADER = """# Verification & validation report: M31 surface photometry

* **Verification** (are the equations solved correctly?): analytic identities, comparison with
  independent proven implementations, and the method of manufactured solutions (MMS)
  [roache2002; oberkampf2010].
* **Validation** (are they the right equations for physical reality?): comparison with
  published measurements, an independent dataset (DSS2), and physical consistency.

Status rules: exact identities use float64 tolerance; quadrature and discretisation use a stated
tolerance; noisy MMS uses |pull| <= 3 plus coverage tests; validation uses
z = |ours - lit| / sqrt(sum sigma^2). PASS z <= 2, WARN 2 < z <= 3, FAIL z > 3. INFO is reported
without a pass/fail test.
"""


def load_report(out_dir: Path) -> list[Registry]:
    """Rebuild registries from an existing report (report.json; registry names from the
    json, or from report.csv for reports written before the json carried them)."""
    import csv

    data = json.loads((out_dir / "report.json").read_text())
    reg_of = {}
    if data["checks"] and "registry" not in data["checks"][0] and (out_dir / "report.csv").exists():
        with open(out_dir / "report.csv", newline="") as fh:
            reg_of = {row["id"]: row["registry"] for row in csv.DictReader(fh)}
    regs: dict[str, Registry] = {}
    for d in data["checks"]:
        name = d.pop("registry", None) or reg_of.get(d["id"], "Merged")
        regs.setdefault(name, Registry(name)).checks.append(Check(**d))
    return list(regs.values())


def merge_reports(old: list[Registry], new: list[Registry]) -> list[Registry]:
    """Replace rows of ``old`` by rows with the same id from ``new`` (in place, keeping order);
    rows with new ids are appended to their registry."""
    fresh = {c.id: (r.name, c) for r in new for c in r.checks}
    by_name = {r.name: r for r in old}
    for r in old:
        r.checks = [fresh.pop(c.id)[1] if c.id in fresh else c for c in r.checks]
    for cid, (name, c) in fresh.items():
        by_name.setdefault(name, Registry(name)).checks.append(c)
        if name not in [r.name for r in old]:
            old.append(by_name[name])
    return old


def write_report(registries: list[Registry], out_dir: Path, extra_md: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = [c for r in registries for c in r.checks]
    used = sorted({k for c in checks for k in c.refs})
    counts = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL, INFO)}
    lines = [HEADER, f"\n**Summary:** {counts[PASS]} PASS, {counts[WARN]} WARN, "
             f"{counts[FAIL]} FAIL, {counts[INFO]} INFO ({len(checks)} checks).\n", extra_md]
    for r in registries:
        lines += [f"\n## {r.name}\n", "| ID | Check | Status | Value | Expected | Tolerance | Refs |",
                  "|---|---|---|---|---|---|---|"]
        for c in r.checks:
            lines.append(f"| {c.id} | {_cell(c.title)} | **{c.status}** | {_cell(c.value)} | "
                         f"{_cell(c.expected)} | {_cell(c.tolerance)} | {', '.join(c.refs)} |")
        notes = [c for c in r.checks if c.notes]
        if notes:
            lines.append("\nNotes:\n")
            for c in notes:
                lines.append(f"- **{c.id}**: {c.notes.strip().splitlines()[0] if c.status == FAIL and 'Traceback' in c.notes else c.notes.strip()}")
    lines += ["\n## References\n"]
    for k in used:
        ref = REFERENCES[k]
        ids = " ".join(x for x in (f"doi:{ref['doi']}" if ref.get("doi") else "",
                                    f"arXiv:{ref['arxiv']}" if ref.get("arxiv") else "",
                                    ref.get("ads", "")) if x)
        lines.append(f"- **[{k}]** {ref['cite']}. {ids}")
    md = out_dir / "report.md"
    md.write_text("\n".join(lines) + "\n")
    import csv

    with open(out_dir / "report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "registry", "title", "status", "value", "expected", "tolerance", "refs", "seconds"])
        for r in registries:
            for c in r.checks:
                w.writerow([c.id, c.kind, r.name, c.title, c.status, _fmt(c.value), _fmt(c.expected),
                            _fmt(c.tolerance), ";".join(c.refs), c.seconds])
    (out_dir / "report.json").write_text(json.dumps(
        {"summary": counts, "checks": [{**asdict(c), "registry": r.name} for r in registries for c in r.checks],
         "references": {k: REFERENCES[k] for k in used}}, indent=2, default=str))
    return md
