"""pytest wrapper for the fast verification checks (scripts/verify_math.py).

    .venv/bin/python -m pytest tests/ -q

Each check function becomes a test. It fails if any row it records has status FAIL.
"""

import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import verify_math  # noqa: E402
from vv.framework import FAIL, Registry  # noqa: E402


@pytest.mark.parametrize("fn", verify_math.CHECKS, ids=[f.check_id for f in verify_math.CHECKS])
def test_verification(fn):
    reg = Registry("pytest")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg.run(fn)
    bad = [f"{c.id}: {c.title} -> {c.value} (expected {c.expected}) {c.notes[:200]}"
           for c in reg.checks if c.status == FAIL]
    assert not bad, "\n".join(bad)
