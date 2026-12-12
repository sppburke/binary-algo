#!/usr/bin/env python3
"""Focused regression tests for cpcv_deriv, certificate, and ledger hardening guards.

Run from the repository root::

    ~/binary-algo-venv/bin/python scripts/test_cpcv_and_certificate_guards.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import certificate as cert
import cpcv_deriv as cd
import render_ledger as rl


def _make_tiny_dataset(root: Path, pair: str = "USDJPY") -> None:
    n = 32
    df = pd.DataFrame({
        "bar_start_ts": np.arange(1754000000, 1754000000 + n * 60, 60, dtype=np.int64),
        "decision_ts": np.arange(1754000060, 1754000060 + n * 60, 60, dtype=np.int64),
        "ret_fwd_15m": np.linspace(-0.002, 0.002, n, dtype=np.float64),
        "valid_15m": np.ones(n, dtype=bool),
        "f_safe_1": np.linspace(0.0, 1.0, n, dtype=np.float32),
        "f_safe_2": np.linspace(1.0, 0.0, n, dtype=np.float32),
    })
    df.to_parquet(root / f"{pair}.parquet", index=False)


def test_cpcv_load_rejects_forbidden_listed_features() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _make_tiny_dataset(d)
        X, fwd, ts, feats = cd.load(d, "USDJPY", 15, "all", 1, listed=["f_safe_1", "f_safe_2"])
        assert X.shape == (32, 2) and feats == ["f_safe_1", "f_safe_2"]
        for bad in ("ret_fwd_15m", "valid_15m", "bar_start_ts", "decision_ts"):
            try:
                cd.load(d, "USDJPY", 15, "all", 1, listed=["f_safe_1", bad])
            except SystemExit as exc:
                assert bad in str(exc), f"Expected column name {bad!r} in error: {exc}"
            else:
                raise AssertionError(f"cpcv_deriv.load accepted forbidden listed column {bad!r}")


def test_regression_only_july_filter_never_certifies_or_amends() -> None:
    # 1. Direct certificate check on a fixture with regression_only=True
    r = cert._fixture([0.60] * 15)
    r["regression_only"] = True
    c = cert.strict_certificate(r, "UP")
    assert c["status"] == "not certified", c
    assert any("regression-only" in reason for reason in c["reasons"]), c["reasons"]

    # 2. cpcv_deriv.result_json vetoes regression_only runs cleanly
    raw = cert._fixture([0.60] * 15)
    raw["regression_only"] = True
    raw["bycov"] = {"0.03": {"verdict": {"UP": {"CERTIFIED": True}, "DOWN": {"CERTIFIED": False}}}}
    parsed = json.loads(cd.result_json(raw))
    assert parsed["verdict_goal"]["UP"]["CERTIFIED"] is False, parsed["verdict_goal"]
    assert parsed["bycov"]["0.03"]["verdict"]["UP"]["CERTIFIED"] is False
    assert "noncertifying" in parsed and "regression-only" in parsed["noncertifying"], parsed

    # 3. Drift amendment (render_ledger.amended_verdict) MUST refuse regression_only=True
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        (pdir / "deriv_a1placebo_USDJPY_15m_result.json").write_text(
            json.dumps({
                "cov": 0.03,
                "horizon_min": 15,
                "sides": {"UP": {"verdict": "SKILL BEYOND DRIFT TIMING"}, "DOWN": {"verdict": "NO SKILL"}},
            })
        )
        base = cert._fixture([0.60] * 15, valid=False)
        base.update({"tag": "e1t", "horizon_min": 15, "operating_cov": 0.03})
        # Control: non-regression invalid run with valid placebo still amends
        assert rl.amended_verdict(base, "0.03", "UP", "USDJPY", pdir).startswith("DEV-CERT")
        # Regression-only run MUST NOT amend
        reg = copy.deepcopy(base)
        reg["regression_only"] = True
        assert rl.amended_verdict(reg, "0.03", "UP", "USDJPY", pdir) == ""
        # And noncertifying reason directly MUST NOT amend
        nc = copy.deepcopy(base)
        nc["noncertifying"] = "a continuing policy"
        assert rl.amended_verdict(nc, "0.03", "UP", "USDJPY", pdir) == ""


def test_certificate_rejects_malformed_serialized_counts_ranges_and_paths() -> None:
    canon_pairs = list(combinations(range(6), 2))

    # 1. Tuple-valued paths (non-list iterable with valid rows) -> unreadable
    r_tuple = cert._fixture([0.60] * 15)
    r_tuple["paths"] = tuple(r_tuple["paths"])
    c_tuple = cert.strict_certificate(r_tuple, "UP")
    assert c_tuple["status"] == "unreadable", c_tuple

    # 2. Boolean win rate and boolean trade count -> rejected
    r_bool_w = cert._fixture([0.60] * 15)
    r_bool_w["paths"][0]["bycov"]["0.03"]["UP"][1] = True
    assert cert.strict_certificate(r_bool_w, "UP")["status"] != "certified"

    r_bool_n = cert._fixture([0.60] * 15)
    r_bool_n["paths"][0]["bycov"]["0.03"]["UP"][0] = True
    assert cert.strict_certificate(r_bool_n, "UP")["status"] != "certified"

    # 3. B2: Non-finite trade counts surviving JSON serialization as null MUST NOT certify!
    for bad_n in (float("nan"), float("-inf"), float("inf")):
        r_nan = cert._fixture([0.60] * 15)
        r_nan["paths"][0]["bycov"]["0.03"]["UP"][0] = bad_n
        reread_nan = json.loads(cd.result_json(r_nan))
        assert reread_nan["paths"][0]["bycov"]["0.03"]["UP"][0] is None
        c_nan = cert.strict_certificate(reread_nan, "UP")
        assert c_nan["status"] == "unreadable", (bad_n, c_nan)

    # 4. B2: Out-of-range win rate on ANY path (including n < MIN_TRADES, e.g. [24, -0.10]) MUST NOT certify!
    for bad_n, bad_w in ((60, -0.1), (60, 1.5), (24, -0.10), (24, 1.25)):
        r_rng = cert._fixture([0.60] * 15)
        r_rng["paths"][0]["bycov"]["0.03"]["UP"] = [bad_n, bad_w]
        c_rng = cert.strict_certificate(r_rng, "UP")
        assert c_rng["status"] != "certified" and not c_rng["path_success"], (bad_n, bad_w, c_rng)
        assert "win rate out of range" in cert.cell_text(c_rng), cert.cell_text(c_rng)

    # Control: legitimate zero-trade path [0, None] with 14 other clear paths still certifies cleanly!
    r_zero_ok = cert._fixture([0.60] * 14, zero=1)
    reread_zero = json.loads(cd.result_json(r_zero_ok))
    assert cert.strict_certificate(reread_zero, "UP")["status"] == "certified"

    # 5. B1: Reversed pair [1, 0] replacing [4, 5] while retaining [0, 1] MUST NOT certify!
    r_rev = cert._fixture([0.60] * 15)
    for p, (a, b) in zip(r_rev["paths"], canon_pairs):
        p["test"] = [a, b]
    r_rev["paths"][-1]["test"] = [1, 0]
    c_rev = cert.strict_certificate(r_rev, "UP")
    assert c_rev["status"] != "certified" and not c_rev["path_success"], c_rev
    assert "non-canonical paths" in cert.cell_text(c_rev), cert.cell_text(c_rev)

    # 6. B1: Duplicated test_groups and path_id (real AUDNZD / Stack05 dossier formats) MUST NOT certify!
    r_tg = cert._fixture([0.60] * 15)
    for p, (a, b) in zip(r_tg["paths"], canon_pairs):
        p["test_groups"] = [a, b]
    r_tg["paths"][-1]["test_groups"] = [0, 1]
    assert cert.strict_certificate(r_tg, "UP")["status"] != "certified"

    r_pid = cert._fixture([0.60] * 15)
    for p, (a, b) in zip(r_pid["paths"], canon_pairs):
        p["path_id"] = f"{a}_{b}"
    r_pid["paths"][-1]["path_id"] = "0_1"
    assert cert.strict_certificate(r_pid, "UP")["status"] != "certified"

    # 7. Malformed nested test [[0, 1]], conflicting identity keys, explicit None identity, and huge 310-digit ints
    r_nested = cert._fixture([0.60] * 15)
    r_nested["paths"][0]["test"] = [[0, 1]]
    assert cert.strict_certificate(r_nested, "UP")["status"] == "unreadable"

    r_conflict = cert._fixture([0.60] * 15)
    for p, (a, b) in zip(r_conflict["paths"], canon_pairs):
        p["test_groups"] = [a, b]
    r_conflict["paths"][-1]["test_groups"] = [0, 1]
    r_conflict["paths"][-1]["test"] = [4, 5]
    assert cert.strict_certificate(r_conflict, "UP")["status"] == "unreadable"

    r_null_id = cert._fixture([0.60] * 15)
    for p in r_null_id["paths"]:
        p["test"] = None
    assert cert.strict_certificate(r_null_id, "UP")["status"] == "unreadable"

    r_huge = cert._fixture([0.60] * 15)
    r_huge["paths"][0]["bycov"]["0.03"]["UP"][0] = 10**310
    assert cert.strict_certificate(r_huge, "UP")["status"] == "unreadable"

    # 8. Canonical 15 distinct combinations across test, test_groups, and path_id all certify cleanly
    #    AND omit default diagnostic keys (preserving exact Stack05 canonical JSON hash equality)!
    for key_mode in ("test", "test_groups", "path_id"):
        r_ok = cert._fixture([0.60] * 15)
        for p, (a, b) in zip(r_ok["paths"], canon_pairs):
            p[key_mode] = f"{a}_{b}" if key_mode == "path_id" else [a, b]
        c_ok = cert.strict_certificate(r_ok, "UP")
        assert c_ok["status"] == "certified", (key_mode, c_ok)
        assert "bad_path_ids" not in c_ok and "out_of_range_rates" not in c_ok, c_ok


def main() -> int:
    tests = [
        test_cpcv_load_rejects_forbidden_listed_features,
        test_regression_only_july_filter_never_certifies_or_amends,
        test_certificate_rejects_malformed_serialized_counts_ranges_and_paths,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} CPCV & CERTIFICATE GUARD TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
