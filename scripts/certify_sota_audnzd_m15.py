#!/usr/bin/env python3
"""Strictly DEV-only (< 2026-08-01) 5-gate certifier and zero-pickle freezer for [AUDNZD·15m·UP].

Certifies and optionally freezes `AUDNZD.sota_ens30_m15_up.v1` (`core70_nys_ens30`, 30-seed
500-component RBF Nyström + unweighted L2-regularized logistic SGD, `cov = 0.04`, NY DST
`08:00-16:35` & `UTC < 21:00`, `15m` Rise/Fall `CALL`, `min_payout_ratio = 1.80`):

- Follow-up variance-reduced arm after initial 5-seed arm `AUDNZD.sota_ens5_m15_up.v1`
  (`results/json/deriv_5gate_AUDNZD_sota_ens5_m15_up_v1_result.json`) failed `G3`/`G5` due to
  5-seed Nyström landmark variance (`p10_d0 = 0.5418`, `+4s = 0.5387`) and 15-seed arm
  `AUDNZD.sota_ens15_m15_up.v1` missed its extra disjoint `seeds 15..29` bar by 8 bps. Includes
  an explicit pre-registered sensitivity check on disjoint random seeds (`seeds 30..59`) over
  the same DEV folds.
- Strictly DEV-only (`decision_ts` and `+29s` delayed expiry strictly `< 2026-08-01T00:00:00Z`).
- Pin-verifies native 1s Deriv `frxAUDNZD` DEV ticks in a single `O_NOFOLLOW` buffer read
  (`size_bytes`, `sha256`, zero path-reopen TOCTOU) and all 7 pinned major FX peer tick streams
  (`EURUSD..NZDUSD`) via `certify_sota_stack05.load_pinned_dev_ticks`.
- Builds exact `core70` features directly via `deriv_sota_tick_stream.build_sota_feature_frame_from_ticks`
  and verifies `max_abs_diff == 0.0` float32 parity against live `extract_decision_feature_row`.
- Evaluates strictly decision-time candidate selection with runtime-aligned non-touching cooldown
  (`CAUSAL_COOLDOWN_GAP_S = HORIZON_S + 60 = 960s`, strictly preventing touching `[1,901]` /
  `[901,1801]` intervals) BEFORE checking settlement validity, emits canonical `scripts/certificate.py`
  `strict_certificate` fields, and uses exact per-group donor-run purging in `G4`.
- With `--freeze` or `--freeze-from-verified-dossier` (recomputing all gate predicates from raw
  per-path/per-shift arrays + verifying exact dossier SHA-256 & DEV pins), fits the final
  full-DEV model on `< 2026-08-01`, checks `platt_coef > 0` and `< 1e-11` pure-NumPy reload
  parity, and freezes into `books/AUDNZD.sota_ens30_m15_up.v1/` + `books/SOTA_INDEX.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from zoneinfo import ZoneInfo

from certificate import strict_certificate
from certify_sota_stack05 import (
    CUTOFF_UTC,
    DEFAULT_DEV_DATASET_DIR,
    DEFAULT_TICKS_ROOT,
    OperationalHoldError,
    load_pinned_dev_manifest,
    load_pinned_dev_ticks,
    nonoverlap_chrono,
    settle_with_intervals,
    sha256_bytes,
)
from deriv_sota_tick_stream import (
    MAJORS,
    build_sota_feature_frame_from_ticks,
    extract_decision_feature_row,
)
from sota_book_freeze import extract_nystroem_ens_arrays, freeze_sota_book
from sota_book_runtime import DEMO_CANARY_LIFECYCLE, SotaBookError

SCHEMA = "sota-audnzd-m15-5gate-dossier/v3"
BOOK_ID = "AUDNZD.sota_ens30_m15_up.v1"
PAIR = "AUDNZD"
SYMBOL = "frxAUDNZD"
HORIZON_MIN = 15
HORIZON_S = 900
CAUSAL_COOLDOWN_GAP_S = HORIZON_S + 60  # 960s: strictly non-touching on 1m bars even under +4s dispatch delay
TOL_S = 30
PURGE_S = HORIZON_S + 300  # 1200s purge buffer around test/val blocks
COV = 0.04
N_SEEDS = 30
N_COMPONENTS = 500
NYSTROM_SUBSAMPLE = 45_000
PRIMARY_CERT_PAYOUT = 1.80
STEP0_REF_PAYOUT = 1.818
PAYOUT_GRID: tuple[float, ...] = (1.780, 1.800, 1.818, 1.840)
MIN_PAYOUT_RATIO = 1.80
PAYOUT_EDGE_MARGIN = 0.005
PROGRAM_HURDLE_WR = 0.541
MIN_PATH_TRADES = 25
DELAYS_EXTRA_S: tuple[int, ...] = (0, 2, 4, 9, 29)
NULL_WEEK_SHIFTS: tuple[int, ...] = tuple(range(3, 49, 3))  # 16 shifts: 3..48
NY_TZ = ZoneInfo("America/New_York")

DEFAULT_AUDNZD_DEV_TICKS = Path(
    "/mnt/data/deriv-sota-lab/cache/mexico_vps_sync/true_ticks_dev/frxAUDNZD_dev_ticks.parquet"
)
PINNED_AUDNZD_DEV_TICKS_BYTES = 96_582_451
PINNED_AUDNZD_DEV_TICKS_SHA256 = "63bb42c2261e3cfaf1b26b21c86398117428087d4d6ce86f89767b3e3eeda44b"
DEFAULT_DOSSIER_REL = "results/json/deriv_5gate_AUDNZD_sota_ens30_m15_up_v1_result.json"

_WORK_SHARED: dict[str, Any] = {}


def _read_regular_nofollow_bytes(path: Path) -> tuple[bytes, int, str]:
    """Read regular non-symlink file once via O_NOFOLLOW and return (raw_bytes, byte_size, sha256_hex)."""
    if path.is_symlink():
        raise OperationalHoldError(f"symlink refused: {path}")
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OperationalHoldError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        h = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
            chunks.append(chunk)
        return b"".join(chunks), total, h.hexdigest()
    finally:
        os.close(fd)


def load_pinned_audnzd_dev_ticks(path: Path = DEFAULT_AUDNZD_DEV_TICKS) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    raw_bytes, size_b, sha = _read_regular_nofollow_bytes(path)
    if size_b != PINNED_AUDNZD_DEV_TICKS_BYTES or sha != PINNED_AUDNZD_DEV_TICKS_SHA256:
        raise OperationalHoldError(
            f"AUDNZD DEV ticks digest mismatch at {path}: bytes={size_b} sha256={sha}"
        )
    tbl = pq.read_table(pa.BufferReader(raw_bytes), columns=["ts", "px"])
    ts = tbl["ts"].to_numpy().astype(np.int64, copy=True)
    px = tbl["px"].to_numpy().astype(np.float64, copy=True)
    if len(ts) == 0:
        raise OperationalHoldError("empty AUDNZD DEV tick series")
    if int(ts.max()) >= int(CUTOFF_UTC):
        raise OperationalHoldError(f"AUDNZD ticks cross CUTOFF_UTC: {int(ts.max())} >= {CUTOFF_UTC}")
    if len(ts) >= 2 and not bool(np.all(ts[:-1] <= ts[1:])):
        order = np.argsort(ts, kind="stable")
        ts = ts[order]
        px = px[order]
    prov = {
        "path": str(path),
        "bytes": size_b,
        "sha256": sha,
        "rows": int(len(ts)),
        "min_ts": int(ts[0]),
        "max_ts": int(ts[-1]),
        "min_utc": dt.datetime.fromtimestamp(int(ts[0]), tz=dt.timezone.utc).isoformat(),
        "max_utc": dt.datetime.fromtimestamp(int(ts[-1]), tz=dt.timezone.utc).isoformat(),
        "strictly_below_cutoff_utc": bool(int(ts[-1]) < int(CUTOFF_UTC)),
    }
    return ts, px, prov


def load_dev_ticks_bundle(
    audnzd_ticks_path: Path = DEFAULT_AUDNZD_DEV_TICKS,
    dev_dataset_dir: Path = DEFAULT_DEV_DATASET_DIR,
    ticks_root: Path = DEFAULT_TICKS_ROOT,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    ts_an, px_an, an_prov = load_pinned_audnzd_dev_ticks(audnzd_ticks_path)
    dev_manifest = load_pinned_dev_manifest(dev_dataset_dir)
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]] = {PAIR: (ts_an, px_an)}
    major_files_counts: dict[str, int] = {}
    for p in MAJORS:
        ts_p, px_p, fnames = load_pinned_dev_ticks(
            p,
            dev_dir=dev_dataset_dir,
            ticks_root=ticks_root,
            manifest=dev_manifest,
            first_day="2025-09-25",
            last_day="2026-07-31",
        )
        if len(ts_p) == 0 or int(ts_p[-1]) >= int(CUTOFF_UTC):
            raise OperationalHoldError(f"invalid DEV peer ticks for {p}")
        ticks_by_pair[p] = (ts_p, px_p)
        major_files_counts[p] = len(fnames)
    return ticks_by_pair, {
        "audnzd_true_1s_ticks": an_prov,
        "major_peer_daily_files": major_files_counts,
        "cutoff_utc": int(CUTOFF_UTC),
    }


def session_and_tradeable_mask_15m(ts: np.ndarray) -> np.ndarray:
    """Exact production Deriv 15m NY DST session mask (08:00 <= NY < 16:35, UTC < 21:00)."""
    dt_utc = pd.to_datetime(ts, unit="s", utc=True)
    dt_ny = dt_utc.tz_convert(NY_TZ)
    wd = dt_ny.dayofweek.to_numpy()
    ny_mod = dt_ny.hour.to_numpy() * 60 + dt_ny.minute.to_numpy()
    in_ny = (wd < 5) & (ny_mod >= 480) & (ny_mod < 1020)
    sub5h_ok = dt_utc.hour.to_numpy() < 21
    rollover_cut = 16 * 60 + 50 - HORIZON_MIN  # 16:35 NY (995)
    rollover_ok = ~((ny_mod >= rollover_cut) & (ny_mod < 18 * 60))
    return in_ny & sub5h_ok & rollover_ok


def verify_live_feature_parity(
    frame: pd.DataFrame,
    fcols: list[str],
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    elig_indices: np.ndarray,
    *,
    n_samples: int = 50,
) -> dict[str, Any]:
    """Verify bit-exact float32 parity between batch training frame and live extract_decision_feature_row."""
    ts_all = frame["decision_ts"].to_numpy(dtype=np.int64)
    eligible_post_warmup = elig_indices[elig_indices >= 2000]
    if len(eligible_post_warmup) < n_samples:
        raise OperationalHoldError("insufficient post-warmup eligible rows for live feature parity check")
    pick_pos = np.linspace(0, len(eligible_post_warmup) - 1, n_samples, dtype=np.int64)
    sample_idx = eligible_post_warmup[pick_pos]
    max_diff = 0.0
    nan_exact = True
    checked = 0
    ring_s = 345_600
    for idx in sample_idx:
        dec_t = int(ts_all[idx])
        lo_t = dec_t - ring_s
        windowed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p, (tp, pp) in ticks_by_pair.items():
            a = int(np.searchsorted(tp, lo_t, side="left"))
            b = int(np.searchsorted(tp, dec_t + 60, side="left"))
            windowed[p] = (tp[a:b], pp[a:b])
        live_row = extract_decision_feature_row(
            PAIR,
            windowed,
            dec_t,
            fcols,
            max_tick_staleness_s=120.0,
            source="parity_selfcheck",
        )
        a_vec = frame.iloc[int(idx)][fcols].to_numpy(dtype=np.float32)
        b_vec = live_row.row[fcols].to_numpy(dtype=np.float32)
        if not bool(np.array_equal(np.isnan(a_vec), np.isnan(b_vec))):
            nan_exact = False
        fin = np.isfinite(a_vec) & np.isfinite(b_vec)
        if fin.any():
            d = float(np.max(np.abs(a_vec[fin] - b_vec[fin])))
            if d > max_diff:
                max_diff = d
        checked += 1
    if not nan_exact or max_diff != 0.0:
        raise OperationalHoldError(f"live feature parity failed: nan_exact={nan_exact}, max_diff={max_diff}")
    return {
        "rows_checked": checked,
        "features_checked": len(fcols),
        "nan_mask_identical": nan_exact,
        "max_abs_diff_float32": max_diff,
        "passed": True,
    }


def compute_freshness_arrays(
    ts_all: np.ndarray,
    tick_ts: np.ndarray,
    tick_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (quote_age_s, mid_change_age_s) strictly before each decision_ts."""
    pos = np.searchsorted(tick_ts, ts_all, side="left") - 1
    q_age = np.full(len(ts_all), np.inf, dtype=np.float64)
    ok = pos >= 0
    q_age[ok] = (ts_all[ok] - tick_ts[pos[ok]]).astype(np.float64)

    chg = np.empty(len(tick_px), dtype=bool)
    chg[0] = True
    chg[1:] = tick_px[1:] != tick_px[:-1]
    chg_ts = tick_ts[chg]
    pos_c = np.searchsorted(chg_ts, ts_all, side="left") - 1
    m_age = np.full(len(ts_all), np.inf, dtype=np.float64)
    ok_c = pos_c >= 0
    m_age[ok_c] = (ts_all[ok_c] - chg_ts[pos_c[ok_c]]).astype(np.float64)
    return q_age, m_age


def hr_rv_placebo_excess(
    chosen_idx: np.ndarray,
    test_idx: np.ndarray,
    ts_all: np.ndarray,
    rv60_all: np.ndarray,
    ret_arr: np.ndarray,
    val_arr: np.ndarray,
) -> float | None:
    """Stratified NY-hour x rv_60m-tertile placebo excess (UP ties-lose WR minus matched base rate)."""
    ch = chosen_idx[val_arr[chosen_idx] & np.isfinite(ret_arr[chosen_idx])]
    te = test_idx[val_arr[test_idx] & np.isfinite(ret_arr[test_idx])]
    if len(ch) < 10 or len(te) < 50:
        return None
    te_hr = pd.to_datetime(ts_all[te], unit="s", utc=True).tz_convert(NY_TZ).hour.to_numpy()
    ch_hr = pd.to_datetime(ts_all[ch], unit="s", utc=True).tz_convert(NY_TZ).hour.to_numpy()
    rv_te = rv60_all[te]
    rv_fin = rv_te[np.isfinite(rv_te)]
    if len(rv_fin) < 10:
        return None
    q1, q2 = float(np.quantile(rv_fin, 1.0 / 3.0)), float(np.quantile(rv_fin, 2.0 / 3.0))

    def _bin(v: np.ndarray) -> np.ndarray:
        out = np.zeros(len(v), dtype=np.int64)
        out[v > q1] = 1
        out[v > q2] = 2
        return out

    te_b = _bin(rv_te)
    ch_b = _bin(rv60_all[ch])
    te_w = (ret_arr[te] > 0.0).astype(np.float64)
    ch_w = (ret_arr[ch] > 0.0).astype(np.float64)
    overall_base = float(te_w.mean())

    cell_base: dict[tuple[int, int], float] = {}
    for hr in set(int(h) for h in te_hr.tolist()):
        for vb in (0, 1, 2):
            m = (te_hr == hr) & (te_b == vb)
            if int(m.sum()) >= 5:
                cell_base[(hr, vb)] = float(te_w[m].mean())
    exp_w = np.array([cell_base.get((int(h), int(vb)), overall_base) for h, vb in zip(ch_hr, ch_b)], dtype=np.float64)
    return float(ch_w.mean() - exp_w.mean())


def fit_ens_core70(
    X_fit_all: np.ndarray,
    mv_in_fit: np.ndarray,
    y_fit_mv: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None = None,
    *,
    n_seeds: int = N_SEEDS,
    seed_offset: int = 0,
    keep_estimators: bool = False,
) -> dict[str, Any]:
    """Exact production `core70_nys_ens30` fit matching `build_certified_sota_books.py:532-586`."""
    med = np.nanmedian(np.where(np.isfinite(X_fit_all), X_fit_all, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float64)
    Zf_all = np.where(np.isfinite(X_fit_all), X_fit_all, med).astype(np.float64)
    mu = Zf_all.mean(axis=0).astype(np.float64)
    sd = (Zf_all.std(axis=0) + 1e-12).astype(np.float64)
    Zf_all = np.clip((Zf_all - mu) / sd, -5.0, 5.0)
    Zv = np.clip((np.where(np.isfinite(X_val), X_val, med).astype(np.float64) - mu) / sd, -5.0, 5.0)
    Zt = (
        np.clip((np.where(np.isfinite(X_test), X_test, med).astype(np.float64) - mu) / sd, -5.0, 5.0)
        if X_test is not None
        else None
    )

    gamma = 1.0 / max(1, Zf_all.shape[1])
    ny_list: list[Any] = []
    sgd_list: list[Any] = []
    pval_acc = np.zeros(len(Zv), dtype=np.float64)
    pt_acc = np.zeros(len(Zt), dtype=np.float64) if Zt is not None else None
    for sd_i in range(int(n_seeds)):
        sd_val = int(seed_offset) + sd_i
        rng = np.random.default_rng(1000 + sd_val * 37)
        sub = (
            rng.choice(len(Zf_all), size=min(len(Zf_all), NYSTROM_SUBSAMPLE), replace=False)
            if len(Zf_all) > NYSTROM_SUBSAMPLE
            else np.arange(len(Zf_all))
        )
        ny_s = Nystroem(kernel="rbf", gamma=gamma, n_components=N_COMPONENTS, random_state=sd_val)
        ny_s.fit(Zf_all[sub])
        Fk_all = ny_s.transform(Zf_all)
        sgd_s = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=30, tol=1e-4, random_state=sd_val)
        sgd_s.fit(Fk_all[mv_in_fit], y_fit_mv)
        if keep_estimators:
            ny_list.append(ny_s)
            sgd_list.append(sgd_s)
        pval_acc += sgd_s.predict_proba(ny_s.transform(Zv))[:, 1]
        if Zt is not None and pt_acc is not None:
            pt_acc += sgd_s.predict_proba(ny_s.transform(Zt))[:, 1]

    pval = pval_acc / float(n_seeds)
    ptest = (pt_acc / float(n_seeds)) if pt_acc is not None else None
    conf_thr = float(np.quantile(np.abs(pval - 0.5), 1.0 - COV))
    out: dict[str, Any] = {
        "pval": pval,
        "ptest": ptest,
        "conf_thr": conf_thr,
    }
    if keep_estimators:
        out.update({"med": med, "mu": mu, "sd": sd, "ny_list": ny_list, "sgd_list": sgd_list})
    return out


def _quarter_kelly_path_metrics(wins_bin: np.ndarray, payout_ratio: float, path_years: float) -> dict[str, float]:
    n = int(len(wins_bin))
    if n == 0 or path_years <= 0.0:
        return {"qk_frac": 0.0, "ann_log_growth": 0.0, "max_dd": 0.0, "ann_net_usd_per_1000": 0.0}
    wr = float(wins_bin.mean())
    b = float(payout_ratio) - 1.0
    f_full = max(0.0, (wr * payout_ratio - 1.0) / b) if b > 0.0 else 0.0
    f_qk = min(0.05, 0.25 * f_full)
    if f_qk <= 0.0:
        return {"qk_frac": 0.0, "ann_log_growth": 0.0, "max_dd": 0.0, "ann_net_usd_per_1000": 0.0}
    steps = np.where(wins_bin > 0, 1.0 + f_qk * b, 1.0 - f_qk)
    eq = np.cumprod(steps)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd_max = float(np.max(1.0 - eq / peak)) if len(eq) else 0.0
    ann_lg = float(np.sum(np.log(steps)) / path_years)
    return {
        "qk_frac": round(f_qk, 6),
        "ann_log_growth": round(ann_lg, 6),
        "max_dd": round(dd_max, 6),
        "ann_net_usd_per_1000": round(1000.0 * (math.exp(min(ann_lg, 20.0)) - 1.0), 2),
    }


def _donor_runs_single_block(dt_arr: np.ndarray, de_arr: np.ndarray) -> list[tuple[int, int]]:
    """Split ONE contiguous receiver block's donor times strictly at the exact circular index wrap (dt[i] < dt[i-1])."""
    if len(dt_arr) == 0:
        return []
    wraps = np.flatnonzero(np.diff(dt_arr) < 0)
    splits = [0] + (wraps + 1).tolist() + [len(dt_arr)]
    return [
        (int(np.min(dt_arr[a:b])), int(np.max(de_arr[a:b])))
        for a, b in zip(splits[:-1], splits[1:])
        if b > a
    ]


def _donor_runs_by_group(
    idx_subset: np.ndarray,
    groups: list[np.ndarray],
    d_t: np.ndarray,
    d_ext: np.ndarray,
) -> list[tuple[int, int]]:
    """Compute donor intervals independently per contiguous CPCV group so non-adjacent blocks are NEVER merged."""
    if len(idx_subset) == 0:
        return []
    sub_set = np.unique(idx_subset)
    spans: list[tuple[int, int]] = []
    for g in groups:
        in_g = g[np.isin(g, sub_set, assume_unique=True)]
        if len(in_g):
            spans.extend(_donor_runs_single_block(d_t[in_g], d_ext[in_g]))
    return spans


def _worker_cpcv_path(arg: tuple[int, int, int]) -> dict[str, Any]:
    ga, gb, seed_offset = arg
    ts_all = _WORK_SHARED["ts"]
    X_all = _WORK_SHARED["X"]
    rv60_all = _WORK_SHARED["rv60"]
    settle_by_delay = _WORK_SHARED["settle_by_delay"]
    groups = _WORK_SHARED["groups"]
    g_bounds = _WORK_SHARED["g_bounds"]
    span_years_total = _WORK_SHARED["span_years_total"]
    ret0, val0, ext0 = settle_by_delay[0]

    te_raw = np.concatenate([groups[ga], groups[gb]])
    tr_parts = []
    for gi in range(6):
        if gi in (ga, gb):
            continue
        g = groups[gi]
        t_g, e_g = ts_all[g], ext0[g]
        keep = np.ones(len(g), dtype=bool)
        for tg in (ga, gb):
            lo, hi = g_bounds[tg]
            keep &= ~((t_g >= lo - PURGE_S) & (t_g <= hi + PURGE_S))
            keep &= ~((e_g >= lo) & (e_g <= hi + PURGE_S))
        tr_parts.append(g[keep])
    tr_pool = np.concatenate(tr_parts)
    n_va = max(500, int(round(len(tr_pool) * 0.15)))
    va_idx = tr_pool[-n_va:]
    va_lo = int(ts_all[va_idx[0]])
    fit_mask = (
        (ts_all[tr_pool] < va_lo - PURGE_S)
        & val0[tr_pool]
        & np.isfinite(ret0[tr_pool])
        & (ext0[tr_pool] > 0)
        & (ext0[tr_pool] < va_lo)
    )
    fit_all_idx = tr_pool[fit_mask]
    mv_in_fit = ret0[fit_all_idx] != 0.0
    fit_res = fit_ens_core70(
        X_all[fit_all_idx],
        mv_in_fit,
        (ret0[fit_all_idx[mv_in_fit]] > 0.0).astype(np.int64),
        X_all[va_idx],
        X_all[te_raw],
        n_seeds=N_SEEDS,
        seed_offset=seed_offset,
        keep_estimators=False,
    )
    pt = fit_res["ptest"]
    thr = float(fit_res["conf_thr"])
    cand = te_raw[(pt > 0.5) & ((pt - 0.5) >= thr)]
    ch_sched = (
        cand[nonoverlap_chrono(ts_all[cand], np.ones(len(cand), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)]
        if len(cand)
        else np.empty(0, dtype=np.int64)
    )
    if len(ch_sched) >= 2 and not bool(np.all(np.diff(ts_all[ch_sched]) >= CAUSAL_COOLDOWN_GAP_S)):
        raise OperationalHoldError("causal cooldown invariant violated in CPCV path")
    settled_mask = val0[ch_sched] & np.isfinite(ret0[ch_sched])
    ch = ch_sched[settled_mask]
    n_unsettled = int(len(ch_sched) - len(ch))
    wins_bin = (ret0[ch] > 0.0).astype(np.int64)
    wr = float(wins_bin.mean()) if len(ch) else 0.0
    wr_cons = float(wins_bin.sum() / max(1, len(ch_sched)))
    path_years = span_years_total * (2.0 / 6.0)
    g2_ex = hr_rv_placebo_excess(ch, te_raw, ts_all, rv60_all, ret0, val0)

    d_wrs_path: dict[str, float] = {}
    for d_s in DELAYS_EXTRA_S:
        rd, vd, _ = settle_by_delay[d_s]
        cd = ch[vd[ch] & np.isfinite(rd[ch])]
        w_d = float((rd[cd] > 0.0).mean()) if len(cd) else float("nan")
        d_wrs_path[str(d_s)] = round(w_d, 6)

    te_val = te_raw[val0[te_raw] & np.isfinite(ret0[te_raw])]
    te_mv = te_val[ret0[te_val] != 0.0]
    return {
        "test_groups": [int(ga), int(gb)],
        "supported": bool(len(ch) >= MIN_PATH_TRADES),
        "n_scheduled": int(len(ch_sched)),
        "n": int(len(ch)),
        "n_unsettled": n_unsettled,
        "wr": round(wr, 6),
        "wr_unsettled_as_loss": round(wr_cons, 6),
        "ev_at_178": round(wr * 1.78 - 1.0, 6),
        "ev_at_180": round(wr * PRIMARY_CERT_PAYOUT - 1.0, 6),
        "ev_at_1818": round(wr * STEP0_REF_PAYOUT - 1.0, 6),
        "g2_excess_hour_vol": round(g2_ex, 6) if g2_ex is not None else None,
        "delay_wr": d_wrs_path,
        "thr": round(thr, 8),
        "path_years": round(path_years, 8),
        "path_moved_up_rate": round(float((ret0[te_mv] > 0.0).mean()), 6) if len(te_mv) else None,
        "qk_at_180": _quarter_kelly_path_metrics(wins_bin, PRIMARY_CERT_PAYOUT, path_years),
        "qk_at_1818": _quarter_kelly_path_metrics(wins_bin, STEP0_REF_PAYOUT, path_years),
        "chosen_indices": ch.tolist(),
        "trade_ts": [int(x) for x in ts_all[ch].tolist()],
        "trade_wins": [int(x) for x in wins_bin.tolist()],
    }


def _worker_aux_fold(arg: tuple[str, int]) -> dict[str, Any]:
    kind, val = arg
    ts_all = _WORK_SHARED["ts"]
    X_all = _WORK_SHARED["X"]
    rv60_all = _WORK_SHARED["rv60"]
    settle_by_delay = _WORK_SHARED["settle_by_delay"]
    groups = _WORK_SHARED["groups"]
    elig = _WORK_SHARED["elig"]
    ret0, val0, ext0 = settle_by_delay[0]
    r4, v4, _ = settle_by_delay[4]
    r29, v29, _ = settle_by_delay[29]

    if kind == "fwd":
        k_end = val
        te_f = groups[k_end + 1]
        lo_te = int(ts_all[te_f[0]])
        tr_f_raw = np.concatenate(groups[: k_end + 1])
        tr_f = tr_f_raw[(ts_all[tr_f_raw] < lo_te - PURGE_S) & (ext0[tr_f_raw] > 0) & (ext0[tr_f_raw] < lo_te)]
        n_va_f = max(400, int(round(len(tr_f) * 0.15)))
        va_f = tr_f[-n_va_f:]
        va_lo_f = int(ts_all[va_f[0]])
        fit_f = tr_f[(ts_all[tr_f] < va_lo_f - PURGE_S) & val0[tr_f] & np.isfinite(ret0[tr_f]) & (ext0[tr_f] < va_lo_f)]
        mv_f = ret0[fit_f] != 0.0
        res_f = fit_ens_core70(
            X_all[fit_f], mv_f, (ret0[fit_f[mv_f]] > 0.0).astype(np.int64), X_all[va_f], X_all[te_f], n_seeds=N_SEEDS
        )
        pt_f = res_f["ptest"]
        cand_f = te_f[(pt_f > 0.5) & ((pt_f - 0.5) >= float(res_f["conf_thr"]))]
        ch_f_s = cand_f[nonoverlap_chrono(ts_all[cand_f], np.ones(len(cand_f), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)] if len(cand_f) else np.empty(0, dtype=np.int64)
        ch_f = ch_f_s[val0[ch_f_s] & np.isfinite(ret0[ch_f_s])]
        wr_f = float((ret0[ch_f] > 0.0).mean()) if len(ch_f) else 0.0
        return {
            "kind": "fwd",
            "train_groups": list(range(k_end + 1)),
            "test_group": k_end + 1,
            "n": int(len(ch_f)),
            "wr": round(wr_f, 6),
            "ev_at_180": round(wr_f * PRIMARY_CERT_PAYOUT - 1.0, 6),
            "ev_at_1818": round(wr_f * STEP0_REF_PAYOUT - 1.0, 6),
            "clear_0541": bool(len(ch_f) >= MIN_PATH_TRADES and wr_f >= PROGRAM_HURDLE_WR),
        }

    # Frozen 2025 -> 2026 OOS
    oos_ts = int(dt.datetime(2026, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    tr25 = elig[(ts_all[elig] < oos_ts - PURGE_S) & (ext0[elig] > 0) & (ext0[elig] < oos_ts)]
    te26 = elig[ts_all[elig] >= oos_ts]
    n_va25 = max(400, int(round(len(tr25) * 0.15)))
    va25 = tr25[-n_va25:]
    va_lo25 = int(ts_all[va25[0]])
    fit25 = tr25[(ts_all[tr25] < va_lo25 - PURGE_S) & val0[tr25] & np.isfinite(ret0[tr25]) & (ext0[tr25] < va_lo25)]
    mv25 = ret0[fit25] != 0.0
    res25 = fit_ens_core70(
        X_all[fit25], mv25, (ret0[fit25[mv25]] > 0.0).astype(np.int64), X_all[va25], X_all[te26], n_seeds=N_SEEDS
    )
    pt26 = res25["ptest"]
    c26 = te26[(pt26 > 0.5) & ((pt26 - 0.5) >= float(res25["conf_thr"]))]
    ch26_s = c26[nonoverlap_chrono(ts_all[c26], np.ones(len(c26), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)] if len(c26) else np.empty(0, dtype=np.int64)
    ch26 = ch26_s[val0[ch26_s] & np.isfinite(ret0[ch26_s])]
    wr26_d0 = float((ret0[ch26] > 0.0).mean()) if len(ch26) else 0.0
    wr26_d4 = float((r4[ch26[v4[ch26] & np.isfinite(r4[ch26])]] > 0.0).mean()) if len(ch26) else 0.0
    wr26_d29 = float((r29[ch26[v29[ch26] & np.isfinite(r29[ch26])]] > 0.0).mean()) if len(ch26) else 0.0
    g2_26 = hr_rv_placebo_excess(ch26, te26, ts_all, rv60_all, ret0, val0)
    return {
        "kind": "frozen26",
        "n_scheduled": int(len(ch26_s)),
        "n": int(len(ch26)),
        "wr_d0": round(wr26_d0, 6),
        "wr_d4": round(wr26_d4, 6),
        "wr_d29": round(wr26_d29, 6),
        "ev": round(wr26_d0 * PRIMARY_CERT_PAYOUT - 1.0, 6),
        "ev_at_178": round(wr26_d0 * 1.78 - 1.0, 6),
        "ev_at_1818": round(wr26_d0 * STEP0_REF_PAYOUT - 1.0, 6),
        "g2_excess_hour_vol": round(g2_26, 6) if g2_26 is not None else None,
    }


def _worker_g4_cell(arg: tuple[int, int, int]) -> tuple[int, float | None, float | None, int]:
    """Run one (week_shift, ga, gb) per-group donor-purged null CPCV path for zero-straggler 12-worker load balance."""
    wshift, ga, gb = arg
    ts_all = _WORK_SHARED["ts"]
    X_all = _WORK_SHARED["X"]
    rv60_all = _WORK_SHARED["rv60"]
    ret0, val0, ext0 = _WORK_SHARED["settle_by_delay"][0]
    elig = _WORK_SHARED["elig"]
    groups = _WORK_SHARED["groups"]
    g_bounds = _WORK_SHARED["g_bounds"]

    span_weeks = max(12.0, (ts_all[elig[-1]] - ts_all[elig[0]]) / (7.0 * 86_400))
    rows_per_week = max(1, int(round(len(elig) / span_weeks)))
    k = (int(wshift) * rows_per_week) % len(elig)
    donor_elig = np.roll(elig, k)

    l_ret = np.full(len(ts_all), np.nan, dtype=np.float64)
    l_val = np.zeros(len(ts_all), dtype=bool)
    d_ext = np.zeros(len(ts_all), dtype=np.int64)
    d_t = np.zeros(len(ts_all), dtype=np.int64)
    l_ret[elig] = ret0[donor_elig]
    l_val[elig] = val0[donor_elig]
    d_ext[elig] = ext0[donor_elig]
    d_t[elig] = ts_all[donor_elig]

    te_raw = np.concatenate([groups[ga], groups[gb]])
    # Exact per-group donor spans (split strictly on circular wrap dt[i] < dt[i-1]) — NEVER merge non-adjacent groups!
    te_dspans = (
        _donor_runs_single_block(d_t[groups[ga]], d_ext[groups[ga]])
        + _donor_runs_single_block(d_t[groups[gb]], d_ext[groups[gb]])
    )
    tr_parts = []
    for gi in range(6):
        if gi in (ga, gb):
            continue
        g = groups[gi]
        t_g, e_g, dt_g, de_g = ts_all[g], ext0[g], d_t[g], d_ext[g]
        keep = np.ones(len(g), dtype=bool)
        for tg in (ga, gb):
            lo, hi = g_bounds[tg]
            keep &= ~((t_g >= lo - PURGE_S) & (t_g <= hi + PURGE_S))
            keep &= ~((e_g >= lo) & (e_g <= hi + PURGE_S))
        for dlo, dhi in te_dspans:
            keep &= ~((dt_g >= dlo - PURGE_S) & (dt_g <= dhi + PURGE_S))
            keep &= ~((de_g >= dlo) & (de_g <= dhi + PURGE_S))
        tr_parts.append(g[keep])
    tr_pool = np.concatenate(tr_parts)
    if len(tr_pool) < 1500:
        return wshift, None, None, 0
    n_va = max(500, int(round(len(tr_pool) * 0.15)))
    va_idx = tr_pool[-n_va:]
    va_lo = int(ts_all[va_idx[0]])
    fit_mask = (
        (ts_all[tr_pool] < va_lo - PURGE_S)
        & l_val[tr_pool]
        & np.isfinite(l_ret[tr_pool])
        & (ext0[tr_pool] > 0)
        & (ext0[tr_pool] < va_lo)
    )
    for dlo, dhi in _donor_runs_by_group(va_idx, groups, d_t, d_ext):
        fit_mask &= ~((d_t[tr_pool] >= dlo - PURGE_S) & (d_t[tr_pool] <= dhi + PURGE_S))
        fit_mask &= ~((d_ext[tr_pool] >= dlo) & (d_ext[tr_pool] <= dhi + PURGE_S))
    fit_all_idx = tr_pool[fit_mask]
    n_fit_all = int(len(fit_all_idx))
    mv_in_fit = l_ret[fit_all_idx] != 0.0
    if int(mv_in_fit.sum()) < 500:
        return wshift, None, None, n_fit_all
    fit_res = fit_ens_core70(
        X_all[fit_all_idx],
        mv_in_fit,
        (l_ret[fit_all_idx[mv_in_fit]] > 0.0).astype(np.int64),
        X_all[va_idx],
        X_all[te_raw],
        n_seeds=N_SEEDS,
        seed_offset=0,
        keep_estimators=False,
    )
    pt = fit_res["ptest"]
    thr = float(fit_res["conf_thr"])
    cand = te_raw[(pt > 0.5) & ((pt - 0.5) >= thr)]
    ch_all = (
        cand[nonoverlap_chrono(ts_all[cand], np.ones(len(cand), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)]
        if len(cand)
        else np.empty(0, dtype=np.int64)
    )
    ch = ch_all[l_val[ch_all] & np.isfinite(l_ret[ch_all])]
    if len(ch) < MIN_PATH_TRADES:
        return wshift, None, None, n_fit_all
    wr = float((l_ret[ch] > 0.0).mean())
    g2 = hr_rv_placebo_excess(ch, te_raw, ts_all, rv60_all, l_ret, l_val)
    return wshift, wr, g2, n_fit_all


def _build_preregistration() -> tuple[dict[str, Any], str]:
    preregistration = {
        "schema": SCHEMA,
        "book_id": BOOK_ID,
        "prior_failed_arms": [
            "results/json/deriv_5gate_AUDNZD_sota_ens5_m15_up_v1_result.json",
            "results/json/deriv_5gate_AUDNZD_sota_ens15_m15_up_v1_result.json",
        ],
        "pair": PAIR,
        "symbol": SYMBOL,
        "horizon_min": HORIZON_MIN,
        "causal_cooldown_gap_s": CAUSAL_COOLDOWN_GAP_S,
        "side": "UP",
        "contract_family": "risefall",
        "model_variant": "core70_nys_ens30",
        "n_seeds": N_SEEDS,
        "n_components": N_COMPONENTS,
        "weight_absret": False,
        "cov": COV,
        "cutoff_utc": int(CUTOFF_UTC),
        "min_payout_ratio": MIN_PAYOUT_RATIO,
        "primary_cert_payout": PRIMARY_CERT_PAYOUT,
        "kill_conditions": {
            "G1_cpcv": "strict_certificate(dossier, 'UP', '0.04')['status'] == 'certified' AND paths_counted >= 12 AND paths_clear_0541 >= 12 AND >=80% clear AND p10_wr >= 0.541 AND moved_up_rate in [0.47, 0.53] AND all path moved_up_rate in [0.45, 0.55] AND tie_rate <= 0.03 AND frozen_2025_to_2026_ev_at_180 > 0",
            "seed_stability_disjoint_30_59": "Disjoint 30-seed sensitivity on same DEV folds (seeds 30..59): paths_clear_0541 >= 12 AND paths_clear_180 >= 12 AND p10_wr >= 1/1.80 (0.5556) AND d4_p10_wr >= 0.541",
            "G2_placebo": "paths_positive >= 12 AND mean_excess_hour_vol >= 0.02",
            "G3_entry_delay": "d4_paths_clear >= 12 AND d4_p10_wr >= 0.541 AND fresh_quote_le2s_wr >= 0.541 AND fresh_midchg_le2s_wr >= 0.541",
            "G4_sign_null": "per-group circular-wrap donor-purged shifts: readable >= 12 AND null_passes <= 1 AND null_ge_real == 0",
            "G5_payout": "At R=1.800: paths_ev_positive >= 12 AND p10_ev > 0.0 (fixed-ratio DEV sensitivity; live NY quote >= 1.81 verified separately on vultr)",
            "final_fit": "platt_coef > 0 AND pure_numpy_reload_max_abs_diff < 1e-11",
        },
    }
    prereg_sha = sha256_bytes(json.dumps(preregistration, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return preregistration, prereg_sha


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SotaBookError(f"non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    raise SotaBookError(f"unsupported JSON value type at {path}: {type(obj).__name__}")


def run_certification(
    *,
    repo_root: Path = REPO_ROOT,
    audnzd_ticks_path: Path = DEFAULT_AUDNZD_DEV_TICKS,
    dev_dataset_dir: Path = DEFAULT_DEV_DATASET_DIR,
    ticks_root: Path = DEFAULT_TICKS_ROOT,
    dossier_out_path: Path | None = None,
    do_freeze: bool = False,
    allow_overwrite: bool = False,
    workers: int = 12,
) -> dict[str, Any]:
    t0 = time.monotonic()
    preregistration, prereg_sha = _build_preregistration()

    print(f"[certify_audnzd_ens30] Loading pinned DEV ticks (< {CUTOFF_UTC})...", flush=True)
    ticks_by_pair, prov = load_dev_ticks_bundle(
        audnzd_ticks_path=audnzd_ticks_path,
        dev_dataset_dir=dev_dataset_dir,
        ticks_root=ticks_root,
    )
    ts_an, px_an = ticks_by_pair[PAIR]

    print("[certify_audnzd_ens30] Building exact core70 features via deriv_sota_tick_stream...", flush=True)
    frame = build_sota_feature_frame_from_ticks(PAIR, ticks_by_pair)
    frame = frame.loc[frame["decision_ts"] < int(CUTOFF_UTC)].sort_values("decision_ts").reset_index(drop=True)
    fcols = [c for c in frame.columns if c not in ("bar_start_ts", "decision_ts")]
    if len(fcols) != 70:
        raise OperationalHoldError(f"expected exactly 70 core70 features for AUDNZD, got {len(fcols)}")

    ts_all = frame["decision_ts"].to_numpy(dtype=np.int64)
    rv60_all = frame["rv_60m"].to_numpy(dtype=np.float64)
    X_all = frame[fcols].to_numpy(dtype=np.float64)
    row_ok = np.mean(~np.isfinite(X_all), axis=1) < 0.50
    smask = session_and_tradeable_mask_15m(ts_all)
    cutoff_ok = (ts_all + 1 + 29 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)
    elig = np.flatnonzero(row_ok & smask & cutoff_ok).astype(np.int64)

    print("[certify_audnzd_ens30] Verifying float32 0.0 live feature parity...", flush=True)
    parity_info = verify_live_feature_parity(frame, fcols, ticks_by_pair, elig, n_samples=50)

    print("[certify_audnzd_ens30] Computing exact next-tick settlement (+0s/+2s/+4s/+9s/+29s) & freshness...", flush=True)
    settle_by_delay: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for d_s in DELAYS_EXTRA_S:
        r_d, v_d, _, e_d = settle_with_intervals(ts_all + d_s, ts_an, px_an, horizon_s=HORIZON_S, tol_s=TOL_S)
        v_d &= (ts_all + d_s + 1 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)
        settle_by_delay[d_s] = (r_d, v_d, e_d)
    ret0, val0, ext0 = settle_by_delay[0]
    q_age, m_age = compute_freshness_arrays(ts_all, ts_an, px_an)

    elig_val0 = elig[val0[elig] & np.isfinite(ret0[elig])]
    ties_n = int((ret0[elig_val0] == 0.0).sum())
    moved_n = int((ret0[elig_val0] != 0.0).sum())
    tie_rate = float(ties_n / max(1, len(elig_val0)))
    moved_up_rate = float((ret0[elig_val0] > 0.0).sum() / max(1, moved_n))
    in_strict_band = bool(0.47 <= moved_up_rate <= 0.53 and 0.0 < tie_rate <= 0.03)

    groups = np.array_split(elig, 6)
    g_bounds = [(int(ts_all[g[0]]), int(ts_all[g[-1]])) for g in groups]
    span_years_total = float((ts_all[elig[-1]] - ts_all[elig[0]]) / (365.25 * 86_400))

    _WORK_SHARED.clear()
    _WORK_SHARED.update({
        "ts": ts_all,
        "X": X_all,
        "rv60": rv60_all,
        "settle_by_delay": settle_by_delay,
        "elig": elig,
        "groups": groups,
        "g_bounds": g_bounds,
        "span_years_total": span_years_total,
    })

    pairs_15 = list(itertools.combinations(range(6), 2))
    ctx = mp.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        print(f"[certify_audnzd_ens30] Running 15 real CPCV paths + 15 disjoint-seed (30..59) stability paths + forward/frozen ({workers} workers)...", flush=True)
        real_futs = [ex.submit(_worker_cpcv_path, (ga, gb, 0)) for ga, gb in pairs_15]
        stab_futs = [ex.submit(_worker_cpcv_path, (ga, gb, 30)) for ga, gb in pairs_15]
        aux_tasks = [("fwd", k) for k in range(1, 5)] + [("frozen26", 0)]
        aux_futs = [ex.submit(_worker_aux_fold, t) for t in aux_tasks]

        real_res = [f.result() for f in real_futs]
        stab_res = [f.result() for f in stab_futs]
        aux_res = [f.result() for f in aux_futs]

        # Summarize real & stability immediately so logs show real metrics before G4!
        wrs_real_now = [float(p["wr"]) for p in real_res if p["supported"]]
        wrs_stab_now = [float(p["wr"]) for p in stab_res if p["supported"]]
        d4_stab_now = [float(p["delay_wr"]["4"]) for p in stab_res if p["supported"] and math.isfinite(float(p["delay_wr"]["4"]))]
        print(
            f"[certify_audnzd_ens30] Real (0..29): p10={np.percentile(wrs_real_now, 10):.4f}, mean={np.mean(wrs_real_now):.4f}, "
            f"clr180={sum(w >= 1.0/1.80 for w in wrs_real_now)}/15 | "
            f"Disjoint (30..59): p10={np.percentile(wrs_stab_now, 10):.4f}, mean={np.mean(wrs_stab_now):.4f}, "
            f"d4_p10={np.percentile(d4_stab_now, 10):.4f}, clr180={sum(w >= 1.0/1.80 for w in wrs_stab_now)}/15",
            flush=True,
        )

        print(f"[certify_audnzd_ens30] Running G4 16x15=240 donor-purged null cells ({workers} workers)...", flush=True)
        g4_tasks = [(w, ga, gb) for w in NULL_WEEK_SHIFTS for (ga, gb) in pairs_15]
        g4_cell_results = list(ex.map(_worker_g4_cell, g4_tasks))
    _WORK_SHARED.clear()

    # Process real CPCV results
    paths_out: list[dict[str, Any]] = []
    delay_wrs: dict[int, list[float]] = {d_s: [] for d_s in DELAYS_EXTRA_S}
    g2_list: list[float] = []
    chosen_union_all: set[int] = set()
    total_unsettled_slots = 0
    for p_rec in real_res:
        total_unsettled_slots += int(p_rec["n_unsettled"])
        chosen_union_all.update(p_rec["chosen_indices"])
        if p_rec["g2_excess_hour_vol"] is not None:
            g2_list.append(float(p_rec["g2_excess_hour_vol"]))
        if p_rec["supported"]:
            for d_s in DELAYS_EXTRA_S:
                wv = float(p_rec["delay_wr"][str(d_s)])
                if math.isfinite(wv):
                    delay_wrs[d_s].append(wv)
        clean_rec = {k: v for k, v in p_rec.items() if k != "chosen_indices"}
        paths_out.append(clean_rec)

    sup_paths = [p for p in paths_out if p["supported"]]
    wrs_all = [float(p["wr"]) for p in sup_paths]
    p10_wr = float(np.percentile(wrs_all, 10, method="linear")) if sup_paths else 0.0
    mean_wr = float(np.mean(wrs_all)) if sup_paths else 0.0
    paths_clear_0541 = sum(1 for w in wrs_all if w >= PROGRAM_HURDLE_WR)

    # Disjoint seed stability (seeds 30..59)
    stab_sup = [p for p in stab_res if p["supported"]]
    stab_wrs = [float(p["wr"]) for p in stab_sup]
    stab_d4s = [float(p["delay_wr"]["4"]) for p in stab_sup if math.isfinite(float(p["delay_wr"]["4"]))]
    stab_p10 = float(np.percentile(stab_wrs, 10, method="linear")) if stab_wrs else 0.0
    stab_mean = float(np.mean(stab_wrs)) if stab_wrs else 0.0
    stab_d4_p10 = float(np.percentile(stab_d4s, 10, method="linear")) if stab_d4s else 0.0
    stab_clr_0541 = sum(1 for w in stab_wrs if w >= PROGRAM_HURDLE_WR)
    stab_clr_180 = sum(1 for w in stab_wrs if w >= (1.0 / PRIMARY_CERT_PAYOUT))
    stab_passed = bool(
        len(stab_sup) >= 12
        and stab_clr_0541 >= 12
        and stab_clr_180 >= 12
        and stab_p10 >= (1.0 / PRIMARY_CERT_PAYOUT)
        and stab_d4_p10 >= PROGRAM_HURDLE_WR
    )
    seed_stability_disjoint = {
        "seed_range": "30..59",
        "paths_counted": len(stab_sup),
        "paths_clear_0541": stab_clr_0541,
        "paths_clear_180": stab_clr_180,
        "p10_wr": round(stab_p10, 6),
        "mean_wr": round(stab_mean, 6),
        "d4_p10_wr": round(stab_d4_p10, 6),
        "passed": stab_passed,
        "paths": [
            {
                "test_groups": p["test_groups"],
                "supported": bool(p["supported"]),
                "n": int(p["n"]),
                "wr": float(p["wr"]),
                "d4_wr": float(p["delay_wr"]["4"]),
            }
            for p in stab_res
        ],
    }

    fwd_folds = [{k: v for k, v in r.items() if k != "kind"} for r in aux_res if r["kind"] == "fwd"]
    frozen_26 = [{k: v for k, v in r.items() if k != "kind"} for r in aux_res if r["kind"] == "frozen26"][0]
    fwd_counted = [f for f in fwd_folds if f["n"] >= MIN_PATH_TRADES]
    fwd_clear = sum(1 for f in fwd_counted if f["clear_0541"])
    fwd_mean_wr = float(np.mean([f["wr"] for f in fwd_counted])) if fwd_counted else 0.0
    fwd_mean_ev_180 = float(np.mean([f["ev_at_180"] for f in fwd_counted])) if fwd_counted else 0.0

    # De-overlapped union freshness & by-NY-hour diagnostics
    u_arr = np.array(sorted(chosen_union_all), dtype=np.int64)
    u_ch = u_arr[nonoverlap_chrono(ts_all[u_arr], np.ones(len(u_arr), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)] if len(u_arr) else np.empty(0, dtype=np.int64)
    fq_mask = q_age[u_ch] <= 2.0
    fm_mask = m_age[u_ch] <= 2.0
    sm_mask = m_age[u_ch] > 2.0
    fq_wr = float((ret0[u_ch[fq_mask]] > 0.0).mean()) if int(fq_mask.sum()) else 0.0
    fm_wr = float((ret0[u_ch[fm_mask]] > 0.0).mean()) if int(fm_mask.sum()) else 0.0
    sm_wr = float((ret0[u_ch[sm_mask]] > 0.0).mean()) if int(sm_mask.sum()) else None
    ny_hrs = pd.to_datetime(ts_all[u_ch], unit="s", utc=True).tz_convert(NY_TZ).hour.to_numpy()
    by_ny_hour: dict[str, dict[str, Any]] = {}
    for hr in sorted(set(int(h) for h in ny_hrs.tolist())):
        mh = ny_hrs == hr
        by_ny_hour[f"ny_{hr:02d}h"] = {"n": int(mh.sum()), "wr": round(float((ret0[u_ch[mh]] > 0.0).mean()), 6)}

    # Aggregate G4 shifts (including per-cell training counts!)
    g4_by_shift: dict[int, tuple[list[float], list[float], list[int]]] = {w: ([], [], []) for w in NULL_WEEK_SHIFTS}
    for wshift, wr_v, g2_v, nfit_v in g4_cell_results:
        g4_by_shift[wshift][2].append(int(nfit_v))
        if wr_v is not None:
            g4_by_shift[wshift][0].append(wr_v)
        if g2_v is not None:
            g4_by_shift[wshift][1].append(g2_v)
    g4_shifts: list[dict[str, Any]] = []
    for wshift in NULL_WEEK_SHIFTS:
        wrs_s, g2s_s, nfits_s = g4_by_shift[wshift]
        p10_s = float(np.percentile(wrs_s, 10, method="linear")) if len(wrs_s) >= 12 else None
        clr_s = sum(1 for w in wrs_s if w >= PROGRAM_HURDLE_WR)
        mg2_s = float(np.mean(g2s_s)) if g2s_s else None
        g4_shifts.append({
            "week_shift": int(wshift),
            "paths_counted": len(wrs_s),
            "paths_clear_0541": clr_s,
            "p10_wr": round(p10_s, 6) if p10_s is not None else None,
            "mean_g2": round(mg2_s, 6) if mg2_s is not None else None,
            "n_fit_min": int(min(nfits_s)) if nfits_s else 0,
            "n_fit_median": int(round(float(np.median(nfits_s)))) if nfits_s else 0,
            "n_fit_max": int(max(nfits_s)) if nfits_s else 0,
            "passed_0541_path_test": bool(len(wrs_s) >= 12 and clr_s >= 12 and (p10_s or 0.0) >= PROGRAM_HURDLE_WR),
        })
    readable_nulls = [s for s in g4_shifts if s["p10_wr"] is not None]
    null_p10s = [float(s["p10_wr"]) for s in readable_nulls]
    null_max_p10 = float(max(null_p10s)) if null_p10s else 0.0
    null_passes = sum(1 for s in readable_nulls if s["passed_0541_path_test"])
    null_ge_real = sum(1 for v in null_p10s if v >= p10_wr)
    real_rank_num = len(readable_nulls) + 1 - null_ge_real
    g4_passed = bool(len(readable_nulls) >= 12 and null_passes <= 1 and null_ge_real == 0)

    # Canonical scripts/certificate.py strict_certificate fields (including per-path [0.45, 0.55] tripwire!)
    cov_key = f"{COV}"
    path_ups = [float(p["path_moved_up_rate"]) for p in paths_out if p.get("path_moved_up_rate") is not None]
    agg_band_ok = bool(0.47 <= moved_up_rate <= 0.53)
    paths_tripwire_ok = bool(len(path_ups) == 15 and all(0.45 <= u <= 0.55 for u in path_ups if math.isfinite(u)))
    validity_obj = {
        "VALID": bool(agg_band_ok and paths_tripwire_ok),
        "in_session_up_rate_in_band": agg_band_ok,
        "paths_up_rate_in_tripwire": paths_tripwire_ok,
        "paths_up_rate_in_0.47_0.53": bool(len(path_ups) == 15 and all(0.47 <= u <= 0.53 for u in path_ups)),
        "path_up_rate_range": [round(min(path_ups), 6), round(max(path_ups), 6)] if path_ups else None,
        "moved_up_rate": round(moved_up_rate, 6),
        "tie_rate": round(tie_rate, 6),
    }
    canon_paths = [
        {
            "test_groups": p["test_groups"],
            "moved_up_rate": p["path_moved_up_rate"],
            "bycov": {cov_key: {"UP": [int(p["n"]), float(p["wr"])]}},
        }
        for p in paths_out
    ]
    raw_up_cert = bool(
        validity_obj["VALID"]
        and len(paths_out) == 15
        and len(sup_paths) >= 12
        and paths_clear_0541 >= 12
        and math.isfinite(p10_wr)
        and p10_wr >= PROGRAM_HURDLE_WR
    )
    verdict_goal_obj = {"UP": {"CERTIFIED": raw_up_cert}}
    strict_cert_obj = strict_certificate(
        {
            "operating_cov": cov_key,
            "covs": [cov_key],
            "paths": canon_paths,
            "validity": validity_obj,
            "verdict_goal": verdict_goal_obj,
        },
        "UP",
        cov_key,
    )

    # Gate verdicts
    g1_passed = bool(
        strict_cert_obj["status"] == "certified"
        and len(sup_paths) >= 12
        and paths_clear_0541 >= 12
        and (paths_clear_0541 / max(1, len(sup_paths))) >= 0.80
        and p10_wr >= PROGRAM_HURDLE_WR
        and in_strict_band
        and paths_tripwire_ok
        and float(frozen_26["ev"]) > 0.0
    )
    g2_pos = sum(1 for x in g2_list if x > 0.0)
    g2_mean = float(np.mean(g2_list)) if g2_list else 0.0
    g2_passed = bool(len(g2_list) >= 12 and g2_pos >= 12 and g2_mean >= 0.02)

    d4_list = delay_wrs[4]
    d29_list = delay_wrs[29]
    d4_p10 = float(np.percentile(d4_list, 10, method="linear")) if d4_list else 0.0
    d4_clr = sum(1 for w in d4_list if w >= PROGRAM_HURDLE_WR)
    d29_p10 = float(np.percentile(d29_list, 10, method="linear")) if d29_list else 0.0
    g3_passed = bool(
        len(d4_list) >= 12
        and d4_clr >= 12
        and d4_p10 >= PROGRAM_HURDLE_WR
        and fq_wr >= PROGRAM_HURDLE_WR
        and fm_wr >= PROGRAM_HURDLE_WR
    )

    payout_sensitivity: dict[str, Any] = {}
    est_trades_per_year = int(round(np.mean([p["n"] / p["path_years"] for p in sup_paths]))) if sup_paths else 0
    for r_val in PAYOUT_GRID:
        evs_r = [w * r_val - 1.0 for w in wrs_all]
        pos_r = sum(1 for e in evs_r if e > 0.0)
        p10_ev_r = float(np.percentile(evs_r, 10, method="linear")) if evs_r else -1.0
        mean_ev_r = float(np.mean(evs_r)) if evs_r else -1.0
        b_r = r_val - 1.0
        f_qk_fixed = min(0.05, 0.25 * max(0.0, (p10_wr * r_val - 1.0) / b_r)) if b_r > 0 else 0.0
        ann_lgs_r = []
        for p_rec in sup_paths:
            wb = np.asarray(p_rec["trade_wins"], dtype=np.int64)
            if f_qk_fixed > 0.0 and len(wb):
                st_r = np.where(wb > 0, 1.0 + f_qk_fixed * b_r, 1.0 - f_qk_fixed)
                ann_lgs_r.append(float(np.sum(np.log(st_r)) / float(p_rec["path_years"])))
            else:
                ann_lgs_r.append(0.0)
        payout_sensitivity[f"R_{r_val:.3f}"] = {
            "payout_ratio": r_val,
            "breakeven": round(1.0 / r_val, 6),
            "paths_ev_positive": pos_r,
            "paths_counted": len(sup_paths),
            "p10_ev": round(p10_ev_r, 6),
            "mean_ev": round(mean_ev_r, 6),
            "qk_frac_from_p10": round(f_qk_fixed, 6),
            "annual_floor_log_growth_path_p10": round(float(np.percentile(ann_lgs_r, 10, method="linear")), 6) if ann_lgs_r else 0.0,
            "annual_mean_log_growth": round(float(np.mean(ann_lgs_r)), 6) if ann_lgs_r else 0.0,
            "passed": bool(len(sup_paths) >= 12 and pos_r >= 12 and p10_ev_r > 0.0),
        }

    g5_prim = payout_sensitivity[f"R_{PRIMARY_CERT_PAYOUT:.3f}"]
    g5_step0 = payout_sensitivity[f"R_{STEP0_REF_PAYOUT:.3f}"]
    g5_passed = bool(g5_prim["passed"])

    # Final full-DEV (< 2026-08-01) fit + Platt + val_h1/val_h2
    print("[certify_audnzd_ens30] Fitting final full-DEV (< 2026-08-01) 30-seed model & Platt calibration...", flush=True)
    idx_elig_settled = elig[val0[elig] & np.isfinite(ret0[elig])]
    n_val_final = max(500, int(round(len(idx_elig_settled) * 0.15)))
    val_idx_final = idx_elig_settled[-n_val_final:]
    val_start_ts = int(ts_all[val_idx_final[0]])
    fit_all_final = idx_elig_settled[
        (ts_all[idx_elig_settled] < (val_start_ts - HORIZON_S))
        & (ext0[idx_elig_settled] > 0)
        & (ext0[idx_elig_settled] < val_start_ts)
    ]
    mv_in_fit_final = ret0[fit_all_final] != 0.0
    final_res = fit_ens_core70(
        X_all[fit_all_final],
        mv_in_fit_final,
        (ret0[fit_all_final[mv_in_fit_final]] > 0.0).astype(np.int64),
        X_all[val_idx_final],
        n_seeds=N_SEEDS,
        seed_offset=0,
        keep_estimators=True,
    )
    pval_final = final_res["pval"]
    conf_thr_final = float(final_res["conf_thr"])
    fv_final = ret0[val_idx_final]
    logits_v = np.clip(
        np.log(np.clip(pval_final, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pval_final, 1e-6, 1.0 - 1e-6)),
        -15.0,
        15.0,
    ).reshape(-1, 1)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000).fit(logits_v, (fv_final > 0.0).astype(int))
    platt_coef = float(cal_clf.coef_[0, 0])
    platt_intercept = float(cal_clf.intercept_[0])
    platt = {
        "UP": {
            "coef": platt_coef,
            "intercept": platt_intercept,
            "n_val_oos": int(len(val_idx_final)),
        }
    }

    half_v = len(val_idx_final) // 2
    val_halves: dict[str, Any] = {}
    for h_name, sl in (("val_h1", slice(0, half_v)), ("val_h2", slice(half_v, len(val_idx_final)))):
        sub_i = val_idx_final[sl]
        sub_p = pval_final[sl]
        c_h = sub_i[(sub_p > 0.5) & ((sub_p - 0.5) >= conf_thr_final)]
        ch_h = c_h[nonoverlap_chrono(ts_all[c_h], np.ones(len(c_h), dtype=bool), gap=CAUSAL_COOLDOWN_GAP_S)] if len(c_h) else np.empty(0, dtype=np.int64)
        val_halves[h_name] = {
            "n": int(len(ch_h)),
            "wr": round(float((ret0[ch_h] > 0.0).mean()), 6) if len(ch_h) else None,
        }

    final_fit_ok = bool(math.isfinite(platt_coef) and platt_coef > 0.0 and math.isfinite(conf_thr_final) and conf_thr_final > 0.0)
    all_5_passed = bool(g1_passed and stab_passed and g2_passed and g3_passed and g4_passed and g5_passed and final_fit_ok)

    dossier: dict[str, Any] = {
        "schema": SCHEMA,
        "book_id": BOOK_ID,
        "prior_failed_arms": [
            "results/json/deriv_5gate_AUDNZD_sota_ens5_m15_up_v1_result.json",
            "results/json/deriv_5gate_AUDNZD_sota_ens15_m15_up_v1_result.json",
        ],
        "pair": PAIR,
        "symbol": SYMBOL,
        "horizon_min": HORIZON_MIN,
        "causal_cooldown_gap_s": CAUSAL_COOLDOWN_GAP_S,
        "side": "UP",
        "contract_family": "risefall",
        "model_variant": "core70_nys_ens30",
        "n_seeds": N_SEEDS,
        "feature_count": len(fcols),
        "feature_cols": fcols,
        "cov": COV,
        "operating_cov": cov_key,
        "covs": [cov_key],
        "paths": canon_paths,
        "validity": validity_obj,
        "verdict_goal": verdict_goal_obj,
        "strict_certificate": strict_cert_obj,
        "quoted_payout_ratio": PRIMARY_CERT_PAYOUT,
        "step0_reference_payout_ratio": STEP0_REF_PAYOUT,
        "min_payout_ratio": MIN_PAYOUT_RATIO,
        "preregistration": preregistration,
        "preregistration_sha256": prereg_sha,
        "data_provenance": prov,
        "live_feature_parity_selfcheck": parity_info,
        "moved_up_rate": round(moved_up_rate, 6),
        "tie_rate": round(tie_rate, 6),
        "in_strict_047_053_moved_band": in_strict_band,
        "total_unsettled_scheduled_slots_across_15_paths": total_unsettled_slots,
        "all_5_gates_passed": all_5_passed,
        "verdict": "PASS" if all_5_passed else "FAIL",
        "seed_stability_disjoint_30_59": seed_stability_disjoint,
        "G1_cpcv": {
            "passed": g1_passed,
            "paths_counted": len(sup_paths),
            "paths_clear_0541": paths_clear_0541,
            "p10_wr": round(p10_wr, 6),
            "mean_wr": round(mean_wr, 6),
            "forward_counted": len(fwd_counted),
            "forward_clear": fwd_clear,
            "forward_mean_wr": round(fwd_mean_wr, 6),
            "forward_mean_ev": round(fwd_mean_ev_180, 6),
            "forward_folds": fwd_folds,
            "paths": paths_out,
        },
        "frozen_2025_to_2026_oos": frozen_26,
        "G2_placebo": {
            "passed": g2_passed,
            "verdict": "SKILL BEYOND DRIFT TIMING" if g2_passed else "FAIL",
            "paths_counted": len(g2_list),
            "paths_positive": g2_pos,
            "mean_excess_hour_vol": round(g2_mean, 6),
            "min_excess_hour_vol": round(float(min(g2_list)), 6) if g2_list else None,
        },
        "G3_entry_delay": {
            "passed": g3_passed,
            "verdict_delay": "OPERATIONALLY ROBUST" if (d4_clr >= 12 and d4_p10 >= PROGRAM_HURDLE_WR) else "FAIL",
            "verdict_staleness": "NOT A STALE-FEED ARTIFACT" if (fq_wr >= PROGRAM_HURDLE_WR and fm_wr >= PROGRAM_HURDLE_WR) else "FAIL",
            "d4_paths_clear": d4_clr,
            "d4_p10_wr": round(d4_p10, 6),
            "d29_p10_wr": round(d29_p10, 6),
            "summary_by_delay": {
                str(d_s): {
                    "paths": len(delay_wrs[d_s]),
                    "paths_clear_0541": sum(1 for w in delay_wrs[d_s] if w >= PROGRAM_HURDLE_WR),
                    "p10_wr": round(float(np.percentile(delay_wrs[d_s], 10, method="linear")), 6) if delay_wrs[d_s] else None,
                    "mean_wr": round(float(np.mean(delay_wrs[d_s])), 6) if delay_wrs[d_s] else None,
                }
                for d_s in DELAYS_EXTRA_S
            },
            "freshness_union": {
                "deoverlap_union_n": int(len(u_ch)),
                "deoverlap_union_wr": round(float((ret0[u_ch] > 0.0).mean()), 6) if len(u_ch) else None,
                "fresh_quote_le2s": {"n": int(fq_mask.sum()), "wr": round(fq_wr, 6)},
                "fresh_midchg_le2s": {"n": int(fm_mask.sum()), "wr": round(fm_wr, 6)},
                "stale_midchg_gt2s": {"n": int(sm_mask.sum()), "wr": round(sm_wr, 6) if sm_wr is not None else None},
            },
            "by_ny_hour": by_ny_hour,
        },
        "G4_sign_null": {
            "passed": g4_passed,
            "verdict": "SIGNIFICANT vs sign-null replay" if g4_passed else "FAIL",
            "readable": len(readable_nulls),
            "null_passes": null_passes,
            "null_ge_real": null_ge_real,
            "null_max_p10": round(null_max_p10, 6),
            "real_p10_rank": f"{real_rank_num}/{len(readable_nulls) + 1}",
            "shifts": g4_shifts,
        },
        "G5_payout": {
            "passed": g5_passed,
            "verdict": "PAYOUT-CLEARED" if g5_passed else "FAIL",
            "classification": "fixed_ratio_dev_sensitivity_only_not_decision5",
            "decision5_per_trade_15m_payout_reading": "unavailable",
            "primary_payout_ratio": PRIMARY_CERT_PAYOUT,
            "paths_ev_positive": int(g5_prim["paths_ev_positive"]),
            "paths_counted": int(g5_prim["paths_counted"]),
            "p10_ev": float(g5_prim["p10_ev"]),
            "mean_ev": float(g5_prim["mean_ev"]),
            "annual_floor_log_growth_path_p10": float(g5_step0["annual_floor_log_growth_path_p10"]),
            "annual_floor_log_growth_path_p10_at_180": float(g5_prim["annual_floor_log_growth_path_p10"]),
            "est_trades_per_year": est_trades_per_year,
            "sensitivity_grid": payout_sensitivity,
        },
        "final_fit": {
            "passed": final_fit_ok,
            "n_fit_all": int(len(fit_all_final)),
            "n_fit_moved": int(mv_in_fit_final.sum()),
            "n_val_oos": int(len(val_idx_final)),
            "val_start_ts": val_start_ts,
            "val_start_utc": dt.datetime.fromtimestamp(val_start_ts, tz=dt.timezone.utc).isoformat(),
            "confidence_threshold": round(conf_thr_final, 8),
            "platt_calibration": platt,
            "val_halves": val_halves,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # Guard against overwriting an existing frozen book's evidence_json when --allow-overwrite is not set!
    out_path = dossier_out_path if dossier_out_path is not None else (repo_root / DEFAULT_DOSSIER_REL)
    if do_freeze and not allow_overwrite and (repo_root / "books" / BOOK_ID).exists():
        raise SotaBookError(f"{BOOK_ID}: frozen book already exists and allow_overwrite=False; refusing to overwrite evidence dossier {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dossier_bytes = (json.dumps(dossier, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    out_path.write_bytes(dossier_bytes)
    dossier_sha = sha256_bytes(dossier_bytes)
    try:
        evidence_rel = str(out_path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        evidence_rel = str(out_path)
    print(f"[certify_audnzd_ens30] Wrote dossier {out_path} (verdict={dossier['verdict']}, sha256={dossier_sha[:16]}, elapsed={dossier['elapsed_s']}s)", flush=True)

    if do_freeze:
        if not all_5_passed:
            raise SotaBookError(f"{BOOK_ID}: refusing freeze because all_5_gates_passed={all_5_passed}")
        fin_rows = np.flatnonzero(np.all(np.isfinite(X_all), axis=1))[:1000]
        nan_counts = np.sum(~np.isfinite(X_all), axis=1)
        nan_ok_rows = np.flatnonzero((nan_counts > 0) & (nan_counts < int(0.50 * len(fcols))))[:20]
        par_idx = np.concatenate([fin_rows, nan_ok_rows])
        X_par = X_all[par_idx].copy()
        if len(nan_ok_rows) == 0:
            extra = X_all[fin_rows[0]].copy()
            extra[:3] = np.nan
            X_par = np.vstack([X_par, extra[None, :]])
        parity_df = pd.DataFrame(X_par, columns=fcols)
        Zp = np.clip((np.where(np.isfinite(X_par), X_par, final_res["med"]).astype(np.float64) - final_res["mu"]) / final_res["sd"], -5.0, 5.0)
        parity_probs = np.mean(
            [sgd.predict_proba(ny.transform(Zp))[:, 1] for ny, sgd in zip(final_res["ny_list"], final_res["sgd_list"])],
            axis=0,
        )
        arrays = extract_nystroem_ens_arrays(
            final_res["med"],
            final_res["mu"],
            final_res["sd"],
            final_res["ny_list"],
            final_res["sgd_list"],
        )
        certs: dict[str, dict[str, Any]] = {
            "G1_cpcv": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "strict_certificate_status": strict_cert_obj["status"],
                "paths_clear": int(paths_clear_0541),
                "paths_counted": int(len(sup_paths)),
                "p10_wr": round(p10_wr, 6),
                "mean_wr": round(mean_wr, 6),
                "forward_mean_ev": round(fwd_mean_ev_180, 6),
                "validity_note": "Strict [0.47, 0.53] moved band, per-path [0.45, 0.55] tripwire, runtime-aligned 960s cooldown, & disjoint 30-seed sensitivity satisfied on native 1s Deriv ticks",
            },
            "G2_placebo": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "verdict": "SKILL BEYOND DRIFT TIMING",
                "mean_excess_hour_vol": round(g2_mean, 6),
                "paths_positive": int(g2_pos),
            },
            "G3_entry_delay": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "verdict_delay": "OPERATIONALLY ROBUST",
                "verdict_staleness": "NOT A STALE-FEED ARTIFACT",
                "d4_p10_wr": round(d4_p10, 6),
                "d4_paths_clear": int(d4_clr),
            },
            "G4_sign_null": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "verdict": "SIGNIFICANT vs sign-null replay",
                "real_p10_rank": f"{real_rank_num}/{len(readable_nulls) + 1}",
                "null_max_p10": round(null_max_p10, 6),
                "null_passes": int(null_passes),
            },
            "G5_payout": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "verdict": "PAYOUT-CLEARED",
                "classification": "fixed_ratio_dev_sensitivity_only_not_decision5",
                "decision5_per_trade_15m_payout_reading": "unavailable",
                "paths_ev_positive": int(g5_prim["paths_ev_positive"]),
                "paths_counted": int(g5_prim["paths_counted"]),
                "p10_ev": float(g5_prim["p10_ev"]),
                "mean_ev": float(g5_prim["mean_ev"]),
                "quoted_payout_ratio": PRIMARY_CERT_PAYOUT,
                "annual_floor_log_growth_p10": float(g5_step0["annual_floor_log_growth_path_p10"]),
            },
            "G6_holdout_or_prospective": {
                "passed": False,
                "mode": "prospective_demo_venue_settled",
                "reason": "Sealed >= 2026-08-01 holdout preserved untouched; promote after >=50 Demo VENUE_SETTLED trades with EV CI95_lo > 0 via scripts/deriv_live_pnl_ledger.py.",
            },
        }
        book_dir = freeze_sota_book(
            book_id=BOOK_ID,
            pair=PAIR,
            horizon_minutes=HORIZON_MIN,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem-ens",
            feature_cols=fcols,
            coverage=COV,
            confidence_threshold=conf_thr_final,
            refit_cpcv_p10_floors={"UP": round(p10_wr, 6)},
            platt_calibration=platt,
            gate_certificates=certs,
            summary=(
                f"[AUDNZD·15m·UP] SOTA nystroem-ens (30-seed 500-comp RBF Nystroem) on 70 native 1s-tick features "
                f"(cov={COV:.3f}, floor={MIN_PAYOUT_RATIO:.2f}). Passed G1 ({paths_clear_0541}/{len(sup_paths)}, "
                f"p10={p10_wr:.4f}, mean={mean_wr:.4f}, moved_up={moved_up_rate:.4f}), disjoint seeds 30..59 "
                f"(p10={stab_p10:.4f}, +4s={stab_d4_p10:.4f}), G2 (+{g2_mean:.4f} hour x vol placebo), "
                f"G3 (+4s p10={d4_p10:.4f}, +29s p10={d29_p10:.4f}), G4 (rank {real_rank_num}/{len(readable_nulls)+1}, "
                f"null_max={null_max_p10:.4f}), and G5 fixed-ratio DEV sensitivity (R=1.80 {g5_prim['paths_ev_positive']}/15 "
                f"p10_ev={g5_prim['p10_ev']:+.4f}, R=1.818 g*_p10={g5_step0['annual_floor_log_growth_path_p10']:.4f}/yr)."
            ),
            metrics={
                "cpcv_paths_clear": f"{paths_clear_0541}/{len(sup_paths)}",
                "cpcv_p10_wr": round(p10_wr, 4),
                "cpcv_mean_wr": round(mean_wr, 4),
                "cpcv_p10_ev": round(float(g5_prim["p10_ev"]), 4),
                "cpcv_mean_ev": round(float(g5_prim["mean_ev"]), 4),
                "cpcv_p10_ev_at_1818": round(float(g5_step0["p10_ev"]), 4),
                "annual_floor_log_growth_p10": round(float(g5_step0["annual_floor_log_growth_path_p10"]), 4),
                "decision5_per_trade_15m_payout_reading": "unavailable",
                "est_trades_per_year": est_trades_per_year,
            },
            source_script="scripts/certify_sota_audnzd_m15.py",
            weights_arrays=arrays,
            contract_family="risefall",
            drop_ny_16h=False,
            payout_edge_margin=PAYOUT_EDGE_MARGIN,
            min_payout_ratio=MIN_PAYOUT_RATIO,
            parity_check_df=parity_df,
            parity_expected_probs=parity_probs,
            allow_overwrite=allow_overwrite,
            repo_root=repo_root,
        )
        print(f"[certify_audnzd_ens30] Froze {BOOK_ID} -> {book_dir}", flush=True)
    return dossier


def _strict_finite_num(val: Any, label: str) -> float:
    """Strictly require an int/float (never bool or string like 'NaN') that is finite."""
    if type(val) not in (int, float):
        raise SotaBookError(f"{BOOK_ID}: {label} must be finite int/float, got {type(val).__name__} ({val!r})")
    fval = float(val)
    if not math.isfinite(fval):
        raise SotaBookError(f"{BOOK_ID}: {label} is non-finite ({val!r})")
    return fval


def _strict_int(val: Any, label: str) -> int:
    """Strictly require an int (never bool, float, or str)."""
    if type(val) is not int:
        raise SotaBookError(f"{BOOK_ID}: {label} must be int, got {type(val).__name__} ({val!r})")
    return int(val)


def _verify_and_recompute_dossier_gates(
    dossier: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    expected_prereg_sha: str,
) -> dict[str, Any]:
    """Recompute every gate predicate strictly from raw per-path/per-shift records; NEVER trust summary flags."""
    _assert_all_finite(dossier, "dossier")
    if dossier.get("book_id") != BOOK_ID or dossier.get("schema") != SCHEMA:
        raise SotaBookError(f"dossier identity mismatch: book_id={dossier.get('book_id')!r}, schema={dossier.get('schema')!r}")
    if dossier.get("verdict") != "PASS" or dossier.get("all_5_gates_passed") is not True:
        raise SotaBookError(f"{BOOK_ID}: refusing freeze from non-PASS dossier (verdict={dossier.get('verdict')!r})")
    if dossier.get("preregistration") != preregistration or dossier.get("preregistration_sha256") != expected_prereg_sha:
        raise SotaBookError(f"{BOOK_ID}: dossier preregistration or sha256 mismatch")

    # 1. Canonical scripts/certificate.py strict_certificate verification
    cov_key = f"{COV}"
    sc_cert = strict_certificate(dossier, "UP", cov_key)
    if sc_cert.get("status") != "certified":
        raise SotaBookError(f"{BOOK_ID}: canonical strict_certificate failed: {sc_cert}")

    # 2. Recompute G1, G2, G3, G5 strictly from G1_cpcv.paths raw records & cross-verify top-level canonical paths!
    g1 = dossier.get("G1_cpcv")
    canon_paths = dossier.get("paths")
    if not isinstance(g1, dict) or not isinstance(g1.get("paths"), list) or len(g1["paths"]) != 15:
        raise SotaBookError(f"{BOOK_ID}: dossier G1_cpcv.paths must contain exactly 15 raw path records")
    if not isinstance(canon_paths, list) or len(canon_paths) != 15:
        raise SotaBookError(f"{BOOK_ID}: dossier top-level canonical paths must contain exactly 15 records")
    raw_paths = g1["paths"]
    sup_paths: list[dict[str, Any]] = []
    wrs_all: list[float] = []
    d4_list: list[float] = []
    d29_list: list[float] = []
    g2_list: list[float] = []
    path_ups: list[float] = []
    for p_idx, (p, cp) in enumerate(zip(raw_paths, canon_paths)):
        if not isinstance(p, dict) or not isinstance(cp, dict):
            raise SotaBookError(f"{BOOK_ID}: invalid path record at index {p_idx}")
        wins = p.get("trade_wins")
        ts_p = p.get("trade_ts")
        if not isinstance(wins, list) or not isinstance(ts_p, list) or len(wins) != len(ts_p):
            raise SotaBookError(f"{BOOK_ID}: invalid trade_wins/trade_ts in raw path {p.get('test_groups')}")
        if not all(type(w) is int and w in (0, 1) for w in wins):
            raise SotaBookError(f"{BOOK_ID}: non-binary trade_wins in raw path {p.get('test_groups')}")
        if not all(type(t_v) is int for t_v in ts_p):
            raise SotaBookError(f"{BOOK_ID}: non-int trade_ts in raw path {p.get('test_groups')}")
        if len(ts_p) >= 2 and any((ts_p[i + 1] - ts_p[i]) < CAUSAL_COOLDOWN_GAP_S for i in range(len(ts_p) - 1)):
            raise SotaBookError(f"{BOOK_ID}: raw path {p.get('test_groups')} violates {CAUSAL_COOLDOWN_GAP_S}s cooldown")
        n_p = len(wins)
        wr_p = (sum(wins) / n_p) if n_p else 0.0
        if abs(wr_p - _strict_finite_num(p.get("wr"), f"G1.paths[{p_idx}].wr")) > 1e-5 or n_p != _strict_int(p.get("n"), f"G1.paths[{p_idx}].n"):
            raise SotaBookError(f"{BOOK_ID}: path {p.get('test_groups')} summary wr/n disagrees with trade_wins")
        p_up = _strict_finite_num(p.get("path_moved_up_rate"), f"G1.paths[{p_idx}].path_moved_up_rate")
        # Cross-verify top-level canonical path matches raw path 1-to-1!
        cp_entry = ((cp.get("bycov") or {}).get(cov_key) or {}).get("UP")
        if (
            cp.get("test_groups") != p.get("test_groups")
            or not isinstance(cp_entry, list)
            or len(cp_entry) != 2
            or _strict_int(cp_entry[0], f"paths[{p_idx}].n") != n_p
            or abs(_strict_finite_num(cp_entry[1], f"paths[{p_idx}].wr") - wr_p) > 1e-5
            or abs(_strict_finite_num(cp.get("moved_up_rate"), f"paths[{p_idx}].moved_up_rate") - p_up) > 1e-5
        ):
            raise SotaBookError(f"{BOOK_ID}: top-level canonical path {p_idx} disagrees with raw G1_cpcv.paths record")
        path_ups.append(p_up)
        if p.get("g2_excess_hour_vol") is not None:
            g2_list.append(_strict_finite_num(p.get("g2_excess_hour_vol"), f"G1.paths[{p_idx}].g2_excess_hour_vol"))
        if n_p >= MIN_PATH_TRADES:
            p_yrs = _strict_finite_num(p.get("path_years"), f"G1.paths[{p_idx}].path_years")
            if p_yrs <= 0.0:
                raise SotaBookError(f"{BOOK_ID}: non-positive path_years at path {p_idx}")
            dly = p.get("delay_wr") or {}
            d4_v = _strict_finite_num(dly.get("4"), f"G1.paths[{p_idx}].delay_wr.4")
            d29_v = _strict_finite_num(dly.get("29"), f"G1.paths[{p_idx}].delay_wr.29")
            if not (0.0 <= d4_v <= 1.0 and 0.0 <= d29_v <= 1.0):
                raise SotaBookError(f"{BOOK_ID}: out-of-range delay_wr at path {p_idx}")
            sup_paths.append(p)
            wrs_all.append(wr_p)
            d4_list.append(d4_v)
            d29_list.append(d29_v)

    if len(sup_paths) < 12:
        raise SotaBookError(f"{BOOK_ID}: only {len(sup_paths)}/15 supported paths")
    p10_wr = float(np.percentile(wrs_all, 10, method="linear"))
    mean_wr = float(np.mean(wrs_all))
    paths_clear_0541 = sum(1 for w in wrs_all if w >= PROGRAM_HURDLE_WR)
    moved_up_rate = _strict_finite_num(dossier.get("moved_up_rate"), "moved_up_rate")
    tie_rate = _strict_finite_num(dossier.get("tie_rate"), "tie_rate")
    frozen_26 = dossier.get("frozen_2025_to_2026_oos") or {}
    frozen_ev = _strict_finite_num(frozen_26.get("ev"), "frozen_2025_to_2026_oos.ev")
    fwd_folds = g1.get("forward_folds")
    if isinstance(fwd_folds, list) and fwd_folds:
        fwd_wrs = [_strict_finite_num(f.get("wr"), f"G1.forward_folds[{fi}].wr") for fi, f in enumerate(fwd_folds) if _strict_int(f.get("n"), f"G1.forward_folds[{fi}].n") >= MIN_PATH_TRADES]
        if not fwd_wrs or not all(0.0 <= w <= 1.0 for w in fwd_wrs):
            raise SotaBookError(f"{BOOK_ID}: invalid G1.forward_folds")
        fwd_mean_ev_recomp = float(np.mean(fwd_wrs)) * PRIMARY_CERT_PAYOUT - 1.0
        if abs(fwd_mean_ev_recomp - _strict_finite_num(g1.get("forward_mean_ev"), "G1.forward_mean_ev")) > 1e-4:
            raise SotaBookError(f"{BOOK_ID}: G1.forward_mean_ev disagrees with forward_folds")
    else:
        fwd_mean_ev_recomp = _strict_finite_num(g1.get("forward_mean_ev"), "G1.forward_mean_ev")
    if not (
        paths_clear_0541 >= 12
        and (paths_clear_0541 / len(sup_paths)) >= 0.80
        and p10_wr >= PROGRAM_HURDLE_WR
        and 0.47 <= moved_up_rate <= 0.53
        and all(0.45 <= u <= 0.55 for u in path_ups)
        and 0.0 < tie_rate <= 0.03
        and frozen_ev > 0.0
    ):
        raise SotaBookError(f"{BOOK_ID}: recomputed G1 predicate failed")
    if abs(p10_wr - _strict_finite_num(g1.get("p10_wr"), "G1.p10_wr")) > 1e-5 or abs(mean_wr - _strict_finite_num(g1.get("mean_wr"), "G1.mean_wr")) > 1e-5:
        raise SotaBookError(f"{BOOK_ID}: dossier G1 summary p10/mean disagrees with recomputed raw paths")

    # 3. Recompute disjoint 30-seed sensitivity strictly from raw paths!
    stab = dossier.get("seed_stability_disjoint_30_59")
    if not isinstance(stab, dict) or not isinstance(stab.get("paths"), list) or len(stab["paths"]) != 15:
        raise SotaBookError(f"{BOOK_ID}: missing 15 raw paths in seed_stability_disjoint_30_59")
    stab_sup = [p for p in stab["paths"] if _strict_int(p.get("n"), "stab.n") >= MIN_PATH_TRADES]
    stab_wrs = [_strict_finite_num(p.get("wr"), "stab.wr") for p in stab_sup]
    stab_d4s = [_strict_finite_num(p.get("d4_wr"), "stab.d4_wr") for p in stab_sup]
    if not all(0.0 <= w <= 1.0 for w in stab_wrs) or not all(0.0 <= w <= 1.0 for w in stab_d4s):
        raise SotaBookError(f"{BOOK_ID}: out-of-range disjoint-seed path win rate")
    stab_p10 = float(np.percentile(stab_wrs, 10, method="linear")) if stab_wrs else 0.0
    stab_d4_p10 = float(np.percentile(stab_d4s, 10, method="linear")) if stab_d4s else 0.0
    if not (
        len(stab_sup) >= 12
        and sum(1 for w in stab_wrs if w >= PROGRAM_HURDLE_WR) >= 12
        and sum(1 for w in stab_wrs if w >= (1.0 / PRIMARY_CERT_PAYOUT)) >= 12
        and stab_p10 >= (1.0 / PRIMARY_CERT_PAYOUT)
        and stab_d4_p10 >= PROGRAM_HURDLE_WR
    ):
        raise SotaBookError(f"{BOOK_ID}: recomputed disjoint 30-seed stability predicate failed")

    # 4. Recompute G2 & G3 (requiring non-trivial freshness support n >= 50 and wr in [0, 1]!)
    g2_pos = sum(1 for x in g2_list if x > 0.0)
    g2_mean = float(np.mean(g2_list)) if g2_list else 0.0
    if not (len(g2_list) >= 12 and g2_pos >= 12 and g2_mean >= 0.02):
        raise SotaBookError(f"{BOOK_ID}: recomputed G2 placebo predicate failed")
    d4_p10 = float(np.percentile(d4_list, 10, method="linear"))
    d4_clr = sum(1 for w in d4_list if w >= PROGRAM_HURDLE_WR)
    d29_p10 = float(np.percentile(d29_list, 10, method="linear"))
    fresh_u = (dossier.get("G3_entry_delay") or {}).get("freshness_union") or {}
    fq_obj = fresh_u.get("fresh_quote_le2s") or {}
    fm_obj = fresh_u.get("fresh_midchg_le2s") or {}
    fq_n = _strict_int(fq_obj.get("n"), "G3.fresh_quote_le2s.n")
    fm_n = _strict_int(fm_obj.get("n"), "G3.fresh_midchg_le2s.n")
    fq_wr = _strict_finite_num(fq_obj.get("wr"), "G3.fresh_quote_le2s.wr")
    fm_wr = _strict_finite_num(fm_obj.get("wr"), "G3.fresh_midchg_le2s.wr")
    if not (
        len(d4_list) >= 12
        and d4_clr >= 12
        and d4_p10 >= PROGRAM_HURDLE_WR
        and fq_n >= 50
        and fm_n >= 50
        and 0.0 <= fq_wr <= 1.0
        and 0.0 <= fm_wr <= 1.0
        and fq_wr >= PROGRAM_HURDLE_WR
        and fm_wr >= PROGRAM_HURDLE_WR
    ):
        raise SotaBookError(f"{BOOK_ID}: recomputed G3 delay/freshness predicate failed")

    # 5. Recompute G4 strictly from G4_sign_null.shifts (distinct week_shift == NULL_WEEK_SHIFTS, bounded p10_wr & n_fit!)
    g4 = dossier.get("G4_sign_null")
    if not isinstance(g4, dict) or not isinstance(g4.get("shifts"), list) or len(g4["shifts"]) != len(NULL_WEEK_SHIFTS):
        raise SotaBookError(f"{BOOK_ID}: invalid G4_sign_null.shifts")
    seen_shifts: set[int] = set()
    readable_nulls: list[dict[str, Any]] = []
    for s_idx, s in enumerate(g4["shifts"]):
        if not isinstance(s, dict):
            raise SotaBookError(f"{BOOK_ID}: invalid G4 shift record at {s_idx}")
        ws_i = _strict_int(s.get("week_shift"), f"G4.shifts[{s_idx}].week_shift")
        if ws_i in seen_shifts:
            raise SotaBookError(f"{BOOK_ID}: duplicate G4 week_shift={ws_i}")
        seen_shifts.add(ws_i)
        pc_i = _strict_int(s.get("paths_counted"), f"G4.shifts[{s_idx}].paths_counted")
        pclr_i = _strict_int(s.get("paths_clear_0541"), f"G4.shifts[{s_idx}].paths_clear_0541")
        if not (0 <= pc_i <= 15 and 0 <= pclr_i <= pc_i):
            raise SotaBookError(f"{BOOK_ID}: invalid G4 path counts at shift {ws_i}")
        if s.get("p10_wr") is not None:
            sp10 = _strict_finite_num(s.get("p10_wr"), f"G4.shifts[{s_idx}].p10_wr")
            if not (0.0 <= sp10 <= 1.0):
                raise SotaBookError(f"{BOOK_ID}: out-of-range G4 p10_wr={sp10} at shift {ws_i}")
            nfit_min = _strict_int(s.get("n_fit_min"), f"G4.shifts[{s_idx}].n_fit_min")
            nfit_max = _strict_int(s.get("n_fit_max"), f"G4.shifts[{s_idx}].n_fit_max")
            if not (nfit_min > 0 and nfit_max >= nfit_min):
                raise SotaBookError(f"{BOOK_ID}: invalid G4 n_fit bounds at shift {ws_i}")
            if pc_i >= 12:
                readable_nulls.append(s)
    if seen_shifts != set(NULL_WEEK_SHIFTS):
        raise SotaBookError(f"{BOOK_ID}: G4 week_shift set mismatch: {sorted(seen_shifts)} != {list(NULL_WEEK_SHIFTS)}")
    null_p10s = [float(s["p10_wr"]) for s in readable_nulls]
    null_passes = sum(1 for s in readable_nulls if int(s["paths_clear_0541"]) >= 12 and float(s["p10_wr"]) >= PROGRAM_HURDLE_WR)
    null_ge_real = sum(1 for v in null_p10s if v >= p10_wr)
    null_max_p10 = max(null_p10s) if null_p10s else 0.0
    if not (len(readable_nulls) >= 12 and null_passes <= 1 and null_ge_real == 0):
        raise SotaBookError(f"{BOOK_ID}: recomputed G4 sign-null predicate failed")

    # 6. Recompute G5 at PRIMARY_CERT_PAYOUT (1.80) and STEP0_REF_PAYOUT (1.818) from raw wrs_all + trade_wins
    evs_prim = [w * PRIMARY_CERT_PAYOUT - 1.0 for w in wrs_all]
    g5_prim_pos = sum(1 for e in evs_prim if e > 0.0)
    g5_prim_p10_ev = float(np.percentile(evs_prim, 10, method="linear"))
    g5_prim_mean_ev = float(np.mean(evs_prim))
    if not (g5_prim_pos >= 12 and g5_prim_p10_ev > 0.0):
        raise SotaBookError(f"{BOOK_ID}: recomputed G5 payout predicate failed at R={PRIMARY_CERT_PAYOUT}")
    evs_step0 = [w * STEP0_REF_PAYOUT - 1.0 for w in wrs_all]
    g5_step0_p10_ev = float(np.percentile(evs_step0, 10, method="linear"))
    b_step0 = STEP0_REF_PAYOUT - 1.0
    f_qk_step0 = min(0.05, 0.25 * max(0.0, (p10_wr * STEP0_REF_PAYOUT - 1.0) / b_step0))
    ann_lgs_step0 = [
        float(np.sum(np.log(np.where(np.asarray(p["trade_wins"], dtype=np.int64) > 0, 1.0 + f_qk_step0 * b_step0, 1.0 - f_qk_step0))) / float(p["path_years"]))
        if f_qk_step0 > 0.0 and p["trade_wins"]
        else 0.0
        for p in sup_paths
    ]
    g5_step0_ann_p10 = float(np.percentile(ann_lgs_step0, 10, method="linear"))
    est_trades_per_year = int(round(np.mean([len(p["trade_wins"]) / float(p["path_years"]) for p in sup_paths])))

    return {
        "p10_wr": p10_wr,
        "mean_wr": mean_wr,
        "paths_counted": len(sup_paths),
        "paths_clear_0541": paths_clear_0541,
        "moved_up_rate": moved_up_rate,
        "stab_p10": stab_p10,
        "stab_d4_p10": stab_d4_p10,
        "g2_mean": g2_mean,
        "g2_pos": g2_pos,
        "d4_p10": d4_p10,
        "d4_clr": d4_clr,
        "d29_p10": d29_p10,
        "g4_rank": f"{len(readable_nulls) + 1 - null_ge_real}/{len(readable_nulls) + 1}",
        "g4_null_max_p10": null_max_p10,
        "g4_null_passes": null_passes,
        "g5_prim_pos": g5_prim_pos,
        "g5_prim_p10_ev": g5_prim_p10_ev,
        "g5_prim_mean_ev": g5_prim_mean_ev,
        "g5_step0_p10_ev": g5_step0_p10_ev,
        "g5_step0_ann_p10": g5_step0_ann_p10,
        "est_trades_per_year": est_trades_per_year,
        "forward_mean_ev": fwd_mean_ev_recomp,
        "strict_cert_status": str(sc_cert["status"]),
    }


def freeze_from_verified_dossier(
    dossier_path: Path,
    *,
    expected_dossier_sha256: str,
    audnzd_ticks_path: Path = DEFAULT_AUDNZD_DEV_TICKS,
    dev_dataset_dir: Path = DEFAULT_DEV_DATASET_DIR,
    ticks_root: Path = DEFAULT_TICKS_ROOT,
    repo_root: Path = REPO_ROOT,
    allow_overwrite: bool = False,
) -> Path:
    """Authenticate mandatory dossier digest, recompute ALL gate predicates from raw records, deterministically refit, and freeze."""
    want = str(expected_dossier_sha256 or "").strip().lower()
    if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
        raise SotaBookError(f"{BOOK_ID}: --expected-dossier-sha256 must be a mandatory 64-hex SHA-256 digest")
    raw_dossier_bytes, _, dossier_sha = _read_regular_nofollow_bytes(dossier_path)
    if dossier_sha != want:
        raise SotaBookError(f"{BOOK_ID}: dossier sha256 mismatch (got {dossier_sha}, expected {want})")
    dossier = json.loads(raw_dossier_bytes.decode("utf-8"))
    preregistration, expected_prereg_sha = _build_preregistration()
    recomp = _verify_and_recompute_dossier_gates(
        dossier,
        preregistration=preregistration,
        expected_prereg_sha=expected_prereg_sha,
    )

    print(f"[certify_audnzd_ens30] Verifying pinned DEV ticks (< {CUTOFF_UTC}) against authenticated dossier {dossier_sha[:16]}...", flush=True)
    ticks_by_pair, prov = load_dev_ticks_bundle(
        audnzd_ticks_path=audnzd_ticks_path,
        dev_dataset_dir=dev_dataset_dir,
        ticks_root=ticks_root,
    )
    if prov != dossier.get("data_provenance"):
        raise SotaBookError(f"{BOOK_ID}: on-disk DEV tick provenance does not match verified dossier")
    ts_an, px_an = ticks_by_pair[PAIR]

    frame = build_sota_feature_frame_from_ticks(PAIR, ticks_by_pair)
    frame = frame.loc[frame["decision_ts"] < int(CUTOFF_UTC)].sort_values("decision_ts").reset_index(drop=True)
    fcols = [c for c in frame.columns if c not in ("bar_start_ts", "decision_ts")]
    if fcols != dossier.get("feature_cols"):
        raise SotaBookError(f"{BOOK_ID}: feature_cols mismatch vs dossier")

    ts_all = frame["decision_ts"].to_numpy(dtype=np.int64)
    X_all = frame[fcols].to_numpy(dtype=np.float64)
    row_ok = np.mean(~np.isfinite(X_all), axis=1) < 0.50
    smask = session_and_tradeable_mask_15m(ts_all)
    cutoff_ok = (ts_all + 1 + 29 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)
    elig = np.flatnonzero(row_ok & smask & cutoff_ok).astype(np.int64)
    verify_live_feature_parity(frame, fcols, ticks_by_pair, elig, n_samples=50)

    ret0, val0, _, ext0 = settle_with_intervals(ts_all, ts_an, px_an, horizon_s=HORIZON_S, tol_s=TOL_S)
    val0 &= (ts_all + 1 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)

    idx_elig_settled = elig[val0[elig] & np.isfinite(ret0[elig])]
    n_val_final = max(500, int(round(len(idx_elig_settled) * 0.15)))
    val_idx_final = idx_elig_settled[-n_val_final:]
    val_start_ts = int(ts_all[val_idx_final[0]])
    fit_all_final = idx_elig_settled[
        (ts_all[idx_elig_settled] < (val_start_ts - HORIZON_S))
        & (ext0[idx_elig_settled] > 0)
        & (ext0[idx_elig_settled] < val_start_ts)
    ]
    mv_in_fit_final = ret0[fit_all_final] != 0.0
    print("[certify_audnzd_ens30] Refitting deterministic 30-seed full-DEV model & verifying bit-for-bit dossier parity...", flush=True)
    final_res = fit_ens_core70(
        X_all[fit_all_final],
        mv_in_fit_final,
        (ret0[fit_all_final[mv_in_fit_final]] > 0.0).astype(np.int64),
        X_all[val_idx_final],
        n_seeds=N_SEEDS,
        seed_offset=0,
        keep_estimators=True,
    )
    pval_final = final_res["pval"]
    conf_thr_final = float(final_res["conf_thr"])
    fv_final = ret0[val_idx_final]
    logits_v = np.clip(
        np.log(np.clip(pval_final, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pval_final, 1e-6, 1.0 - 1e-6)),
        -15.0,
        15.0,
    ).reshape(-1, 1)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000).fit(logits_v, (fv_final > 0.0).astype(int))
    platt_coef = float(cal_clf.coef_[0, 0])
    platt_intercept = float(cal_clf.intercept_[0])
    platt = {
        "UP": {
            "coef": platt_coef,
            "intercept": platt_intercept,
            "n_val_oos": int(len(val_idx_final)),
        }
    }

    d_ff = dossier["final_fit"]
    d_up = d_ff["platt_calibration"]["UP"]
    if (
        not (math.isfinite(platt_coef) and platt_coef > 0.0)
        or abs(platt_coef - float(d_up["coef"])) > 1e-10
        or abs(platt_intercept - float(d_up["intercept"])) > 1e-10
        or abs(conf_thr_final - float(d_ff["confidence_threshold"])) > 1e-7
        or int(len(fit_all_final)) != int(d_ff["n_fit_all"])
        or int(len(val_idx_final)) != int(d_ff["n_val_oos"])
    ):
        raise SotaBookError(f"{BOOK_ID}: deterministic final_fit refit drifted from verified dossier")

    fin_rows = np.flatnonzero(np.all(np.isfinite(X_all), axis=1))[:1000]
    nan_counts = np.sum(~np.isfinite(X_all), axis=1)
    nan_ok_rows = np.flatnonzero((nan_counts > 0) & (nan_counts < int(0.50 * len(fcols))))[:20]
    par_idx = np.concatenate([fin_rows, nan_ok_rows])
    X_par = X_all[par_idx].copy()
    if len(nan_ok_rows) == 0:
        extra = X_all[fin_rows[0]].copy()
        extra[:3] = np.nan
        X_par = np.vstack([X_par, extra[None, :]])
    parity_df = pd.DataFrame(X_par, columns=fcols)
    Zp = np.clip((np.where(np.isfinite(X_par), X_par, final_res["med"]).astype(np.float64) - final_res["mu"]) / final_res["sd"], -5.0, 5.0)
    parity_probs = np.mean(
        [sgd.predict_proba(ny.transform(Zp))[:, 1] for ny, sgd in zip(final_res["ny_list"], final_res["sgd_list"])],
        axis=0,
    )
    arrays = extract_nystroem_ens_arrays(
        final_res["med"],
        final_res["mu"],
        final_res["sd"],
        final_res["ny_list"],
        final_res["sgd_list"],
    )

    try:
        evidence_rel = str(dossier_path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        evidence_rel = str(dossier_path)

    certs: dict[str, dict[str, Any]] = {
        "G1_cpcv": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "strict_certificate_status": recomp["strict_cert_status"],
            "paths_clear": int(recomp["paths_clear_0541"]),
            "paths_counted": int(recomp["paths_counted"]),
            "p10_wr": round(recomp["p10_wr"], 6),
            "mean_wr": round(recomp["mean_wr"], 6),
            "forward_mean_ev": round(recomp["forward_mean_ev"], 6),
            "validity_note": "Strict [0.47, 0.53] moved band, per-path [0.45, 0.55] tripwire, runtime-aligned 960s cooldown, & disjoint 30-seed sensitivity satisfied on native 1s Deriv ticks",
        },
        "G2_placebo": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "verdict": "SKILL BEYOND DRIFT TIMING",
            "mean_excess_hour_vol": round(recomp["g2_mean"], 6),
            "paths_positive": int(recomp["g2_pos"]),
        },
        "G3_entry_delay": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "verdict_delay": "OPERATIONALLY ROBUST",
            "verdict_staleness": "NOT A STALE-FEED ARTIFACT",
            "d4_p10_wr": round(recomp["d4_p10"], 6),
            "d4_paths_clear": int(recomp["d4_clr"]),
        },
        "G4_sign_null": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "verdict": "SIGNIFICANT vs sign-null replay",
            "real_p10_rank": recomp["g4_rank"],
            "null_max_p10": round(recomp["g4_null_max_p10"], 6),
            "null_passes": int(recomp["g4_null_passes"]),
        },
        "G5_payout": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "verdict": "PAYOUT-CLEARED",
            "classification": "fixed_ratio_dev_sensitivity_only_not_decision5",
            "decision5_per_trade_15m_payout_reading": "unavailable",
            "paths_ev_positive": int(recomp["g5_prim_pos"]),
            "paths_counted": int(recomp["paths_counted"]),
            "p10_ev": round(recomp["g5_prim_p10_ev"], 6),
            "mean_ev": round(recomp["g5_prim_mean_ev"], 6),
            "quoted_payout_ratio": PRIMARY_CERT_PAYOUT,
            "annual_floor_log_growth_p10": round(recomp["g5_step0_ann_p10"], 6),
        },
        "G6_holdout_or_prospective": {
            "passed": False,
            "mode": "prospective_demo_venue_settled",
            "reason": "Sealed >= 2026-08-01 holdout preserved untouched; promote after >=50 Demo VENUE_SETTLED trades with EV CI95_lo > 0 via scripts/deriv_live_pnl_ledger.py.",
        },
    }
    book_dir = freeze_sota_book(
        book_id=BOOK_ID,
        pair=PAIR,
        horizon_minutes=HORIZON_MIN,
        allowed_sides=["UP"],
        lifecycle_status=DEMO_CANARY_LIFECYCLE,
        model_kind="nystroem-ens",
        feature_cols=fcols,
        coverage=COV,
        confidence_threshold=conf_thr_final,
        refit_cpcv_p10_floors={"UP": round(recomp["p10_wr"], 6)},
        platt_calibration=platt,
        gate_certificates=certs,
        summary=(
            f"[AUDNZD·15m·UP] SOTA nystroem-ens (30-seed 500-comp RBF Nystroem) on 70 native 1s-tick features "
            f"(cov={COV:.3f}, cooldown={CAUSAL_COOLDOWN_GAP_S}s, floor={MIN_PAYOUT_RATIO:.2f}). Passed canonical strict_certificate "
            f"& G1 ({recomp['paths_clear_0541']}/{recomp['paths_counted']}, p10={recomp['p10_wr']:.4f}, mean={recomp['mean_wr']:.4f}, "
            f"moved_up={recomp['moved_up_rate']:.4f}), disjoint seeds 30..59 (p10={recomp['stab_p10']:.4f}, +4s={recomp['stab_d4_p10']:.4f}), "
            f"G2 (+{recomp['g2_mean']:.4f} hour x vol placebo), G3 (+4s p10={recomp['d4_p10']:.4f}, +29s p10={recomp['d29_p10']:.4f}), "
            f"G4 (per-group donor-purged rank {recomp['g4_rank']}, null_max={recomp['g4_null_max_p10']:.4f}), and G5 fixed-ratio DEV sensitivity "
            f"(R=1.80 {recomp['g5_prim_pos']}/15 p10_ev={recomp['g5_prim_p10_ev']:+.4f}, R=1.818 g*_p10={recomp['g5_step0_ann_p10']:.4f}/yr)."
        ),
        metrics={
            "cpcv_paths_clear": f"{recomp['paths_clear_0541']}/{recomp['paths_counted']}",
            "cpcv_p10_wr": round(recomp["p10_wr"], 4),
            "cpcv_mean_wr": round(recomp["mean_wr"], 4),
            "cpcv_p10_ev": round(recomp["g5_prim_p10_ev"], 4),
            "cpcv_mean_ev": round(recomp["g5_prim_mean_ev"], 4),
            "cpcv_p10_ev_at_1818": round(recomp["g5_step0_p10_ev"], 4),
            "annual_floor_log_growth_p10": round(recomp["g5_step0_ann_p10"], 4),
            "decision5_per_trade_15m_payout_reading": "unavailable",
            "est_trades_per_year": recomp["est_trades_per_year"],
        },
        source_script="scripts/certify_sota_audnzd_m15.py",
        weights_arrays=arrays,
        contract_family="risefall",
        drop_ny_16h=False,
        payout_edge_margin=PAYOUT_EDGE_MARGIN,
        min_payout_ratio=MIN_PAYOUT_RATIO,
        parity_check_df=parity_df,
        parity_expected_probs=parity_probs,
        allow_overwrite=allow_overwrite,
        repo_root=repo_root,
    )
    print(f"[certify_audnzd_ens30] Froze verified {BOOK_ID} -> {book_dir}", flush=True)
    return book_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="Freeze AUDNZD.sota_ens30_m15_up.v1 into books/ and SOTA_INDEX.json if all gates pass")
    ap.add_argument("--freeze-from-verified-dossier", default=None, help="Verify an existing PASS dossier (recomputing all gates from raw records) + DEV pins, refit deterministic final model, and freeze")
    ap.add_argument("--expected-dossier-sha256", default=None, help="Expected 64-hex SHA-256 of the verified dossier JSON")
    ap.add_argument("--allow-overwrite", action="store_true", help="Allow overwriting existing book dir during freeze")
    ap.add_argument("--workers", type=int, default=12, help="Parallel worker count across CPCV, stability, and G4 cells")
    ap.add_argument("--dossier-out", default=None, help="Optional custom output path for dossier JSON")
    args = ap.parse_args()
    if args.freeze_from_verified_dossier:
        if not args.expected_dossier_sha256:
            raise SotaBookError("--freeze-from-verified-dossier requires --expected-dossier-sha256 <64-hex>")
        book_dir = freeze_from_verified_dossier(
            Path(args.freeze_from_verified_dossier),
            expected_dossier_sha256=args.expected_dossier_sha256,
            allow_overwrite=bool(args.allow_overwrite),
        )
        print(json.dumps({"book_id": BOOK_ID, "frozen_dir": str(book_dir), "status": "FROZEN"}, indent=2))
        return 0
    res = run_certification(
        dossier_out_path=Path(args.dossier_out) if args.dossier_out else None,
        do_freeze=bool(args.freeze),
        allow_overwrite=bool(args.allow_overwrite),
        workers=int(args.workers),
    )
    print(
        json.dumps(
            {
                "book_id": res["book_id"],
                "verdict": res["verdict"],
                "all_5_gates_passed": res["all_5_gates_passed"],
                "moved_up_rate": res["moved_up_rate"],
                "tie_rate": res["tie_rate"],
                "G1_p10_wr": res["G1_cpcv"]["p10_wr"],
                "G1_mean_wr": res["G1_cpcv"]["mean_wr"],
                "G1_paths_clear": f"{res['G1_cpcv']['paths_clear_0541']}/{res['G1_cpcv']['paths_counted']}",
                "seed_stability_disjoint_30_59": res["seed_stability_disjoint_30_59"],
                "frozen_2025_to_2026": res["frozen_2025_to_2026_oos"],
                "G2_mean_excess": res["G2_placebo"]["mean_excess_hour_vol"],
                "G3_d4_p10_wr": res["G3_entry_delay"]["d4_p10_wr"],
                "G3_d29_p10_wr": res["G3_entry_delay"]["d29_p10_wr"],
                "G4_rank": res["G4_sign_null"]["real_p10_rank"],
                "G4_null_max_p10": res["G4_sign_null"]["null_max_p10"],
                "G5_p10_ev_180": res["G5_payout"]["p10_ev"],
                "G5_g_star_p10_1818": res["G5_payout"]["annual_floor_log_growth_path_p10"],
                "final_platt_coef": res["final_fit"]["platt_calibration"]["UP"]["coef"],
                "final_val_halves": res["final_fit"]["val_halves"],
            },
            indent=2,
        )
    )
    return 0 if res["all_5_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
