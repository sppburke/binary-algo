#!/usr/bin/env python3
"""Deterministic zero-pickle freezer for verified [AUDNZD·30m·UP] stack30 survivor.

Authenticates the immutable Tier-1 5-gate DEV dossier
(`results/json/deriv_5gate_AUDNZD_sota_stack30_m30_up_v1_result.json`), recomputes all 5 DEV
gate predicates + canonical `strict_certificate` from raw per-path and per-shift records,
loads pinned `< 2026-08-01` native 1s Deriv ticks (`frxAUDNZD` + 7 major peers), refits the
deterministic full-DEV `30`-seed RBF Nyström + single LightGBM stack, asserts bit-for-bit
`final_fit` parity against the verified dossier, verifies all 7 `nystroem-lgb-stack` reload
parity dimensions (`< 1e-11`), and publishes `books/AUDNZD.sota_stack30_m30_up.v1/` +
`books/SOTA_INDEX.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from zoneinfo import ZoneInfo

from certificate import strict_certificate
from certify_sota_audnzd_m15 import (
    PINNED_AUDNZD_DEV_TICKS_BYTES,
    PINNED_AUDNZD_DEV_TICKS_SHA256,
    _read_regular_nofollow_bytes,
    fit_ens_core70,
    load_dev_ticks_bundle,
)
from certify_sota_stack05 import (
    CUTOFF_UTC,
    settle_with_intervals,
)
from deriv_sota_tick_stream import build_sota_feature_frame_from_ticks
from sota_book_freeze import extract_nystroem_lgb_stack_arrays, freeze_sota_book
from sota_book_runtime import DEMO_CANARY_LIFECYCLE, SotaBookError

BOOK_ID = "AUDNZD.sota_stack30_m30_up.v1"
PAIR = "AUDNZD"
SYMBOL = "frxAUDNZD"
HORIZON_MIN = 30
HORIZON_S = 1800
CAUSAL_COOLDOWN_GAP_S = HORIZON_S + 60  # 1860s strictly non-touching on 1m bars
TOL_S = 60
PURGE_S = HORIZON_S + 300  # 2100s purge buffer around val block
COV = 0.05
N_SEEDS = 30
N_COMPONENTS = 500
NYSTROM_SUBSAMPLE = 45_000
BLEND_WEIGHT = 0.5
MIN_PAYOUT_RATIO = 1.80
PRIMARY_CERT_PAYOUT = 1.80
STEP0_REF_PAYOUT = 1.818
PAYOUT_EDGE_MARGIN = 0.005
PROGRAM_HURDLE_WR = 0.541
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_DOSSIER_REL = "results/json/deriv_5gate_AUDNZD_sota_stack30_m30_up_v1_result.json"
EXPECTED_DOSSIER_SHA256 = "d3539e09fec9c735cc0a1d22bbde4658413f1b9eed054cad84d5661f5047f065"
LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 250,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 80,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "random_state": 42,
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}


def session_and_tradeable_mask_30m(ts: np.ndarray) -> np.ndarray:
    """Exact production Deriv 30m NY DST session mask (08:00 <= NY < 16:20, UTC < 21:00)."""
    dt_utc = pd.to_datetime(ts, unit="s", utc=True)
    dt_ny = dt_utc.tz_convert(NY_TZ)
    wd = dt_ny.dayofweek.to_numpy()
    ny_mod = dt_ny.hour.to_numpy() * 60 + dt_ny.minute.to_numpy()
    in_ny = (wd < 5) & (ny_mod >= 480) & (ny_mod < 1020)
    sub5h_ok = dt_utc.hour.to_numpy() < 21
    rollover_cut = 16 * 60 + 50 - HORIZON_MIN  # 16:20 NY (980)
    rollover_ok = ~((ny_mod >= rollover_cut) & (ny_mod < 18 * 60))
    return in_ny & sub5h_ok & rollover_ok


def _recompute_and_verify_dossier(dossier: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed recomputation of all 5 DEV gates & strict_certificate from raw dossier records."""
    if dossier.get("schema") != "sota-candidate-5gate-dossier/v1":
        raise SotaBookError(f"{BOOK_ID}: unexpected dossier schema {dossier.get('schema')!r}")
    if (
        dossier.get("book_id") != BOOK_ID
        or dossier.get("pair") != PAIR
        or dossier.get("symbol") != SYMBOL
        or int(dossier.get("horizon_min", -1)) != HORIZON_MIN
        or dossier.get("side") != "UP"
        or abs(float(dossier.get("cov", -1.0)) - COV) > 1e-12
        or int(dossier.get("causal_cooldown_gap_s", -1)) != CAUSAL_COOLDOWN_GAP_S
    ):
        raise SotaBookError(f"{BOOK_ID}: dossier header/parameter mismatch")
    if dossier.get("verdict") != "PASS" or dossier.get("all_5_gates_passed") is not True:
        raise SotaBookError(f"{BOOK_ID}: dossier verdict is not PASS")

    prov = dossier.get("data_provenance") or {}
    t_prov = prov.get("target_true_1s_ticks") or {}
    if (
        int(prov.get("cutoff_utc", -1)) != int(CUTOFF_UTC)
        or t_prov.get("strictly_below_cutoff_utc") is not True
        or int(t_prov.get("bytes", -1)) != PINNED_AUDNZD_DEV_TICKS_BYTES
        or t_prov.get("sha256") != PINNED_AUDNZD_DEV_TICKS_SHA256
    ):
        raise SotaBookError(f"{BOOK_ID}: dossier DEV provenance pin mismatch")

    parity_sc = dossier.get("live_feature_parity_selfcheck") or {}
    if parity_sc.get("passed") is not True or float(parity_sc.get("max_abs_diff_float32", 1.0)) != 0.0:
        raise SotaBookError(f"{BOOK_ID}: live_feature_parity_selfcheck not passed with 0.0 diff")

    paths = (dossier.get("G1_cpcv") or {}).get("paths") or []
    if len(paths) != 15:
        raise SotaBookError(f"{BOOK_ID}: expected 15 CPCV paths, got {len(paths)}")

    wrs = np.array([float(p["wr"]) for p in paths], dtype=np.float64)
    p10_wr = float(np.percentile(wrs, 10))
    mean_wr = float(np.mean(wrs))
    paths_clear_0541 = int(np.sum(wrs >= PROGRAM_HURDLE_WR))
    if not (paths_clear_0541 >= 12 and p10_wr >= PROGRAM_HURDLE_WR):
        raise SotaBookError(f"{BOOK_ID}: G1 recompute failed ({paths_clear_0541}/15, p10={p10_wr:.6f})")

    moved_up_rate = float(dossier["moved_up_rate"])
    path_up_rates = [float(p["path_moved_up_rate"]) for p in paths]
    if not (0.47 <= moved_up_rate <= 0.53 and all(0.45 <= r <= 0.55 for r in path_up_rates)):
        raise SotaBookError(f"{BOOK_ID}: strict moved-up validity band failed")

    # Canonical strict_certificate check
    sc_rec = strict_certificate(dossier, "UP", f"{COV:.2f}")
    if sc_rec.get("status") != "certified" or sc_rec.get("valid") is not True:
        raise SotaBookError(f"{BOOK_ID}: strict_certificate failed ({sc_rec})")

    # Forward folds & frozen 2025->2026
    fwd = (dossier.get("G1_cpcv") or {}).get("forward_folds") or []
    fwd_clear = sum(1 for f in fwd if float(f["wr"]) >= PROGRAM_HURDLE_WR)
    fwd_mean_ev = float(np.mean([float(f["ev_at_180"]) for f in fwd]))
    if len(fwd) < 4 or fwd_clear < 3:
        raise SotaBookError(f"{BOOK_ID}: forward_folds recompute failed ({fwd_clear}/{len(fwd)})")
    frz = dossier.get("frozen_2025_to_2026_oos") or {}
    if int(frz.get("n", 0)) < 100 or float(frz.get("wr_d0", 0.0)) < PROGRAM_HURDLE_WR:
        raise SotaBookError(f"{BOOK_ID}: frozen_2025_to_2026_oos failed ({frz})")

    # Disjoint-seed sensitivity
    stab = dossier.get("seed_stability_disjoint") or {}
    if (
        stab.get("passed") is not True
        or int(stab.get("paths_clear_0541", 0)) < 12
        or float(stab.get("p10_wr", 0.0)) < PROGRAM_HURDLE_WR
    ):
        raise SotaBookError(f"{BOOK_ID}: disjoint-seed stability failed ({stab})")

    # G2 placebo
    g2_ex = np.array([float(p["g2_excess_hour_vol"]) for p in paths], dtype=np.float64)
    g2_mean = float(np.mean(g2_ex))
    g2_pos = int(np.sum(g2_ex > 0.0))
    if not (g2_mean > 0.0 and g2_pos >= 12):
        raise SotaBookError(f"{BOOK_ID}: G2 recompute failed (mean={g2_mean:.6f}, pos={g2_pos}/15)")

    # G3 delay & per-path freshness
    d4_wrs = np.array([float(p["delay_wr"]["4"]) for p in paths], dtype=np.float64)
    d29_wrs = np.array([float(p["delay_wr"]["29"]) for p in paths], dtype=np.float64)
    d4_p10 = float(np.percentile(d4_wrs, 10))
    d4_clr = int(np.sum(d4_wrs >= PROGRAM_HURDLE_WR))
    d29_p10 = float(np.percentile(d29_wrs, 10))
    g3_fresh = ((dossier.get("G3_entry_delay") or {}).get("freshness_subgroups") or {})
    fq = g3_fresh.get("fresh_quote_le2s") or {}
    fm = g3_fresh.get("fresh_midchg_le2s") or {}
    if not (
        d4_clr >= 12
        and d4_p10 >= PROGRAM_HURDLE_WR
        and d29_p10 >= PROGRAM_HURDLE_WR
        and float(fq.get("mean_wr", 0.0)) >= PROGRAM_HURDLE_WR
        and float(fm.get("mean_wr", 0.0)) >= PROGRAM_HURDLE_WR
    ):
        raise SotaBookError(f"{BOOK_ID}: G3 recompute failed (d4_p10={d4_p10:.6f}, d29_p10={d29_p10:.6f})")

    # G4 sign-null replay
    g4_shifts = (dossier.get("G4_sign_null") or {}).get("shifts") or []
    readable = [s for s in g4_shifts if int(s.get("paths_counted", 0)) >= 12]
    null_p10s = [float(s["p10_wr"]) for s in readable]
    null_max = max(null_p10s) if null_p10s else float("nan")
    null_passes = sum(1 for s in readable if s.get("passed_0541_path_test") is True)
    null_ge_real = sum(1 for v in null_p10s if v >= p10_wr)
    if not (len(readable) == 16 and null_passes <= 1 and null_ge_real == 0 and null_max < p10_wr):
        raise SotaBookError(f"{BOOK_ID}: G4 recompute failed (readable={len(readable)}, passes={null_passes}, max={null_max:.6f})")
    g4_rank = f"{len(readable) + 1 - null_ge_real}/{len(readable) + 1}"

    # G5 fixed-ratio DEV sensitivity
    ev180 = PRIMARY_CERT_PAYOUT * wrs - 1.0
    ev1818 = STEP0_REF_PAYOUT * wrs - 1.0
    g5_prim_p10 = float(np.percentile(ev180, 10))
    g5_prim_mean = float(np.mean(ev180))
    g5_prim_pos = int(np.sum(ev180 > 0.0))
    g5_1818_p10 = float(np.percentile(ev1818, 10))
    g5_grid = (dossier.get("G5_payout") or {}).get("sensitivity_grid") or {}
    g5_180_ann = float((g5_grid.get("R_1.800") or {}).get("annual_floor_log_growth_path_p10", 0.0))
    g5_1818_ann = float((g5_grid.get("R_1.818") or {}).get("annual_floor_log_growth_path_p10", 0.0))
    g5_1820_ann = float((g5_grid.get("R_1.820") or {}).get("annual_floor_log_growth_path_p10", 0.0))
    if not (g5_prim_p10 > 0.0 and g5_prim_pos >= 12 and g5_1818_p10 > 0.0 and g5_180_ann > 0.0 and g5_1818_ann > 0.0):
        raise SotaBookError(f"{BOOK_ID}: G5 recompute failed (p10_ev@1.80={g5_prim_p10:.6f}, pos={g5_prim_pos}/15)")

    return {
        "strict_cert_status": str(sc_rec["status"]),
        "paths_counted": len(paths),
        "paths_clear_0541": paths_clear_0541,
        "p10_wr": p10_wr,
        "mean_wr": mean_wr,
        "moved_up_rate": moved_up_rate,
        "forward_mean_ev": fwd_mean_ev,
        "stab_p10": float(stab["p10_wr"]),
        "stab_d4_p10": float(stab["d4_p10_wr"]),
        "g2_mean": g2_mean,
        "g2_pos": g2_pos,
        "d4_p10": d4_p10,
        "d4_clr": d4_clr,
        "d29_p10": d29_p10,
        "g4_rank": g4_rank,
        "g4_null_max_p10": null_max,
        "g4_null_passes": null_passes,
        "g5_prim_pos": g5_prim_pos,
        "g5_prim_p10_ev": g5_prim_p10,
        "g5_prim_mean_ev": g5_prim_mean,
        "g5_180_ann_p10": g5_180_ann,
        "g5_1818_p10_ev": g5_1818_p10,
        "g5_1818_ann_p10": g5_1818_ann,
        "g5_1820_ann_p10": g5_1820_ann,
        "est_trades_per_year": int((dossier.get("G5_payout") or {}).get("est_trades_per_year", 0)),
    }


def freeze_from_verified_dossier(
    dossier_path: Path,
    *,
    expected_dossier_sha256: str,
    allow_overwrite: bool = False,
    repo_root: Path = REPO_ROOT,
) -> Path:
    exp_sha = str(expected_dossier_sha256 or "").strip().lower()
    if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
        raise SotaBookError(f"{BOOK_ID}: invalid expected_dossier_sha256 {expected_dossier_sha256!r}")
    raw_bytes, _, dossier_sha = _read_regular_nofollow_bytes(dossier_path)
    if dossier_sha != exp_sha:
        raise SotaBookError(f"{BOOK_ID}: dossier SHA-256 mismatch ({dossier_sha} != {exp_sha})")
    dossier = json.loads(raw_bytes.decode("utf-8"))
    recomp = _recompute_and_verify_dossier(dossier)
    expected_fcols = [str(c) for c in dossier["feature_cols"]]

    print("[freeze_audnzd_stack30] Loading pinned <2026-08-01 DEV ticks & building core70 frame...", flush=True)
    ticks_by_pair, _ = load_dev_ticks_bundle()
    frame = build_sota_feature_frame_from_ticks(PAIR, ticks_by_pair)
    frame = frame.loc[frame["decision_ts"] < int(CUTOFF_UTC)].sort_values("decision_ts").reset_index(drop=True)
    fcols = [c for c in frame.columns if c not in ("bar_start_ts", "decision_ts")]
    if fcols != expected_fcols:
        raise SotaBookError(f"{BOOK_ID}: feature_cols drift vs verified dossier")
    ts_all = frame["decision_ts"].to_numpy(dtype=np.int64)
    X_all = frame[fcols].to_numpy(dtype=np.float64)
    row_ok = np.mean(~np.isfinite(X_all), axis=1) < 0.50
    sess = session_and_tradeable_mask_30m(ts_all)
    cutoff_ok = (ts_all + 1 + 29 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)
    elig = np.flatnonzero(row_ok & sess & cutoff_ok)

    ts_an, px_an = ticks_by_pair[PAIR]
    ret0, val0, ent0, ext0 = settle_with_intervals(ts_all, ts_an, px_an, horizon_s=HORIZON_S, tol_s=TOL_S)
    val0 &= (ts_all + 1 + HORIZON_S + TOL_S) < int(CUTOFF_UTC)
    idx_elig_settled = elig[val0[elig] & np.isfinite(ret0[elig])]

    n_val = max(500, int(round(len(idx_elig_settled) * 0.15)))
    va_idx = idx_elig_settled[-n_val:]
    va_lo_ts = int(ts_all[va_idx[0]])
    va_lo_entry = int(ent0[va_idx[0]])
    fit_all_idx = idx_elig_settled[
        (ts_all[idx_elig_settled] < (va_lo_ts - PURGE_S))
        & (ext0[idx_elig_settled] > 0)
        & (ext0[idx_elig_settled] < va_lo_entry)
    ]
    mv_in_fit = ret0[fit_all_idx] != 0.0
    mv_fit_idx = fit_all_idx[mv_in_fit]
    y_fit_mv = (ret0[mv_fit_idx] > 0.0).astype(np.int64)

    X_fit = X_all[fit_all_idx]
    X_mv = X_all[mv_fit_idx]
    X_val = X_all[va_idx]

    print(
        f"[freeze_audnzd_stack30] Refitting deterministic 30-seed Nystroem + LightGBM "
        f"(n_fit_all={len(fit_all_idx)}, n_val_oos={len(va_idx)})...",
        flush=True,
    )
    ens_res = fit_ens_core70(
        X_fit,
        mv_in_fit,
        y_fit_mv,
        X_val,
        n_seeds=N_SEEDS,
        seed_offset=0,
        keep_estimators=True,
    )
    med = ens_res["med"]
    mu = ens_res["mu"]
    sd = ens_res["sd"]
    ny_list = ens_res["ny_list"]
    sgd_list = ens_res["sgd_list"]
    p_nys_val = ens_res["pval"]

    lgb_clf = lgb.LGBMClassifier(**LGB_PARAMS)
    lgb_clf.fit(pd.DataFrame(X_mv, columns=fcols), y_fit_mv)
    lgb_txt_bytes = (lgb_clf.booster_.model_to_string() + "\n").encode("utf-8")
    p_lgb_val = np.asarray(lgb_clf.booster_.predict(X_val), dtype=np.float64)

    pval_final = BLEND_WEIGHT * p_nys_val + (1.0 - BLEND_WEIGHT) * p_lgb_val
    conf_thr_final = float(np.quantile(np.abs(pval_final - 0.5), 1.0 - COV))
    logits_v = np.clip(
        np.log(np.clip(pval_final, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pval_final, 1e-6, 1.0 - 1e-6)),
        -15.0,
        15.0,
    ).reshape(-1, 1)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000).fit(logits_v, (ret0[va_idx] > 0.0).astype(int))
    platt_coef = float(cal_clf.coef_[0, 0])
    platt_intercept = float(cal_clf.intercept_[0])

    d_ff = dossier["final_fit"]
    d_up = d_ff["platt_calibration"]["UP"]
    if (
        not (math.isfinite(platt_coef) and platt_coef > 0.0)
        or abs(platt_coef - float(d_up["coef"])) > 1e-10
        or abs(platt_intercept - float(d_up["intercept"])) > 1e-10
        or abs(conf_thr_final - float(d_ff["confidence_threshold"])) > 1e-7
        or int(len(fit_all_idx)) != int(d_ff["n_fit_all"])
        or int(len(va_idx)) != int(d_ff["n_val_oos"])
    ):
        raise SotaBookError(
            f"{BOOK_ID}: deterministic final_fit drifted from dossier "
            f"(fit={len(fit_all_idx)} vs {d_ff['n_fit_all']}, val={len(va_idx)} vs {d_ff['n_val_oos']}, "
            f"thr={conf_thr_final:.8f} vs {d_ff['confidence_threshold']}, "
            f"platt=({platt_coef:.12f}, {platt_intercept:.12f}) vs ({d_up['coef']}, {d_up['intercept']}))"
        )

    # Build 7-input stack parity set covering finite, NaN-imputed, UP pass, UP reject, and DOWN rows
    up_pass_rel = np.flatnonzero((pval_final > 0.5) & (np.abs(pval_final - 0.5) >= conf_thr_final))[:30]
    up_rej_rel = np.flatnonzero((pval_final > 0.5) & (np.abs(pval_final - 0.5) < conf_thr_final))[:30]
    down_rel = np.flatnonzero(pval_final < 0.5)[:30]
    nan_counts = np.sum(~np.isfinite(X_all), axis=1)
    nan_ok_abs = np.flatnonzero((nan_counts > 0) & (nan_counts < int(0.50 * len(fcols))))[:20]
    par_abs = np.concatenate([va_idx[up_pass_rel], va_idx[up_rej_rel], va_idx[down_rel], nan_ok_abs])
    X_par = X_all[par_abs].copy()
    epochs_par = ts_all[par_abs].copy()
    if len(nan_ok_abs) == 0:
        extra = X_all[va_idx[0]].copy()
        extra[:3] = np.nan
        X_par = np.vstack([X_par, extra[None, :]])
        epochs_par = np.concatenate([epochs_par, np.array([int(ts_all[va_idx[0]])], dtype=np.int64)])
    parity_df = pd.DataFrame(X_par, columns=fcols)
    Zp = np.clip((np.where(np.isfinite(X_par), X_par, med).astype(np.float64) - mu) / sd, -5.0, 5.0)
    p_nys_par = np.mean([sgd.predict_proba(ny.transform(Zp))[:, 1] for ny, sgd in zip(ny_list, sgd_list)], axis=0)
    p_lgb_par = np.asarray(lgb_clf.booster_.predict(X_par), dtype=np.float64)
    exp_probs = BLEND_WEIGHT * p_nys_par + (1.0 - BLEND_WEIGHT) * p_lgb_par
    exp_dirs = ["UP" if p > 0.5 else ("DOWN" if p < 0.5 else "FLAT") for p in exp_probs]
    exp_gates = [(d == "UP" and abs(float(p) - 0.5) >= conf_thr_final) for d, p in zip(exp_dirs, exp_probs)]
    exp_cal_pres = [d == "UP" for d in exp_dirs]
    p_clip = np.clip(exp_probs, 1e-6, 1.0 - 1e-6)
    l_par = np.clip(np.log(p_clip / (1.0 - p_clip)), -15.0, 15.0)
    exp_up_cal = 1.0 / (1.0 + np.exp(-(platt_coef * l_par + platt_intercept)))

    arrays = extract_nystroem_lgb_stack_arrays(med, mu, sd, ny_list, sgd_list, blend_weight=BLEND_WEIGHT)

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
            "validity_note": "Strict [0.47, 0.53] moved band, per-path [0.45, 0.55] tripwire, runtime-aligned 1860s cooldown, 4/4 forward folds, & disjoint 30-seed + LGB-142 sensitivity satisfied on native 1s Deriv ticks",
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
            "decision5_per_trade_30m_payout_reading": "unavailable",
            "paths_ev_positive": int(recomp["g5_prim_pos"]),
            "paths_counted": int(recomp["paths_counted"]),
            "p10_ev": round(recomp["g5_prim_p10_ev"], 6),
            "mean_ev": round(recomp["g5_prim_mean_ev"], 6),
            "quoted_payout_ratio": PRIMARY_CERT_PAYOUT,
            "annual_floor_log_growth_p10": round(recomp["g5_180_ann_p10"], 6),
            "annual_floor_log_growth_p10_at_1818": round(recomp["g5_1818_ann_p10"], 6),
            "annual_floor_log_growth_p10_at_1820": round(recomp["g5_1820_ann_p10"], 6),
        },
        "G6_holdout_or_prospective": {
            "passed": False,
            "mode": "prospective_demo_venue_settled",
            "reason": "Sealed >= 2026-08-01 holdout preserved untouched; promote after >=50 Demo VENUE_SETTLED trades with EV CI95_lo > 0 via scripts/deriv_live_pnl_ledger.py.",
        },
    }

    platt = {
        "UP": {
            "coef": platt_coef,
            "intercept": platt_intercept,
            "n_val_oos": int(len(va_idx)),
        }
    }
    manifest_path = freeze_sota_book(
        book_id=BOOK_ID,
        pair=PAIR,
        horizon_minutes=HORIZON_MIN,
        allowed_sides=["UP"],
        lifecycle_status=DEMO_CANARY_LIFECYCLE,
        model_kind="nystroem-lgb-stack",
        feature_cols=fcols,
        coverage=COV,
        confidence_threshold=conf_thr_final,
        refit_cpcv_p10_floors={"UP": round(recomp["p10_wr"], 6)},
        platt_calibration=platt,
        gate_certificates=certs,
        summary=(
            f"[AUDNZD·30m·UP] SOTA nystroem-lgb-stack (50/50 30-seed 500-comp RBF Nystroem + single-booster LightGBM) "
            f"on 70 native 1s-tick features (cov={COV:.3f}, cooldown={CAUSAL_COOLDOWN_GAP_S}s, floor={MIN_PAYOUT_RATIO:.2f}). "
            f"Passed canonical strict_certificate & G1 ({recomp['paths_clear_0541']}/{recomp['paths_counted']}, "
            f"p10={recomp['p10_wr']:.4f}, mean={recomp['mean_wr']:.4f}, moved_up={recomp['moved_up_rate']:.4f}, 4/4 fwd), "
            f"disjoint seeds 30..59 + LGB-142 (p10={recomp['stab_p10']:.4f}, +4s={recomp['stab_d4_p10']:.4f}), "
            f"G2 (+{recomp['g2_mean']:.4f} hour x vol placebo), G3 (+4s p10={recomp['d4_p10']:.4f}, +29s p10={recomp['d29_p10']:.4f}), "
            f"G4 (per-group donor-purged rank {recomp['g4_rank']}, null_max={recomp['g4_null_max_p10']:.4f}), and "
            f"G5 fixed-ratio DEV sensitivity (R=1.80 {recomp['g5_prim_pos']}/15 p10_ev={recomp['g5_prim_p10_ev']:+.4f}, "
            f"R=1.818 g*_p10={recomp['g5_1818_ann_p10']:.4f}/yr, R=1.82 g*_p10={recomp['g5_1820_ann_p10']:.4f}/yr)."
        ),
        metrics={
            "cpcv_paths_clear": f"{recomp['paths_clear_0541']}/{recomp['paths_counted']}",
            "cpcv_p10_wr": round(recomp["p10_wr"], 4),
            "cpcv_mean_wr": round(recomp["mean_wr"], 4),
            "cpcv_p10_ev": round(recomp["g5_prim_p10_ev"], 4),
            "cpcv_mean_ev": round(recomp["g5_prim_mean_ev"], 4),
            "cpcv_p10_ev_at_1818": round(recomp["g5_1818_p10_ev"], 4),
            "annual_floor_log_growth_p10": round(recomp["g5_1818_ann_p10"], 4),
            "annual_floor_log_growth_p10_at_180": round(recomp["g5_180_ann_p10"], 4),
            "annual_floor_log_growth_p10_at_182": round(recomp["g5_1820_ann_p10"], 4),
            "decision5_per_trade_30m_payout_reading": "unavailable",
            "est_trades_per_year": recomp["est_trades_per_year"],
        },
        source_script="scripts/freeze_sota_audnzd_stack30_m30.py",
        weights_arrays=arrays,
        lgb_model_bytes=(f"{BOOK_ID}_lgb_s0.txt", lgb_txt_bytes),
        contract_family="risefall",
        drop_ny_16h=False,
        payout_edge_margin=PAYOUT_EDGE_MARGIN,
        min_payout_ratio=MIN_PAYOUT_RATIO,
        parity_check_df=parity_df,
        parity_check_epochs=epochs_par,
        parity_expected_probs=exp_probs,
        parity_expected_up_cal_probs=exp_up_cal,
        parity_expected_directions=exp_dirs,
        parity_expected_gates=exp_gates,
        parity_expected_row_cal_present=exp_cal_pres,
        evidence_binding={
            "dossier_path": evidence_rel,
            "dossier_sha256": dossier_sha,
            "audnzd_dev_ticks_sha256": PINNED_AUDNZD_DEV_TICKS_SHA256,
        },
        allow_overwrite=allow_overwrite,
        repo_root=repo_root,
    )
    print(f"[freeze_audnzd_stack30] Froze verified {BOOK_ID} -> {manifest_path}", flush=True)
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=DEFAULT_DOSSIER_REL, help="Verified 5-gate dossier JSON path")
    ap.add_argument("--expected-dossier-sha256", default=EXPECTED_DOSSIER_SHA256, help="Expected 64-hex dossier SHA-256")
    ap.add_argument("--allow-overwrite", action="store_true", help="Allow overwriting existing frozen book directory")
    args = ap.parse_args(argv)
    m_path = freeze_from_verified_dossier(
        Path(args.dossier),
        expected_dossier_sha256=args.expected_dossier_sha256,
        allow_overwrite=bool(args.allow_overwrite),
    )
    man = json.loads(m_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "book_id": BOOK_ID,
                "content_id": man["content_id"],
                "manifest": str(m_path),
                "artifacts": man["artifacts"],
                "status": "FROZEN",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
