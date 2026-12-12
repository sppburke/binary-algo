"""Deriv SOTA 1-second tick stream & zero-drift live feature builder.

Sibling to scripts/deriv_market_stream.py and scripts/live_features.py (both kept
byte-frozen for evidence/objects and PARITY_TRACKED_PATHS seals).

Calls scripts/deriv_dataset.py (`minute_bars`, `own_features`, `cross_features`)
directly on 1-second mid ticks so live feature vectors (`n`, `nchg`, `activity_*`,
`ticks_per_bar_15m`, `ret_*`, `rv_*`, `rangepos_*`, `x_<PAIR>_ret_*`, `x_<PAIR>_stale_s`,
`x_usd_weak_15m`) are float32-identical to the CPCV certification dataset (`dataset_dev_v0.1`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
import pandas as pd

import deriv_dataset as dd
from deriv_async_client import DerivAsyncClient
from deriv_client import PUBLIC_WS_URL, DerivAPIError
from deriv_runtime_core_v2 import SOTA_DERIV_SYMBOLS, JsonlLogger, assert_non_us_deriv_host

HistoryRequestFn = Callable[[dict[str, Any], float], Awaitable[dict[str, Any]]]

MAJORS: tuple[str, ...] = tuple(dd.PAIRS)
DEFAULT_RING_SECONDS = 345_600  # 96h of 1s ticks (~2.8 MB/pair) spans 48h FX weekends + 1440m lookbacks
DEFAULT_WARMUP_MIN_BARS = 1_600
WARMUP_CANONICAL_PAGE_S = 999  # One quote per second stays below the 1,000-quote saturation threshold.
DEFAULT_SOTA_TICK_STORE = Path("deriv_data/sota_ticks_1s")

MICRO1S_FEATURE_COLS: tuple[str, ...] = (
    "m1s_imb_1m",
    "m1s_imb_5m",
    "m1s_imb_15m",
    "m1s_imb_60m",
    "m1s_hawkes_diff_30s",
    "m1s_hawkes_ratio_30s",
    "m1s_hawkes_diff_3m",
    "m1s_hawkes_ratio_3m",
    "m1s_hawkes_diff_15m",
    "m1s_hawkes_ratio_15m",
    "m1s_tickclock_sgn_30",
    "m1s_tickclock_sgn_120",
    "m1s_tickclock_sgn_600",
    "m1s_act_ratio_5_60",
    "m1s_chg_density_15m",
    "m1s_levy_area_15m",
    "m1s_levy_area_60m",
    "m1s_imb_accel_5_60",
)
MICRO1S_FEATURE_SET: frozenset[str] = frozenset(MICRO1S_FEATURE_COLS)

TRIBASIS_TARGETS: tuple[str, ...] = ("USDJPY", "AUDNZD", "AUDJPY")
_TRIBASIS_USD_SIGN: dict[str, int] = {p: (1 if p.startswith("USD") else -1) for p in MAJORS}
_TRIBASIS_FLOW_TAGS: tuple[str, ...] = ("imb_1m", "imb_5m", "imb_15m", "hawkes_diff_3m")
_TRIBASIS_BASIS_COLS: tuple[str, ...] = (
    "tri_basis",
    "tri_basis_mean_1m",
    "tri_basis_mean_5m",
    "tri_basis_mean_15m",
    "tri_basis_z_15m",
    "tri_basis_z_60m",
    "tri_basis_delta_1m",
    "tri_basis_delta_5m",
    "tri_basis_maxabs_5m",
)
_TRIBASIS_INDEX_COLS: tuple[str, ...] = tuple(f"tri_jpy_exjpy_usd_index_gap_{w}m" for w in (1, 5, 15, 60))
_TRIBASIS_LEG_COLS: tuple[str, ...] = tuple(
    f"tri_usd_signed_{p}_{tag}" for p in MAJORS for tag in _TRIBASIS_FLOW_TAGS
)
_TRIBASIS_DIVERGENCE_COLS: tuple[str, ...] = tuple(
    f"tri_{kind}_{tag}" for kind in ("own", "implied", "implied_minus_own") for tag in _TRIBASIS_FLOW_TAGS
)
_TRIBASIS_BASKET_COLS: tuple[str, ...] = tuple(
    f"tri_usd_basket_{kind}_{w}m"
    for kind in ("mean", "breadth", "dispersion", "lagged_minus_own")
    for w in (1, 5, 15)
)
TRIANGULAR_BASKET_FEATURE_COLS: tuple[str, ...] = (
    _TRIBASIS_BASIS_COLS
    + _TRIBASIS_INDEX_COLS
    + _TRIBASIS_LEG_COLS
    + _TRIBASIS_DIVERGENCE_COLS
    + _TRIBASIS_BASKET_COLS
)
TRIANGULAR_BASKET_FEATURE_SET: frozenset[str] = frozenset(TRIANGULAR_BASKET_FEATURE_COLS)
_TRIBASIS_EPS = 1e-9


def required_tribasis_pairs(target_pair: str) -> tuple[str, ...]:
    """Return exact tick streams required by triangular/basket features for target_pair."""
    tgt = str(target_pair).upper()
    if tgt not in TRIBASIS_TARGETS:
        raise SotaFeatureError(f"{tgt}: triangular-basis features unsupported for pair")
    return (*MAJORS, "AUDNZD" if tgt == "AUDNZD" else "AUDJPY")


def required_pairs_for_features(
    target_pair: str,
    feature_cols: list[str] | tuple[str, ...] | None = None,
    *,
    include_tribasis: bool = False,
) -> tuple[str, ...]:
    """Return ordered unique tick pairs required to score target_pair with feature_cols."""
    tgt = str(target_pair).upper()
    need_tri = bool(include_tribasis) or bool(
        feature_cols is not None and any(c in TRIANGULAR_BASKET_FEATURE_SET for c in feature_cols)
    )
    if need_tri:
        return required_tribasis_pairs(tgt)
    return tuple(MAJORS) if tgt in MAJORS else (*MAJORS, tgt)


def _tribasis_log_asof(ts: np.ndarray, px: np.ndarray, grid: np.ndarray) -> np.ndarray:
    i = np.searchsorted(ts, grid, side="left") - 1
    out = np.full(len(grid), np.nan)
    ok = i >= 0
    if ok.any():
        p = px[i[ok]]
        if not np.all(np.isfinite(p) & (p > 0.0)):
            raise SotaFeatureError("nonpositive/nonfinite historical tick price in triangular basis")
        out[ok] = np.log(p)
    return out


def _tribasis_flow_minutes(ts: np.ndarray, px: np.ndarray, start: int, end: int) -> np.ndarray:
    """Minute imbalances and 90m causal FIR truncation of 3m half-life Hawkes signed intensity."""
    lo, hi = np.searchsorted(ts, [start, end], side="left")
    n = (end - start) // 60
    s = max(1, int(lo))
    if hi > s:
        prev, cur = px[s - 1 : hi - 1], px[s:hi]
        idx = (ts[s:hi] - start) // 60
        up = np.bincount(idx[cur > prev], minlength=n)
        dn = np.bincount(idx[cur < prev], minlength=n)
    else:
        up = np.zeros(n, dtype=np.int64)
        dn = np.zeros(n, dtype=np.int64)
    signed, changed = up - dn, up + dn
    cs, cc = np.r_[0, np.cumsum(signed)], np.r_[0, np.cumsum(changed)]
    hi_i = np.arange(1, n + 1)
    out = []
    for w in (1, 5, 15):
        low_i = np.maximum(0, hi_i - w)
        out.append((cs[hi_i] - cs[low_i]) / (cc[hi_i] - cc[low_i] + 1e-6))
    decay = 2.0 ** (-1.0 / 3.0)
    weights = (1.0 - decay) * decay ** np.arange(90)
    out.append(np.convolve(signed.astype(float), weights, mode="full")[:n])
    return np.column_stack(out)


def _tribasis_basis_features(b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    s = pd.Series(b)
    feats = [b[idx]]
    for w in (60, 300, 900):
        feats.append(s.rolling(w, min_periods=1).mean().to_numpy()[idx])
    for w in (900, 3600):
        r = s.rolling(w, min_periods=1)
        feats.append((b[idx] - r.mean().to_numpy()[idx]) / (r.std(ddof=0).to_numpy()[idx] + _TRIBASIS_EPS))
    for w in (60, 300):
        feats.append(b[idx] - b[idx - w])
    feats.append(s.abs().rolling(300, min_periods=1).max().to_numpy()[idx])
    return np.column_stack(feats)


def build_triangular_and_basket_1s_features(
    target_pair: str,
    target_ts: np.ndarray,
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[str]]:
    """Build strictly pre-close (tick_ts < decision_ts, side='left') 65-column triangular & basket features.

    Bit-exact shared implementation used by both live scoring (deriv_sota_tick_stream.py) and
    offline rolling refits (deriv_sota_rolling_refit.py), matching Idea 1 DEV 5-gate certification
    (Owner Decision 24 / Option 4).
    """
    target_u = str(target_pair).upper()
    need = required_tribasis_pairs(target_u)
    tgt = np.asarray(target_ts, dtype=np.int64)
    if tgt.ndim != 1 or np.any(tgt % 60) or np.any(tgt[1:] <= tgt[:-1]):
        raise SotaFeatureError("target_ts must be unique increasing UTC minute-close epochs")
    out = np.empty((len(tgt), len(TRIANGULAR_BASKET_FEATURE_COLS)), dtype=np.float64)
    if not len(tgt):
        return out, list(TRIANGULAR_BASKET_FEATURE_COLS)
    ticks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in need:
        if p not in ticks_by_pair:
            raise SotaFeatureError(f"{target_u}: missing required triangular-basis tick pair {p}")
        ts, px = ticks_by_pair[p]
        ts, px = np.asarray(ts, dtype=np.int64), np.asarray(px, dtype=np.float64)
        if ts.ndim != 1 or px.shape != ts.shape:
            raise SotaFeatureError(f"{p}: invalid tick shapes for triangular basis")
        # Exclude all decision-boundary and future ticks before any computation.
        hi = int(np.searchsorted(ts, tgt[-1], side="left"))
        ts, px = ts[:hi], px[:hi]
        if len(ts) >= 2 and np.any(ts[1:] < ts[:-1]):
            raise SotaFeatureError(f"{p}: ticks must be sorted for triangular basis")
        ticks[p] = (ts, px)

    days = tgt // 86400
    cuts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(tgt)]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        t = tgt[lo:hi]
        start = int(days[lo]) * 86400 - 7200
        end = int(t[-1])
        seconds = np.arange(start, end + 1, dtype=np.int64)
        ix = t - start
        mi = ix // 60 - 1  # minute bin ending at t, not starting at t
        logs = {p: _tribasis_log_asof(*ticks[p], seconds) for p in need}
        if target_u == "AUDJPY":
            basis = logs["AUDJPY"] - (logs["AUDUSD"] + logs["USDJPY"])
        elif target_u == "AUDNZD":
            basis = logs["AUDNZD"] - (logs["AUDUSD"] - logs["NZDUSD"])
        else:
            basis = logs["USDJPY"] - (logs["AUDJPY"] - logs["AUDUSD"])
        basis_x = _tribasis_basis_features(basis, ix)
        jpy_gap = []
        for w in (1, 5, 15, 60):
            prev = ix - w * 60
            jpy_r = logs["USDJPY"][ix] - logs["USDJPY"][prev]
            basket_r = np.mean(
                [_TRIBASIS_USD_SIGN[p] * (logs[p][ix] - logs[p][prev]) for p in MAJORS if p != "USDJPY"],
                axis=0,
            )
            jpy_gap.append(jpy_r - basket_r)
        del logs, seconds, basis
        flow = {p: _tribasis_flow_minutes(*ticks[p], start, end) for p in need}
        signed = np.stack([_TRIBASIS_USD_SIGN[p] * flow[p] for p in MAJORS], axis=1)  # minute x 7 x 4
        own = flow[target_u][mi]
        if target_u == "AUDJPY":
            implied = (flow["AUDUSD"][mi] + flow["USDJPY"][mi]) / 2.0
        elif target_u == "AUDNZD":
            implied = (flow["AUDUSD"][mi] - flow["NZDUSD"][mi]) / 2.0
        else:
            implied = signed[mi][:, [i for i, p in enumerate(MAJORS) if p != "USDJPY"]].mean(axis=1)
        basket = signed[:, :, :3]
        mean = basket.mean(axis=1)
        cur = basket[mi]
        sign = np.sign(mean[mi])
        breadth = ((np.sign(cur) == sign[:, None, :]) & (sign[:, None, :] != 0)).mean(axis=1)
        dispersion = cur.std(axis=1)
        lag_resid = np.column_stack([mean[mi - w, k] - own[:, k] for k, w in enumerate((1, 5, 15))])
        block = np.column_stack(
            [
                basis_x,
                *jpy_gap,
                signed[mi].reshape(len(t), -1),
                own,
                implied,
                implied - own,
                mean[mi],
                breadth,
                dispersion,
                lag_resid,
            ]
        )
        if np.isinf(block).any():
            raise SotaFeatureError(f"{target_u}: infinite triangular feature")
        out[lo:hi] = np.where(np.isnan(block), 0.0, block)
    return out, list(TRIANGULAR_BASKET_FEATURE_COLS)


def build_micro1s_features_strict_left(
    target_ts: np.ndarray,
    tick_ts: np.ndarray,
    tick_px: np.ndarray,
    ref_ret_1m: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Build strictly pre-close (tick_ts < target_ts, side='left') 1-second microstructure features.

    Bit-exact shared implementation used by both live scoring (deriv_sota_tick_stream.py) and
    offline rolling refits (deriv_sota_rolling_refit.py), matching DEV 5-gate strict-left
    certification (Owner Decision 21 / Phase 2A).
    """
    tgt = np.asarray(target_ts, dtype=np.int64)
    ts = np.asarray(tick_ts, dtype=np.int64)
    px = np.asarray(tick_px, dtype=np.float64)
    ret1 = np.asarray(ref_ret_1m, dtype=np.float64)
    n_t = len(ts)
    n_b = len(tgt)
    if n_b == 0:
        return np.empty((0, len(MICRO1S_FEATURE_COLS)), dtype=np.float64), list(MICRO1S_FEATURE_COLS)
    up_b = np.zeros(n_t, dtype=np.bool_)
    dn_b = np.zeros(n_t, dtype=np.bool_)
    if n_t >= 2:
        up_b[1:] = px[1:] > px[:-1]
        dn_b[1:] = px[1:] < px[:-1]
    dec_tick = (ts // 60) * 60 + 60
    if n_b == 1 or bool(np.all(tgt[1:] > tgt[:-1])):
        uniq_tgt = tgt
        inv_tgt = None
    else:
        uniq_tgt, inv_tgt = np.unique(tgt, return_inverse=True)
    n_u = len(uniq_tgt)
    idx = np.searchsorted(uniq_tgt, dec_tick)
    in_rng = idx < n_u
    valid = np.zeros(n_t, dtype=np.bool_)
    if np.any(in_rng):
        valid[in_rng] = uniq_tgt[idx[in_rng]] == dec_tick[in_rng]
    cnt_u = np.bincount(idx[valid], minlength=n_u).astype(np.float64)
    up_u = np.bincount(idx[valid & up_b], minlength=n_u).astype(np.float64)
    dn_u = np.bincount(idx[valid & dn_b], minlength=n_u).astype(np.float64)
    del dec_tick, idx, in_rng, valid
    if inv_tgt is None:
        up_m, dn_m, cnt_m = up_u, dn_u, cnt_u
    else:
        up_m, dn_m, cnt_m = up_u[inv_tgt], dn_u[inv_tgt], cnt_u[inv_tgt]
    sgn_m = up_m - dn_m
    chg_m = up_m + dn_m

    feats: list[np.ndarray] = []
    names: list[str] = []
    s_sgn, s_chg, s_cnt = pd.Series(sgn_m), pd.Series(chg_m), pd.Series(cnt_m)
    for w in (1, 5, 15, 60):
        feats.append(
            s_sgn.rolling(w, min_periods=1).sum().to_numpy()
            / (s_chg.rolling(w, min_periods=1).sum().to_numpy() + 1e-6)
        )
        names.append(f"m1s_imb_{w}m")
    s_up, s_dn = pd.Series(up_m), pd.Series(dn_m)
    for hl_min, tag in ((0.5, "30s"), (3.0, "3m"), (15.0, "15m")):
        lu = s_up.ewm(halflife=hl_min, adjust=False).mean().to_numpy()
        ld = s_dn.ewm(halflife=hl_min, adjust=False).mean().to_numpy()
        feats.append(lu - ld)
        names.append(f"m1s_hawkes_diff_{tag}")
        feats.append((lu - ld) / (lu + ld + 1e-6))
        names.append(f"m1s_hawkes_ratio_{tag}")

    # Strictly tick_ts < target_ts (side='left') so minute-boundary ticks never leak.
    nz_idx = np.flatnonzero(up_b | dn_b)
    nz_ts = ts[nz_idx]
    nz_sgn = up_b[nz_idx].astype(np.int8) - dn_b[nz_idx].astype(np.int8)
    del up_b, dn_b, nz_idx
    nz_cs = np.cumsum(nz_sgn, dtype=np.float64)
    del nz_sgn
    pos = np.searchsorted(nz_ts, tgt, side="left") - 1
    for k_ticks in (30, 120, 600):
        val = np.zeros(len(tgt), dtype=np.float64)
        ok_p = pos >= k_ticks
        if np.any(ok_p):
            p_ok = pos[ok_p]
            val[ok_p] = (nz_cs[p_ok] - nz_cs[p_ok - k_ticks]) / float(k_ticks)
        feats.append(val)
        names.append(f"m1s_tickclock_sgn_{k_ticks}")

    act5 = s_cnt.rolling(5, min_periods=1).mean().to_numpy()
    act60 = s_cnt.rolling(60, min_periods=1).mean().to_numpy() + 1e-6
    feats.append(act5 / act60)
    names.append("m1s_act_ratio_5_60")
    feats.append(
        s_chg.rolling(15, min_periods=1).sum().to_numpy()
        / (s_cnt.rolling(15, min_periods=1).sum().to_numpy() + 1e-6)
    )
    names.append("m1s_chg_density_15m")

    x_inc = sgn_m / (chg_m + 1.0)
    y_inc = np.where(np.isfinite(ret1), ret1, 0.0)
    x_lag = np.roll(x_inc, 1)
    x_lag[0] = 0.0
    y_lag = np.roll(y_inc, 1)
    y_lag[0] = 0.0
    levy_inc = pd.Series(x_lag * y_inc - y_lag * x_inc)
    for w in (15, 60):
        feats.append(levy_inc.rolling(w, min_periods=1).sum().to_numpy())
        names.append(f"m1s_levy_area_{w}m")

    feats.append(feats[1] - feats[3])
    names.append("m1s_imb_accel_5_60")
    return np.column_stack(feats), names


class SotaFeatureError(RuntimeError):
    pass


@dataclass(frozen=True)
class LiveSotaFeatureRow:
    pair: str
    decision_epoch: int
    decision_utc: str
    row: pd.Series
    tick_age_s: float
    source: str
    spot_ref: float = 0.0


def build_sota_feature_frame_from_ticks(
    target_pair: str,
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    feature_cols: list[str] | None = None,
    include_micro1s: bool = False,
    include_tribasis: bool = False,
) -> pd.DataFrame:
    """Pure, deterministic feature builder calling deriv_dataset.{minute_bars,own_features,cross_features}."""
    target = target_pair.upper()
    missing_majors = [p for p in MAJORS if p not in ticks_by_pair]
    if missing_majors:
        raise SotaFeatureError(f"{target}: missing major tick series for cross features: {missing_majors}")
    if target not in ticks_by_pair:
        raise SotaFeatureError(f"{target}: target tick series missing")

    needed_pairs = list(MAJORS) if target in MAJORS else list(MAJORS) + [target]
    bars: dict[str, pd.DataFrame] = {}
    closes: dict[str, pd.Series] = {}
    for p in needed_pairs:
        ts_p, px_p = ticks_by_pair[p]
        if len(ts_p) == 0:
            raise SotaFeatureError(f"{p}: empty tick series")
        b = dd.minute_bars(np.asarray(ts_p, dtype=np.int64), np.asarray(px_p, dtype=np.float64))
        bars[p] = b
        closes[p] = pd.Series(b["close"].values, index=b.index.values.astype(np.int64) + 60)

    b_tgt = bars[target]
    X = dd.own_features(b_tgt)
    dec = b_tgt.index.values.astype(np.int64) + 60
    target_close_t = pd.Series(dec, index=b_tgt.index)
    others = {p: closes[p] for p in needed_pairs if p != target}
    X = X.join(dd.cross_features(target_close_t, others).set_index(b_tgt.index))
    X["decision_ts"] = dec
    X = X.astype({c: "float32" for c in X.columns if X[c].dtype == np.float64})
    need_micro1s = bool(include_micro1s) or bool(
        feature_cols is not None and any(c in MICRO1S_FEATURE_SET for c in feature_cols)
    )
    if need_micro1s:
        ts_t, px_t = ticks_by_pair[target]
        X_m1, m1_cols = build_micro1s_features_strict_left(
            dec,
            np.asarray(ts_t, dtype=np.int64),
            np.asarray(px_t, dtype=np.float64),
            X["ret_1m"].to_numpy(dtype=np.float64),
        )
        for j, cname in enumerate(m1_cols):
            X[cname] = X_m1[:, j]
        del X_m1
    need_tribasis = bool(include_tribasis) or bool(
        feature_cols is not None and any(c in TRIANGULAR_BASKET_FEATURE_SET for c in feature_cols)
    )
    if need_tribasis:
        X_tri, tri_cols = build_triangular_and_basket_1s_features(target, dec, ticks_by_pair)
        for j, cname in enumerate(tri_cols):
            X[cname] = X_tri[:, j]
        del X_tri
    X = X.reset_index(names="bar_start_ts")
    if feature_cols is not None:
        absent = [c for c in feature_cols if c not in X.columns]
        if absent:
            raise SotaFeatureError(f"{target}: missing requested columns {absent[:10]}")
    return X


def extract_decision_feature_row(
    target_pair: str,
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    decision_epoch: int,
    feature_cols: list[str],
    *,
    max_tick_staleness_s: float = 120.0,
    source: str = "live_1s_ticks",
) -> LiveSotaFeatureRow:
    """Build causal features strictly from ticks < decision_epoch and return the exact bar-close row."""
    dec_t = int(decision_epoch)
    if dec_t % 60 != 0:
        raise SotaFeatureError(f"{target_pair}: decision_epoch {dec_t} is not on a minute boundary")

    target_u = target_pair.upper()
    if target_u not in ticks_by_pair:
        raise SotaFeatureError(f"{target_u}: target tick series missing")
    missing_majors = [p for p in MAJORS if p not in ticks_by_pair]
    if missing_majors:
        raise SotaFeatureError(f"{target_u}: missing major tick series for cross features: {missing_majors}")

    need_tribasis = any(c in TRIANGULAR_BASKET_FEATURE_SET for c in feature_cols)
    needed_pairs = list(required_pairs_for_features(target_u, feature_cols))
    missing_needed = [p for p in needed_pairs if p not in ticks_by_pair]
    if missing_needed:
        raise SotaFeatureError(f"{target_u}: missing required tick series {missing_needed}")
    clipped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in needed_pairs:
        ts_p, px_p = ticks_by_pair[p]
        # Minute bar [m, m+60) uses ticks with ts < dec_t: zero ticks at or after decision_epoch enter features.
        cut = int(np.searchsorted(ts_p, dec_t, side="left"))
        if cut == 0:
            raise SotaFeatureError(f"{p}: no ticks strictly before decision_epoch {dec_t}")
        clipped[p] = (ts_p[:cut], px_p[:cut])

    tgt_last_ts = int(clipped[target_u][0][-1])
    tgt_spot_ref = float(clipped[target_u][1][-1])
    tick_age_s = float(dec_t - tgt_last_ts)
    if tick_age_s > max_tick_staleness_s:
        raise SotaFeatureError(
            f"{target_pair}: target tick feed stale at decision {dec_t} (age={tick_age_s:.1f}s > {max_tick_staleness_s}s)"
        )

    non_tri_cols = [c for c in feature_cols if c not in TRIANGULAR_BASKET_FEATURE_SET]
    frame = build_sota_feature_frame_from_ticks(
        target_pair,
        clipped,
        feature_cols=non_tri_cols,
        include_tribasis=False,
    )
    matched = frame.loc[frame["decision_ts"] == dec_t]
    if matched.empty:
        raise SotaFeatureError(
            f"{target_pair}: no Real-Tick minute bar closed at {dec_t} (never forward-filled)"
        )
    base_row = matched.iloc[-1]
    if need_tribasis:
        tri_arr, tri_cols = build_triangular_and_basket_1s_features(
            target_u,
            np.array([dec_t], dtype=np.int64),
            clipped,
        )
        tri_map = {cname: float(tri_arr[0, j]) for j, cname in enumerate(tri_cols)}
        row = pd.Series(
            [tri_map[c] if c in tri_map else float(base_row[c]) for c in feature_cols],
            index=list(feature_cols),
            dtype="float64",
        )
    else:
        row = base_row[feature_cols].astype("float64")
    vals = row.to_numpy(dtype=np.float64)
    if np.isinf(vals).any():
        bad_inf = row.index[np.isinf(vals)].tolist()
        raise SotaFeatureError(f"{target_pair}: infinite live features at {dec_t}: {bad_inf[:10]}")
    # Match cpcv_deriv_x.py / build_certified_sota_books.py: reject >= 50% missing, allow < 50% NaN for median imputation
    if float(np.mean(np.isnan(vals))) >= 0.50:
        bad_nan = row.index[np.isnan(vals)].tolist()
        raise SotaFeatureError(f"{target_pair}: >=50% missing live features at {dec_t}: {bad_nan[:10]}")

    return LiveSotaFeatureRow(
        pair=target_u,
        decision_epoch=dec_t,
        decision_utc=datetime.fromtimestamp(dec_t, tz=timezone.utc).isoformat(),
        row=row,
        tick_age_s=tick_age_s,
        source=source,
        spot_ref=tgt_spot_ref,
    )


def build_pair_decision_snapshot(
    target_pair: str,
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    decision_epoch: int,
    feature_cols: list[str],
    *,
    min_active_bars: int = DEFAULT_WARMUP_MIN_BARS,
    max_tick_staleness_s: float = 120.0,
    source: str = "live_1s_ticks",
) -> LiveSotaFeatureRow:
    """Build ONE causal pair snapshot enforcing min_active_bars=1600 strictly before decision_epoch (spec §3.3)."""
    dec_t = int(decision_epoch)
    target_u = target_pair.upper()
    if target_u not in ticks_by_pair:
        raise SotaFeatureError(f"{target_u}: target tick series missing")
    ts_tgt, _ = ticks_by_pair[target_u]
    cut = int(np.searchsorted(ts_tgt, dec_t, side="left"))
    if cut == 0:
        raise SotaFeatureError(f"{target_u}: no ticks strictly before decision_epoch {dec_t}")
    active_bars = int(len(np.unique(ts_tgt[:cut] // 60)))
    if active_bars < int(min_active_bars):
        raise SotaFeatureError(
            f"{target_u}: insufficient warmup active bars before {dec_t} ({active_bars} < {min_active_bars})"
        )
    return extract_decision_feature_row(
        target_u,
        ticks_by_pair,
        dec_t,
        feature_cols,
        max_tick_staleness_s=max_tick_staleness_s,
        source=source,
    )


def read_tick_store_watermark(store_dir: Path) -> dict[str, Any]:
    wm = Path(store_dir) / "watermark.json"
    if not wm.exists():
        return {}
    try:
        return json.loads(wm.read_text(encoding="utf-8"))
    except Exception:
        return {}


_TRANSIENT_HISTORY_ERROR_CODES = frozenset({"RateLimit", "RequestTimeout", "Busy", "Timeout"})


def is_retryable_history_error(exc: BaseException) -> tuple[bool, bool]:
    """Return (retryable, is_rate_limit) for transient ticks_history failures (disconnects take precedence)."""
    if isinstance(exc, asyncio.TimeoutError):
        return True, False
    if isinstance(exc, DerivAPIError):
        if type(exc.code) is str:
            if exc.code in _TRANSIENT_HISTORY_ERROR_CODES:
                return True, exc.code == "RateLimit"
            return False, False
        low = str(exc).lower()
        if isinstance(exc.__cause__, OSError) or low.startswith(("connection lost", "websocket closed")):
            return False, False
        if "ratelimit" in low or "rate limit" in low:
            return True, True
        if "timeout" in low:
            return True, False
    return False, False


class LiveTickBuffer:
    """In-memory + atomic-parquet 1-second mid-tick ring buffer with minute-boundary watermark."""

    def __init__(self, pairs: list[str], store_dir: Path = DEFAULT_SOTA_TICK_STORE, ring_seconds: int = DEFAULT_RING_SECONDS):
        self.pairs = sorted(set(list(MAJORS) + [p.upper() for p in pairs]))
        for p in self.pairs:
            if p not in SOTA_DERIV_SYMBOLS:
                raise SotaFeatureError(f"unsupported Deriv FX symbol {p!r}")
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.ring_seconds = int(ring_seconds)
        self._epochs: dict[str, deque[int]] = {p: deque(maxlen=self.ring_seconds) for p in self.pairs}
        self._prices: dict[str, deque[float]] = {p: deque(maxlen=self.ring_seconds) for p in self.pairs}

    def ingest_ticks(self, pair: str, epochs: list[int] | np.ndarray, prices: list[float] | np.ndarray) -> int:
        p = pair.upper()
        de, dp = self._epochs[p], self._prices[p]
        added = 0
        for e_raw, px_raw in zip(epochs, prices):
            e = int(e_raw)
            px = float(px_raw)
            if not math.isfinite(px) or px <= 0.0:
                continue
            if de and e <= de[-1]:
                if e == de[-1]:
                    dp[-1] = px
                continue
            de.append(e)
            dp.append(px)
            added += 1
        return added

    def merge_sorted_ticks(self, pair: str, epochs: np.ndarray, prices: np.ndarray) -> None:
        """Merge arbitrary historical + new tick arrays in strictly ascending epoch order."""
        p = pair.upper()
        cur_e = np.asarray(self._epochs[p], dtype=np.int64)
        cur_p = np.asarray(self._prices[p], dtype=np.float64)
        all_e = np.concatenate([cur_e, np.asarray(epochs, dtype=np.int64)])
        all_p = np.concatenate([cur_p, np.asarray(prices, dtype=np.float64)])
        fin = np.isfinite(all_p) & (all_p > 0.0)
        all_e, all_p = all_e[fin], all_p[fin]
        if len(all_e) == 0:
            return
        order = np.argsort(all_e, kind="stable")
        all_e, all_p = all_e[order], all_p[order]
        # Keep last quote per second
        keep_last = np.empty(len(all_e), dtype=bool)
        keep_last[:-1] = all_e[:-1] != all_e[1:]
        keep_last[-1] = True
        all_e, all_p = all_e[keep_last][-self.ring_seconds :], all_p[keep_last][-self.ring_seconds :]
        self._epochs[p] = deque(all_e.tolist(), maxlen=self.ring_seconds)
        self._prices[p] = deque(all_p.tolist(), maxlen=self.ring_seconds)

    def distinct_minute_count(self, pair: str) -> int:
        arr = np.asarray(self._epochs[pair.upper()], dtype=np.int64)
        return int(len(np.unique(arr // 60))) if len(arr) else 0

    def snapshot_ticks(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            p: (np.asarray(self._epochs[p], dtype=np.int64), np.asarray(self._prices[p], dtype=np.float64))
            for p in self.pairs
        }

    def persist_snapshot(self, *, minute_boundary_epoch: int | None = None) -> None:
        max_by_pair: dict[str, int] = {}
        for p in self.pairs:
            if not self._epochs[p]:
                continue
            max_by_pair[p] = int(self._epochs[p][-1])
            df = pd.DataFrame({
                "epoch": np.asarray(self._epochs[p], dtype=np.int64),
                "price": np.asarray(self._prices[p], dtype=np.float64),
            })
            out = self.store_dir / f"{p}_ticks.parquet"
            tmp = out.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(out)

        wm_payload = {
            "flushed_utc": datetime.now(timezone.utc).isoformat(),
            "flushed_epoch": int(time.time()),
            "minute_boundary_epoch": int(minute_boundary_epoch) if minute_boundary_epoch is not None else None,
            "max_tick_epoch_by_pair": max_by_pair,
        }
        wm_out = self.store_dir / "watermark.json"
        wm_tmp = wm_out.with_suffix(".json.tmp")
        wm_tmp.write_text(json.dumps(wm_payload, sort_keys=True) + "\n", encoding="utf-8")
        wm_tmp.replace(wm_out)

    def load_persisted(self) -> None:
        for p in self.pairs:
            path = self.store_dir / f"{p}_ticks.parquet"
            if path.exists():
                df = pd.read_parquet(path)
                self.merge_sorted_ticks(p, df["epoch"].to_numpy(dtype=np.int64), df["price"].to_numpy(dtype=np.float64))

    async def _request_history_paced(
        self,
        client: Any,
        sym: str,
        w_start: int,
        w_end: int,
        *,
        request_spacing_s: float,
        history_request_fn: HistoryRequestFn | None = None,
        retry_backoff_s: float | None = None,
    ) -> tuple[list[int], list[float]]:
        """Fetch an inclusive page, subdividing saturated canonical windows before commit."""
        req_fn: Any = history_request_fn if history_request_fn is not None else client.request
        for attempt in range(4):
            try:
                payload = {
                    "ticks_history": sym,
                    "style": "ticks",
                    "start": int(w_start),
                    "end": int(w_end),
                    "count": 1000,
                }
                try:
                    resp = await req_fn(payload, timeout=20.0)
                except TypeError:
                    resp = await req_fn(payload, 20.0)
                if request_spacing_s > 0.0:
                    await asyncio.sleep(request_spacing_s)
                break
            except (DerivAPIError, asyncio.TimeoutError) as exc:
                retryable, is_rl = is_retryable_history_error(exc)
                if retryable and attempt < 3:
                    base_b = float(retry_backoff_s) if retry_backoff_s is not None else (5.0 if is_rl else 2.0)
                    delay = max(0.0, base_b) * (2**attempt)
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                    continue
                raise
        hist = resp.get("history") or {}
        raw_t = [int(x) for x in (hist.get("times") or [])]
        raw_p = [float(x) for x in (hist.get("prices") or [])]
        if len(raw_t) != len(raw_p):
            raise SotaFeatureError(f"{sym}: unequal history arrays")
        # Wide probes are discarded by the adaptive scanner. Split canonical
        # pages outside the retry loop so an exhausted child fails only once.
        if len(raw_t) >= 1000 and w_end - w_start < 1000:
            if w_start == w_end:
                raise SotaFeatureError(f"{sym}: saturated single second {w_start}")
            mid = (w_start + w_end) // 2
            options = dict(
                request_spacing_s=request_spacing_s,
                history_request_fn=history_request_fn,
                retry_backoff_s=retry_backoff_s,
            )
            left_t, left_p = await self._request_history_paced(client, sym, w_start, mid, **options)
            right_t, right_p = await self._request_history_paced(client, sym, mid + 1, w_end, **options)
            return left_t + right_t, left_p + right_p
        # Guard Provenance #3: keep only ticks strictly inside [w_start, w_end]
        times = [t for t, p in zip(raw_t, raw_p) if w_start <= t <= w_end and math.isfinite(p) and p > 0.0]
        prices = [p for t, p in zip(raw_t, raw_p) if w_start <= t <= w_end and math.isfinite(p) and p > 0.0]
        return times, prices

    async def warmup_from_public_ws(
        self,
        client: Any,
        *,
        lookback_hours: int = 36,
        min_bars: int = DEFAULT_WARMUP_MIN_BARS,
        request_spacing_s: float = 2.6,
        history_request_fn: HistoryRequestFn | None = None,
        now_epoch: int | None = None,
    ) -> None:
        """Rate-limit-safe (< 24 req/min), weekend-aware incremental warmup using inclusive windows."""
        now_s = int(time.time()) if now_epoch is None else int(now_epoch)
        max_scan_floor = now_s - 5 * 86_400  # 5 calendar days spans any 48h weekend + holiday + 1440m lookback
        for p in self.pairs:
            sym = SOTA_DERIV_SYMBOLS[p]
            existing_max = int(self._epochs[p][-1]) if self._epochs[p] else None
            existing_min = int(self._epochs[p][0]) if self._epochs[p] else None

            # 1. Fill forward gap from `now_s` down to `existing_max`
            cursor = now_s
            forward_floor = max(max_scan_floor, existing_max) if existing_max is not None else max_scan_floor
            while cursor >= forward_floor:
                if existing_max is None and self.distinct_minute_count(p) >= min_bars and cursor <= (now_s - lookback_hours * 3600):
                    break
                w_start = max(forward_floor, cursor - WARMUP_CANONICAL_PAGE_S + 1)
                times, prices = await self._request_history_paced(
                    client,
                    sym,
                    w_start,
                    cursor,
                    request_spacing_s=request_spacing_s,
                    history_request_fn=history_request_fn,
                )
                if times:
                    self.merge_sorted_ticks(
                        p,
                        np.asarray(times, dtype=np.int64),
                        np.asarray(prices, dtype=np.float64),
                    )
                cursor = w_start - 1

            # 2. If persisted + recent ticks still have < min_bars distinct minutes (e.g. Monday morning after 48h weekend),
            # page backwards prior to `existing_min` until >= min_bars active minutes are loaded.
            if self.distinct_minute_count(p) < min_bars and existing_min is not None:
                cursor_old = existing_min - 1
                while cursor_old > max_scan_floor and self.distinct_minute_count(p) < min_bars:
                    w_start = max(max_scan_floor, cursor_old - WARMUP_CANONICAL_PAGE_S + 1)
                    times, prices = await self._request_history_paced(
                        client,
                        sym,
                        w_start,
                        cursor_old,
                        request_spacing_s=request_spacing_s,
                        history_request_fn=history_request_fn,
                    )
                    if times:
                        self.merge_sorted_ticks(
                            p,
                            np.asarray(times, dtype=np.int64),
                            np.asarray(prices, dtype=np.float64),
                        )
                    cursor_old = w_start - 1

        self.persist_snapshot(minute_boundary_epoch=(now_s // 60) * 60)


def run_dataset_parity_selfcheck(
    dataset_dir: Path = Path("/mnt/data/deriv-sota-lab/cache/dataset_dev_v0.1"),
    ticks_dir: Path = Path("/mnt/data/deriv/ticks"),
    pair: str = "USDJPY",
) -> dict[str, Any]:
    """Prove exact Decimal 0.0 float32 drift via O_NOFOLLOW DEV loader across all 7 input lanes (spec §3.3)."""
    from certify_sota_stack05 import (
        load_pinned_dev_manifest,
        load_pinned_dev_parquet,
        load_pinned_dev_ticks,
    )

    dev_manifest = load_pinned_dev_manifest(dataset_dir)
    # Load all 7 pinned input lanes including holiday files 2025-12-24 & 2025-12-31 via O_NOFOLLOW!
    ticks_by_pair: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    files_by_pair: dict[str, int] = {}
    holiday_files_verified: list[str] = []
    for p in MAJORS:
        ts_p, px_p, fnames = load_pinned_dev_ticks(
            p,
            dev_dir=dataset_dir,
            ticks_root=ticks_dir,
            manifest=dev_manifest,
            first_day="2025-08-11",
            last_day="2026-07-31",
        )
        ticks_by_pair[p] = (ts_p, px_p)
        files_by_pair[p] = len(fnames)
        for hf in (f"{p}_2025-12-24_ticks.parquet", f"{p}_2025-12-31_ticks.parquet"):
            if hf not in fnames:
                raise SotaFeatureError(f"missing expected holiday file {hf} in DEV manifest inputs")
            holiday_files_verified.append(hf)

    ref = load_pinned_dev_parquet(pair, dev_dir=dataset_dir)
    fcols = [c for c in ref.columns if c not in ("bar_start_ts", "decision_ts") and not c.startswith(("ret_fwd_", "valid_"))]
    rebuilt = build_sota_feature_frame_from_ticks(pair, ticks_by_pair, feature_cols=fcols)

    # Compare across nonempty multi-week window spanning both early DEV and Dec holiday files
    t_lo = int(datetime(2025, 12, 18, 0, 0, tzinfo=timezone.utc).timestamp())
    t_hi = int(datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc).timestamp())
    ref_sub = ref[(ref["decision_ts"] >= t_lo) & (ref["decision_ts"] < t_hi)].set_index("decision_ts")[fcols]
    reb_sub = rebuilt[(rebuilt["decision_ts"] >= t_lo) & (rebuilt["decision_ts"] < t_hi)].set_index("decision_ts")[fcols]
    if ref_sub.empty:
        raise SotaFeatureError("empty USDJPY comparison window")
    if not ref_sub.index.equals(reb_sub.index):
        raise SotaFeatureError(f"decision_ts index mismatch: ref={len(ref_sub)} vs rebuilt={len(reb_sub)}")

    a = ref_sub.to_numpy(dtype=np.float32)
    b = reb_sub.to_numpy(dtype=np.float32)
    nan_match = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    fin = np.isfinite(a) & np.isfinite(b)
    max_diff = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
    exact_share = float(np.mean(a[fin] == b[fin])) if fin.any() else 1.0
    if not nan_match or Decimal(str(max_diff)) != Decimal("0"):
        raise SotaFeatureError(f"feature parity failed: nan_match={nan_match}, max_diff={max_diff}")
    return {
        "pair": pair,
        "input_pair_lanes": list(MAJORS),
        "daily_files_verified_by_pair": files_by_pair,
        "holiday_files_verified_count": len(holiday_files_verified),
        "window_utc": [t_lo, t_hi],
        "rows_checked": int(len(ref_sub)),
        "features_checked": int(len(fcols)),
        "nan_mask_identical": nan_match,
        "float32_exact_share": round(exact_share, 6),
        "max_abs_diff": max_diff,
        "passed": True,
    }


async def run_stream_daemon(args: argparse.Namespace) -> int:
    assert_non_us_deriv_host()
    logger = JsonlLogger(Path(args.log_dir) / "sota_tick_stream")
    pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
    buf = LiveTickBuffer(pairs=pairs, store_dir=Path(args.store_dir))
    buf.load_persisted()
    async with DerivAsyncClient(PUBLIC_WS_URL, silence_timeout_s=45.0) as client:
        logger.write("warmup_start", pairs=buf.pairs, lookback_hours=args.warmup_hours)
        await buf.warmup_from_public_ws(client, lookback_hours=args.warmup_hours)
        logger.write(
            "warmup_complete",
            counts={p: len(buf._epochs[p]) for p in buf.pairs},
            distinct_minutes={p: buf.distinct_minute_count(p) for p in buf.pairs},
        )
        subs = {}
        for p in buf.pairs:
            subs[p] = await client.subscribe({"ticks": SOTA_DERIV_SYMBOLS[p], "subscribe": 1})
        last_flush = time.monotonic()
        last_flushed_minute = (int(time.time()) // 60) * 60
        deadline = (time.monotonic() + args.duration_seconds) if args.duration_seconds else None
        while deadline is None or time.monotonic() < deadline:
            if client._background_failed.is_set():
                raise SotaFeatureError(f"public WS background failure: {client._background_error}")
            for p, sub in subs.items():
                if sub.error is not None:
                    raise SotaFeatureError(f"tick subscription error on {p}: {sub.error}")
                while not sub.queue.empty():
                    frame = sub.queue.get_nowait()
                    tk = frame.get("tick")
                    if isinstance(tk, dict) and "epoch" in tk and "quote" in tk:
                        buf.ingest_ticks(p, [int(tk["epoch"])], [float(tk["quote"])])

            now_wall = time.time()
            cur_min = (int(now_wall) // 60) * 60
            all_past_boundary = all(
                bool(buf._epochs[p]) and int(buf._epochs[p][-1]) >= cur_min for p in buf.pairs
            )
            if cur_min > last_flushed_minute and (all_past_boundary or (now_wall - cur_min) >= 1.2):
                buf.persist_snapshot(minute_boundary_epoch=cur_min)
                last_flushed_minute = cur_min
                last_flush = time.monotonic()
            elif time.monotonic() - last_flush >= 15.0:
                buf.persist_snapshot(minute_boundary_epoch=last_flushed_minute)
                last_flush = time.monotonic()
            await asyncio.sleep(0.15)
        buf.persist_snapshot(minute_boundary_epoch=(int(time.time()) // 60) * 60)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity-selfcheck", action="store_true")
    ap.add_argument("--pairs", default="EURUSD,GBPUSD,USDJPY,USDCHF,USDCAD,AUDUSD,NZDUSD")
    ap.add_argument("--store-dir", default=str(DEFAULT_SOTA_TICK_STORE))
    ap.add_argument("--log-dir", default="logs/sota_runtime")
    ap.add_argument("--warmup-hours", type=int, default=36)
    ap.add_argument("--duration-seconds", type=float, default=0.0)
    args = ap.parse_args()
    if args.parity_selfcheck:
        res = run_dataset_parity_selfcheck()
        print(json.dumps(res, indent=2))
        return 0
    return asyncio.run(run_stream_daemon(args))


if __name__ == "__main__":
    raise SystemExit(main())
