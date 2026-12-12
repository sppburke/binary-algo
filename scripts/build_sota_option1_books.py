#!/usr/bin/env python3
"""Reproducible zero-pickle Option 1 packager: 2 static USDJPY books + 10 rolling policies + 5 certified reserve dossiers.

Strictly DEV-only (< 2026-08-01T00:00:00Z, zero holdout touches, zero network):
1. Authenticates all 17 archived DEV 5-gate certification dossiers by exact SHA-256 (O_NOFOLLOW) and
   copies them byte-for-byte into results/json/deriv_5gate_*_result.json (including the 5 certified
   reserve rolling dossiers, which stay strictly outside books/ and both indexes).
2. Fail-closed recomputes all 5 DEV gate predicates from authenticated per-path, per-shift, and per-null
   dossier records under Owner Decisions 1, 15, 17, 18, and 19 (Demo-only, live_real_money_eligible=false).
3. Deterministically fits and freezes the 2 static USDJPY books (`USDJPY.sota_absstack15_m45_up.v1` and
   `USDJPY.sota_absstack15_m90_up.v1`) via sota_book_freeze.freeze_sota_book with full 7-input <1e-11
   reload parity verification and atomic books/SOTA_INDEX.json publication (skipped under --rolling-only).
4. Publishes the new rolling policy bundles under books/<book_id>/ and atomically updates
   books/SOTA_ROLLING_INDEX.json (keeping incumbent USDJPY.sota_roll14d_m60_up.v1 and existing published
   bundles byte-identical under --rolling-only) and verifies every policy loads cleanly through
   sota_rolling_runtime.load_rolling_policy.
"""

from __future__ import annotations

import argparse
import datetime as dt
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
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from zoneinfo import ZoneInfo

from certify_sota_audnzd_m15 import _read_regular_nofollow_bytes
from certify_sota_stack05 import (
    CUTOFF_UTC,
    DEFAULT_DEV_DATASET_DIR,
    DEFAULT_TICKS_ROOT,
    DEV_MANIFEST_SHA256,
    PINNED_DEV_PARQUETS,
    _clipped_logits,
    load_pinned_dev_manifest,
    load_pinned_dev_parquet,
    load_pinned_dev_ticks,
    select_core66_columns,
    settle_with_intervals,
)
from sota_book_freeze import (
    atomic_write_file_bytes,
    extract_nystroem_lgb_stack_arrays,
    freeze_sota_book,
    serialize_sota_lgb_txt_bytes,
    serialize_sota_strategy_bytes,
)
from sota_book_runtime import (
    DEMO_CANARY_LIFECYCLE,
    SOTA_MANIFEST_SCHEMA,
    SotaBookError,
    compute_sota_content_id_from_buffers,
)
from deriv_sota_tick_stream import MICRO1S_FEATURE_COLS, TRIANGULAR_BASKET_FEATURE_COLS
from sota_rolling_runtime import (
    DEMO_ROLLING_LIFECYCLE,
    ROLLING_BOOK_MODE,
    SOTA_ROLLING_INDEX_SCHEMA,
    SOTA_ROLLING_POLICY_SCHEMA,
    load_rolling_policy,
)

DEFAULT_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/untested_highpot_20261205/certs")
OPTION_A_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/option_a_20261206/certs")
OPTION_B_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/option_b_20261206/certs")
PHASE1_P4T_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/p4t_phase1_20261208/certs")
PHASE2A_P4T_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/p4t_phase2a_20261209/certs")
OPTION4_ARCHIVE_CERTS_DIR = Path("/mnt/data/deriv-sota-lab/archive/option4_20261212/certs")
NY_TZ = ZoneInfo("America/New_York")
PROGRAM_HURDLE_WR = 0.541
DEV_REF_PAYOUT = 1.82
PAYOUT_EDGE_MARGIN = 0.005
TOL_S = 60
CADENCE_ORIGIN_UTC_EPOCH = 1754870400  # 2025-08-11T00:00:00Z (shared with incumbent USDJPY 60m rolling)
PROTOCOL_AMENDMENT_17 = "Owner Decision 17 (2026-12-05)"
PROTOCOL_AMENDMENT_18 = "Owner Decision 18 (2026-12-06)"
PROTOCOL_AMENDMENT_19 = "Owner Decision 19 (2026-12-06)"
PROTOCOL_AMENDMENT_20 = "Owner Decision 20 (2026-12-08)"
PROTOCOL_AMENDMENT_21 = "Owner Decision 21 (2026-12-09)"
PROTOCOL_AMENDMENT_24 = "Owner Decision 24 (2026-12-12)"

LGB_PARAMS_BASE: dict[str, Any] = {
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

DOSSIER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "role": "static",
        "book_id": "USDJPY.sota_absstack15_m45_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "cov": 0.05,
        "qmode": "sidecal",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_USDJPY_m45_up_absstack15_sidecal05.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_absstack15_m45_up_v1_result.json",
        "sha256": "f6a4c9ed2450179c29b5255b5a8677f0492430ef09105644721c12f6c6348f44",
    },
    {
        "role": "static",
        "book_id": "USDJPY.sota_absstack15_m90_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 90,
        "cov": 0.06,
        "qmode": "sym",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_USDJPY_m90_up_absstack15_sym06.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_absstack15_m90_up_v1_result.json",
        "sha256": "e30b8df4eb600ebcc6f1ee6032033c706eafabe9cb97336c6de50d4ea4a566e3",
    },
    {
        "role": "rolling",
        "book_id": "AUDJPY.sota_roll14d_w180d_absstack_m45_up.v1",
        "pair": "AUDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70",
        "train_days": 180,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_AUDJPY_m45_up_roll14d_w180d_absstack_sidecal04_raw.json",
        "dest_rel": "results/json/deriv_5gate_AUDJPY_sota_roll14d_w180d_absstack_m45_up_v1_result.json",
        "sha256": "ddea3131a9f99b2ef4dc1a44720855df6390163c71c824a0f554a0259c856188",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll14d_m30_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 30,
        "model_kind": "nystroem-ens",
        "feature_set": "core66",
        "train_days": 120,
        "cov": 0.08,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "platt_ev",
        "min_payout_ratio": 1.78,
        "archive_file": "cert_USDJPY_m30_up_roll14d_ens5_sidecal08_platt.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_m30_up_v1_result.json",
        "sha256": "374fcfd4200be687c7ee8ea5289a5ab69fe2affaddbc75846d893688c5e9956b",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll14d_stack_m30_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70",
        "train_days": 120,
        "cov": 0.04,
        "threshold_mode": "sym",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_AUDNZD_m30_up_roll14d_stack_sym04.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll14d_stack_m30_up_v1_result.json",
        "sha256": "b819176480054fb542e5b5179935a5d9975801dcbff5665b9e53fea8483d4184",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll14d_w180d_absstack_m60_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 60,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "platt_ev",
        "min_payout_ratio": 1.78,
        "archive_file": "cert_USDJPY_m60_up_roll14d_w180d_absstack_sidecal04_platt.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_absstack_m60_up_v1_result.json",
        "sha256": "b2a8ecf6e121c09b7e571bc68f3f59699413ce7199a0f133b6983f62b677982e",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll14d_absret_m90_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 90,
        "model_kind": "nystroem-ens",
        "feature_set": "core70",
        "train_days": 120,
        "cov": 0.04,
        "threshold_mode": "sym",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_AUDNZD_m90_up_roll14d_absret_sym04_raw.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll14d_absret_m90_up_v1_result.json",
        "sha256": "726e4a85b62e9269745578f8563003e3d546d76ddacddcdc8a33109506882c78",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll14d_w180d_ens5_m60_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 60,
        "model_kind": "nystroem-ens",
        "feature_set": "core70",
        "train_days": 180,
        "cov": 0.06,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_18,
        "archive_dir": OPTION_A_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_AUDNZD_m60_up_w180d_ens5_sidecal06_raw.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll14d_w180d_ens5_m60_up_v1_result.json",
        "sha256": "d9dca5bc5e5af67c50249bc52a73755f423a84336ea8d834098f3047c06f255d",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll14d_w180d_absret_m15_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 15,
        "model_kind": "nystroem-ens",
        "feature_set": "core70",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "platt_ev",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_AUDNZD_m15_up_c14d_w180d_absret_sidecal04_platt.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll14d_w180d_absret_m15_up_v1_result.json",
        "sha256": "d8e88792899021d36069f85efc01c337f32407f2b883a3435da3ee69ed79f8a8",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll7d_w120d_absret_m90_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 90,
        "model_kind": "nystroem-ens",
        "feature_set": "core70",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_AUDNZD_m90_up_c7d_w120d_absret_sidecal04_raw.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll7d_w120d_absret_m90_up_v1_result.json",
        "sha256": "99ed0f07b8d38b9f56dce7305a90dd32052187a53255c22093e436318233225a",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll14d_w180d_absstack_m30_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.06,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "platt_ev",
        "min_payout_ratio": 1.78,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_USDJPY_m30_up_c14d_w180d_absstack_sidecal06_platt.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_absstack_m30_up_v1_result.json",
        "sha256": "72e05c9a1d7d93198f257625c7a3c5ab650df977fd0e64d3a813f7db990c7353",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll7d_w180d_stack_m90_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 90,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.06,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_USDJPY_m90_up_c7d_w180d_stack_sidecal06_raw.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll7d_w180d_stack_m90_up_v1_result.json",
        "sha256": "98a85ca44680af38d4e41f46b74f85dbb7cb8c721051c91556050d0baf7900e1",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll7d_w180d_nypm_absstack_m30_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "session_mode": "ny_pm",
        "recency_half_life_days": 0.0,
        "min_payout_ratio": 1.78,
        "protocol_amendment": PROTOCOL_AMENDMENT_20,
        "archive_dir": PHASE1_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "prod_usdjpy_nypm_m30_absstack_c7d.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll7d_w180d_nypm_absstack_m30_up_v1_result.json",
        "sha256": "4c155b3c1f2a09b27b613c53bad0c51d08590325d836f19371065e3454138c42",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll7d_w180d_rec60_absstack_m90_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 90,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "session_mode": "ny",
        "recency_half_life_days": 60.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_20,
        "archive_dir": PHASE1_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "prod_usdjpy_m90_rec60_absstack_c7d.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll7d_w180d_rec60_absstack_m90_up_v1_result.json",
        "sha256": "6ed0705d7879ec10db2eabc32ddb65605ccb678d9320009e1ac700b6b91ddebc",
    },
    {
        "role": "rolling",
        "book_id": "AUDJPY.sota_roll14d_w180d_lf_m1s_ens5_m30_up.v1",
        "pair": "AUDJPY",
        "horizon_minutes": 30,
        "model_kind": "nystroem-ens",
        "feature_set": "core70_micro1s",
        "policy_feature_set": "core_plus_micro1s",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "platt_ev",
        "session_mode": "london_full",
        "recency_half_life_days": 0.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_21,
        "archive_dir": PHASE2A_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "left_audjpy_lf_m30_c14d.json",
        "dest_rel": "results/json/deriv_5gate_AUDJPY_sota_roll14d_w180d_lf_m1s_ens5_m30_up_v1_result.json",
        "sha256": "3b18401ebc63d80fbf30f86664afd99d94f4f725335240fd56a2e7c7faada34b",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70_micro1s",
        "policy_feature_set": "core_plus_micro1s",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "london_full",
        "recency_half_life_days": 60.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_21,
        "archive_dir": PHASE2A_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "left_audnzd_lf_m45_c14d.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up_v1_result.json",
        "sha256": "e575157646c42f03d7902835d3d5391dde497915b8a44bf1f2ac81929f6df355",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70_micro1s",
        "policy_feature_set": "core_plus_micro1s",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "ny",
        "recency_half_life_days": 0.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_21,
        "archive_dir": PHASE2A_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "left_audnzd_ny_m30_c7d_w120d.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll7d_w120d_ny_m1s_stack_m30_up_v1_result.json",
        "sha256": "7766d82fed488512ef639332374b0a57cd30ab89bbfda908680fe89cc80074e2",
    },
    {
        "role": "rolling",
        "book_id": "AUDJPY.sota_roll7d_w120d_lf_rec60_stack_m120_up.v1",
        "pair": "AUDJPY",
        "horizon_minutes": 120,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "london_full",
        "recency_half_life_days": 60.0,
        "block_val_gap_s": 7260,
        "cooldown_gap_s": 7260,
        "strict_whole_contract_session": True,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_24,
        "archive_dir": OPTION4_ARCHIVE_CERTS_DIR,
        "archive_file": "AUDJPY_london_full_120_core_rec60_stack_UP_120_7_0.04_raw_top_cov.json",
        "dest_rel": "results/json/deriv_5gate_AUDJPY_sota_roll7d_w120d_lf_rec60_stack_m120_up_v1_result.json",
        "sha256": "8a7b0c088c1ccdfe15b6e8c63b33fa719a98038bcfb46966669ff28f179f1791",
    },
    {
        "role": "rolling",
        "book_id": "USDJPY.sota_roll7d_w120d_tk_rec60_stack_m120_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 120,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.03,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "tokyo_asia",
        "recency_half_life_days": 60.0,
        "block_val_gap_s": 7260,
        "cooldown_gap_s": 7260,
        "strict_whole_contract_session": True,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_24,
        "archive_dir": OPTION4_ARCHIVE_CERTS_DIR,
        "archive_file": "USDJPY_tokyo_asia_120_core_rec60_stack_UP_120_7_0.03_raw_top_cov.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll7d_w120d_tk_rec60_stack_m120_up_v1_result.json",
        "sha256": "308c2b0b127bc13afab2e37e385f53fccf65110d6bf18d449a449a40229ff8cd",
    },
    {
        "role": "rolling",
        "book_id": "AUDNZD.sota_roll7d_w120d_nypm_tribasis_rec60_stack_m30_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70_tribasis",
        "policy_feature_set": "core_plus_tribasis",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "ny_pm",
        "recency_half_life_days": 60.0,
        "cooldown_gap_s": 1860,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_24,
        "archive_dir": OPTION4_ARCHIVE_CERTS_DIR,
        "archive_file": "AUDNZD_ny_pm_30_UP_rec60_stack_tribasis_c7_w120_raw_0.04.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll7d_w120d_nypm_tribasis_rec60_stack_m30_up_v1_result.json",
        "sha256": "17317151fec67b7e97ab33f6fa8946d8f95b00f8643f9a4c9d1fda9bab14bc8d",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll14d_stack_m45_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 120,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "archive_file": "cert_USDJPY_m45_up_roll14d_stack_sidecal04_raw.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_stack_m45_up_v1_result.json",
        "sha256": "93489c46aaad07740c00953682452e9915ceb53632faabc2df3c59246149526a",
    },
    {
        "role": "reserve",
        "book_id": "AUDNZD.sota_roll7d_w120d_stack_m30_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 30,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70",
        "train_days": 120,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_AUDNZD_m30_up_c7d_w120d_stack_sidecal04_raw.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll7d_w120d_stack_m30_up_v1_result.json",
        "sha256": "b61bb9a3b20cb0167144c67b75f13f2dc2cbf592a2f192e0a9eda275d4d62de8",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll14d_w180d_ens5_m45_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-ens",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_USDJPY_m45_up_c14d_w180d_ens5_sidecal04_raw.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_ens5_m45_up_v1_result.json",
        "sha256": "e0c9409fbad47b15d5f5eb111020ac50a2d3809d10c7b70229ca85b6f2d0ac81",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll7d_w180d_absstack_m45_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.06,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "platt_ev",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_USDJPY_m45_up_c7d_w180d_absstack_sidecal06_platt.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll7d_w180d_absstack_m45_up_v1_result.json",
        "sha256": "fc1354376b345b21b4ffd3b2adb58ef92171d459972ec56efb26f9a2c66b7d74",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll14d_w180d_absstack_m90_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 90,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.06,
        "threshold_mode": "sidecal",
        "sample_weighting": "absret",
        "selection_mode": "raw_top_cov",
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_19,
        "archive_dir": OPTION_B_ARCHIVE_CERTS_DIR,
        "archive_file": "cert_USDJPY_m90_up_c14d_w180d_absstack_sidecal06_raw.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_absstack_m90_up_v1_result.json",
        "sha256": "346f358612adfdb04c5454fa7484718b9937175dbe00d54140be8189af6fb6fc",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll14d_w180d_rec60_stack_m45_platt_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "platt_ev",
        "session_mode": "ny",
        "recency_half_life_days": 60.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_20,
        "archive_dir": PHASE1_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "prod_usdjpy_m45_rec60_stack_platt.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_rec60_stack_m45_platt_up_v1_result.json",
        "sha256": "a5293a7fa7d99a1769e036a8a4e517b3c3b64752e6798e0b61fdf4d26f7883f8",
    },
    {
        "role": "reserve",
        "book_id": "USDJPY.sota_roll14d_w180d_rec60_stack_m45_raw_up.v1",
        "pair": "USDJPY",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core66",
        "train_days": 180,
        "cadence_days": 14,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "ny",
        "recency_half_life_days": 60.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_20,
        "archive_dir": PHASE1_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "prod_usdjpy_m45_rec60_stack_raw.json",
        "dest_rel": "results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_rec60_stack_m45_raw_up_v1_result.json",
        "sha256": "f0c25b3b41b9b5632e75bd072dbc8c2fa7730469c964a7abfa93007f06e2f0f1",
    },
    {
        "role": "reserve",
        "book_id": "AUDJPY.sota_roll7d_w180d_lf_m1s_ens5_m30_up.v1",
        "pair": "AUDJPY",
        "horizon_minutes": 30,
        "model_kind": "nystroem-ens",
        "feature_set": "core70_micro1s",
        "policy_feature_set": "core_plus_micro1s",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "platt_ev",
        "session_mode": "london_full",
        "recency_half_life_days": 0.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_21,
        "archive_dir": PHASE2A_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "left_audjpy_lf_m30_c7d.json",
        "dest_rel": "results/json/deriv_5gate_AUDJPY_sota_roll7d_w180d_lf_m1s_ens5_m30_up_v1_result.json",
        "sha256": "d199c4e269c1324f6b1e2cd13774634a02186cbff76c79a633b7787e3e02ab04",
    },
    {
        "role": "reserve",
        "book_id": "AUDNZD.sota_roll7d_w180d_lf_m1s_rec60_stack_m45_up.v1",
        "pair": "AUDNZD",
        "horizon_minutes": 45,
        "model_kind": "nystroem-lgb-stack",
        "feature_set": "core70_micro1s",
        "policy_feature_set": "core_plus_micro1s",
        "train_days": 180,
        "cadence_days": 7,
        "cov": 0.04,
        "threshold_mode": "sidecal",
        "sample_weighting": "uniform",
        "selection_mode": "raw_top_cov",
        "session_mode": "london_full",
        "recency_half_life_days": 60.0,
        "min_payout_ratio": 1.80,
        "protocol_amendment": PROTOCOL_AMENDMENT_21,
        "archive_dir": PHASE2A_P4T_ARCHIVE_CERTS_DIR,
        "archive_file": "left_audnzd_lf_m45_c7d.json",
        "dest_rel": "results/json/deriv_5gate_AUDNZD_sota_roll7d_w180d_lf_m1s_rec60_stack_m45_up_v1_result.json",
        "sha256": "9d8b2296bfe3b0b98fa5daf6818f39afb02f8d96c24f9513fec24b95b95f7ec7",
    },
)


def _sync_and_verify_dossier(
    spec: dict[str, Any],
    *,
    repo_root: Path,
    archive_certs_dir: Path,
) -> tuple[Path, dict[str, Any], str]:
    """Authenticate archived cert JSON by exact SHA-256 and ensure byte-identical copy in results/json/."""
    dst = repo_root / spec["dest_rel"]
    want_sha = spec["sha256"]
    if dst.is_file():
        raw, _, got_sha = _read_regular_nofollow_bytes(dst)
        if got_sha != want_sha:
            raise SotaBookError(f"{spec['book_id']}: existing {dst} SHA-256 {got_sha} != {want_sha}")
    else:
        src_dir = Path(spec.get("archive_dir") or archive_certs_dir)
        src = src_dir / spec["archive_file"]
        raw, _, got_sha = _read_regular_nofollow_bytes(src)
        if got_sha != want_sha:
            raise SotaBookError(f"{spec['book_id']}: archive {src} SHA-256 {got_sha} != {want_sha}")
        atomic_write_file_bytes(dst, raw, mode=0o644, sync_parent=True)
    return dst, json.loads(raw.decode("utf-8")), want_sha


def _recompute_static_dossier(spec: dict[str, Any], dossier: dict[str, Any]) -> dict[str, Any]:
    bid = spec["book_id"]
    if (
        dossier.get("pair") != spec["pair"]
        or int(dossier.get("horizon_min", -1)) != int(spec["horizon_minutes"])
        or dossier.get("side") != "UP"
        or abs(float(dossier.get("cov", -1.0)) - float(spec["cov"])) > 1e-12
        or dossier.get("qmode") != spec["qmode"]
        or dossier.get("all_5_gates_passed") is not True
    ):
        raise SotaBookError(f"{bid}: static dossier metadata mismatch")

    paths = (dossier.get("G1_cpcv") or {}).get("paths") or []
    if len(paths) != 15:
        raise SotaBookError(f"{bid}: expected 15 CPCV paths, got {len(paths)}")
    wrs = np.array([float(p["wr"]) for p in paths], dtype=np.float64)
    p10_wr = float(np.percentile(wrs, 10))
    mean_wr = float(np.mean(wrs))
    paths_clear = int(np.sum(wrs >= PROGRAM_HURDLE_WR))
    if not (paths_clear >= 12 and p10_wr >= PROGRAM_HURDLE_WR):
        raise SotaBookError(f"{bid}: G1 recompute failed ({paths_clear}/15, p10={p10_wr:.6f})")

    fwd = (dossier.get("G1_cpcv") or {}).get("forward_folds") or []
    fwd_clear = sum(1 for f in fwd if float(f["wr"]) >= PROGRAM_HURDLE_WR)
    fwd_mean_ev = float(np.mean([float(f["ev"]) for f in fwd]))
    if len(fwd) < 4 or fwd_clear < 3:
        raise SotaBookError(f"{bid}: forward_folds recompute failed ({fwd_clear}/{len(fwd)})")

    frz = dossier.get("frozen_2025_to_2026_oos") or {}
    if int(frz.get("n", 0)) < 50 or float(frz.get("wr", 0.0)) < PROGRAM_HURDLE_WR:
        raise SotaBookError(f"{bid}: frozen_2025_to_2026_oos failed ({frz})")

    disj = dossier.get("disjoint_seeds") or {}
    if int(disj.get("paths_clear_0541", 0)) < 12 or float(disj.get("p10_wr", 0.0)) < PROGRAM_HURDLE_WR:
        raise SotaBookError(f"{bid}: disjoint_seeds failed ({disj})")

    g2_ex = np.array([float(p["g2_excess_hour_vol"]) for p in paths], dtype=np.float64)
    g2_mean = float(np.mean(g2_ex))
    g2_pos = int(np.sum(g2_ex > 0.0))
    if not (g2_mean > 0.0 and g2_pos >= 12):
        raise SotaBookError(f"{bid}: G2 recompute failed (mean={g2_mean:.6f}, pos={g2_pos}/15)")

    d4_wrs = np.array([float(p["delay_wr"]["4"]) for p in paths], dtype=np.float64)
    d29_wrs = np.array([float(p["delay_wr"]["29"]) for p in paths], dtype=np.float64)
    d4_p10 = float(np.percentile(d4_wrs, 10))
    d4_clr = int(np.sum(d4_wrs >= PROGRAM_HURDLE_WR))
    d29_p10 = float(np.percentile(d29_wrs, 10))
    if not (d4_clr >= 12 and d4_p10 >= PROGRAM_HURDLE_WR and d29_p10 >= PROGRAM_HURDLE_WR):
        raise SotaBookError(f"{bid}: G3 recompute failed (d4_p10={d4_p10:.6f}, d29_p10={d29_p10:.6f})")

    g4_shifts = (dossier.get("G4_sign_null") or {}).get("shifts") or []
    readable = [s for s in g4_shifts if int(s.get("paths_counted", 0)) >= 12]
    null_p10s = [float(s["p10_wr"]) for s in readable]
    null_max = max(null_p10s) if null_p10s else float("nan")
    null_passes = sum(1 for s in readable if s.get("passed_0541_path_test") is True)
    null_ge_real = sum(1 for v in null_p10s if v >= p10_wr)
    if not (len(readable) == 16 and null_passes <= 1 and null_ge_real == 0 and null_max < p10_wr):
        raise SotaBookError(f"{bid}: G4 recompute failed (readable={len(readable)}, passes={null_passes})")
    g4_rank = f"{len(readable) + 1 - null_ge_real}/{len(readable) + 1}"

    ev180 = 1.80 * wrs - 1.0
    ev182 = DEV_REF_PAYOUT * wrs - 1.0
    p10_ev_180 = float(np.percentile(ev180, 10))
    mean_ev_180 = float(np.mean(ev180))
    pos_180 = int(np.sum(ev180 > 0.0))
    p10_ev_182 = float(np.percentile(ev182, 10))
    mean_ev_182 = float(np.mean(ev182))
    pos_182 = int(np.sum(ev182 > 0.0))
    ann_lg_p10 = float(np.percentile([float(p["qk"]["ann_log_growth"]) for p in paths], 10))
    est_tpy = int(round(float(np.mean([float(p["n"]) / float(p["path_years"]) for p in paths]))))
    if not (p10_ev_180 > 0.0 and pos_180 >= 12 and p10_ev_182 > 0.0 and pos_182 >= 12):
        raise SotaBookError(f"{bid}: G5 recompute failed (p10_ev@1.80={p10_ev_180:.6f})")

    return {
        "paths_counted": len(paths),
        "paths_clear_0541": paths_clear,
        "p10_wr": p10_wr,
        "mean_wr": mean_wr,
        "moved_up_rate": float(dossier["moved_up_rate"]),
        "tie_rate": float(dossier["tie_rate"]),
        "fwd_clear": fwd_clear,
        "fwd_total": len(fwd),
        "fwd_mean_ev": fwd_mean_ev,
        "frozen_n": int(frz["n"]),
        "frozen_wr": float(frz["wr"]),
        "disj_p10_wr": float(disj["p10_wr"]),
        "disj_mean_wr": float(disj["mean_wr"]),
        "disj_paths_clear": int(disj["paths_clear_0541"]),
        "g2_mean": g2_mean,
        "g2_pos": g2_pos,
        "d4_p10": d4_p10,
        "d4_clr": d4_clr,
        "d29_p10": d29_p10,
        "g4_rank": g4_rank,
        "g4_null_max_p10": null_max,
        "g4_null_passes": null_passes,
        "p10_ev_180": p10_ev_180,
        "mean_ev_180": mean_ev_180,
        "pos_180": pos_180,
        "p10_ev_182": p10_ev_182,
        "mean_ev_182": mean_ev_182,
        "pos_182": pos_182,
        "ann_lg_p10": ann_lg_p10,
        "est_trades_per_year": est_tpy,
    }


def _recompute_rolling_dossier(spec: dict[str, Any], dossier: dict[str, Any]) -> dict[str, Any]:
    bid = spec["book_id"]
    cadence_days = int(spec.get("cadence_days", 14))
    session_mode = str(spec.get("session_mode", "ny"))
    rec_hl = float(spec.get("recency_half_life_days", 0.0))
    want_fset = spec.get("policy_feature_set")
    if cadence_days not in (7, 14):
        raise SotaBookError(f"{bid}: unsupported rolling cadence_days={cadence_days}")
    if (
        dossier.get("pair") != spec["pair"]
        or int(dossier.get("horizon_min", -1)) != int(spec["horizon_minutes"])
        or dossier.get("side") != "UP"
        or abs(float(dossier.get("cov", -1.0)) - float(spec["cov"])) > 1e-12
        or dossier.get("qmode") != spec["threshold_mode"]
        or dossier.get("selection_mode") != spec["selection_mode"]
        or str(dossier.get("session", "ny")) != session_mode
        or (want_fset is not None and str(dossier.get("feature_set", "")) != str(want_fset))
        or not math.isclose(float(dossier.get("recency_hl_days", 0.0)), rec_hl, abs_tol=1e-12)
        or int(dossier.get("train_days", -1)) != int(spec["train_days"])
        or int(dossier.get("cadence_days", 14)) != cadence_days
        or dossier.get("all_5_gates_passed") is not True
    ):
        raise SotaBookError(f"{bid}: rolling dossier metadata mismatch")

    gates = dossier.get("gates") or {}
    if not all(gates.get(gk) is True for gk in ("G1", "G2", "G3", "G4", "G5")):
        raise SotaBookError(f"{bid}: rolling dossier gates not all True ({gates})")

    expected_shifts = ("0", "2", "4", "5") if cadence_days == 7 else ("0", "3", "7", "10")
    shifts = dossier.get("shifts") or {}
    if set(shifts.keys()) != set(expected_shifts):
        raise SotaBookError(f"{bid}: expected 4 calendar boundary shifts {'/'.join(expected_shifts)}")

    s0 = shifts["0"]
    sub15 = s0.get("sub15") or {}
    sub15_p10 = float(sub15["p10_wr"])
    sub15_p10_ev = float(sub15["p10_ev"])
    sub15_clear = int(sub15["paths_clear_0541"])
    sub15_counted = int(sub15["paths_counted"])
    sub15_g2_pos = int(sub15["g2_paths_pos"])
    ref_payout = float(dossier.get("ref_payout", DEV_REF_PAYOUT))
    min_payout = float(spec["min_payout_ratio"])
    if (
        sub15_counted < 12
        or sub15_p10 < PROGRAM_HURDLE_WR
        or sub15_p10_ev <= 0.0
        or ref_payout < min_payout - 1e-12
        or (min_payout * sub15_p10 - 1.0) <= 0.0
        or sub15_clear / max(1, sub15_counted) < 0.80
        or sub15_g2_pos < 12
    ):
        raise SotaBookError(f"{bid}: +0d sub15 recompute failed ({sub15}, min_payout={min_payout}, ref_payout={ref_payout})")
    if float(s0["ev_ci95"][0]) <= 0.0:
        raise SotaBookError(f"{bid}: +0d ev_ci95_lo <= 0 ({s0['ev_ci95']})")
    fresh0 = s0.get("freshness") or {}
    if int(fresh0.get("fresh_midchg_le2s_n", 0)) < 30 or float(fresh0.get("fresh_midchg_le2s_wr", 0.0)) < PROGRAM_HURDLE_WR:
        raise SotaBookError(f"{bid}: +0d fresh_midchg_le2s check failed ({fresh0})")

    min_shift_wr = min(float(shifts[k]["wr"]) for k in expected_shifts)
    min_shift_n = min(int(shifts[k]["n"]) for k in expected_shifts)
    min_shift_g2 = min(float(shifts[k]["g2_excess"]) for k in expected_shifts)
    min_shift_d4 = min(float(shifts[k]["delays"]["4"]["wr"]) for k in expected_shifts)
    min_shift_d29 = min(float(shifts[k]["delays"]["29"]["wr"]) for k in expected_shifts)
    min_n_floor = 80 if session_mode in {"ny_pm", "tokyo_asia"} else 95
    if not (min_shift_wr >= 0.58 and min_shift_n >= min_n_floor and min_shift_g2 > 0.0 and min_shift_d4 >= PROGRAM_HURDLE_WR and min_shift_d29 >= PROGRAM_HURDLE_WR):
        raise SotaBookError(
            f"{bid}: rolling shift bounds failed (wr={min_shift_wr:.4f}, n={min_shift_n}, min_n_floor={min_n_floor}, g2={min_shift_g2:.4f}, d4={min_shift_d4:.4f}, d29={min_shift_d29:.4f})"
        )

    g4 = dossier.get("G4_sign_null") or {}
    g4_shifts = g4.get("shifts") or []
    readable = [s for s in g4_shifts if s.get("readable") is True]
    joint_passes = sum(1 for s in readable if s.get("joint_pass") is True)
    real_wr = float(s0["wr"])
    real_g2 = float(s0["g2_excess"])
    wr_ge = sum(1 for s in readable if float(s["wr"]) >= real_wr)
    g2_ge = sum(1 for s in readable if float(s["g2_excess"]) >= real_g2)
    null_max_wr = max(float(s["wr"]) for s in readable) if readable else float("nan")
    if not (len(readable) == 16 and joint_passes <= 1 and wr_ge == 0 and g2_ge == 0):
        raise SotaBookError(f"{bid}: rolling G4 recompute failed (readable={len(readable)}, joint={joint_passes}, wr_ge={wr_ge}, g2_ge={g2_ge})")

    # Annualize trade rate from actual +0d trade timestamps span
    t_ts = s0.get("trade_ts") or []
    span_years = max(0.25, (int(t_ts[-1]) - int(t_ts[0])) / (365.25 * 86400.0)) if len(t_ts) >= 2 else 0.5
    est_tpy = round(float(s0["n"]) / span_years, 2)

    return {
        "primary_n": int(s0["n"]),
        "primary_wins": int(s0["wins"]),
        "primary_wr": real_wr,
        "primary_ev": float(s0["ev"]),
        "primary_ev_ci95": [float(s0["ev_ci95"][0]), float(s0["ev_ci95"][1])],
        "primary_g2": real_g2,
        "sub15_p10_wr": sub15_p10,
        "sub15_p10_ev": float(sub15["p10_ev"]),
        "sub15_clear": sub15_clear,
        "sub15_counted": sub15_counted,
        "sub15_g2_pos": int(sub15["g2_paths_pos"]),
        "min_shift_wr": min_shift_wr,
        "min_shift_n": min_shift_n,
        "min_shift_g2": min_shift_g2,
        "min_shift_d4": min_shift_d4,
        "min_shift_d29": min_shift_d29,
        "g4_readable": len(readable),
        "g4_joint_passes": joint_passes,
        "g4_null_max_wr": null_max_wr,
        "g4_rank_wr": f"{len(readable) + 1 - wr_ge}/{len(readable) + 1}",
        "g4_rank_g2": f"{len(readable) + 1 - g2_ge}/{len(readable) + 1}",
        "est_trades_per_year": est_tpy,
        "cadence_days": cadence_days,
        "ref_payout": ref_payout,
    }


def _session_mask_usdjpy(ts: np.ndarray, horizon_minutes: int) -> np.ndarray:
    dt_utc = pd.to_datetime(ts, unit="s", utc=True)
    dt_ny = dt_utc.tz_convert(NY_TZ)
    wd = dt_ny.dayofweek.to_numpy()
    ny_mod = dt_ny.hour.to_numpy() * 60 + dt_ny.minute.to_numpy()
    ny_end_mod = 16 * 60 + 50 - int(horizon_minutes)
    return (wd < 5) & (ny_mod >= 480) & (ny_mod < ny_end_mod) & (dt_utc.hour.to_numpy() < 21)


def _freeze_static_usdjpy_absstack15(
    spec: dict[str, Any],
    *,
    dossier_path: Path,
    dossier_sha: str,
    recomp: dict[str, Any],
    df_dev: pd.DataFrame,
    fcols: list[str],
    ts_ticks: np.ndarray,
    px_ticks: np.ndarray,
    dataset_sha: str,
    ticks_sha: str,
    allow_overwrite: bool,
    repo_root: Path,
) -> Path:
    bid = spec["book_id"]
    hm = int(spec["horizon_minutes"])
    horizon_s = hm * 60
    purge_s = horizon_s + 300
    cov = float(spec["cov"])
    qmode = str(spec["qmode"])
    min_pay = float(spec["min_payout_ratio"])

    ts_all = df_dev["decision_ts"].to_numpy(dtype=np.int64)
    X_all = df_dev[fcols].to_numpy(dtype=np.float64)
    row_ok = np.mean(~np.isfinite(X_all), axis=1) < 0.50
    sess = _session_mask_usdjpy(ts_all, hm)
    cutoff_ok = (ts_all + 1 + 29 + horizon_s + TOL_S) < int(CUTOFF_UTC)
    elig = np.flatnonzero(row_ok & sess & cutoff_ok)

    ret0, val0, ent0, ext0 = settle_with_intervals(ts_all, ts_ticks, px_ticks, horizon_s=horizon_s, tol_s=TOL_S)
    val0 &= (ts_all + 1 + horizon_s + TOL_S) < int(CUTOFF_UTC)
    idx_elig_settled = elig[val0[elig] & np.isfinite(ret0[elig])]

    n_val = max(500, int(round(len(idx_elig_settled) * 0.15)))
    va_idx = idx_elig_settled[-n_val:]
    va_lo_ts = int(ts_all[va_idx[0]])
    va_lo_entry = int(ent0[va_idx[0]])
    fit_all_idx = idx_elig_settled[
        (ts_all[idx_elig_settled] < (va_lo_ts - purge_s))
        & (ext0[idx_elig_settled] > 0)
        & (ext0[idx_elig_settled] < va_lo_entry)
    ]

    mv_in_fit = ret0[fit_all_idx] != 0.0
    mv_fit_idx = fit_all_idx[mv_in_fit]
    y_fit = (ret0[mv_fit_idx] > 0.0).astype(np.int64)
    abs_r = np.abs(ret0[mv_fit_idx]).astype(np.float64)
    sw_mv = abs_r / (float(abs_r.mean()) + 1e-18)

    Xf_all = X_all[fit_all_idx]
    med = np.nanmedian(np.where(np.isfinite(Xf_all), Xf_all, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float64)
    Zf_all = np.where(np.isfinite(Xf_all), Xf_all, med).astype(np.float64)
    mu = Zf_all.mean(axis=0).astype(np.float64)
    sd = (Zf_all.std(axis=0) + 1e-12).astype(np.float64)
    Zf_all = np.clip((Zf_all - mu) / sd, -5.0, 5.0)

    Xv = X_all[va_idx]
    Zv = np.clip((np.where(np.isfinite(Xv), Xv, med).astype(np.float64) - mu) / sd, -5.0, 5.0)
    gamma = 1.0 / max(1, len(fcols))

    ny_list: list[Any] = []
    sgd_list: list[Any] = []
    p_nys_val = np.zeros(len(va_idx), dtype=np.float64)
    for seed in range(15):
        rng = np.random.default_rng(1000 + seed * 37)
        sub = rng.choice(len(Zf_all), 45_000, replace=False) if len(Zf_all) > 45_000 else np.arange(len(Zf_all))
        ny = Nystroem(kernel="rbf", gamma=gamma, n_components=500, random_state=seed)
        ny.fit(Zf_all[sub])
        Fk_all = ny.transform(Zf_all)
        sgd = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=30, tol=1e-4, random_state=seed)
        sgd.fit(Fk_all[mv_in_fit], y_fit, sample_weight=sw_mv)
        p_nys_val += sgd.predict_proba(ny.transform(Zv))[:, 1]
        ny_list.append(ny)
        sgd_list.append(sgd)
    p_nys_val /= 15.0

    # LightGBM is fit unweighted on named DataFrame matching common_dev_eval.py verbatim.
    lgb_clf = lgb.LGBMClassifier(**LGB_PARAMS_BASE)
    lgb_clf.fit(pd.DataFrame(Xf_all[mv_in_fit], columns=fcols), y_fit)
    p_lgb_val = np.asarray(lgb_clf.booster_.predict(Xv), dtype=np.float64)
    p_val = 0.5 * p_nys_val + 0.5 * p_lgb_val

    if qmode == "sidecal":
        conf_thr = max(0.0, float(np.quantile(p_val, 1.0 - cov, method="linear")) - 0.5)
    else:
        conf_thr = float(np.quantile(np.abs(p_val - 0.5), 1.0 - cov, method="linear"))

    y_val = (ret0[va_idx] > 0.0).astype(np.int64)
    cal_clf = LogisticRegression(C=1.0, max_iter=1000).fit(_clipped_logits(p_val).reshape(-1, 1), y_val)
    platt_coef = float(cal_clf.coef_[0, 0])
    platt_int = float(cal_clf.intercept_[0])
    if not (math.isfinite(platt_coef) and platt_coef > 0.0 and math.isfinite(platt_int)):
        raise SotaBookError(f"{bid}: non-positive Platt calibration on full-DEV val block ({platt_coef}, {platt_int})")

    # Build 7-input stack reload parity matrix (finite, NaN-imputed, UP pass, UP reject, DOWN)
    up_pass_rel = np.flatnonzero((p_val > 0.5) & (np.abs(p_val - 0.5) >= conf_thr))[:30]
    up_rej_rel = np.flatnonzero((p_val > 0.5) & (np.abs(p_val - 0.5) < conf_thr))[:30]
    down_rel = np.flatnonzero(p_val < 0.5)[:30]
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
    exp_probs = 0.5 * p_nys_par + 0.5 * p_lgb_par
    exp_dirs = ["UP" if p > 0.5 else ("DOWN" if p < 0.5 else "FLAT") for p in exp_probs]
    exp_gates = [(d == "UP" and abs(float(p) - 0.5) >= conf_thr) for d, p in zip(exp_dirs, exp_probs)]
    exp_cal_pres = [d == "UP" for d in exp_dirs]
    p_clip = np.clip(exp_probs, 1e-6, 1.0 - 1e-6)
    l_par = np.clip(np.log(p_clip / (1.0 - p_clip)), -15.0, 15.0)
    exp_up_cal = 1.0 / (1.0 + np.exp(-(platt_coef * l_par + platt_int)))

    arrays = extract_nystroem_lgb_stack_arrays(med, mu, sd, ny_list, sgd_list, blend_weight=0.5)
    lgb_txt_bytes = serialize_sota_lgb_txt_bytes(
        lgb_clf, fcols, num_iteration=int(lgb_clf.booster_.current_iteration())
    )
    evidence_rel = str(dossier_path.resolve().relative_to(repo_root.resolve()))

    certs: dict[str, dict[str, Any]] = {
        "G1_cpcv": {
            "passed": True,
            "evidence_json": evidence_rel,
            "evidence_sha256": dossier_sha,
            "paths_clear": int(recomp["paths_clear_0541"]),
            "paths_counted": int(recomp["paths_counted"]),
            "p10_wr": round(recomp["p10_wr"], 6),
            "mean_wr": round(recomp["mean_wr"], 6),
            "moved_up_rate": round(recomp["moved_up_rate"], 6),
            "tie_rate": round(recomp["tie_rate"], 6),
            "forward_folds_clear": f"{recomp['fwd_clear']}/{recomp['fwd_total']}",
            "forward_mean_ev": round(recomp["fwd_mean_ev"], 6),
            "frozen_2025_to_2026_n": int(recomp["frozen_n"]),
            "frozen_2025_to_2026_wr": round(recomp["frozen_wr"], 6),
            "disjoint_seeds_p10_wr": round(recomp["disj_p10_wr"], 6),
            "disjoint_seeds_paths_clear": int(recomp["disj_paths_clear"]),
            "validity_note": (
                f"Owner Decision 1 drift amendment + {PROTOCOL_AMENDMENT_17} (Demo-only) satisfied via "
                f"15/15 CPCV + disjoint seeds + G2 placebo + G4 rank {recomp['g4_rank']} + frozen 2025->2026 OOS"
            ),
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
            "d29_p10_wr": round(recomp["d29_p10"], 6),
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
            "verdict": "FIXED_RATIO_SENSITIVITY_PASS",
            "classification": "fixed_ratio_dev_sensitivity_only_not_decision5",
            f"decision5_per_trade_{hm}m_payout_reading": "unavailable",
            "paths_ev_positive": int(recomp["pos_180"]),
            "paths_counted": int(recomp["paths_counted"]),
            "p10_ev": round(recomp["p10_ev_180"], 6),
            "mean_ev": round(recomp["mean_ev_180"], 6),
            "p10_ev_at_182": round(recomp["p10_ev_182"], 6),
            "mean_ev_at_182": round(recomp["mean_ev_182"], 6),
            "quoted_payout_ratio": min_pay,
            "dev_ref_payout_ratio": DEV_REF_PAYOUT,
            "annual_floor_log_growth_p10": round(recomp["ann_lg_p10"], 6),
        },
        "G6_holdout_or_prospective": {
            "passed": False,
            "live_real_money_eligible": False,
            "mode": "prospective_demo_venue_settled",
            "reason": (
                "Sealed >= 2026-08-01 holdout preserved untouched; Demo-only under Owner Decision 17; "
                "requires >=50 prospective Demo VENUE_SETTLED trades with EV CI95_lo > 0 via scripts/deriv_live_pnl_ledger.py."
            ),
        },
    }

    return freeze_sota_book(
        book_id=bid,
        pair="USDJPY",
        horizon_minutes=hm,
        allowed_sides=["UP"],
        lifecycle_status=DEMO_CANARY_LIFECYCLE,
        model_kind="nystroem-lgb-stack",
        feature_cols=fcols,
        coverage=cov,
        confidence_threshold=conf_thr,
        refit_cpcv_p10_floors={"UP": round(recomp["p10_wr"], 6)},
        platt_calibration={"UP": {"coef": platt_coef, "intercept": platt_int, "n_val_oos": int(len(va_idx))}},
        gate_certificates=certs,
        summary=(
            f"[USDJPY·{hm}m·UP] SOTA nystroem-lgb-stack (50/50 15-seed |ret|-weighted RBF Nystroem + unweighted LightGBM) "
            f"on 66 native 1s-tick features (cov={cov:.2f}, qmode={qmode}, floor={min_pay:.2f}, Demo-only under {PROTOCOL_AMENDMENT_17}). "
            f"Passed G1 ({recomp['paths_clear_0541']}/15, p10={recomp['p10_wr']:.4f}, mean={recomp['mean_wr']:.4f}, "
            f"moved_up={recomp['moved_up_rate']:.4f}, fwd={recomp['fwd_clear']}/{recomp['fwd_total']}, "
            f"frozen26={recomp['frozen_wr']:.4f} n={recomp['frozen_n']}), disjoint seeds (p10={recomp['disj_p10_wr']:.4f}), "
            f"G2 (+{recomp['g2_mean']:.4f}, {recomp['g2_pos']}/15), G3 (+4s p10={recomp['d4_p10']:.4f}, +29s p10={recomp['d29_p10']:.4f}), "
            f"G4 (rank {recomp['g4_rank']}, null_passes={recomp['g4_null_passes']}/16), and G5 (R=1.80 p10_ev={recomp['p10_ev_180']:+.4f}, "
            f"R=1.82 p10_ev={recomp['p10_ev_182']:+.4f})."
        ),
        metrics={
            "cpcv_paths_clear": f"{recomp['paths_clear_0541']}/{recomp['paths_counted']}",
            "cpcv_p10_wr": round(recomp["p10_wr"], 4),
            "cpcv_mean_wr": round(recomp["mean_wr"], 4),
            "cpcv_p10_ev": round(recomp["p10_ev_180"], 4),
            "cpcv_mean_ev": round(recomp["mean_ev_180"], 4),
            "cpcv_p10_ev_at_182": round(recomp["p10_ev_182"], 4),
            "annual_floor_log_growth_p10": round(recomp["ann_lg_p10"], 4),
            f"decision5_per_trade_{hm}m_payout_reading": "unavailable",
            "est_trades_per_year": recomp["est_trades_per_year"],
        },
        source_script="scripts/build_sota_option1_books.py",
        weights_arrays=arrays,
        lgb_model_bytes=(f"{bid}_lgb_s0.txt", lgb_txt_bytes),
        contract_family="risefall",
        drop_ny_16h=False,
        payout_edge_margin=PAYOUT_EDGE_MARGIN,
        min_payout_ratio=min_pay,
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
            "dev_dataset_parquet_sha256": dataset_sha,
            "usdjpy_dev_ticks_sha256": ticks_sha,
        },
        allow_overwrite=allow_overwrite,
        repo_root=repo_root,
    )


def _publish_rolling_policy_bundle(
    spec: dict[str, Any],
    *,
    dossier_path: Path,
    dossier_sha: str,
    recomp: dict[str, Any],
    feature_cols: list[str],
    repo_root: Path,
) -> dict[str, Any]:
    bid = spec["book_id"]
    hm = int(spec["horizon_minutes"])
    cadence_days = int(recomp["cadence_days"])
    proto_amend = str(spec.get("protocol_amendment") or PROTOCOL_AMENDMENT_17)
    req_pos_platt = spec["selection_mode"] == "platt_ev"
    evidence_rel = str(dossier_path.resolve().relative_to(repo_root.resolve()))
    created_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    pol_obj: dict[str, Any] = {
        "schema": SOTA_ROLLING_POLICY_SCHEMA,
        "book_id": bid,
        "book_mode": ROLLING_BOOK_MODE,
        "protocol_amendment": proto_amend,
        "pair": spec["pair"],
        "horizon_minutes": hm,
        "allowed_sides": ["UP"],
        "contract_family": "risefall",
        "model_kind": spec["model_kind"],
        "n_seeds": 5,
        "n_components": 500,
        "feature_cols": list(feature_cols),
        "coverage": float(spec["cov"]),
        "threshold_mode": spec["threshold_mode"],
        "sample_weighting": spec["sample_weighting"],
        "selection_mode": spec["selection_mode"],
        "train_days": int(spec["train_days"]),
        "warmup_days": 7,
        "refit_cadence_days": cadence_days,
        "max_vintage_age_days": cadence_days,
        "cadence_origin_utc_epoch": CADENCE_ORIGIN_UTC_EPOCH,
        "block_val_gap_s": int(spec.get("block_val_gap_s", hm * 60)),
        "settle_tol_s": 30 if hm <= 15 else TOL_S,
        "require_positive_platt_slope": req_pos_platt,
        "drop_ny_16h": False,
        "min_payout_ratio": float(spec["min_payout_ratio"]),
        "payout_edge_margin": PAYOUT_EDGE_MARGIN,
        "rolling_oos_p10_floors": {"UP": round(recomp["sub15_p10_wr"], 6)},
        f"decision5_per_trade_{hm}m_payout_reading": "unavailable",
        "runtime_candidate_rule": (
            "conf_thr_then_live_quote_ev_and_fill_cooldown"
            if req_pos_platt
            else "raw_top_cov_conf_thr_and_quote_floor_cooldown"
        ),
    }
    if "session_mode" in spec:
        pol_obj["session_mode"] = str(spec["session_mode"])
    if "recency_half_life_days" in spec:
        pol_obj["recency_half_life_days"] = float(spec["recency_half_life_days"])
    if "policy_feature_set" in spec:
        pol_obj["feature_set"] = str(spec["policy_feature_set"])
    if "cooldown_gap_s" in spec:
        pol_obj["cooldown_gap_s"] = int(spec["cooldown_gap_s"])
    if "strict_whole_contract_session" in spec:
        pol_obj["strict_whole_contract_session"] = bool(spec["strict_whole_contract_session"])
    pol_fname = f"{bid}_policy.json"
    pol_bytes = serialize_sota_strategy_bytes(pol_obj)
    pol_sha = hashlib.sha256(pol_bytes).hexdigest()
    cid = compute_sota_content_id_from_buffers([(pol_fname, pol_bytes)])

    metrics = {
        "rolling_oos_primary_wr": round(recomp["primary_wr"], 4),
        "rolling_oos_p10_wr": round(recomp["sub15_p10_wr"], 4),
        "rolling_oos_paths_clear": f"{recomp['sub15_clear']}/{recomp['sub15_counted']}",
        "rolling_oos_mean_ev": round(recomp["primary_ev"], 4),
        "rolling_oos_p10_ev": round(recomp["sub15_p10_ev"], 4),
        "est_trades_per_year": recomp["est_trades_per_year"],
        f"decision5_per_trade_{hm}m_payout_reading": "unavailable",
    }
    manifest_obj: dict[str, Any] = {
        "schema": SOTA_MANIFEST_SCHEMA,
        "id": bid,
        "book_mode": ROLLING_BOOK_MODE,
        "protocol_amendment": proto_amend,
        "pair": spec["pair"],
        "horizon_minutes": hm,
        "allowed_sides": ["UP"],
        "lifecycle_status": DEMO_ROLLING_LIFECYCLE,
        "model_kind": spec["model_kind"],
        "settlement_substrate": "deriv_1s_ticks",
        "content_id": cid,
        "created_utc": created_utc,
        "artifacts": [
            {"file": pol_fname, "bytes": len(pol_bytes), "sha256": pol_sha},
        ],
        "gate_certificates": {
            "G1_rolling_oos": {
                "passed": True,
                "protocol_amendment": proto_amend,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "primary_n": recomp["primary_n"],
                "primary_wr": round(recomp["primary_wr"], 6),
                "primary_ev": round(recomp["primary_ev"], 6),
                "primary_ev_ci95": [round(x, 6) for x in recomp["primary_ev_ci95"]],
                "p10_wr": round(recomp["sub15_p10_wr"], 6),
                "paths_clear_0541": recomp["sub15_clear"],
                "paths_counted": recomp["sub15_counted"],
                "min_shift_wr": round(recomp["min_shift_wr"], 6),
                "min_shift_n": recomp["min_shift_n"],
                "est_trades_per_year": recomp["est_trades_per_year"],
                "note": (
                    f"Overlapping C(6,2) rolling sub-block pair-paths on causal {cadence_days}d/{spec['train_days']}d DEV stream "
                    f"(<2026-08-01); NOT strict_certificate CPCV."
                ),
            },
            "G2_placebo": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "primary_excess_hour_vol": round(recomp["primary_g2"], 6),
                "min_shift_excess_hr_rv": round(recomp["min_shift_g2"], 6),
                "paths_positive": recomp["sub15_g2_pos"],
                "verdict": "SKILL BEYOND DRIFT TIMING",
            },
            "G3_entry_delay": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "min_shift_d4_wr": round(recomp["min_shift_d4"], 6),
                "min_shift_d29_wr": round(recomp["min_shift_d29"], 6),
                "verdict_delay": "OPERATIONALLY ROBUST",
                "verdict_staleness": "NOT A STALE-FEED ARTIFACT",
            },
            "G4_sign_null": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                "readable_nulls": recomp["g4_readable"],
                "null_joint_passes": recomp["g4_joint_passes"],
                "null_max_wr": round(recomp["g4_null_max_wr"], 6),
                "rank_wr": recomp["g4_rank_wr"],
                "rank_excess_hr_rv": recomp["g4_rank_g2"],
                "null_protocol": "circular_week_shift_donor_interval_purged_with_receiver_time_causal_blocks",
            },
            "G5_payout": {
                "passed": True,
                "evidence_json": evidence_rel,
                "evidence_sha256": dossier_sha,
                f"decision5_per_trade_{hm}m_payout_reading": "unavailable",
                "quoted_payout_ratio": round(float(recomp["ref_payout"]), 4),
                "min_payout_ratio": float(spec["min_payout_ratio"]),
                "mean_ev": round(recomp["primary_ev"], 6),
                "p10_ev": round(recomp["sub15_p10_ev"], 6),
                "verdict": "PAYOUT-CLEARED",
            },
            "G6_holdout_or_prospective": {
                "passed": False,
                "live_real_money_eligible": False,
                "mode": "prospective_demo_venue_settled_rotating_vintage",
                "reason": (
                    f"Demo-only rotating-vintage canary under {proto_amend}; requires >=50 prospective "
                    "Demo VENUE_SETTLED trades with EV CI95_lo > 0 verified against canonical transitions.jsonl; "
                    "never authorizes live CR* trading."
                ),
            },
        },
        "metrics": metrics,
        "summary": (
            f"[{spec['pair']}·{hm}m·UP] Bounded Demo-only {cadence_days}d trailing-{spec['train_days']}d causal rolling-refit policy "
            f"({spec['model_kind']}, {spec['feature_set']}, weighting={spec['sample_weighting']}, "
            f"threshold={spec['threshold_mode']}, selection={spec['selection_mode']}, cov={spec['cov']:.2f}, "
            f"min_payout={spec['min_payout_ratio']:.2f}) under {proto_amend}. "
            f"DEV +0d wr={recomp['primary_wr']:.4f} (n={recomp['primary_n']}, sub15 p10={recomp['sub15_p10_wr']:.4f}), "
            f"G4 rank {recomp['g4_rank_wr']} (joint_passes={recomp['g4_joint_passes']}/16)."
        ),
    }

    bdir = repo_root / "books" / bid
    bdir.mkdir(parents=True, exist_ok=True)
    atomic_write_file_bytes(bdir / pol_fname, pol_bytes, mode=0o644, sync_parent=False)
    man_fname = f"{bid}.manifest.json"
    atomic_write_file_bytes(bdir / man_fname, serialize_sota_strategy_bytes(manifest_obj), mode=0o644, sync_parent=True)

    return {
        "id": bid,
        "book_mode": ROLLING_BOOK_MODE,
        "pair": spec["pair"],
        "horizon_minutes": hm,
        "allowed_sides": ["UP"],
        "lifecycle_status": DEMO_ROLLING_LIFECYCLE,
        "model_kind": spec["model_kind"],
        "content_id": cid,
        "manifest": f"books/{bid}/{man_fname}",
        "metrics": metrics,
    }


def build_all(
    *,
    repo_root: Path = REPO_ROOT,
    archive_certs_dir: Path = DEFAULT_ARCHIVE_CERTS_DIR,
    allow_overwrite: bool = False,
    rolling_only: bool = False,
) -> dict[str, Any]:
    if rolling_only and allow_overwrite:
        raise SotaBookError("--rolling-only refuses --allow-overwrite to preserve existing published bundles byte-identically")
    # 1. Authenticate & copy all DEV cert dossiers (Option 1 + reserve) and recompute all 5 DEV gates
    verified: dict[str, dict[str, Any]] = {}
    for spec in DOSSIER_SPECS:
        dst_p, dossier, d_sha = _sync_and_verify_dossier(
            spec, repo_root=repo_root, archive_certs_dir=archive_certs_dir
        )
        recomp = (
            _recompute_static_dossier(spec, dossier)
            if spec["role"] == "static"
            else _recompute_rolling_dossier(spec, dossier)
        )
        verified[spec["book_id"]] = {"spec": spec, "path": dst_p, "sha256": d_sha, "recomp": recomp}
        print(f"[build_option1] Verified DEV 5-gate dossier ({spec['role']}): {spec['book_id']} sha256={d_sha[:12]}", flush=True)

    # 2. Load pinned <2026-08-01 USDJPY DEV dataset + 1s ticks ONCE and freeze the 2 static books (skipped under --rolling-only)
    static_out: dict[str, Any] = {}
    fcols_core66: list[str] | None = None
    if not rolling_only:
        print("[build_option1] Loading pinned <2026-08-01 USDJPY DEV dataset + 1s ticks...", flush=True)
        dev_manifest = load_pinned_dev_manifest(DEFAULT_DEV_DATASET_DIR)
        df_dev = load_pinned_dev_parquet("USDJPY", DEFAULT_DEV_DATASET_DIR)
        dataset_sha = str(PINNED_DEV_PARQUETS["USDJPY"][1])
        fcols_core66 = select_core66_columns(df_dev)
        ts_ticks, px_ticks, _ = load_pinned_dev_ticks(
            "USDJPY",
            dev_dir=DEFAULT_DEV_DATASET_DIR,
            ticks_root=DEFAULT_TICKS_ROOT,
            manifest=dev_manifest,
        )
        ticks_sha = str(DEV_MANIFEST_SHA256)

        for spec in DOSSIER_SPECS:
            if spec["role"] != "static":
                continue
            bid = spec["book_id"]
            v = verified[bid]
            print(f"[build_option1] Fitting & freezing static {bid}...", flush=True)
            m_path = _freeze_static_usdjpy_absstack15(
                spec,
                dossier_path=v["path"],
                dossier_sha=v["sha256"],
                recomp=v["recomp"],
                df_dev=df_dev,
                fcols=fcols_core66,
                ts_ticks=ts_ticks,
                px_ticks=px_ticks,
                dataset_sha=dataset_sha,
                ticks_sha=ticks_sha,
                allow_overwrite=allow_overwrite,
                repo_root=repo_root,
            )
            man = json.loads(m_path.read_text(encoding="utf-8"))
            static_out[bid] = {"content_id": man["content_id"], "manifest": str(m_path)}

    # 3. Publish rolling policies using canonical core66 / core70 ordered columns
    incumbent_roll_pol = json.loads(
        (repo_root / "books" / "USDJPY.sota_roll14d_m60_up.v1" / "USDJPY.sota_roll14d_m60_up.v1_policy.json").read_text(encoding="utf-8")
    )
    core66_cols = list(incumbent_roll_pol["feature_cols"])
    if len(core66_cols) != 66 or len(set(core66_cols)) != 66:
        raise SotaBookError(f"unexpected core66 width {len(core66_cols)}")
    if fcols_core66 is not None and core66_cols != fcols_core66:
        raise SotaBookError("core66 ordered feature list drift between incumbent rolling policy and dataset_dev_v0.1")
    incumbent_cross_strat = json.loads(
        (repo_root / "books" / "AUDNZD.sota_stack30_m30_up.v1" / "AUDNZD.sota_stack30_m30_up.v1_strategy.json").read_text(encoding="utf-8")
    )
    core70_cols = list(incumbent_cross_strat["feature_cols"])
    if len(core70_cols) != 70 or len(set(core70_cols)) != 70:
        raise SotaBookError(f"unexpected core70 width {len(core70_cols)}")

    r_idx_path = repo_root / "books" / "SOTA_ROLLING_INDEX.json"
    r_idx_obj = json.loads(r_idx_path.read_text(encoding="utf-8"))
    if r_idx_obj.get("schema") != SOTA_ROLLING_INDEX_SCHEMA or not isinstance(r_idx_obj.get("books"), list):
        raise SotaBookError("malformed existing books/SOTA_ROLLING_INDEX.json")

    by_id_existing = {ent["id"]: ent for ent in r_idx_obj["books"]}
    incumbent_entry = by_id_existing.get("USDJPY.sota_roll14d_m60_up.v1")
    if incumbent_entry is None:
        raise SotaBookError("missing incumbent USDJPY.sota_roll14d_m60_up.v1 in SOTA_ROLLING_INDEX.json")

    new_rolling_entries: list[dict[str, Any]] = [incumbent_entry]
    rolling_out: dict[str, Any] = {}
    for spec in DOSSIER_SPECS:
        if spec["role"] != "rolling":
            continue
        bid = spec["book_id"]
        if not allow_overwrite and bid in by_id_existing and (repo_root / "books" / bid / f"{bid}.manifest.json").is_file():
            ent = by_id_existing[bid]
        else:
            v = verified[bid]
            fset_name = str(spec["feature_set"])
            base_cols = core66_cols if fset_name.startswith("core66") else core70_cols
            extra_cols: list[str] = []
            if fset_name.endswith("_micro1s_tribasis"):
                extra_cols = list(MICRO1S_FEATURE_COLS) + list(TRIANGULAR_BASKET_FEATURE_COLS)
            elif fset_name.endswith("_micro1s"):
                extra_cols = list(MICRO1S_FEATURE_COLS)
            elif fset_name.endswith("_tribasis"):
                extra_cols = list(TRIANGULAR_BASKET_FEATURE_COLS)
            fcols_use = base_cols + extra_cols
            ent = _publish_rolling_policy_bundle(
                spec,
                dossier_path=v["path"],
                dossier_sha=v["sha256"],
                recomp=v["recomp"],
                feature_cols=fcols_use,
                repo_root=repo_root,
            )
        new_rolling_entries.append(ent)
        rolling_out[bid] = {"content_id": ent["content_id"], "manifest": ent["manifest"]}

    updated_r_idx = {
        "schema": SOTA_ROLLING_INDEX_SCHEMA,
        "protocol_amendment": f"Owner Decision 15 (2026-11-26) + {PROTOCOL_AMENDMENT_17} + {PROTOCOL_AMENDMENT_18} + {PROTOCOL_AMENDMENT_19} + {PROTOCOL_AMENDMENT_20} + {PROTOCOL_AMENDMENT_21} + {PROTOCOL_AMENDMENT_24}",
        "books": new_rolling_entries,
    }
    atomic_write_file_bytes(r_idx_path, serialize_sota_strategy_bytes(updated_r_idx), mode=0o644, sync_parent=True)

    # 4. Self-verify every rolling policy via canonical loader & assert certified reserves stay strictly excluded!
    for ent in new_rolling_entries:
        pol_loaded = load_rolling_policy(ent["id"], repo_root=repo_root, allow_demo_canary=True)
        if pol_loaded.content_id != ent["content_id"]:
            raise SotaBookError(f"{ent['id']}: reloaded content_id mismatch")
    reserve_dossiers: list[dict[str, Any]] = []
    for spec in DOSSIER_SPECS:
        if spec["role"] != "reserve":
            continue
        reserve_id = spec["book_id"]
        if (repo_root / "books" / reserve_id).exists():
            raise SotaBookError(f"certified reserve {reserve_id} must NOT exist under books/")
        reserve_dossiers.append(
            {
                "book_id": reserve_id,
                "dossier": verified[reserve_id]["spec"]["dest_rel"],
                "sha256": verified[reserve_id]["sha256"],
                "status": "certified_reserve_excluded_from_indexes",
            }
        )

    return {
        "static_books": static_out,
        "rolling_policies": rolling_out,
        "reserve_dossiers": reserve_dossiers,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & verify Option 1 static books, rolling policies, and reserve dossier")
    ap.add_argument("--archive-certs-dir", default=str(DEFAULT_ARCHIVE_CERTS_DIR))
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--rolling-only", action="store_true")
    args = ap.parse_args(argv)
    out = build_all(
        repo_root=REPO_ROOT,
        archive_certs_dir=Path(args.archive_certs_dir),
        allow_overwrite=bool(args.allow_overwrite),
        rolling_only=bool(args.rolling_only),
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
