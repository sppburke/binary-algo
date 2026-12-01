"""Comprehensive positive & negative safety test suite for the SOTA Deriv VPS runtime.

Verifies every DO-NOT-SHIP invariant before any book is frozen or traded:
1. Quote parser & dual floor + calibrated-EV gate (`NaN`, `±inf`, `<=0`, `bool`, missing fields).
2. Demo (`VRTC*`) vs. Live (`CR*` + `DERIV_ALLOW_LIVE_REAL_MONEY=1`) fail-closed boundary.
3. Session, `21:00-23:59 UTC` sub-5h blackout, `16:50-H` NY rollover (`15m` & `30m`, EDT & EST), and `16h` NY haircut gates.
4. Currency-leg concentration caps (`USD` AND `JPY` simultaneously) + persisted SQLite daily-loss, drawdown, stake, open-count, and cooldown circuit breakers.
5. Pure-NumPy `nystroem` & `logit-hourly` book freeze/reload parity (`< 1e-11` vs. `sklearn`), `allowed_sides` enforcement, lifecycle gating (`inactive_candidate` / `demo_venue_settled_canary` / `active`), SHA-256 tamper detection, and symlink rejection.
6. Strict tick-level feature causality (`ts < decision_epoch`) and stale-tick rejection (`deriv_sota_tick_stream.py`).
7. End-to-end async `SotaTradeExecutor` signal -> proposal -> EV-gated buy -> settlement reconciliation -> `deriv_live_pnl_ledger.py` exact-cent promotion gate + 5-error `KILL` tripwire.
"""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier

from deriv_live_pnl_ledger import summarize_settled_queue
from deriv_runtime_core_v2 import (
    SOTA_DERIV_SYMBOLS,
    ExecutorError,
    after_last_start_cutoff_v2,
    assert_non_us_deriv_host,
    contract_type_for,
    currency_leg_exposure,
    evaluate_sota_multiplier_gate,
    evaluate_sota_payout_gate,
    format_barrier_levels,
    is_ny_16h_haircut_window,
    is_venue_sub5h_open,
    parse_quote_v2,
    validate_account_mode,
)
from deriv_sota_executor import (
    RiskBreakerConfig,
    SotaTradeExecutor,
    check_risk_and_exposure,
    connect_sota_queue,
    enqueue_sota_signal,
)
from deriv_sota_tick_stream import (
    MAJORS,
    SotaFeatureError,
    extract_decision_feature_row,
)
from sota_book_freeze import (
    extract_hourly_logit_arrays,
    extract_nystroem_arrays,
    extract_nystroem_ens_arrays,
    freeze_sota_book,
)
from sota_book_runtime import (
    ACTIVE_LIFECYCLE,
    DEMO_CANARY_LIFECYCLE,
    INACTIVE_LIFECYCLE,
    SotaBookError,
    load_enabled_sota_books,
    load_sota_book,
    parse_book_ids_spec,
)


def _expect_raises(exc_type: type[BaseException], fn: Any, *args: Any, **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}, but no exception was raised")


def test_quote_parser_and_dual_ev_gate() -> None:
    for bad_val in (None, 0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "nan", "inf", "-inf", "abc", ""):
        ask, pay, be, reason = parse_quote_v2({"ask_price": bad_val, "payout": 1.85})
        assert reason == "missing_or_invalid_ask", f"failed to reject bad ask {bad_val!r}: {reason}"
        ask2, pay2, be2, reason2 = parse_quote_v2({"ask_price": 1.0, "payout": bad_val})
        assert reason2 == "missing_or_invalid_payout", f"failed to reject bad payout {bad_val!r}: {reason2}"

    # Valid quote passing floor AND calibrated EV
    dec_ok = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.80},
        effective_floor=0.570,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=0.575,
        ev_margin=0.01,
        min_payout_ratio=1.75,
    )
    assert dec_ok.passed and dec_ok.reason is None
    assert abs((dec_ok.calibrated_ev or 0.0) - (0.575 * 1.80 - 1.0)) < 1e-12

    # Fails when 16:00 NY payout haircut drops payout to 1.58 (breakeven = 0.6329 > floor 0.570)
    dec_haircut = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.58},
        effective_floor=0.570,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=0.59,
        ev_margin=0.005,
    )
    assert not dec_haircut.passed and dec_haircut.reason == "edge_not_positive"

    # Passes floor (0.570 > 1/1.76 = 0.56818) but fails calibrated EV margin (0.569 * 1.76 - 1 = +0.00144 < 0.005)
    dec_ev_low = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.76},
        effective_floor=0.570,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=0.569,
        ev_margin=0.005,
    )
    assert not dec_ev_low.passed and dec_ev_low.reason == "calibrated_ev_below_margin"

    # Fails min_payout_ratio
    dec_min_pay = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.74},
        effective_floor=0.585,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=0.59,
        ev_margin=0.005,
        min_payout_ratio=1.75,
    )
    assert not dec_min_pay.passed and dec_min_pay.reason == "payout_below_floor"

    # Fails closed when calibrated_win_prob is None (MAJOR-1) or proposal currency != USD (CRITICAL-3)
    dec_no_cal = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.82},
        effective_floor=0.585,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=None,
        ev_margin=0.005,
    )
    assert not dec_no_cal.passed and dec_no_cal.reason == "missing_calibrated_probability"
    dec_eur = evaluate_sota_payout_gate(
        {"ask_price": 1.0, "payout": 1.82, "currency": "EUR"},
        effective_floor=0.585,
        absolute_breakeven_ceiling=0.60,
        calibrated_win_prob=0.60,
        ev_margin=0.005,
    )
    assert not dec_eur.passed and dec_eur.reason == "non_usd_proposal_currency"


def test_account_mode_isolation() -> None:
    # Valid Demo (WS v3 VRTC*/VRW* and Options v1 D[A-Z]{2}[0-9]+)
    validate_account_mode(
        account_mode="demo",
        account_id="VRTC991122",
        ws_url="wss://api.derivws.com/trading/v1/options/ws/demo",
        env_live_flag="0",
    )
    validate_account_mode(
        account_mode="demo",
        account_id="VRW12345678",
        ws_url="wss://ws.derivws.com/websockets/v3?app_id=1089",
        env_live_flag="0",
    )
    validate_account_mode(
        account_mode="demo",
        account_id="DMO12345678",
        ws_url="wss://api.derivws.com/trading/v1/options/ws/demo",
        env_live_flag="0",
    )
    # Options v1 3-letter D-prefixed ID MUST be refused on WS v3 and in live mode!
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="DMO12345678", ws_url="wss://ws.derivws.com/websockets/v3?app_id=1089", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="DMO12345678", ws_url="wss://api.derivws.com/trading/v1/options/ws/live", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="DMO12345678", ws_url="wss://api.derivws.com/trading/v1/options/ws/live", env_live_flag="1")
    # options_otp transport MUST refuse WS v3 URL even for VRTC/VRW, and MUST NOT leak ?otp=... in error messages!
    try:
        validate_account_mode(account_mode="demo", account_id="VRTC991122", ws_url="wss://ws.derivws.com/websockets/v3?otp=SECRET_OTP_TOK", env_live_flag="0", expected_transport="options_otp")
        raise AssertionError("expected options_otp refusal for v3 URL")
    except ExecutorError as exc:
        assert "SECRET_OTP_TOK" not in str(exc)
    for bad_demo_acct in ("CR887766", "MF123456", "MLT123456", "MX123456", "REAL123456", "VRTC_FROM_ENV", "DMO", "D12345678"):
        _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id=bad_demo_acct, ws_url="wss://api.derivws.com/trading/v1/options/ws/demo", env_live_flag="0")
    # Valid Live (Options OTP /live and Classic v3)
    validate_account_mode(
        account_mode="live",
        account_id="CR887766",
        ws_url="wss://api.derivws.com/trading/v1/options/ws/live",
        env_live_flag="1",
    )
    validate_account_mode(
        account_mode="live",
        account_id="CR887766",
        ws_url="wss://ws.derivws.com/websockets/v3?app_id=1089",
        env_live_flag="1",
    )

    # Demo rejections
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="CR887766", ws_url="wss://api.derivws.com/trading/v1/options/ws/demo", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="VRTC991122", ws_url="wss://api.derivws.com/trading/v1/options/ws/live", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="VRTC991122", ws_url="wss://api.derivws.com/trading/v1/options/ws/demo", env_live_flag="1")

    # Live & Demo spoofed URL rejections (CRITICAL-3: urlsplit exact host/path pinning)
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="CR887766", ws_url="wss://api.derivws.com/trading/v1/options/ws/live", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="VRTC991122", ws_url="wss://api.derivws.com/trading/v1/options/ws/live", env_live_flag="1")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="CR887766", ws_url="wss://api.derivws.com/trading/v1/options/ws/demo", env_live_flag="1")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="CR887766", ws_url="wss://evil.example/ws", env_live_flag="1")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="demo", account_id="VRTC991122", ws_url="wss://evil.example/trading/v1/options/ws/demo", env_live_flag="0")
    _expect_raises(ExecutorError, validate_account_mode, account_mode="live", account_id="CR887766", ws_url="wss://evil.example/?x=ws.derivws.com", env_live_flag="1")

    # Jurisdiction fence: US workstation (`quantum` or missing mexico_vps flag) MUST fail closed!
    _expect_raises(ExecutorError, assert_non_us_deriv_host, hostname="quantum", jurisdiction_flag="mexico_vps", us_lab_marker=Path("/nonexistent_marker"))
    _expect_raises(ExecutorError, assert_non_us_deriv_host, hostname="mx-vps-01", jurisdiction_flag="", us_lab_marker=Path("/nonexistent_marker"))
    assert_non_us_deriv_host(hostname="mx-vps-01", jurisdiction_flag="mexico_vps", us_lab_marker=Path("/nonexistent_marker"))


def test_session_cutoffs_blackout_and_haircut() -> None:
    # Summer EDT (UTC-4): 16:34:40 NY = 20:34:40 UTC; 16:35:00 NY = 20:35:00 UTC
    assert not after_last_start_cutoff_v2(datetime(2026, 7, 15, 20, 34, 40, tzinfo=timezone.utc), 15)
    assert after_last_start_cutoff_v2(datetime(2026, 7, 15, 20, 35, 0, tzinfo=timezone.utc), 15)
    # 30m cutoff in EDT: 16:19:40 NY allowed, 16:20:00 NY blocked
    assert not after_last_start_cutoff_v2(datetime(2026, 7, 15, 20, 19, 40, tzinfo=timezone.utc), 30)
    assert after_last_start_cutoff_v2(datetime(2026, 7, 15, 20, 20, 0, tzinfo=timezone.utc), 30)

    # Winter EST (UTC-5): 16:00 NY = 21:00 UTC -> blocked by 21:00-23:59 UTC sub-5h venue blackout!
    assert is_venue_sub5h_open(datetime(2026, 11, 18, 20, 59, 0, tzinfo=timezone.utc), 15)
    assert not is_venue_sub5h_open(datetime(2026, 11, 18, 21, 0, 0, tzinfo=timezone.utc), 15)
    assert not is_venue_sub5h_open(datetime(2026, 11, 18, 23, 59, 59, tzinfo=timezone.utc), 30)
    assert is_venue_sub5h_open(datetime(2026, 11, 18, 22, 0, 0, tzinfo=timezone.utc), 300)

    # NY 16:00-16:35 haircut window
    assert not is_ny_16h_haircut_window(datetime(2026, 7, 15, 19, 59, 0, tzinfo=timezone.utc))
    assert is_ny_16h_haircut_window(datetime(2026, 7, 15, 20, 0, 0, tzinfo=timezone.utc))
    assert is_ny_16h_haircut_window(datetime(2026, 7, 15, 20, 34, 0, tzinfo=timezone.utc))


def test_currency_legs_and_risk_circuit_breakers() -> None:
    assert currency_leg_exposure("USDJPY", "UP") == {"USD": 1, "JPY": -1}
    assert currency_leg_exposure("EURJPY", "UP") == {"EUR": 1, "JPY": -1}
    assert currency_leg_exposure("EURUSD", "UP") == {"EUR": 1, "USD": -1}

    with tempfile.TemporaryDirectory() as td:
        conn = connect_sota_queue(Path(td) / "q.sqlite")
        now = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)
        cfg = RiskBreakerConfig(
            max_stake_usd=5.0,
            max_daily_loss_usd=10.0,
            max_drawdown_usd=15.0,
            max_open_contracts=4,
            max_usd_factor_open=2,
            max_jpy_factor_open=2,
        )

        # Stake cap
        assert check_risk_and_exposure(conn, book_id="b1", pair="USDJPY", horizon_minutes=15, side="UP", stake_usd=6.0, cfg=cfg, now_utc=now) == "stake_exceeds_max_stake_usd"

        # Insert 2 short-JPY open contracts: USDJPY UP and EURJPY UP (opened 2.4s after bar close)
        for idx, (p, bid) in enumerate([("USDJPY", "b1"), ("EURJPY", "b2")]):
            sid = f"sig-{idx}"
            conn.execute(
                "INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',0,?,0.57,0.58,'{}','bought',NULL,?,?)",
                (sid, bid, p, 15, "UP", now.isoformat(), now.isoformat(), now.isoformat()),
            )
            conn.execute(
                "INSERT INTO sota_contracts VALUES (?,?,?,?,?,?,?,100,180,0,0,'open',?,?,NULL,'h',?,'risefall',NULL,'demo',NULL)",
                (f"c-{idx}", sid, bid, p, 15, "UP", f"p-{idx}", (now + timedelta(seconds=2.4)).isoformat(), (now + timedelta(minutes=15)).isoformat(), now.isoformat()),
            )

        # 3rd short-JPY (GBPJPY UP -> JPY:-1) MUST be blocked by max_jpy_factor_open=2!
        assert check_risk_and_exposure(conn, book_id="b3", pair="GBPJPY", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=cfg, now_utc=now) == "max_jpy_factor_open_reached"
        # Opposite JPY direction (GBPJPY DOWN -> JPY:+1) is NOT blocked by JPY cap!
        assert check_risk_and_exposure(conn, book_id="b3", pair="GBPJPY", horizon_minutes=15, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now) is None
        # Active open contract on b1 blocks ALL same-book buys until settled (even at exact +15m boundary)!
        assert check_risk_and_exposure(conn, book_id="b1", pair="USDJPY", horizon_minutes=15, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=5), signal_close_utc=(now + timedelta(minutes=5)).isoformat()) == "same_book_open_contract_active"
        assert check_risk_and_exposure(conn, book_id="b1", pair="USDJPY", horizon_minutes=15, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=15, seconds=1), signal_close_utc=(now + timedelta(minutes=15)).isoformat()) == "same_book_open_contract_active"
        # Settled contract on separate book b1_settled verifies MAJOR-2: +5m blocked by same_pair_horizon_cooldown, while exact +15m bar close is NOT falsely blocked by 2.4s open lag!
        conn.execute(
            "INSERT INTO sota_signals VALUES ('sig-settled','b1_settled','USDJPY',15,'UP','wall',0,?,0.57,0.58,'{}','contract_closed',NULL,?,?)",
            (now.isoformat(), now.isoformat(), now.isoformat()),
        )
        conn.execute(
            "INSERT INTO sota_contracts VALUES ('c-settled','sig-settled','b1_settled','USDJPY',15,'UP','p-settled',100,180,100,0,'won',?,?,?,'h',?,'risefall',NULL,'demo',NULL)",
            ((now + timedelta(seconds=2.4)).isoformat(), (now + timedelta(minutes=15)).isoformat(), (now + timedelta(minutes=15)).isoformat(), now.isoformat()),
        )
        assert check_risk_and_exposure(conn, book_id="b1_settled", pair="USDJPY", horizon_minutes=15, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=5), signal_close_utc=(now + timedelta(minutes=5)).isoformat()) == "same_pair_horizon_cooldown"
        assert check_risk_and_exposure(conn, book_id="b1_settled", pair="USDJPY", horizon_minutes=15, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=15, seconds=1), signal_close_utc=(now + timedelta(minutes=15)).isoformat()) is None
        assert check_risk_and_exposure(conn, book_id="b1_30", pair="USDJPY", horizon_minutes=30, side="DOWN", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=5), signal_close_utc=(now + timedelta(minutes=5)).isoformat()) is None

        # Settle two losing contracts (-$9.00 realized today) + $2.00 open stake + $1.00 new stake = $12.00 > $10.00 daily loss cap!
        conn.execute("INSERT INTO sota_signals VALUES ('s-loss','b4','AUDUSD',15,'UP','wall',0,?,0.57,0.58,'{}','contract_closed',NULL,?,?)", (now.isoformat(), now.isoformat(), now.isoformat()))
        conn.execute(
            "INSERT INTO sota_contracts VALUES ('c-loss','s-loss','b4','AUDUSD',15,'UP','p-loss',900,1620,0,-900,'lost',?,?,?,'h',?,'risefall',NULL,'demo',NULL)",
            (now.isoformat(), now.isoformat(), now.isoformat(), now.isoformat()),
        )
        assert check_risk_and_exposure(conn, book_id="b5", pair="NZDUSD", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=cfg, now_utc=now + timedelta(minutes=20)) == "daily_loss_circuit_breaker"

        # CRITICAL-2: any buy_unknown signal immediately halts all new buys!
        conn.execute("INSERT INTO sota_signals VALUES ('s-unk','b5','NZDUSD',15,'UP','wall',0,?,0.57,0.58,'{}','buy_unknown','timeout',?,?)", (now.isoformat(), now.isoformat(), now.isoformat()))
        assert check_risk_and_exposure(conn, book_id="b5", pair="NZDUSD", horizon_minutes=15, side="UP", stake_usd=0.5, cfg=cfg, now_utc=now + timedelta(days=1)) == "unresolved_buy_uncertainty_halt"
        conn.close()


def test_book_freeze_parity_and_certificate_gates() -> None:
    rng = np.random.default_rng(42)
    fcols = [f"f_{i}" for i in range(12)]
    X = rng.normal(size=(600, 12))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=600) > 0).astype(int)
    df = pd.DataFrame(X, columns=fcols)

    # 1. Nystroem parity (< 1e-12)
    med = np.median(X, axis=0)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    ny = Nystroem(kernel="rbf", gamma=1.0 / X.shape[1], n_components=64, random_state=0).fit(Z)
    sgd = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=50, tol=1e-5, random_state=0).fit(ny.transform(Z), y)
    expected_nys = sgd.predict_proba(ny.transform(Z[:50]))[:, 1]
    nys_arrays = extract_nystroem_arrays(med, mu, sd, ny, sgd)

    dev_certs = {
        "G1_cpcv": {"passed": True, "p10_wr": 0.576},
        "G2_placebo": {"passed": True, "mean_excess": 0.063},
        "G3_entry_delay": {"passed": True, "d4_p10": 0.575},
        "G4_sign_null": {"passed": True, "null_max": 0.548},
        "G5_payout": {"passed": True, "p10_ev": 0.0143},
    }

    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "books").mkdir()
        # Freezing as ACTIVE without G6 MUST fail closed!
        _expect_raises(
            SotaBookError,
            freeze_sota_book,
            book_id="USDJPY.test_nys.v1",
            pair="USDJPY",
            horizon_minutes=15,
            allowed_sides=["UP"],
            lifecycle_status=ACTIVE_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.05,
            refit_cpcv_p10_floors={"UP": 0.576},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="test",
            metrics={"p10_wr": 0.576},
            source_script="test",
            weights_arrays=nys_arrays,
            repo_root=repo,
        )

        # Freezing as DEMO_CANARY_LIFECYCLE with G1-G5 succeeds and verifies < 1e-11 parity!
        freeze_sota_book(
            book_id="USDJPY.test_nys.v1",
            pair="USDJPY",
            horizon_minutes=15,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.576},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="test canary",
            metrics={"p10_wr": 0.576},
            source_script="test",
            weights_arrays=nys_arrays,
            drop_ny_16h=True,
            parity_check_df=df.iloc[:50],
            parity_expected_probs=expected_nys,
            repo_root=repo,
        )

        # Demo mode loads canary; Live mode refuses canary!
        demo_books = load_enabled_sota_books(repo_root=repo, account_mode="demo")
        assert len(demo_books) == 1
        live_books = load_enabled_sota_books(repo_root=repo, account_mode="live")
        assert len(live_books) == 0
        _expect_raises(SotaBookError, load_sota_book, "USDJPY.test_nys.v1", repo_root=repo, allow_demo_canary=False)

        # DOWN prediction on UP-only book fails gate!
        b = demo_books[0]
        low_row = df.iloc[int(np.argmin(expected_nys))]
        sc_dn = b.score_row(low_row, int(datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc).timestamp()))
        assert sc_dn.direction == "DOWN" and not sc_dn.gate_passed

        # 2. Hourly logit parity (< 1e-12) + G6 active book
        epochs = np.array([int(datetime(2026, 7, 15, 12 + (i % 3), 0, tzinfo=timezone.utc).timestamp()) for i in range(600)], dtype=np.int64)
        ny_h = pd.to_datetime(epochs, unit="s", utc=True).tz_convert("America/New_York").hour.to_numpy()
        h_models = {}
        expected_hl = np.zeros(60, dtype=np.float64)
        for h in sorted(set(ny_h.tolist())):
            m = ny_h == h
            Xh = X[m]
            med_h = np.median(Xh, axis=0)
            mu_h = Xh.mean(axis=0)
            sd_h = np.where(Xh.std(axis=0) > 0, Xh.std(axis=0), 1.0)
            Zh = np.clip((Xh - mu_h) / sd_h, -5.0, 5.0)
            clf = LogisticRegression(C=0.05, max_iter=1000).fit(Zh, y[m])
            h_models[int(h)] = (med_h, mu_h, sd_h, clf)
            m60 = ny_h[:60] == h
            if m60.any():
                expected_hl[m60] = clf.predict_proba(np.clip((X[:60][m60] - mu_h) / sd_h, -5.0, 5.0))[:, 1]

        full_certs = {**dev_certs, "G6_holdout_or_prospective": {"passed": True, "holdout_ev_ci95_lo": 0.012}}
        freeze_sota_book(
            book_id="EURJPY.test_hlogit.v1",
            pair="EURJPY",
            horizon_minutes=15,
            allowed_sides=["UP"],
            lifecycle_status=ACTIVE_LIFECYCLE,
            model_kind="logit-hourly",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.585},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=full_certs,
            summary="test active",
            metrics={"p10_wr": 0.585},
            source_script="test",
            weights_arrays=extract_hourly_logit_arrays(h_models),
            parity_check_df=df.iloc[:60],
            parity_check_epochs=epochs[:60],
            parity_expected_probs=expected_hl,
            repo_root=repo,
        )
        assert len(load_enabled_sota_books(repo_root=repo, account_mode="live")) == 1

        # Tampering with strategy JSON must fail SHA-256 verification!
        strat_p = repo / "books" / "EURJPY.test_hlogit.v1" / "EURJPY.test_hlogit.v1_strategy.json"
        strat_p.write_text(strat_p.read_text() + " ")
        _expect_raises(SotaBookError, load_sota_book, "EURJPY.test_hlogit.v1", repo_root=repo)


def test_tick_feature_strict_causality() -> None:
    # Synthesize 30 hours of 1-second ticks across all 7 majors
    t0 = int(datetime(2026, 7, 14, 8, 0, tzinfo=timezone.utc).timestamp())
    dec_t = t0 + 26 * 3600  # 26 hours in -> all 1440m lookbacks finite
    ts = np.arange(t0, dec_t + 600, 5, dtype=np.int64)
    rng = np.random.default_rng(7)
    ticks_a = {}
    ticks_b = {}
    for p in MAJORS:
        px = 100.0 + np.cumsum(rng.normal(0.0, 0.01, size=len(ts)))
        ticks_a[p] = (ts.copy(), px.copy())
        px_b = px.copy()
        # Wildly corrupt every tick AT or AFTER decision_epoch: causal features MUST NOT change by a single bit!
        px_b[ts >= dec_t] *= 50.0
        ticks_b[p] = (ts.copy(), px_b)

    cols = ["ret_1m", "ret_15m", "ret_1440m", "rv_60m", "activity_15m", "ticks_per_bar_15m", "x_EURUSD_ret_15m", "x_usd_weak_15m"]
    fa = extract_decision_feature_row("USDJPY", ticks_a, dec_t, cols)
    fb = extract_decision_feature_row("USDJPY", ticks_b, dec_t, cols)
    assert np.array_equal(fa.row.to_numpy(), fb.row.to_numpy()), "future tick leaked into causal decision row!"

    # Stale feed (> 120s before dec_t) must fail closed
    stale_ticks = dict(ticks_a)
    ts_u, px_u = stale_ticks["USDJPY"]
    keep = ts_u < (dec_t - 180)
    stale_ticks["USDJPY"] = (ts_u[keep], px_u[keep])
    _expect_raises(SotaFeatureError, extract_decision_feature_row, "USDJPY", stale_ticks, dec_t, cols)


class _FakeAsyncDerivClient:
    def __init__(self, *, ask: float = 1.0, payout: float = 1.82, win: bool = True, fail_reconcile: bool = False):
        self.ask = ask
        self.payout = payout
        self.win = win
        self.fail_reconcile = fail_reconcile
        self.seq = 0

    async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
        self.seq += 1
        if "proposal" in payload:
            return {"proposal": {"id": f"prop-{self.seq}", "ask_price": self.ask, "payout": self.payout}}
        if "buy" in payload:
            return {"buy": {"contract_id": f"cid-{self.seq}", "buy_price": self.ask, "payout": self.payout}}
        if "proposal_open_contract" in payload:
            if self.fail_reconcile:
                raise RuntimeError("simulated transport failure")
            cid = payload["contract_id"]
            profit = round(self.payout - self.ask, 2) if self.win else -self.ask
            sell = self.payout if self.win else 0.0
            return {
                "proposal_open_contract": {
                    "contract_id": cid,
                    "is_sold": 1,
                    "status": "won" if self.win else "lost",
                    "sell_price": sell,
                    "profit": profit,
                }
            }
        raise AssertionError(f"unexpected payload {payload}")


def test_async_executor_and_live_pnl_promotion_gate() -> None:
    async def _scenario() -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "sota_demo.sqlite"
            log_dir = root / "logs"
            conn = connect_sota_queue(db_path)
            ex = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=1.0,
                db_path=db_path,
                log_dir=log_dir,
                risk_cfg=RiskBreakerConfig(
                    max_stake_usd=5.0,
                    max_daily_loss_usd=100.0,
                    max_drawdown_usd=100.0,
                    max_open_contracts=10,
                    max_usd_factor_open=10,
                    max_jpy_factor_open=10,
                    same_book_min_gap_seconds=0,
                ),
                ev_margin=0.005,
            )
            ex.client = _FakeAsyncDerivClient(ask=1.0, payout=1.82, win=True)  # type: ignore[assignment]

            base_t = datetime(2026, 7, 13, 13, 0, 0, tzinfo=timezone.utc)  # Monday
            # Simulate 55 settled trades across distinct weekday NY-session hours
            for i in range(55):
                day_idx = i // 3
                weeks, wd = divmod(day_idx, 5)
                t_i = base_t + timedelta(days=weeks * 7 + wd, hours=(i % 3))
                ex.client.win = (i % 11) not in {0, 1, 2}  # type: ignore[attr-defined]
                sig = {
                    "book_id": "USDJPY.c2nysabs.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 15,
                    "side": "UP",
                    "lane": "wall",
                    "offset_id": i,
                    "signal_close_utc": t_i.isoformat(),
                    "effective_floor": 0.571,
                    "calibrated_win_prob": 0.580,
                    "drop_ny_16h": True,
                    "contract_family": "risefall",
                    "book_content_id": "deadbeef12345678",
                }
                ok_ins, sid = enqueue_sota_signal(conn, sig)
                assert ok_ins
                out = await ex.process_one_signal(conn, sid, sig, now_utc=t_i + timedelta(seconds=2))
                assert out["status"] == "bought", f"expected bought, got {out}"
                await ex.reconcile_open_contracts(conn)

                if i == 20:
                    early = summarize_settled_queue(db_path, min_settled_for_promotion=50, book_id="USDJPY.c2nysabs.v1")
                    assert not early["promotion_eligible"] and early["settled_contracts"] == 21

            # CRITICAL-4: Add 5 losing trades on a second book (`USDJPY.other_30m.v1`) and verify per-book non-pooling!
            for j in range(5):
                t_j = base_t + timedelta(days=42 + j)
                ex.client.win = False  # type: ignore[attr-defined]
                sig_b = {
                    "book_id": "USDJPY.other_30m.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "lane": "wall",
                    "offset_id": j,
                    "signal_close_utc": t_j.isoformat(),
                    "effective_floor": 0.571,
                    "calibrated_win_prob": 0.580,
                    "book_content_id": "cafebabe87654321",
                }
                _, sid_b = enqueue_sota_signal(conn, sig_b)
                await ex.process_one_signal(conn, sid_b, sig_b, now_utc=t_j + timedelta(seconds=2))
                await ex.reconcile_open_contracts(conn)

            final_a = summarize_settled_queue(db_path, min_settled_for_promotion=50, book_id="USDJPY.c2nysabs.v1")
            final_b = summarize_settled_queue(db_path, min_settled_for_promotion=50, book_id="USDJPY.other_30m.v1")
            assert final_a["settled_contracts"] == 60
            assert final_a["promotion_eligible"] is True
            assert final_a["by_book"]["USDJPY.c2nysabs.v1"]["ev_ci95"][0] > 0.0
            assert final_b["promotion_eligible"] is False
            assert final_a["promotion_eligible_books"] == ["USDJPY.c2nysabs.v1"]

            # Test 5 consecutive reconciliation errors trip automatic KILL switch
            t_k = datetime(2026, 9, 16, 14, 0, 0, tzinfo=timezone.utc)
            sig_k = {
                "book_id": "USDJPY.c2nysabs.v1",
                "pair": "USDJPY",
                "horizon_minutes": 15,
                "side": "UP",
                "lane": "wall",
                "offset_id": 999,
                "signal_close_utc": t_k.isoformat(),
                "effective_floor": 0.571,
                "calibrated_win_prob": 0.580,
            }
            _, sid_k = enqueue_sota_signal(conn, sig_k)
            await ex.process_one_signal(conn, sid_k, sig_k, now_utc=t_k + timedelta(seconds=2))
            ex.client = _FakeAsyncDerivClient(fail_reconcile=True)  # type: ignore[assignment]
            for _ in range(5):
                await ex.reconcile_open_contracts(conn)
            assert ex.kill_path.exists(), "KILL switch was not tripped after 5 consecutive reconcile errors"
            conn.close()

    asyncio.run(_scenario())


def test_real_frozen_sota_books_end_to_end() -> None:
    repo = Path(__file__).resolve().parents[1]
    demo_books = load_enabled_sota_books(repo_root=repo, account_mode="demo")
    assert {
        "USDJPY.sota_ens5_m30_up.v1",
        "USDJPY.sota_ens5_m15_up.v1",
        "USDJPY.sota_c2nysabs_m15_up.v1",
        "USDJPY.sota_e49nys30_m30_up.v1",
    }.issubset({b.book_id for b in demo_books})
    # Rank #1 30m ensemble precedes legacy 1-seed 30m; 15m ensemble precedes legacy 1-seed 15m
    demo_ids = [b.book_id for b in demo_books]
    assert demo_ids.index("USDJPY.sota_ens5_m30_up.v1") < demo_ids.index("USDJPY.sota_e49nys30_m30_up.v1")
    assert demo_ids.index("USDJPY.sota_ens5_m15_up.v1") < demo_ids.index("USDJPY.sota_c2nysabs_m15_up.v1")
    sel_books = load_enabled_sota_books(
        repo_root=repo,
        account_mode="demo",
        book_ids=parse_book_ids_spec("USDJPY.sota_ens5_m30_up.v1,USDJPY.sota_ens5_m15_up.v1"),
    )
    assert [b.book_id for b in sel_books] == ["USDJPY.sota_ens5_m30_up.v1", "USDJPY.sota_ens5_m15_up.v1"]
    _expect_raises(SotaBookError, parse_book_ids_spec, "USDJPY.sota_ens5_m30_up.v1,USDJPY.sota_ens5_m30_up.v1")
    assert load_enabled_sota_books(repo_root=repo, account_mode="live") == []

    t0 = int(datetime(2026, 7, 14, 8, 0, tzinfo=timezone.utc).timestamp())
    dec_t = t0 + 28 * 3600  # 2026-07-15 12:00 UTC (08:00 EDT)
    ts = np.arange(t0, dec_t + 60, 5, dtype=np.int64)
    rng = np.random.default_rng(123)
    all_pairs = sorted(set(MAJORS) | {b.pair for b in demo_books})
    ticks = {p: (ts.copy(), 100.0 + np.cumsum(rng.normal(0.0, 0.01, size=len(ts)))) for p in all_pairs}

    for b in demo_books:
        frow = extract_decision_feature_row(b.pair, ticks, dec_t, b.feature_cols)
        sc = b.score_row(frow.row, dec_t)
        assert math.isfinite(sc.proba_up_raw) and 0.0 < sc.proba_up_raw < 1.0
        cal_up = b.calibrate_side_prob(sc.proba_up_raw, "UP")
        assert cal_up is not None and 0.0 < cal_up < 1.0
        if sc.direction in b.allowed_sides:
            assert sc.calibrated_win_prob is not None and 0.0 < sc.calibrated_win_prob < 1.0
        else:
            assert not sc.gate_passed and sc.calibrated_win_prob is None

        # MAJOR-6: < 50% NaN imputes via saved median cleanly; >= 50% NaN or inf fails closed!
        nan_row = frow.row.copy()
        nan_row.iloc[0] = float("nan")
        sc_nan1 = b.score_row(nan_row, dec_t)
        assert math.isfinite(sc_nan1.proba_up_raw)
        half_nan = frow.row.copy()
        half_nan.iloc[:35] = float("nan")
        _expect_raises(SotaBookError, b.score_row, half_nan, dec_t)
        inf_row = frow.row.copy()
        inf_row.iloc[0] = float("inf")
        _expect_raises(SotaBookError, b.score_row, inf_row, dec_t)


def test_nystroem_ens_multiplier_and_barrier_extensions() -> None:
    # 1. Pure-NumPy 3-seed `nystroem-ens` parity (< 1e-12 vs sklearn)
    rng = np.random.default_rng(99)
    fcols = [f"f_{i}" for i in range(10)]
    X = rng.normal(size=(400, 10))
    y = (X[:, 0] + 0.6 * X[:, 2] + rng.normal(scale=0.5, size=400) > 0).astype(int)
    df = pd.DataFrame(X, columns=fcols)
    med = np.median(X, axis=0)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    ny_list, sgd_list, prob_list = [], [], []
    for s_i in range(3):
        ny_s = Nystroem(kernel="rbf", gamma=1.0 / X.shape[1], n_components=48, random_state=s_i).fit(Z)
        sgd_s = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=40, tol=1e-5, random_state=s_i).fit(ny_s.transform(Z), y)
        ny_list.append(ny_s)
        sgd_list.append(sgd_s)
        prob_list.append(sgd_s.predict_proba(ny_s.transform(Z[:40]))[:, 1])
    expected_ens = np.mean(prob_list, axis=0)
    ens_arrays = extract_nystroem_ens_arrays(med, mu, sd, ny_list, sgd_list)

    dev_certs = {
        "G1_cpcv": {"passed": True, "p10_wr": 0.59},
        "G2_placebo": {"passed": True, "mean_excess": 0.07},
        "G3_entry_delay": {"passed": True, "d4_p10": 0.58},
        "G4_sign_null": {"passed": True, "null_max": 0.53},
        "G5_payout": {"passed": True, "p10_ev": 0.08},
    }
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "books").mkdir()
        freeze_sota_book(
            book_id="USDJPY.test_ens3_m60.v1",
            pair="USDJPY",
            horizon_minutes=60,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem-ens",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.59},
            platt_calibration={"UP": {"coef": 1.2, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="test nystroem-ens",
            metrics={"p10_wr": 0.59},
            source_script="test",
            weights_arrays=ens_arrays,
            parity_check_df=df.iloc[:40],
            parity_expected_probs=expected_ens,
            repo_root=repo,
        )
        loaded = load_sota_book("USDJPY.test_ens3_m60.v1", repo_root=repo, allow_demo_canary=True)
        got = loaded.predict_probabilities(df.iloc[:40])
        assert float(np.max(np.abs(got - expected_ens))) < 1e-12

    # 2. Multi-asset symbols, exposure legs, barrier formatting, and multiplier gate
    assert SOTA_DERIV_SYMBOLS["XAUUSD"] == "frxXAUUSD"
    assert SOTA_DERIV_SYMBOLS["BTCUSD"] == "cryBTCUSD"
    assert SOTA_DERIV_SYMBOLS["WLDUSD"] == "WLDUSD"
    assert SOTA_DERIV_SYMBOLS["OTC_SPC"] == "OTC_SPC"
    assert currency_leg_exposure("WLDUSD", "UP") == {"USD": 1}
    assert currency_leg_exposure("OTC_SPC", "DOWN") == {"OTC_SPC": -1}
    assert currency_leg_exposure("EURGBP", "NEUTRAL") == {"VOL_EURGBP": 1}
    assert contract_type_for("UP", "multiplier") == "MULTUP"
    assert contract_type_for("NEUTRAL", "barrier_1d", barrier_contract_type="EXPIRYRANGE") == "EXPIRYRANGE"
    hi_jpy, lo_jpy = format_barrier_levels("USDJPY", 155.000, 0.005, "RANGE", side="NEUTRAL")
    assert hi_jpy == "155.775" and lo_jpy == "154.225"
    b1_eur, b2_eur = format_barrier_levels("EURUSD", 1.10000, 0.005, "ONETOUCH", side="DOWN")
    assert b1_eur == "1.09450" and b2_eur is None

    ok_mult = evaluate_sota_multiplier_gate(
        {"ask_price": 10.0, "commission": 0.30, "spot": 158.0, "currency": "USD", "limit_order": {"stop_out": {"value": 156.46}}},
        expected_ev=0.04,
        ev_margin=0.005,
    )
    assert ok_mult.passed and ok_mult.reason is None
    bad_comm = evaluate_sota_multiplier_gate(
        {"ask_price": 10.0, "commission": 2.50, "spot": 158.0, "currency": "USD", "limit_order": {"stop_out": {"value": 156.46}}},
        expected_ev=0.04,
        max_commission_frac=0.20,
    )
    assert not bad_comm.passed and bad_comm.reason == "commission_above_ceiling"

    # 3. Executor end-to-end timed `sell` on Multiplier & 1d Barrier proposal/buy
    class _MultBarrierClient:
        def __init__(self) -> None:
            self.sold = False
            self.last_prop: dict[str, Any] = {}

        async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
            if "proposal" in payload:
                self.last_prop = dict(payload)
                if payload["contract_type"] == "MULTUP":
                    return {
                        "proposal": {
                            "id": "p-mult-1",
                            "ask_price": 10.0,
                            "commission": 0.30,
                            "spot": 158.0,
                            "currency": "USD",
                            "limit_order": {"stop_out": {"value": 156.46}},
                        }
                    }
                return {"proposal": {"id": "p-bar-1", "ask_price": 10.0, "payout": 18.5, "currency": "USD"}}
            if "buy" in payload:
                is_m = payload["buy"] == "p-mult-1"
                return {"buy": {"contract_id": "c-mult" if is_m else "c-bar", "buy_price": 10.0, "payout": 0.0 if is_m else 18.5}}
            if "sell" in payload:
                self.sold = True
                return {"sell": {"sold_for": 11.40, "contract_id": payload["sell"]}}
            if "proposal_open_contract" in payload:
                if self.sold:
                    return {
                        "proposal_open_contract": {
                            "contract_id": payload["contract_id"],
                            "is_sold": 1,
                            "status": "sold",
                            "sell_price": 11.40,
                            "profit": 1.40,
                        }
                    }
                return {
                    "proposal_open_contract": {
                        "contract_id": payload["contract_id"],
                        "is_sold": 0,
                        "status": "open",
                        "is_valid_to_sell": 1,
                    }
                }
            raise AssertionError(f"unexpected {payload}")

    async def _run_mb() -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_p = root / "mb.sqlite"
            conn = connect_sota_queue(db_p)
            ex = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=10.0,
                db_path=db_p,
                log_dir=root / "logs",
                risk_cfg=RiskBreakerConfig(max_stake_usd=20.0, max_daily_loss_usd=100.0, max_drawdown_usd=100.0),
                ev_margin=0.005,
            )
            fake = _MultBarrierClient()
            ex.client = fake  # type: ignore[assignment]
            t_now = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)

            # Multiplier buy -> before expiry stays open -> at expiry triggers timed `sell`!
            sig_m = {
                "book_id": "USDJPY.mult100.v1",
                "pair": "USDJPY",
                "horizon_minutes": 30,
                "side": "UP",
                "signal_close_utc": t_now.isoformat(),
                "effective_floor": 0.0,
                "expected_ev": 0.035,
                "multiplier": 100,
                "contract_family": "multiplier",
            }
            _, sid_m = enqueue_sota_signal(conn, sig_m)
            r_m = await ex.process_one_signal(conn, sid_m, sig_m, now_utc=t_now + timedelta(seconds=2))
            assert r_m["status"] == "bought" and fake.last_prop["multiplier"] == 100
            await ex.reconcile_open_contracts(conn, now_utc=t_now + timedelta(minutes=10))
            assert not fake.sold
            await ex.reconcile_open_contracts(conn, now_utc=t_now + timedelta(minutes=31))
            assert fake.sold
            st_row = conn.execute("SELECT status, profit_cents FROM sota_contracts WHERE contract_id='c-mult'").fetchone()
            assert st_row["status"] == "won" and int(st_row["profit_cents"]) == 140

            # 1d Barrier two-barrier proposal & buy
            sig_b = {
                "book_id": "EURGBP.range1d.v1",
                "pair": "EURGBP",
                "horizon_minutes": 1440,
                "side": "NEUTRAL",
                "signal_close_utc": t_now.isoformat(),
                "effective_floor": 0.56,
                "calibrated_win_prob": 0.60,
                "contract_family": "barrier_1d",
                "barrier_contract_type": "RANGE",
                "spot_ref": 0.85000,
                "barrier_rel_half_width": 0.0030,
            }
            _, sid_b = enqueue_sota_signal(conn, sig_b)
            r_b = await ex.process_one_signal(conn, sid_b, sig_b, now_utc=t_now + timedelta(seconds=3))
            assert r_b["status"] == "bought"
            assert fake.last_prop["duration_unit"] == "d" and "barrier" in fake.last_prop and "barrier2" in fake.last_prop
            conn.close()

    asyncio.run(_run_mb())

    # 4. Adversarial edge cases: legacy SQLite migration, wire integer IDs, incomplete post-sell poc,
    #    dry-run sell suppression, malformed limit_order/NPZ rejection, and empty unrelated tick tolerance.
    _expect_raises(ExecutorError, format_barrier_levels, "USDJPY", 158.000, 1e-7, "ONETOUCH", side="UP")
    _expect_raises(ExecutorError, format_barrier_levels, "USDJPY", 158.000, 0.005, "ONETOUCH", side="NEUTRAL")
    bad_lo = evaluate_sota_multiplier_gate(
        {"ask_price": 5.0, "commission": 0.10, "spot": 158.0, "limit_order": "malformed"},
        expected_ev=0.03,
        side="UP",
    )
    assert not bad_lo.passed and bad_lo.reason == "missing_or_invalid_stop_out"
    wrong_side_so = evaluate_sota_multiplier_gate(
        {"ask_price": 5.0, "commission": 0.10, "spot": 158.0, "limit_order": {"stop_out": {"value": 159.5}}},
        expected_ev=0.03,
        side="UP",
    )
    assert not wrong_side_so.passed and wrong_side_so.reason == "invalid_stop_out_side"
    nan_policy = evaluate_sota_multiplier_gate(
        {"ask_price": 5.0, "commission": 0.10, "spot": 158.0, "limit_order": {"stop_out": {"value": 156.5}}},
        expected_ev=0.03,
        ev_margin=float("nan"),
    )
    assert not nan_policy.passed and nan_policy.reason == "invalid_policy_bounds"

    # Malformed NPZ rejection (object array or zero sd) before writing any artifact
    bad_arrays = dict(ens_arrays)
    bad_arrays["sd"] = np.zeros_like(ens_arrays["sd"])
    with tempfile.TemporaryDirectory() as td_bad:
        repo_b = Path(td_bad)
        (repo_b / "books").mkdir()
        _expect_raises(
            SotaBookError,
            freeze_sota_book,
            book_id="USDJPY.bad_sd.v1",
            pair="USDJPY",
            horizon_minutes=30,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem-ens",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.59},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="bad",
            metrics={},
            source_script="test",
            weights_arrays=bad_arrays,
            parity_check_df=df.iloc[:10],
            parity_expected_probs=expected_ens[:10],
            repo_root=repo_b,
        )
        assert not (repo_b / "books" / "SOTA_INDEX.json").exists()

    # Empty unrelated XAUUSD tick array in snapshot must NOT break USDJPY feature extraction!
    t0_tk = int(datetime(2026, 7, 14, 8, 0, tzinfo=timezone.utc).timestamp())
    dec_tk = t0_tk + 26 * 3600
    ts_tk = np.arange(t0_tk, dec_tk + 60, 5, dtype=np.int64)
    snap_with_empty_xau = {p: (ts_tk.copy(), np.full(len(ts_tk), 100.0) + np.arange(len(ts_tk)) * 1e-4) for p in MAJORS}
    snap_with_empty_xau["XAUUSD"] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    frow_ok = extract_decision_feature_row("USDJPY", snap_with_empty_xau, dec_tk, ["ret_15m", "rv_60m", "x_usd_weak_15m"])
    assert frow_ok.spot_ref > 0.0

    # Legacy SQLite queue migration + numeric wire ID + incomplete post-sell response safety
    async def _run_migration_and_wire_safety() -> None:
        import sqlite3
        with tempfile.TemporaryDirectory() as td_mig:
            db_old = Path(td_mig) / "legacy.sqlite"
            raw_c = sqlite3.connect(str(db_old))
            raw_c.executescript(
                """
                CREATE TABLE sota_signals (
                    signal_id TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    horizon_minutes INTEGER NOT NULL CHECK (horizon_minutes IN (15,30)),
                    side TEXT NOT NULL CHECK (side IN ('UP','DOWN')),
                    lane TEXT NOT NULL DEFAULT 'wall',
                    offset_id INTEGER NOT NULL DEFAULT 0,
                    signal_close_utc TEXT NOT NULL,
                    effective_floor REAL NOT NULL,
                    calibrated_win_prob REAL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'queued','claimed','buy_intent','bought','contract_closed',
                        'terminal_skip','signal_expired','buy_blocked_risk','buy_unknown'
                    )),
                    reason TEXT,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    UNIQUE(pair, horizon_minutes, side, lane, offset_id, signal_close_utc)
                );
                CREATE TABLE sota_contracts (
                    contract_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL UNIQUE REFERENCES sota_signals(signal_id),
                    book_id TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    horizon_minutes INTEGER NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('UP','DOWN')),
                    proposal_id TEXT NOT NULL,
                    buy_price_cents INTEGER NOT NULL,
                    payout_cents INTEGER NOT NULL,
                    sell_price_cents INTEGER NOT NULL DEFAULT 0,
                    profit_cents INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL CHECK (status IN ('open','won','lost','sold','expired','cancelled','unknown')),
                    opened_utc TEXT NOT NULL,
                    expected_expiry_utc TEXT NOT NULL,
                    closed_utc TEXT,
                    raw_hash TEXT NOT NULL
                );
                """
            )
            raw_c.close()
            conn_m = connect_sota_queue(db_old)
            ins_n, _ = enqueue_sota_signal(
                conn_m,
                {
                    "book_id": "EURGBP.range1d.v1",
                    "pair": "EURGBP",
                    "horizon_minutes": 1440,
                    "side": "NEUTRAL",
                    "signal_close_utc": "2026-07-15T14:00:00+00:00",
                    "effective_floor": 0.58,
                },
            )
            assert ins_n, "migrated legacy SQLite table failed to insert NEUTRAL 1440m signal!"

            # Test integer wire contract_id AND incomplete post-sell follow-up NOT booking a fake loss
            wire_seen: list[Any] = []
            poll_step = 0

            class _WireCheckClient:
                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    nonlocal poll_step
                    if "proposal_open_contract" in payload:
                        wire_seen.append(payload["contract_id"])
                        poll_step += 1
                        if poll_step == 1:
                            return {"proposal_open_contract": {"contract_id": 987654, "is_sold": 0, "status": "open", "is_valid_to_sell": 1}}
                        if poll_step == 2:
                            # Incomplete non-terminal follow-up right after sell: must stay open, NEVER book -$5 loss!
                            return {"proposal_open_contract": {}}
                        return {"proposal_open_contract": {"contract_id": 987654, "is_sold": 1, "status": "sold", "sell_price": 6.40, "profit": 1.40}}
                    if "sell" in payload:
                        wire_seen.append(payload["sell"])
                        return {"sell": {"sold_for": 6.40, "contract_id": 987654}}
                    raise AssertionError(f"unexpected {payload}")

            conn_m.execute(
                "INSERT INTO sota_signals VALUES ('sig-w','USDJPY.m.v1','USDJPY',30,'UP','wall',0,'2026-07-15T14:00:00+00:00',0.0,NULL,'{}','bought',NULL,'2026-07-15T14:00:00+00:00','2026-07-15T14:00:00+00:00')"
            )
            conn_m.execute(
                "INSERT INTO sota_contracts VALUES ('987654','sig-w','USDJPY.m.v1','USDJPY',30,'UP','p1',500,0,0,0,'open','2026-07-15T14:00:00+00:00','2026-07-15T14:30:00+00:00',NULL,'h','2026-07-15T14:00:00+00:00','multiplier',NULL,'demo',NULL)"
            )
            ex_w = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=5.0,
                db_path=db_old,
                log_dir=Path(td_mig) / "logs",
                risk_cfg=RiskBreakerConfig(),
                dry_run_proposal_only=True,
            )
            ex_w.client = _WireCheckClient()  # type: ignore[assignment]
            # Dry-run mode MUST NOT send sell!
            await ex_w.reconcile_open_contracts(conn_m, now_utc=datetime(2026, 7, 15, 14, 31, tzinfo=timezone.utc))
            assert wire_seen == [987654] and all(isinstance(x, int) for x in wire_seen)
            # Live mode sends sell; incomplete immediate poc keeps contract open (not -$5 loss!); next poll settles +$1.40!
            ex_w.dry_run_proposal_only = False
            poll_step = 0
            await ex_w.reconcile_open_contracts(conn_m, now_utc=datetime(2026, 7, 15, 14, 31, tzinfo=timezone.utc))
            r_mid = conn_m.execute("SELECT status, profit_cents FROM sota_contracts WHERE contract_id='987654'").fetchone()
            assert r_mid["status"] == "open" and int(r_mid["profit_cents"]) == 0
            await ex_w.reconcile_open_contracts(conn_m, now_utc=datetime(2026, 7, 15, 14, 31, 5, tzinfo=timezone.utc))
            r_fin = conn_m.execute("SELECT status, profit_cents FROM sota_contracts WHERE contract_id='987654'").fetchone()
            assert r_fin["status"] == "won" and int(r_fin["profit_cents"]) == 140
            led = summarize_settled_queue(db_old, min_settled_for_promotion=1, book_id="USDJPY.m.v1")
            assert led["by_book"]["USDJPY.m.v1"]["mean_payout_ratio"] is None
            assert led["promotion_eligible"] is False
            assert any(r.startswith("min_trades_arg_below_hard_floor:") for r in led["reasons"])
            conn_m.close()

    asyncio.run(_run_migration_and_wire_safety())


def test_da2_adversarial_hardening_regressions() -> None:
    from build_certified_sota_books import freeze_from_v2_dossier
    from vps_preflight import run_network_proposal_smoke

    # #8: Reject empty elements in explicit book_ids spec while keeping blank/omitted as None
    assert parse_book_ids_spec(None) is None
    assert parse_book_ids_spec("") is None
    assert parse_book_ids_spec("   ") is None
    _expect_raises(SotaBookError, parse_book_ids_spec, " , , ")
    _expect_raises(SotaBookError, parse_book_ids_spec, "USDJPY.sota_ens5_m30_up.v1,")
    _expect_raises(SotaBookError, parse_book_ids_spec, ",USDJPY.sota_ens5_m30_up.v1")

    # #3 & #4: No-replace book publication + strict v2 dossier validation
    rng = np.random.default_rng(77)
    fcols = [f"f_{i}" for i in range(6)]
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] > 0).astype(int)
    med, mu, sd = np.median(X, axis=0), X.mean(axis=0), X.std(axis=0) + 1e-12
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    ny1 = Nystroem(kernel="rbf", gamma=1.0 / 6, n_components=16, random_state=1).fit(Z)
    sgd1 = SGDClassifier(loss="log_loss", max_iter=30, random_state=1).fit(ny1.transform(Z), y)
    ny2 = Nystroem(kernel="rbf", gamma=1.0 / 6, n_components=16, random_state=2).fit(Z)
    sgd2 = SGDClassifier(loss="log_loss", max_iter=30, random_state=2).fit(ny2.transform(Z), y)
    dev_certs = {
        "G1_cpcv": {"passed": True, "p10_wr": 0.58},
        "G2_placebo": {"passed": True, "mean_excess": 0.05},
        "G3_entry_delay": {"passed": True, "d4_p10": 0.57},
        "G4_sign_null": {"passed": True, "null_max": 0.52},
        "G5_payout": {"passed": True, "p10_ev": 0.04},
    }
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "books").mkdir()
        df_p = pd.DataFrame(X[:20], columns=fcols)
        p1 = sgd1.predict_proba(ny1.transform(Z[:20]))[:, 1]
        freeze_sota_book(
            book_id="USDJPY.noreplace.v1",
            pair="USDJPY",
            horizon_minutes=30,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.58},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="v1",
            metrics={"p10_wr": 0.58},
            source_script="scripts/test_deriv_sota_runtime.py",
            weights_arrays=extract_nystroem_arrays(med, mu, sd, ny1, sgd1),
            parity_check_df=df_p,
            parity_expected_probs=p1,
            repo_root=repo,
        )
        assert not (repo / "books" / ".sota_index.lock").exists()
        # Same content_id + same lifecycle retry succeeds idempotently; lifecycle change or different weights fail closed unless allow_overwrite=True
        freeze_sota_book(
            book_id="USDJPY.noreplace.v1",
            pair="USDJPY",
            horizon_minutes=30,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.58},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="v1 retry",
            metrics={"p10_wr": 0.58},
            source_script="scripts/test_deriv_sota_runtime.py",
            weights_arrays=extract_nystroem_arrays(med, mu, sd, ny1, sgd1),
            parity_check_df=df_p,
            parity_expected_probs=p1,
            repo_root=repo,
        )
        _expect_raises(
            SotaBookError,
            freeze_sota_book,
            book_id="USDJPY.noreplace.v1",
            pair="USDJPY",
            horizon_minutes=30,
            allowed_sides=["UP"],
            lifecycle_status=ACTIVE_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.58},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates={**dev_certs, "G6_holdout_or_prospective": {"passed": True}},
            summary="v1 lifecycle mutation without overwrite",
            metrics={"p10_wr": 0.58},
            source_script="scripts/test_deriv_sota_runtime.py",
            weights_arrays=extract_nystroem_arrays(med, mu, sd, ny1, sgd1),
            parity_check_df=df_p,
            parity_expected_probs=p1,
            repo_root=repo,
        )
        p2 = sgd2.predict_proba(ny2.transform(Z[:20]))[:, 1]
        _expect_raises(
            SotaBookError,
            freeze_sota_book,
            book_id="USDJPY.noreplace.v1",
            pair="USDJPY",
            horizon_minutes=30,
            allowed_sides=["UP"],
            lifecycle_status=DEMO_CANARY_LIFECYCLE,
            model_kind="nystroem",
            feature_cols=fcols,
            coverage=0.03,
            confidence_threshold=0.02,
            refit_cpcv_p10_floors={"UP": 0.58},
            platt_calibration={"UP": {"coef": 1.0, "intercept": 0.0}},
            gate_certificates=dev_certs,
            summary="v1 overwrite attempt",
            metrics={"p10_wr": 0.58},
            source_script="scripts/test_deriv_sota_runtime.py",
            weights_arrays=extract_nystroem_arrays(med, mu, sd, ny2, sgd2),
            parity_check_df=df_p,
            parity_expected_probs=p2,
            repo_root=repo,
        )

        # Synthetic tampered dossier with false individual gates or non-USDJPY out-of-band drift MUST fail before fit!
        (repo / "results" / "json").mkdir(parents=True)
        bad_dos = {
            "schema": "sota-5gate-certification-dossier/v2",
            "book_id": "EURJPY.bad.v1",
            "contract_family": "risefall",
            "shared_calendar_aligned": True,
            "cutoff_utc": 1785542400,
            "all_5_gates_passed": True,
            "drift_check_passed": True,
            "pair": "EURJPY",
            "horizon_min": 30,
            "side": "UP",
            "cov": 0.03,
            "model_variant": "core66_nys_ens5",
            "feature_count": 6,
            "moved_up_rate": 0.555,
            "tie_rate": 0.01,
            "frozen_2025_to_2026_oos": {"ev": 0.05},
            "G1_cpcv": {"passed": True, "paths_counted": 15, "paths_clear_0541": 15, "p10_wr": 0.59, "mean_wr": 0.61},
            "G2_placebo": {"passed": True, "paths_positive": 14, "mean_excess_hour_vol": 0.05, "verdict": "SKILL BEYOND DRIFT TIMING"},
            "G3_entry_delay": {"passed": True, "d4_paths_clear": 14, "d4_p10_wr": 0.58, "verdict_delay": "OPERATIONALLY ROBUST", "verdict_staleness": "OK"},
            "G4_sign_null": {"passed": True, "null_passes": 0, "null_max_p10": 0.52, "real_p10_rank": "16/16", "verdict": "SIGNIFICANT vs sign-null replay"},
            "G5_payout": {"passed": True, "paths_ev_positive": 14, "p10_ev": 0.05, "mean_ev": 0.10, "annual_floor_log_growth_path_p10": 0.2, "est_trades_per_year": 200, "verdict": "PAYOUT-CLEARED"},
            "quoted_payout_ratio": 1.82,
        }
        (repo / "results" / "json" / "bad.json").write_text(json.dumps(bad_dos), encoding="utf-8")
        dummy_dev = pd.DataFrame(X, columns=fcols)
        dummy_dev["decision_ts"] = np.arange(1755000000, 1755000000 + len(X) * 60, 60, dtype=np.int64)
        _expect_raises(
            SotaBookError,
            freeze_from_v2_dossier,
            book_id="EURJPY.bad.v1",
            dossier_json_rel="results/json/bad.json",
            df_dev=dummy_dev,
            ret_fwd_true=np.ones(len(X)) * 0.001,
            valid_true=np.ones(len(X), dtype=bool),
            min_payout_ratio=1.78,
            repo_root=repo,
        )

    # #1, #2, #5, #6, #7: Post-quote KILL/expiry, malformed start_time persistence, correlated uncertain-buy recovery,
    # zero-proceeds sell_ack_cents=0 settlement + no duplicate sell, and Demo+content_id+50-trade promotion floor
    async def _exec_hardening() -> None:
        with tempfile.TemporaryDirectory() as td_ex:
            root = Path(td_ex)
            db_p = root / "harden.sqlite"
            log_d = root / "logs"
            conn = connect_sota_queue(db_p)
            ex = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=5.0,
                db_path=db_p,
                log_dir=log_d,
                risk_cfg=RiskBreakerConfig(max_stake_usd=20.0, max_daily_loss_usd=200.0, max_drawdown_usd=200.0, same_book_min_gap_seconds=0),
                ev_margin=0.005,
            )
            t0 = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)

            # #2a: Proposal trips KILL mid-flight -> MUST NOT send buy!
            buy_calls = 0

            class _KillDuringQuoteClient:
                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    nonlocal buy_calls
                    if "proposal" in payload:
                        ex.trip_kill_switch("mid_quote_kill")
                        return {"proposal": {"id": "p-kill", "ask_price": 5.0, "payout": 9.10, "currency": "USD"}}
                    if "buy" in payload:
                        buy_calls += 1
                        return {"buy": {"contract_id": "c-never"}}
                    raise AssertionError(payload)

            ex.client = _KillDuringQuoteClient()  # type: ignore[assignment]
            _, sid_kq = enqueue_sota_signal(
                conn,
                {
                    "book_id": "USDJPY.sota_ens5_m30_up.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "signal_close_utc": t0.isoformat(),
                    "effective_floor": 0.58,
                    "calibrated_win_prob": 0.60,
                    "book_content_id": "c8d0b13768a4c649",
                },
            )
            r_kq = await ex.process_one_signal(conn, sid_kq, json.loads(conn.execute("SELECT payload_json FROM sota_signals WHERE signal_id=?", (sid_kq,)).fetchone()[0]), now_utc=t0 + timedelta(seconds=10))
            assert buy_calls == 0 and r_kq["reason"] == "kill_switch_triggered"
            ex.kill_path.unlink(missing_ok=True)

            # #2b: Proposal starts at age 44s, finishes at age 46s -> signal_expired, zero buy!
            ex._post_quote_clock_fn = lambda: t0 + timedelta(seconds=46)  # type: ignore[attr-defined]

            class _SlowQuoteClient:
                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    nonlocal buy_calls
                    if "proposal" in payload:
                        return {"proposal": {"id": "p-slow", "ask_price": 5.0, "payout": 9.10, "currency": "USD"}}
                    if "buy" in payload:
                        buy_calls += 1
                        return {"buy": {"contract_id": "c-never2"}}
                    raise AssertionError(payload)

            ex.client = _SlowQuoteClient()  # type: ignore[assignment]
            _, sid_exp = enqueue_sota_signal(
                conn,
                {
                    "book_id": "USDJPY.sota_ens5_m30_up.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "offset_id": 1,
                    "signal_close_utc": t0.isoformat(),
                    "effective_floor": 0.58,
                    "calibrated_win_prob": 0.60,
                },
            )
            r_exp = await ex.process_one_signal(conn, sid_exp, json.loads(conn.execute("SELECT payload_json FROM sota_signals WHERE signal_id=?", (sid_exp,)).fetchone()[0]), now_utc=t0 + timedelta(seconds=44))
            assert buy_calls == 0 and r_exp["status"] == "signal_expired"
            ex._post_quote_clock_fn = None  # type: ignore[attr-defined]

            # #5: Confirmed buy with malformed start_time='bad' MUST persist contract_id=12345 cleanly!
            class _BadStartBuyClient:
                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    if "proposal" in payload:
                        return {"proposal": {"id": "p-bads", "ask_price": 5.0, "payout": 9.10, "currency": "USD"}}
                    if "buy" in payload:
                        assert payload.get("passthrough", {}).get("sota_signal_id") is not None
                        return {"buy": {"contract_id": 12345, "buy_price": 5.0, "payout": 9.10, "start_time": "bad", "expiry_time": "1e20"}}
                    raise AssertionError(payload)

            ex.client = _BadStartBuyClient()  # type: ignore[assignment]
            _, sid_bs = enqueue_sota_signal(
                conn,
                {
                    "book_id": "USDJPY.sota_ens5_m30_up.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "offset_id": 2,
                    "signal_close_utc": t0.isoformat(),
                    "effective_floor": 0.58,
                    "calibrated_win_prob": 0.60,
                    "book_content_id": "c8d0b13768a4c649",
                },
            )
            r_bs = await ex.process_one_signal(conn, sid_bs, json.loads(conn.execute("SELECT payload_json FROM sota_signals WHERE signal_id=?", (sid_bs,)).fetchone()[0]), now_utc=t0 + timedelta(seconds=2))
            assert r_bs["status"] == "bought" and r_bs["contract_id"] == "12345"
            conn.execute("UPDATE sota_contracts SET status='won', profit_cents=410, closed_utc=? WHERE contract_id='12345'", (t0.isoformat(),))

            # #1: Uncertain buy MUST NOT adopt unrelated 800x contract 987 by proximity, MUST adopt correlated passthrough match!
            _, sid_u = enqueue_sota_signal(
                conn,
                {
                    "book_id": "USDJPY.mult100.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "offset_id": 3,
                    "signal_close_utc": t0.isoformat(),
                    "effective_floor": 0.0,
                    "expected_ev": 0.04,
                    "multiplier": 100,
                    "contract_family": "multiplier",
                },
            )
            conn.execute("UPDATE sota_signals SET status='buy_unknown', reason='proposal_id:prop-want-1|buy_transport_uncertain' WHERE signal_id=?", (sid_u,))

            class _UnrelatedStatementClient:
                def __init__(self, include_match: bool = False) -> None:
                    self.include_match = include_match

                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    if "portfolio" in payload:
                        cs = [{"contract_id": 987, "symbol": "frxUSDJPY", "contract_type": "MULTUP", "date_start": int(t0.timestamp()) + 2}]
                        if self.include_match:
                            cs.append({"contract_id": 988, "symbol": "frxUSDJPY", "contract_type": "MULTUP", "buy_price": 5.0, "passthrough": {"sota_signal_id": sid_u}})
                        return {"portfolio": {"contracts": cs}}
                    if "statement" in payload:
                        return {
                            "statement": {
                                "transactions": [
                                    {"action_type": "buy", "contract_id": 987, "shortcode": "MULTUP_FRXUSDJPY_5.00_800_1", "amount": -5.0, "transaction_time": int(t0.timestamp()) + 2}
                                ]
                            }
                        }
                    if "proposal_open_contract" in payload:
                        return {"proposal_open_contract": {"contract_id": payload["contract_id"], "is_sold": 0, "status": "open"}}
                    raise AssertionError(payload)

            ex.client = _UnrelatedStatementClient(include_match=False)  # type: ignore[assignment]
            await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(seconds=10))
            assert conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE contract_id='987'").fetchone()[0] == 0
            assert conn.execute("SELECT status FROM sota_signals WHERE signal_id=?", (sid_u,)).fetchone()[0] == "buy_unknown"

            ex.client = _UnrelatedStatementClient(include_match=True)  # type: ignore[assignment]
            await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(seconds=15))
            assert conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE contract_id='988'").fetchone()[0] == 1
            assert conn.execute("SELECT status FROM sota_signals WHERE signal_id=?", (sid_u,)).fetchone()[0] == "bought"

            # #6: sold_for=0.0 sets sell_ack_cents=0, blocks duplicate sell on stale open poll, and settles -500 cents on terminal status-only poll!
            sell_count = 0
            poc_call = 0

            class _ZeroProceedsSellClient:
                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    nonlocal sell_count, poc_call
                    if "sell" in payload:
                        sell_count += 1
                        return {"sell": {"sold_for": 0.0, "contract_id": payload["sell"]}}
                    if "proposal_open_contract" in payload:
                        poc_call += 1
                        if poc_call in {1, 2, 3}:
                            # Call 1 triggers sell; Call 2 (immediate follow-up) & Call 3 (next loop) return stale open+valid_to_sell
                            return {"proposal_open_contract": {"contract_id": 988, "is_sold": 0, "status": "open", "is_valid_to_sell": 1}}
                        # Call 4 returns terminal sold status WITHOUT sell_price/profit fields
                        return {"proposal_open_contract": {"contract_id": 988, "is_sold": 1, "status": "sold"}}
                    raise AssertionError(payload)

            ex.client = _ZeroProceedsSellClient()  # type: ignore[assignment]
            await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31))
            await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31, seconds=5))
            assert sell_count == 1, f"expected exactly 1 sell call after sell_ack_cents=0, got {sell_count}"
            await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31, seconds=10))
            c988 = conn.execute("SELECT status, sell_price_cents, profit_cents FROM sota_contracts WHERE contract_id='988'").fetchone()
            assert c988["status"] == "lost" and int(c988["sell_price_cents"]) == 0 and int(c988["profit_cents"]) == -500

            # #7: Live account_mode or wrong book_content_id MUST block promotion even at n >= 50!
            for idx_l in range(55):
                conn.execute(
                    "INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',?,?,'0.58','0.60','{}','contract_closed',NULL,?,?)",
                    (f"sig-lv-{idx_l}", "USDJPY.sota_ens5_m30_up.v1", "USDJPY", 30, "UP", 100 + idx_l, t0.isoformat(), t0.isoformat(), t0.isoformat()),
                )
                conn.execute(
                    """
                    INSERT INTO sota_contracts (
                        contract_id, signal_id, book_id, pair, horizon_minutes, side,
                        proposal_id, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                        status, opened_utc, expected_expiry_utc, closed_utc, raw_hash,
                        signal_close_utc, contract_family, account_mode, book_content_id
                    ) VALUES (?,?,?,?,?,?,?,100,182,182,82,'won',?,?,?,'h',?,'risefall','live','wrong_cid_000000')
                    """,
                    (f"c-lv-{idx_l}", f"sig-lv-{idx_l}", "USDJPY.sota_ens5_m30_up.v1", "USDJPY", 30, "UP", f"p-lv-{idx_l}", t0.isoformat(), t0.isoformat(), t0.isoformat(), t0.isoformat()),
                )
            rep_bad = summarize_settled_queue(db_p, min_settled_for_promotion=50, book_id="USDJPY.sota_ens5_m30_up.v1")
            assert rep_bad["promotion_eligible"] is False
            assert any(r.startswith("non_demo_provenance_rows:") for r in rep_bad["reasons"])
            assert any(r.startswith("mixed_book_content_ids:") or r.startswith("book_content_id_mismatch:") for r in rep_bad["reasons"])
            conn.close()

            # #10: Preflight smoke rejects empty `{}` proposal response
            import vps_preflight as vp_mod

            orig_assert = vp_mod.assert_non_us_deriv_host
            orig_env = vp_mod.DerivEnv.from_env
            orig_req_ws = vp_mod.request_authenticated_ws_url
            orig_val = vp_mod.validate_account_mode
            orig_client = vp_mod.SotaDerivAsyncClient

            class _EmptyPropClient:
                def __init__(self, *a: Any, **kw: Any) -> None:
                    self.allow_buy = False
                    self.expected_account_id = "VRTC123"
                    self.url = "wss://ws.derivws.com/websockets/v3?app_id=1089"

                async def connect(self) -> None:
                    return None

                async def close(self) -> None:
                    return None

                def is_identity_verified(self) -> bool:
                    return False

                async def establish_identity(self, **kw: Any) -> int:
                    return 1780000000

                async def request_proposal(self, payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any]:
                    return {}

            try:
                vp_mod.assert_non_us_deriv_host = lambda *a, **kw: None  # type: ignore[assignment]
                vp_mod.DerivEnv.from_env = classmethod(lambda cls: type("E", (), {"account_id": "VRTC123", "pat": "tok", "app_id": "1089"})())  # type: ignore[assignment]
                vp_mod.request_authenticated_ws_url = lambda env, mode: ("wss://ws.derivws.com/websockets/v3?app_id=1089", "v3_authorize")  # type: ignore[assignment]
                vp_mod.validate_account_mode = lambda **kw: None  # type: ignore[assignment]
                vp_mod.SotaDerivAsyncClient = _EmptyPropClient  # type: ignore[assignment]
                repo_real = Path(__file__).resolve().parents[1]
                b1 = load_enabled_sota_books(repo_root=repo_real, account_mode="demo", book_ids=["USDJPY.sota_ens5_m30_up.v1"])
                smoke_res = await run_network_proposal_smoke("demo", b1, 1.0, pace_s=0.0)
                assert smoke_res[0]["proposal_received"] is False and smoke_res[0]["smoke_passed"] is False

                class _BadRatioPropClient(_EmptyPropClient):
                    async def request_proposal(self, payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any]:
                        return {"proposal": {"id": "p1", "ask_price": 5.0, "payout": 4.5, "currency": "USD"}}

                vp_mod.SotaDerivAsyncClient = _BadRatioPropClient  # type: ignore[assignment]
                smoke_bad_ratio = await run_network_proposal_smoke("demo", b1, 1.0, pace_s=0.0)
                assert smoke_bad_ratio[0]["proposal_received"] is False and smoke_bad_ratio[0]["smoke_passed"] is False
            finally:
                vp_mod.assert_non_us_deriv_host = orig_assert  # type: ignore[assignment]
                vp_mod.DerivEnv.from_env = orig_env  # type: ignore[assignment]
                vp_mod.request_authenticated_ws_url = orig_req_ws  # type: ignore[assignment]
                vp_mod.validate_account_mode = orig_val  # type: ignore[assignment]
                vp_mod.SotaDerivAsyncClient = orig_client  # type: ignore[assignment]

    asyncio.run(_exec_hardening())


# ---------------------------------------------------------------------------
# Phase 1 Comprehensive Unit, Negative-Control & Consumer Proof Suites (§6 #1)
# ---------------------------------------------------------------------------


def _fit_synthetic_stack05_bundle(n_rows: int = 240, n_feat: int = 8, seed: int = 11) -> dict[str, Any]:
    import lightgbm as lgb
    from sota_book_freeze import (
        extract_nystroem_lgb_stack_arrays,
        serialize_sota_lgb_txt_bytes,
        serialize_sota_strategy_bytes,
        serialize_sota_weights_npz_bytes,
    )
    from sota_book_runtime import compute_sota_content_id_from_buffers

    rng = np.random.default_rng(seed)
    fcols = [f"f_{i}" for i in range(n_feat)]
    X = rng.normal(size=(n_rows, n_feat)).astype(np.float64)
    X[1, 0] = np.nan
    X[2, 1] = np.nan
    y = ((np.nan_to_num(X[:, 0]) + 0.7 * np.nan_to_num(X[:, 1]) + rng.normal(scale=0.4, size=n_rows)) > 0).astype(int)
    med = np.nanmedian(X, axis=0)
    X_imp = np.where(np.isfinite(X), X, med)
    mu = X_imp.mean(axis=0)
    sd = X_imp.std(axis=0) + 1e-12
    Z = np.clip((X_imp - mu) / sd, -5.0, 5.0)

    ny_list, sgd_list, p_nys_list = [], [], []
    for s_i in range(5):
        ny_s = Nystroem(kernel="rbf", gamma=1.0 / n_feat, n_components=24, random_state=s_i).fit(Z)
        sgd_s = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=30, tol=1e-4, random_state=s_i).fit(ny_s.transform(Z), y)
        ny_list.append(ny_s)
        sgd_list.append(sgd_s)
        p_nys_list.append(sgd_s.predict_proba(ny_s.transform(Z))[:, 1])
    p_nys = np.mean(p_nys_list, axis=0)

    clf = lgb.LGBMClassifier(
        n_estimators=20,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=10,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
    )
    clf.fit(X, y, feature_name=fcols)
    p_lgb = clf.booster_.predict(X, num_iteration=20)
    p_raw = 0.5 * p_nys + 0.5 * p_lgb

    # Construct 7-input parity rows covering finite UP, <50%-NaN, UP boundary, and disallowed DOWN!
    order = np.argsort(p_raw)
    pick_idx = [int(order[-1]), 1, int(order[len(order) // 2]), int(order[0])]
    p_sub = p_raw[pick_idx]
    conf_thr = float(max(0.01, abs(p_sub[2] - 0.5) * 0.5))
    coef, intercept = 1.2, 0.05
    logits = np.clip(np.log(np.clip(p_sub, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_sub, 1e-6, 1.0 - 1e-6))), -15.0, 15.0)
    p_up_cal = 1.0 / (1.0 + np.exp(-(coef * logits + intercept)))
    dirs = ["UP" if p >= 0.5 else "DOWN" for p in p_sub]
    gates = [bool(d == "UP" and abs(p - 0.5) >= conf_thr) for d, p in zip(dirs, p_sub)]
    cal_present = [bool(d == "UP") for d in dirs]
    epochs = np.full(len(pick_idx), int(datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc).timestamp()), dtype=np.int64)

    weights_arrays = extract_nystroem_lgb_stack_arrays(med, mu, sd, ny_list, sgd_list, blend_weight=0.5)
    lgb_bytes = serialize_sota_lgb_txt_bytes(clf, fcols, num_iteration=20)
    npz_bytes = serialize_sota_weights_npz_bytes(weights_arrays)
    strat = {
        "book_id": "USDJPY.test_stack05.v1",
        "pair": "USDJPY",
        "horizon_minutes": 30,
        "allowed_sides": ["UP"],
        "model_kind": "nystroem-lgb-stack",
        "contract_family": "risefall",
        "feature_cols": fcols,
        "coverage": 0.05,
        "confidence_threshold": conf_thr,
        "refit_cpcv_p10_floors": {"UP": 0.58},
        "payout_edge_margin": 0.005,
        "min_payout_ratio": 1.78,
        "drop_ny_16h": False,
        "platt_calibration": {"UP": {"coef": coef, "intercept": intercept}},
    }
    strat_bytes = serialize_sota_strategy_bytes(strat)
    cid = compute_sota_content_id_from_buffers(
        [
            ("USDJPY.test_stack05.v1_strategy.json", strat_bytes),
            ("USDJPY.test_stack05.v1_weights.npz", npz_bytes),
            ("USDJPY.test_stack05.v1_lgb_s0.txt", lgb_bytes),
        ]
    )
    return {
        "fcols": fcols,
        "df_parity": pd.DataFrame(X[pick_idx], columns=fcols),
        "epochs": epochs,
        "p_raw": p_sub,
        "p_up_cal": p_up_cal,
        "dirs": dirs,
        "gates": gates,
        "cal_present": cal_present,
        "conf_thr": conf_thr,
        "platt": {"UP": {"coef": coef, "intercept": intercept}},
        "weights_arrays": weights_arrays,
        "lgb_clf": clf,
        "lgb_bytes": lgb_bytes,
        "npz_bytes": npz_bytes,
        "strat_bytes": strat_bytes,
        "content_id": cid,
        "X": X,
        "y": y,
    }


def test_phase1_stack05_runtime_and_freezer() -> None:
    import hashlib
    import os
    import subprocess
    import sys
    import lightgbm as lgb
    import certify_sota_stack05 as cert_mod
    import sota_book_freeze as freeze_mod
    from build_certified_sota_books import (
        install_staged_stack05,
        stage_stack05_in_lab_dir,
        verify_staged_stack05_in_dir,
    )
    from sota_book_freeze import (
        canonical_deterministic_manifest_sha256,
        complete_interrupted_stack_index_install,
        serialize_sota_lgb_txt_bytes,
        serialize_sota_weights_npz_bytes,
    )
    from sota_book_runtime import check_pipeline_features_dir_exists

    syn = _fit_synthetic_stack05_bundle()
    # 1. Byte determinism + feature_name enforcement (unnamed Column_0.. booster MUST be rejected!)
    assert serialize_sota_weights_npz_bytes(syn["weights_arrays"]) == syn["npz_bytes"]
    assert serialize_sota_lgb_txt_bytes(syn["lgb_clf"], syn["fcols"], num_iteration=20) == syn["lgb_bytes"]
    unnamed_clf = lgb.LGBMClassifier(n_estimators=10, num_leaves=7, min_child_samples=10, random_state=42, verbose=-1)
    unnamed_clf.fit(syn["X"], syn["y"])  # omits feature_name -> emits Column_0..
    _expect_raises(SotaBookError, serialize_sota_lgb_txt_bytes, unnamed_clf, syn["fcols"], num_iteration=10)

    # 2. Pre-import /home/sean/git/binary-algo/features existence check & sys.path / 15-file closure
    check_pipeline_features_dir_exists(Path("/home/sean/git/binary-algo/features"))
    _expect_raises(SotaBookError, check_pipeline_features_dir_exists, Path("/tmp/definitely_missing_features_dir_xyz"))
    # Calling inside test_deriv_sota_runtime.py MUST reject non-closure module (__main__)!
    _expect_raises(cert_mod.OperationalHoldError, cert_mod.verify_source_closure_and_loaded_modules, Path(__file__).resolve().parents[1])
    # Clean subprocess importing ONLY certify_sota_stack05 MUST pass with exact 15-file closure!
    clo_res = subprocess.run(
        [
            sys.executable, "-B", "-E", "-s", "-c",
            "import sys, json; sys.path.insert(0, 'scripts'); import certify_sota_stack05 as c; s, m = c.verify_source_closure_and_loaded_modules(); print(json.dumps({'sha': s, 'n': len(m)}))",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert clo_res.returncode == 0, f"clean closure check failed: {clo_res.stdout} {clo_res.stderr}"
    clo_obj = json.loads(clo_res.stdout)
    assert len(clo_obj["sha"]) == 64 and clo_obj["n"] == 15

    # 3. O_NOFOLLOW DEV loader symlink & hash mismatch negative controls
    with tempfile.TemporaryDirectory() as td_nf:
        tdp = Path(td_nf)
        real_f = tdp / "a.bin"
        real_f.write_bytes(b"hello-world")
        sym_f = tdp / "sym.bin"
        sym_f.symlink_to(real_f)
        assert cert_mod.read_verified_file_nofollow(tdp, ["a.bin"], expected_bytes=11, expected_sha256=hashlib.sha256(b"hello-world").hexdigest()) == b"hello-world"
        _expect_raises(cert_mod.OperationalHoldError, cert_mod.read_verified_file_nofollow, tdp, ["sym.bin"])
        _expect_raises(cert_mod.OperationalHoldError, cert_mod.read_verified_file_nofollow, tdp, ["a.bin"], expected_sha256="0" * 64)

    # 4. 7-input staged parity, D2 staged fsync, B4 dual books/ fsync, pre-rename expected install + 0444 builder_suffix,
    #    and B2 zero-fit interrupted-index recovery after book rename before first books/ barrier!
    dev_certs = {
        "G1_cpcv": {"passed": True, "p10_wr": 0.58},
        "G2_placebo": {"passed": True, "mean_excess": 0.05},
        "G3_entry_delay": {"passed": True, "d4_p10": 0.57},
        "G4_sign_null": {"passed": True, "null_max": 0.52},
        "G5_payout": {"passed": True, "p10_ev": 0.05},
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "books").mkdir()
        (root / "logs").mkdir()
        arch_dir = root / "lab" / "archive" / "stack05_m30_up_v1"
        arch_dir.mkdir(parents=True)
        exp_install_p = root / "logs" / "sota_stack05_expected_install.json"
        bsuf_p = arch_dir / "builder_suffix.json"

        # Spy on fsync_file & fsync_dir during interrupted install (interrupt right after rename_noreplace, before first books/ fsync!)
        fsync_events: list[tuple[str, str]] = []
        orig_ff = freeze_mod.fsync_file
        orig_fd = freeze_mod.fsync_dir

        def _spy_ff(p: Path) -> None:
            fsync_events.append(("file", str(p.resolve())))
            orig_ff(p)

        def _spy_fd(p: Path) -> None:
            fsync_events.append(("dir", str(p.resolve())))
            orig_fd(p)

        class _InjectedCrash(RuntimeError):
            pass

        def _crash_after_rename() -> None:
            raise _InjectedCrash("crash_right_after_book_rename_before_books_fsync")

        try:
            freeze_mod.fsync_file = _spy_ff  # type: ignore[assignment]
            freeze_mod.fsync_dir = _spy_fd  # type: ignore[assignment]
            try:
                freeze_mod.freeze_sota_book(
                    book_id="USDJPY.test_stack05.v1",
                    pair="USDJPY",
                    horizon_minutes=30,
                    allowed_sides=["UP"],
                    lifecycle_status=DEMO_CANARY_LIFECYCLE,
                    model_kind="nystroem-lgb-stack",
                    feature_cols=syn["fcols"],
                    coverage=0.05,
                    confidence_threshold=syn["conf_thr"],
                    refit_cpcv_p10_floors={"UP": 0.58},
                    platt_calibration=syn["platt"],
                    gate_certificates=dev_certs,
                    summary="test stack05",
                    metrics={"p10_wr": 0.58},
                    source_script="scripts/test_deriv_sota_runtime.py",
                    weights_arrays=syn["weights_arrays"],
                    lgb_model_bytes=("USDJPY.test_stack05.v1_lgb_s0.txt", syn["lgb_bytes"]),
                    min_payout_ratio=1.78,
                    parity_check_df=syn["df_parity"],
                    parity_check_epochs=syn["epochs"],
                    parity_expected_probs=syn["p_raw"],
                    parity_expected_up_cal_probs=syn["p_up_cal"],
                    parity_expected_directions=syn["dirs"],
                    parity_expected_gates=syn["gates"],
                    parity_expected_row_cal_present=syn["cal_present"],
                    expected_content_id=syn["content_id"],
                    expected_install_path=exp_install_p,
                    builder_suffix_path=bsuf_p,
                    builder_suffix_metadata={"schema": "sota-stack05-builder-suffix/v1", "book_id": "USDJPY.test_stack05.v1"},
                    archive_sync_stop_at=root / "lab",
                    pre_index_hook=_crash_after_rename,
                    repo_root=root,
                )
                raise AssertionError("expected _InjectedCrash")
            except _InjectedCrash:
                pass

            # Verify D2 + MAJOR #5: staged files & staged dir were fsynced BEFORE descriptor/suffix publish,
            # AND pre_index_hook fired right after rename_noreplace BEFORE the first books/ fsync!
            books_dir_res = str((root / "books").resolve())
            assert any(kind == "file" and "_lgb_s0.txt" in path for kind, path in fsync_events)
            assert any(kind == "dir" and ".stage_USDJPY.test_stack05.v1_" in path for kind, path in fsync_events)
            assert books_dir_res not in [p for k, p in fsync_events if k == "dir"], (
                f"pre_index_hook must fire BEFORE first books/ fsync, saw: {fsync_events}"
            )
            # Verify pre-rename durable files exist, builder_suffix is 0444, book dir exists, SOTA_INDEX.json does NOT yet exist!
            assert exp_install_p.is_file() and bsuf_p.is_file()
            assert (os.stat(bsuf_p).st_mode & 0o777) == 0o444
            assert (root / "books" / "USDJPY.test_stack05.v1").is_dir()
            assert not (root / "books" / "SOTA_INDEX.json").exists()

            # B2 Zero-fit interrupted-index recovery: MUST fsync books/ BEFORE AND AFTER index replacement, then retire marker!
            fsync_events.clear()
            complete_interrupted_stack_index_install(
                book_id="USDJPY.test_stack05.v1",
                repo_root=root,
                expected_install_path=exp_install_p,
            )
            books_sync_count = sum(1 for k, p in fsync_events if k == "dir" and p == books_dir_res)
            assert books_sync_count >= 2, f"expected >=2 books/ fsyncs (before & after index), got {books_sync_count}"
            assert not exp_install_p.exists(), "expected_install marker was not retired after index publish"
            assert (root / "books" / "SOTA_INDEX.json").is_file()
            loaded = load_sota_book("USDJPY.test_stack05.v1", repo_root=root, allow_demo_canary=True)
            assert loaded.content_id == syn["content_id"]
            assert loaded.boosters is not None and loaded.boosters[0].feature_name() == syn["fcols"]

            # Tampering booster text to unnamed Column_0.. MUST fail reload!
            man_path = root / "books" / "USDJPY.test_stack05.v1" / "USDJPY.test_stack05.v1.manifest.json"
            assert len(canonical_deterministic_manifest_sha256(json.loads(man_path.read_text()))) == 64

            # Verify check_book_manifests.py accepts sota-book-manifest/v1 with pair & rejects conflicting currency!
            chk = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve().parent / "check_book_manifests.py")],
                cwd=str(Path(__file__).resolve().parents[1]),
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"check_book_manifests failed: {chk.stdout} {chk.stderr}"
        finally:
            freeze_mod.fsync_file = orig_ff  # type: ignore[assignment]
            freeze_mod.fsync_dir = orig_fd  # type: ignore[assignment]

    # 5. B1: Fresh archive tree & custody retry sync $A, $LAB/archive, and $LAB bottom-up!
    with tempfile.TemporaryDirectory() as td_b1:
        root_b1 = Path(td_b1)
        src_t = root_b1 / "src_t"
        src_t.mkdir()
        ck_root = root_b1 / "checkout"
        (ck_root / "results" / "json").mkdir(parents=True)
        (ck_root / "logs").mkdir(parents=True)
        lab_root = root_b1 / "lab"
        lab_root.mkdir()
        arch_a = lab_root / "archive" / "stack05_m30_up_v1"
        for fname in (
            cert_mod.CANONICAL_SCORES_NAME,
            cert_mod.CANONICAL_LEDGER_NAME,
            cert_mod.CANONICAL_DOSSIER_NAME,
            cert_mod.CANONICAL_RECEIPT_NAME,
        ):
            (src_t / fname).write_bytes(
                b'{"arm_name":"stack05_m30_up_v1"}\n' if fname == cert_mod.CANONICAL_RECEIPT_NAME else f"payload:{fname}\n".encode("utf-8")
            )
        synced_dirs: list[str] = []
        orig_cfd = cert_mod.fsync_dir
        orig_ffd = freeze_mod.fsync_dir
        try:
            def _spy_cfd(p: Path) -> None:
                synced_dirs.append(str(p.resolve()))
                orig_ffd(p)

            cert_mod.fsync_dir = _spy_cfd  # type: ignore[assignment]
            freeze_mod.fsync_dir = _spy_cfd  # type: ignore[assignment]
            # Fresh publish
            cert_mod.publish_certifier_prefix_bundle(src_dir=src_t, checkout_root=ck_root, archive_dir=arch_a, lab_root=lab_root)
            want_order = [str(arch_a.resolve()), str((lab_root / "archive").resolve()), str(lab_root.resolve())]
            # Assert bottom-up subsequence $A -> $LAB/archive -> $LAB on fresh publish
            pos = [synced_dirs.index(d) for d in want_order]
            assert pos == sorted(pos), f"fresh archive ancestry order wrong: {synced_dirs}"
            for fname in (cert_mod.CANONICAL_SCORES_NAME, cert_mod.CANONICAL_LEDGER_NAME, cert_mod.CANONICAL_DOSSIER_NAME, cert_mod.CANONICAL_RECEIPT_NAME):
                assert (os.stat(arch_a / fname).st_mode & 0o777) == 0o444

            # Retry publish MUST re-sync $A -> $LAB/archive -> $LAB bottom-up idempotently!
            synced_dirs.clear()
            cert_mod.publish_certifier_prefix_bundle(src_dir=src_t, checkout_root=ck_root, archive_dir=arch_a, lab_root=lab_root)
            pos2 = [synced_dirs.index(d) for d in want_order]
            assert pos2 == sorted(pos2), f"retry archive ancestry order wrong: {synced_dirs}"
        finally:
            cert_mod.fsync_dir = orig_cfd  # type: ignore[assignment]
            freeze_mod.fsync_dir = orig_ffd  # type: ignore[assignment]

    # 6. B3: Interrupted/uncertain capped launch (absent debit vs spent debit with incomplete stage evidence) -> HOLD!
    with tempfile.TemporaryDirectory() as td_b3:
        root_b3 = Path(td_b3)
        ck = root_b3 / "ck"
        (ck / "results" / "json").mkdir(parents=True)
        (ck / "logs").mkdir(parents=True)
        stage_t = root_b3 / "stage_t"
        stage_t.mkdir()
        prereg_sha = "a" * 64
        dos_stub = {
            "schema": "sota-5gate-certification-dossier/v3",
            "book_id": "USDJPY.sota_stack05_m30_up.v1",
            "verdict": "PASS",
            "all_5_gates_passed": True,
            "drift_check_passed": True,
            "preregistration_sha256": prereg_sha,
            "G1_cpcv": {"passed": True, "p10_wr": 0.59},
            "G2_placebo": {"passed": True},
            "G3_entry_delay": {"passed": True},
            "G4_sign_null": {"passed": True, "verdict": "DESCRIPTIVE_RANK_DIAGNOSTIC_PASS"},
            "G5_payout": {"passed": True, "classification": "fixed_ratio_dev_sensitivity_only_not_decision5"},
            "final_fit_expected_content_id": syn["content_id"],
        }
        dos_b = cert_mod.pretty_json_bytes(dos_stub)
        (ck / "results" / "json" / cert_mod.CANONICAL_DOSSIER_NAME).write_bytes(dos_b)
        led_0 = {"schema": cert_mod.FIT_LEDGER_SCHEMA, "preregistration_sha256": prereg_sha, "max_fit_units": 263, "attempts": []}
        led_0_b = cert_mod.canonical_json_bytes(led_0)
        (ck / "logs" / cert_mod.CANONICAL_LEDGER_NAME).write_bytes(led_0_b)
        rcpt_obj = {
            "schema": cert_mod.RECEIPT_SCHEMA,
            "verdict": "PASS",
            "dossier_sha256": hashlib.sha256(dos_b).hexdigest(),
            "certifier_attempt_count": 0,
            "certifier_fit_ledger_prefix_sha256": hashlib.sha256(led_0_b).hexdigest(),
            "preregistration_sha256": prereg_sha,
            "final_fit_expected_content_id": syn["content_id"],
            "final_fit_expected_artifacts": [
                {"filename": "USDJPY.sota_stack05_m30_up.v1_strategy.json", "bytes": len(syn["strat_bytes"]), "sha256": hashlib.sha256(syn["strat_bytes"]).hexdigest()},
            ],
        }
        rcpt_b = cert_mod.pretty_json_bytes(rcpt_obj)
        rcpt_sha = hashlib.sha256(rcpt_b).hexdigest()
        (ck / "logs" / cert_mod.CANONICAL_RECEIPT_NAME).write_bytes(rcpt_b)

        # Case 6a: Absent debit + missing staged_install_manifest.json -> verify_staged_stack05_in_dir HOLDS specifically on incomplete stage!
        try:
            verify_staged_stack05_in_dir(stage_dir=stage_t, expected_receipt_sha256=rcpt_sha, repo_root=ck)
            raise AssertionError("expected SotaBookError on incomplete stage")
        except SotaBookError as exc:
            assert "incomplete staged evidence" in str(exc), f"unexpected error: {exc}"

        # Case 6b: Spent builder debit in $T ledger + incomplete stage evidence -> HOLDS specifically on debit check AND ledger stays intact!
        led_1 = {
            "schema": cert_mod.FIT_LEDGER_SCHEMA,
            "preregistration_sha256": prereg_sha,
            "max_fit_units": 263,
            "attempts": [{"attempt_id": 1, "stage": "builder", "role": "builder_final_fit", "preregistration_sha256": prereg_sha, "started_utc": "2026-11-25T00:00:00Z"}],
        }
        led_1_b = cert_mod.canonical_json_bytes(led_1)
        (stage_t / cert_mod.CANONICAL_LEDGER_NAME).write_bytes(led_1_b)
        try:
            verify_staged_stack05_in_dir(stage_dir=stage_t, expected_receipt_sha256=rcpt_sha, repo_root=ck)
            raise AssertionError("expected SotaBookError on spent debit with incomplete stage")
        except SotaBookError as exc:
            assert "incomplete staged evidence" in str(exc), f"unexpected error: {exc}"
        assert (stage_t / cert_mod.CANONICAL_LEDGER_NAME).read_bytes() == led_1_b
        # Re-invoking stage_stack05_in_lab_dir on spent debit with incomplete stage MUST reach debit check & refuse without overwriting ledger!
        prog_p = root_b3 / "PROGRESS.md"
        prog_p.write_text("# progress\n", encoding="utf-8")
        try:
            stage_stack05_in_lab_dir(
                out_dir=stage_t,
                expected_receipt_sha256=rcpt_sha,
                progress_md=prog_p,
                repo_root=ck,
                allow_fixture_digest_override=True,
                fixture_root=root_b3,
            )
            raise AssertionError("expected SotaBookError on spent builder debit")
        except SotaBookError as exc:
            assert "builder debit already spent" in str(exc), f"expected debit refusal, got: {exc}"
        assert (stage_t / cert_mod.CANONICAL_LEDGER_NAME).read_bytes() == led_1_b
        import build_certified_sota_books as bcsb_mod
        assert hasattr(bcsb_mod, "os") and callable(bcsb_mod.os.fsync), "build_certified_sota_books must import os for stage fsync"
        assert callable(install_staged_stack05)


def test_phase1_certifier_reducers_and_verify_bundle() -> None:
    import copy
    import hashlib
    import certificate as cert_check_mod
    import certify_sota_stack05 as cert_mod
    import deriv_dataset as dd_mod

    # 1. settle_with_intervals bit-identical to deriv_dataset.settle() at d=0 + [0,1]->(inf,False) + empty ticks safe!
    tick_ts = np.array([1000, 1001, 1061, 2801, 2860, 4000, 5800], dtype=np.int64)
    tick_px = np.array([150.0, 0.0, 150.1, 1.0, 150.5, 151.0, 151.0], dtype=np.float64)
    dec_ts = np.array([1000, 1060, 3999, 9000], dtype=np.int64)  # includes zero-price [0,1]->(inf,False), valid win, tie, out-of-range
    r_ref, v_ref = dd_mod.settle(dec_ts, tick_ts, tick_px, horizon_s=1800, tol_s=60)
    r_got, v_got, ei_got, xi_got = cert_mod.settle_with_intervals(dec_ts, tick_ts, tick_px, horizon_s=1800, delay_s=0, tol_s=60)
    assert np.array_equal(v_got, v_ref)
    assert np.array_equal(np.isnan(r_got), np.isnan(r_ref))
    assert np.array_equal(np.isinf(r_got), np.isinf(r_ref))
    fin = np.isfinite(r_ref)
    assert np.array_equal(r_got[fin], r_ref[fin])
    assert not v_got[0] and np.isinf(r_got[0])  # [0, 1] -> (inf, False)!
    assert ei_got[0] == -1 and xi_got[0] == -1
    # Empty ticks -> safe no IndexError!
    r_e, v_e, ei_e, xi_e = cert_mod.settle_with_intervals(dec_ts, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    assert len(r_e) == len(dec_ts) and not v_e.any() and np.all(ei_e == -1) and np.all(xi_e == -1)

    # Empty registered DEV tick file -> OperationalHoldError before any fit!
    with tempfile.TemporaryDirectory() as td_emp:
        tdp = Path(td_emp)
        ddir = tdp / "dev"
        tdir = tdp / "ticks" / "USDJPY"
        ddir.mkdir()
        tdir.mkdir(parents=True)
        empty_pq = tdir / "USDJPY_2025-08-11_ticks.parquet"
        pd.DataFrame({"datetime_utc": pd.Series([], dtype="datetime64[ns, UTC]"), "price": pd.Series([], dtype="float64")}).to_parquet(empty_pq, index=False)
        raw_pq = empty_pq.read_bytes()
        man = {"inputs": {"USDJPY": [{"file": empty_pq.name, "bytes": len(raw_pq), "sha256": hashlib.sha256(raw_pq).hexdigest()}]}}
        man_b = json.dumps(man).encode("utf-8")
        (ddir / "manifest.json").write_bytes(man_b)
        _expect_raises(
            cert_mod.OperationalHoldError,
            cert_mod.load_pinned_dev_ticks,
            "USDJPY",
            dev_dir=ddir,
            ticks_root=tdp / "ticks",
            expected_manifest_sha256=hashlib.sha256(man_b).hexdigest(),
        )

    # 2. split_train_val support guards + null receiver-cut/donor-purge precedence!
    n_p = 4000
    ts_s = np.arange(1755000000, 1755000000 + n_p * 600, 600, dtype=np.int64)
    ent_s = ts_s + 1
    ext_s = ent_s + 1800
    ret_s = np.where(np.arange(n_p) % 2 == 0, 0.001, -0.001)
    sp_ok = cert_mod.split_train_val(np.arange(n_p, dtype=np.int64), ts_s, ent_s, ext_s, ret_s)
    assert sp_ok["support_ok"] is True
    # Zero overlap across (fit_all, val), (val_h1, val_h2), (tr_sub, es_sub)
    assert not cert_mod.intervals_overlap_any(ent_s[sp_ok["fit_all_idx"]], ext_s[sp_ok["fit_all_idx"]], ent_s[sp_ok["val_idx"]], ext_s[sp_ok["val_idx"]]).any()
    assert not cert_mod.intervals_overlap_any(ent_s[sp_ok["val_h1_idx"]], ext_s[sp_ok["val_h1_idx"]], ent_s[sp_ok["val_h2_idx"]], ext_s[sp_ok["val_h2_idx"]]).any()
    assert not cert_mod.intervals_overlap_any(ent_s[sp_ok["tr_sub_idx"]], ext_s[sp_ok["tr_sub_idx"]], ent_s[sp_ok["es_sub_idx"]], ext_s[sp_ok["es_sub_idx"]]).any()
    # Too-small pool -> exact ordered failure reason
    assert cert_mod.split_train_val(np.arange(100, dtype=np.int64), ts_s, ent_s, ext_s, ret_s)["failure_reason"] == "pool_below_min_val"
    # Donor-purge precedence: make all donor intervals of earlier half collide with val_h2 -> val_h1 purged -> val_support_failed!
    donor_ent = np.full(n_p, int(ent_s[-1]), dtype=np.int64)
    donor_ext = donor_ent + 1800
    sp_null_collide = cert_mod.split_train_val(
        np.arange(n_p, dtype=np.int64),
        ts_s,
        ent_s,
        ext_s,
        ret_s,
        donor_entry_ts=donor_ent,
        donor_exit_ts=donor_ext,
    )
    assert sp_null_collide["support_ok"] is False and sp_null_collide["failure_reason"] == "val_support_failed"

    # 3. Linear percentiles, G5 unavailable branch, strict JSON allow_nan=False, certificate._reread_result (exact=2)
    assert abs((cert_mod._linear_p10([0.50, 0.60, 0.70, 0.80, 0.90]) or 0.0) - 0.54) < 1e-12
    assert cert_mod._linear_p10([]) is None

    # 4. Full synthetic 262-role bundle + verify_bundle PASS + B3 D1 trade_wins swap refusal + missing builder_suffix + false KILL-STACK!
    # Build a compact synthetic DEV dataframe spanning all 6 shared CPCV groups with valid NY weekday rows so all 262 roles exist!
    group_bounds = cert_mod.SHARED_GROUP_BOUNDS_UTC
    rows_ts: list[int] = []
    # Pick valid NY weekday bars spaced 32m (1920s > 1805+2s) apart strictly inside each of the 6 shared CPCV groups!
    for g in range(6):
        dt_g = datetime.fromtimestamp(group_bounds[g] + 86400, tz=timezone.utc).replace(hour=13, minute=0, second=0)
        end_ep = group_bounds[g + 1] - 86400
        while int(dt_g.timestamp()) < end_ep:
            if dt_g.weekday() < 5:
                for m_step in range(0, 448, 32):
                    cand_ep = int((dt_g + timedelta(minutes=m_step)).timestamp())
                    if cand_ep < end_ep:
                        rows_ts.append(cand_ep)
            dt_g += timedelta(days=1)
    ts_all = np.array(sorted(set(rows_ts)), dtype=np.int64)
    n_syn = len(ts_all)
    # Create ticks covering entry (ts+1..ts+30) and expiry (ts+1801..ts+1830) for every synthetic bar, plus fresh prior ticks (ts-1)!
    tk_ts_list: list[int] = []
    tk_px_list: list[float] = []
    for i, t_i in enumerate(ts_all):
        # 70% win rate on positive-score rows, ~2% ties, ~50% overall moved_up_rate
        is_tie = (i % 50 == 0)
        is_up = (i % 2 == 0)
        p0 = 150.0
        p_end = 150.0 if is_tie else (150.2 if is_up else 149.8)
        # Strictly prior tick at t_i - 1 with price change so fresh_quote_le2s and fresh_midchg_le2s are nonempty!
        tk_ts_list.extend([int(t_i - 2), int(t_i - 1), int(t_i + 1), int(t_i + 5), int(t_i + 1801), int(t_i + 1805)])
        tk_px_list.extend([149.99, p0, p0, p0, p_end, p_end])
    order_tk = np.argsort(tk_ts_list, kind="mergesort")
    tk_ts = np.asarray(tk_ts_list, dtype=np.int64)[order_tk]
    tk_px = np.asarray(tk_px_list, dtype=np.float64)[order_tk]
    # Deduplicate timestamps keeping last
    _, uniq_inv = np.unique(tk_ts[::-1], return_index=True)
    keep_idx = (len(tk_ts) - 1) - uniq_inv
    keep_idx.sort()
    tk_ts = tk_ts[keep_idx]
    tk_px = tk_px[keep_idx]

    ret_t, val_t, ent_t, ext_t = cert_mod.settle_with_intervals(ts_all, tk_ts, tk_px, horizon_s=1800, delay_s=0, tol_s=60)
    fcols_syn = ["rv_60m"] + [f"f_{i}" for i in range(65)]
    rng_df = np.random.default_rng(1234)
    df_syn = pd.DataFrame(rng_df.normal(size=(n_syn, 66)), columns=fcols_syn)
    df_syn["rv_60m"] = np.linspace(0.001, 0.010, n_syn)
    df_syn["decision_ts"] = ts_all
    df_syn["bar_start_ts"] = ts_all - 60

    elig_syn = cert_mod.build_eligible_indices(df_syn, fcols_syn, val_t, ret_t)
    # Build synthetic scores favoring even-indexed winning bars on real/fwd/frozen_past/final_fit and noisy on nulls!
    # Use a compact split helper with small min_val so synthetic 4,200 rows support all real/fwd/frozen/final roles cleanly!
    orig_split = cert_mod.split_train_val
    try:
        def _fast_split(pool_idx, ts, entry_ts, exit_ts, ret_fwd, **kw):
            n_pool = len(pool_idx)
            if n_pool < 620:
                return {"support_ok": False, "failure_reason": "pool_below_min_val", "fit_all_idx": np.empty(0, dtype=np.int64), "val_h1_idx": np.empty(0, dtype=np.int64), "val_h2_idx": np.empty(0, dtype=np.int64), "val_idx": np.empty(0, dtype=np.int64), "tr_sub_idx": np.empty(0, dtype=np.int64), "es_sub_idx": np.empty(0, dtype=np.int64)}
            n_val = max(560, int(round(n_pool * 0.25)))
            val_raw = pool_idx[-n_val:]
            mid = len(val_raw) // 2
            val_h2 = val_raw[mid:]
            val_h1 = val_raw[:mid][(ts[val_raw[:mid]] < int(ts[val_h2[0]]) - 1800) & (exit_ts[val_raw[:mid]] < int(entry_ts[val_h2[0]]))]
            val_idx = np.concatenate([val_h1, val_h2])
            fit_all = pool_idx[(ts[pool_idx] < int(ts[val_idx[0]]) - 1800) & (exit_ts[pool_idx] < int(entry_ts[val_idx[0]]))]
            mv_fit = fit_all[ret_fwd[fit_all] != 0.0]
            if len(val_h1) < 1 or len(val_h2) < 1 or len(val_idx) < 500 or len(fit_all) < 20 or len(mv_fit) < 20:
                return {"support_ok": False, "failure_reason": "val_support_failed", "fit_all_idx": np.empty(0, dtype=np.int64), "val_h1_idx": np.empty(0, dtype=np.int64), "val_h2_idx": np.empty(0, dtype=np.int64), "val_idx": np.empty(0, dtype=np.int64), "tr_sub_idx": np.empty(0, dtype=np.int64), "es_sub_idx": np.empty(0, dtype=np.int64)}
            n_es = max(10, len(mv_fit) // 5)
            es_sub = mv_fit[-n_es:]
            tr_sub = mv_fit[(ts[mv_fit] < int(ts[es_sub[0]]) - 1800) & (exit_ts[mv_fit] < int(entry_ts[es_sub[0]]))]
            return {"support_ok": True, "failure_reason": None, "fit_all_idx": fit_all, "val_h1_idx": val_h1, "val_h2_idx": val_h2, "val_idx": val_idx, "tr_sub_idx": tr_sub, "es_sub_idx": es_sub}

        cert_mod.split_train_val = _fast_split  # type: ignore[assignment]
        role_specs = cert_mod.build_all_role_specs(ts_all, ret_t, val_t, ent_t, ext_t, elig_syn)
        scores_dict: dict[str, np.ndarray] = {}
        cal_by_role: dict[str, dict[str, Any]] = {}
        rng_sc = np.random.default_rng(77)
        for rs in role_specs:
            rname = rs["role"]
            if not rs["support_ok"]:
                scores_dict[f"{rname}_val"] = np.empty(0, dtype=np.float64)
                if rname != "final_fit":
                    scores_dict[f"{rname}_test"] = np.empty(0, dtype=np.float64)
                cal_by_role[rname] = {"support_ok": False, "cal_admissible": False, "failure_reason": rs["failure_reason"], "n_val_oos": 0, "conf_thr": None, "platt_coef": None, "platt_intercept": None}
                continue
            v_idx = rs["val_idx"]
            t_idx = rs["test_idx"]
            is_null = rname.startswith("null_")
            if is_null:
                v_p = rng_sc.uniform(0.35, 0.65, size=len(v_idx))
                t_p = rng_sc.uniform(0.35, 0.65, size=len(t_idx))
            else:
                # High score on winning rows + a subset of losing rows well above conf_thr -> strong PASS with both wins & losses!
                v_win = rs["ret_arr"][v_idx] > 0.0
                v_p = np.where(v_win, 0.72, 0.35) + rng_sc.uniform(-0.02, 0.02, size=len(v_idx))
                if len(t_idx) > 0:
                    t_win = rs["ret_arr"][t_idx] > 0.0
                    t_p = np.where(t_win, 0.85, 0.30)
                    lose_pos = np.where(~t_win)[0]
                    if len(lose_pos) >= 10:
                        t_p[lose_pos[::10]] = 0.90
                    t_p = np.clip(t_p + rng_sc.uniform(-0.005, 0.005, size=len(t_idx)), 0.05, 0.95)
                else:
                    t_p = np.empty(0, dtype=np.float64)
            scores_dict[f"{rname}_val"] = v_p.astype(np.float64)
            if rname != "final_fit":
                scores_dict[f"{rname}_test"] = t_p.astype(np.float64)
            conf_thr = float(np.quantile(np.abs(v_p - 0.5), 1.0 - float(rs["cov"]), method="linear"))
            cal_by_role[rname] = {
                "support_ok": True,
                "cal_admissible": True,
                "failure_reason": None,
                "n_val_oos": int(len(v_idx)),
                "conf_thr": conf_thr,
                "platt_coef": 2.0,
                "platt_intercept": 0.2,
            }

        prereg_payload = {"schema": "test", "version": 1}
        prereg_sha = cert_mod.sha256_bytes(cert_mod.canonical_json_bytes(prereg_payload))
        peer_tie_info = {"max_ties": 1, "max_total": 20, "max_tie_rate": 0.05, "pairs": {}}
        exp_id = {"content_id": "0123456789abcdef", "artifacts": []}
        dossier = cert_mod.evaluate_all_gates_from_scores(
            df_dev=df_syn,
            fcols=fcols_syn,
            tick_ts=tk_ts,
            tick_px=tk_px,
            ret_fwd_true=ret_t,
            valid_true=val_t,
            entry_true=ent_t,
            exit_true=ext_t,
            eligible_idx=elig_syn,
            role_specs=role_specs,
            scores_dict=scores_dict,
            cal_by_role=cal_by_role,
            peer_tie_info=peer_tie_info,
            preregistration_payload=prereg_payload,
            preregistration_sha256=prereg_sha,
            local_source_closure_sha256="b" * 64,
            final_fit_expected_identity=exp_id,
        )
        # Verify strict allow_nan=False JSON + certificate._reread_result == (2, [], [], ...)
        dos_bytes = cert_mod.pretty_json_bytes(dossier)
        reread = cert_check_mod._reread_result(cert_mod.CANONICAL_DOSSIER_NAME, json.loads(dos_bytes.decode("utf-8")))
        assert reread[0] == 2 and reread[1] == [] and reread[2] == [], f"certificate._reread_result mismatch: {reread}"
        assert dossier["G4_sign_null"]["verdict"].startswith("DESCRIPTIVE_RANK_DIAGNOSTIC_")
        assert "SIGNIFICANT" not in dossier["G4_sign_null"]["verdict"]
        # Verify G3 empty subgroup & G5 unavailable branch on zero-counted-path KILL-STACK (calibration refusal: _val full, _test empty!)
        zero_scores = {
            k: (scores_dict[k] if k.endswith("_val") else np.empty(0, dtype=np.float64))
            for k in scores_dict
        }
        zero_cal = {
            r["role"]: {
                "support_ok": bool(r["support_ok"]),
                "cal_admissible": False,
                "failure_reason": "up_calibration_inadmissible" if r["support_ok"] else r["failure_reason"],
                "n_val_oos": len(r["val_idx"]),
                "conf_thr": None,
                "platt_coef": None,
                "platt_intercept": None,
            }
            for r in role_specs
        }
        dos_no_prior = cert_mod.evaluate_all_gates_from_scores(
            df_dev=df_syn,
            fcols=fcols_syn,
            tick_ts=tk_ts[tk_ts >= ts_all[0] + 1],
            tick_px=tk_px[tk_ts >= ts_all[0] + 1],
            ret_fwd_true=ret_t,
            valid_true=val_t,
            entry_true=ent_t,
            exit_true=ext_t,
            eligible_idx=elig_syn,
            role_specs=role_specs,
            scores_dict=zero_scores,
            cal_by_role=zero_cal,
            peer_tie_info=peer_tie_info,
            preregistration_payload=prereg_payload,
            preregistration_sha256=prereg_sha,
            local_source_closure_sha256="b" * 64,
        )
        assert dos_no_prior["verdict"] == "KILL-STACK"
        assert dos_no_prior["G5_payout"]["passed"] is False and dos_no_prior["G5_payout"]["p10_ev"] is None
        assert dos_no_prior["G3_entry_delay"]["freshness_subgroups"]["fresh_quote_le2s"]["excess"] is None
        rr_zero = cert_check_mod._reread_result(cert_mod.CANONICAL_DOSSIER_NAME, json.loads(cert_mod.pretty_json_bytes(dos_no_prior)))
        assert rr_zero[0] == 2 and rr_zero[1] == [] and rr_zero[2] == []

        # Write bundle fixture to temp dir and test verify_bundle:
        # (a) Unchanged fixture PASSES!
        # (b) Missing builder_suffix.json under --allow-builder-suffix FAILS!
        # (c) Digest-consistent false KILL-STACK FAILS!
        # (d) D1/B3 digest-consistent G1_cpcv.paths.trade_wins win/loss swap FAILS specifically at trade_wins comparison!
        with tempfile.TemporaryDirectory() as td_vb:
            bdir = Path(td_vb)
            ordered_keys = cert_mod.canonical_scores_npz_keys()
            npz_bytes = cert_mod.write_deterministic_uncompressed_npz(bdir / cert_mod.CANONICAL_SCORES_NAME, [(k, scores_dict[k]) for k in ordered_keys])
            ledger_obj = {
                "schema": cert_mod.FIT_LEDGER_SCHEMA,
                "preregistration_sha256": prereg_sha,
                "max_fit_units": 263,
                "attempts": [{"attempt_id": 1, "stage": "certifier", "role": "real_0_1", "preregistration_sha256": prereg_sha, "started_utc": "2026-11-25T00:00:00Z"}],
            }
            led_bytes = cert_mod.canonical_json_bytes(ledger_obj)
            (bdir / cert_mod.CANONICAL_LEDGER_NAME).write_bytes(led_bytes)
            (bdir / cert_mod.CANONICAL_DOSSIER_NAME).write_bytes(dos_bytes)

            def _write_receipt(d_bytes: bytes, verdict_v: str, failed_p: list[str]) -> str:
                r_obj = {
                    "schema": cert_mod.RECEIPT_SCHEMA,
                    "book_id": cert_mod.BOOK_ID,
                    "dossier_sha256": cert_mod.sha256_bytes(d_bytes),
                    "scores_npz_sha256": cert_mod.sha256_bytes(npz_bytes),
                    "scores_npz_bytes": len(npz_bytes),
                    "certifier_attempt_count": 1,
                    "certifier_fit_ledger_prefix_sha256": cert_mod.sha256_bytes(led_bytes),
                    "preregistration_sha256": prereg_sha,
                    "local_source_closure_sha256": "b" * 64,
                    "verdict": verdict_v,
                    "failed_predicates": failed_p,
                    "final_fit_expected_content_id": exp_id["content_id"] if verdict_v == "PASS" else None,
                    "final_fit_expected_artifacts": exp_id["artifacts"] if verdict_v == "PASS" else None,
                }
                rb = cert_mod.pretty_json_bytes(r_obj)
                (bdir / cert_mod.CANONICAL_RECEIPT_NAME).write_bytes(rb)
                return cert_mod.sha256_bytes(rb)

            injected = {
                "df_dev": df_syn,
                "fcols": fcols_syn,
                "tick_ts": tk_ts,
                "tick_px": tk_px,
                "ret_fwd_true": ret_t,
                "valid_true": val_t,
                "entry_true": ent_t,
                "exit_true": ext_t,
                "eligible_idx": elig_syn,
                "role_specs": role_specs,
                "peer_tie_info": peer_tie_info,
            }
            rcpt_sha_ok = _write_receipt(dos_bytes, dossier["verdict"], dossier["failed_predicates"])
            res_ok = cert_mod.verify_bundle(
                expected_receipt_sha256=rcpt_sha_ok,
                bundle_dir=bdir,
                expected_verdict=dossier["verdict"],
                skip_closure_check=True,
                _injected_data=injected,
            )
            assert res_ok["verified"] is True

            # (b) Missing progress_md / builder_suffix.json / non-builder_final_fit role under allow_builder_suffix=True MUST FAIL!
            _expect_raises(
                cert_mod.OperationalHoldError,
                cert_mod.verify_bundle,
                expected_receipt_sha256=rcpt_sha_ok,
                bundle_dir=bdir,
                allow_builder_suffix=True,
                progress_md=None,
                skip_closure_check=True,
                _injected_data=injected,
            )
            prog_vb = bdir / "PROGRESS.md"
            prog_vb.write_text("# empty\n", encoding="utf-8")
            _expect_raises(
                cert_mod.OperationalHoldError,
                cert_mod.verify_bundle,
                expected_receipt_sha256=rcpt_sha_ok,
                bundle_dir=bdir,
                allow_builder_suffix=True,
                progress_md=prog_vb,
                skip_closure_check=True,
                _injected_data=injected,
            )
            # Non-builder_final_fit role in ledger MUST be refused!
            bad_role_ldg = {
                "schema": cert_mod.FIT_LEDGER_SCHEMA,
                "preregistration_sha256": prereg_sha,
                "max_fit_units": 263,
                "attempts": ledger_obj["attempts"] + [
                    {"attempt_id": 2, "stage": "builder", "role": "rogue_role", "preregistration_sha256": prereg_sha, "started_utc": "2026-11-25T00:00:00Z"}
                ],
            }
            _expect_raises(
                cert_mod.OperationalHoldError,
                cert_mod.validate_fit_ledger_obj,
                bad_role_ldg,
                expected_prereg_sha=prereg_sha,
                allow_builder_attempt=True,
            )

            # (c) Digest-consistent false KILL-STACK (mutated verdict with recomputed dossier & receipt SHA-256) MUST FAIL!
            if dossier["verdict"] == "PASS":
                dos_fk = copy.deepcopy(dossier)
                dos_fk["verdict"] = "KILL-STACK"
                dos_fk["failed_predicates"] = ["fake_kill"]
                dos_fk_b = cert_mod.pretty_json_bytes(dos_fk)
                (bdir / cert_mod.CANONICAL_DOSSIER_NAME).write_bytes(dos_fk_b)
                rcpt_fk = _write_receipt(dos_fk_b, "KILL-STACK", ["fake_kill"])
                _expect_raises(
                    cert_mod.OperationalHoldError,
                    cert_mod.verify_bundle,
                    expected_receipt_sha256=rcpt_fk,
                    bundle_dir=bdir,
                    expected_verdict="KILL-STACK",
                    skip_closure_check=True,
                    _injected_data=injected,
                )

            # (d) D1 / B3 Negative Fixture: swap an early win & early loss in G1_cpcv.paths.trade_wins while preserving
            #     trade_ts, n, wins, scores.npz, trade_ts_sha256, role_indices_sha256; recompute dossier & receipt SHA-256!
            dos_swap = copy.deepcopy(dossier)
            swapped = False
            for p_ent in dos_swap["G1_cpcv"]["paths"]:
                tw = p_ent["trade_wins"]
                if 1 in tw and 0 in tw:
                    i1 = tw.index(1)
                    i0 = tw.index(0)
                    tw[i1], tw[i0] = tw[i0], tw[i1]
                    swapped = True
                    break
            assert swapped, "synthetic fixture must have at least one path with both a win and a loss"
            dos_swap_b = cert_mod.pretty_json_bytes(dos_swap)
            (bdir / cert_mod.CANONICAL_DOSSIER_NAME).write_bytes(dos_swap_b)
            rcpt_swap = _write_receipt(dos_swap_b, dossier["verdict"], dossier["failed_predicates"])
            try:
                cert_mod.verify_bundle(
                    expected_receipt_sha256=rcpt_swap,
                    bundle_dir=bdir,
                    expected_verdict=dossier["verdict"],
                    skip_closure_check=True,
                    _injected_data=injected,
                )
                raise AssertionError("D1 trade_wins swap was NOT rejected by verify_bundle!")
            except cert_mod.OperationalHoldError as exc:
                assert "trade_wins mismatch" in str(exc), f"expected refusal specifically at trade_wins comparison, got: {exc}"

            # (e) stack05_m30_up_v2 raw_top5 G4 mode: null roles with cal_admissible=False & full _test scores remain readable & verify_bundle PASSES!
            cal_v2 = copy.deepcopy(cal_by_role)
            scores_v2 = dict(scores_dict)
            rng_v2 = np.random.default_rng(2026)
            for rs in role_specs:
                if rs["kind"] == "null" and rs["support_ok"]:
                    r_n = rs["role"]
                    cal_v2[r_n]["cal_admissible"] = False
                    cal_v2[r_n]["failure_reason"] = "up_calibration_inadmissible"
                    cal_v2[r_n]["platt_coef"] = -0.1
                    # Keep conf_thr consistent with val_scores while ensuring >= 25 uncorrelated UP tail trades on compact synthetic test fold
                    v_n = scores_v2[f"{r_n}_val"]
                    thr_n = float(np.quantile(np.abs(v_n - 0.5), 1.0 - float(rs["cov"]), method="linear"))
                    cal_v2[r_n]["conf_thr"] = thr_n
                    t_n = rng_v2.uniform(0.50 + thr_n + 0.01, 0.70, size=len(rs["test_idx"]))
                    scores_v2[f"{r_n}_test"] = t_n.astype(np.float64)
            prereg_v2 = {"schema": "test", "version": 2, "arm_name": "stack05_m30_up_v2", "g4_selection_mode": "raw_top5_apples_to_apples"}
            prereg_v2_sha = cert_mod.sha256_bytes(cert_mod.canonical_json_bytes(prereg_v2))
            dos_v2 = cert_mod.evaluate_all_gates_from_scores(
                df_dev=df_syn,
                fcols=fcols_syn,
                tick_ts=tk_ts,
                tick_px=tk_px,
                ret_fwd_true=ret_t,
                valid_true=val_t,
                entry_true=ent_t,
                exit_true=ext_t,
                eligible_idx=elig_syn,
                role_specs=role_specs,
                scores_dict=scores_v2,
                cal_by_role=cal_v2,
                peer_tie_info=peer_tie_info,
                preregistration_payload=prereg_v2,
                preregistration_sha256=prereg_v2_sha,
                local_source_closure_sha256="b" * 64,
                final_fit_expected_identity=exp_id,
                arm_name="stack05_m30_up_v2",
                g4_mode="raw_top5",
            )
            assert dos_v2["arm_name"] == "stack05_m30_up_v2"
            assert dos_v2["G4_sign_null"]["g4_selection_mode"] == "raw_top5_apples_to_apples"
            assert dos_v2["G4_sign_null"]["real_raw_top5_paths_counted"] == 15
            assert dos_v2["G4_sign_null"]["readable_null_shifts"] == 8  # all 8 support-ok synthetic shifts readable despite cal_admissible=False!
            assert dos_v2["G4_sign_null"]["n_null_ge_real_raw"] == 0 and dos_v2["G4_sign_null"]["n_null_ge_real_platt"] == 0
            with tempfile.TemporaryDirectory() as td_v2:
                b2 = Path(td_v2)
                nm2 = cert_mod.artifact_names_for_arm("stack05_m30_up_v2")
                npz2 = cert_mod.write_deterministic_uncompressed_npz(b2 / nm2["scores"], [(k, scores_v2[k]) for k in ordered_keys])
                ldg2 = cert_mod.canonical_json_bytes({
                    "schema": cert_mod.FIT_LEDGER_SCHEMA,
                    "preregistration_sha256": prereg_v2_sha,
                    "max_fit_units": 263,
                    "attempts": [{"attempt_id": 1, "stage": "certifier", "role": "real_0_1", "preregistration_sha256": prereg_v2_sha, "started_utc": "2026-11-26T00:00:00Z"}],
                })
                (b2 / nm2["ledger"]).write_bytes(ldg2)
                dos2_b = cert_mod.pretty_json_bytes(dos_v2)
                (b2 / nm2["dossier"]).write_bytes(dos2_b)
                rcpt2_b = cert_mod.pretty_json_bytes({
                    "schema": cert_mod.RECEIPT_SCHEMA,
                    "book_id": cert_mod.BOOK_ID,
                    "arm_name": "stack05_m30_up_v2",
                    "dossier_sha256": cert_mod.sha256_bytes(dos2_b),
                    "scores_npz_sha256": cert_mod.sha256_bytes(npz2),
                    "scores_npz_bytes": len(npz2),
                    "certifier_attempt_count": 1,
                    "certifier_fit_ledger_prefix_sha256": cert_mod.sha256_bytes(ldg2),
                    "preregistration_sha256": prereg_v2_sha,
                    "local_source_closure_sha256": "b" * 64,
                    "verdict": dos_v2["verdict"],
                    "failed_predicates": dos_v2["failed_predicates"],
                    "final_fit_expected_content_id": exp_id["content_id"] if dos_v2["verdict"] == "PASS" else None,
                    "final_fit_expected_artifacts": exp_id["artifacts"] if dos_v2["verdict"] == "PASS" else None,
                })
                (b2 / nm2["receipt"]).write_bytes(rcpt2_b)
                res_v2 = cert_mod.verify_bundle(
                    expected_receipt_sha256=cert_mod.sha256_bytes(rcpt2_b),
                    bundle_dir=b2,
                    expected_verdict=dos_v2["verdict"],
                    skip_closure_check=True,
                    arm_name="stack05_m30_up_v2",
                    _injected_data=injected,
                )
                assert res_v2["verified"] is True

                # Cross-arm identity & protocol binding refusals (review MAJOR #2 & #3 + delta review edge cases)
                for bad_arm in ("stack05", "..", "../escape", "a.b"):
                    try:
                        cert_mod.artifact_names_for_arm(bad_arm)
                        raise AssertionError(f"expected invalid arm_name refusal for {bad_arm!r}")
                    except cert_mod.OperationalHoldError:
                        pass
                try:
                    cert_mod.validate_arm_g4_mode("stack05_m30_up_v1", "raw_top5")
                    raise AssertionError("expected refusal for v1 + raw_top5")
                except cert_mod.OperationalHoldError:
                    pass
                assert cert_mod.default_out_dir_for_arm("stack05_m30_up_v2").name == "stack05_m30_up_v2"
                assert cert_mod.default_archive_dir_for_arm("stack05_m30_up_v2").name == "stack05_m30_up_v2"
                # Verify --verify-bundle CLI dispatch when --bundle-dir is omitted (with & without --allow-builder-suffix)
                cli_calls: list[dict[str, Any]] = []
                orig_vb = cert_mod.verify_bundle
                try:
                    def _spy_vb(**kw: Any) -> dict[str, Any]:
                        cli_calls.append(kw)
                        return {"verified": True}
                    cert_mod.verify_bundle = _spy_vb  # type: ignore[assignment]
                    rc_chk = cert_mod.main(["--verify-bundle", "--expected-receipt-sha256", "a" * 64, "--arm-name", "stack05_m30_up_v2"])
                    rc_arc = cert_mod.main(["--verify-bundle", "--expected-receipt-sha256", "a" * 64, "--arm-name", "stack05_m30_up_v2", "--allow-builder-suffix"])
                    assert rc_chk == 0 and rc_arc == 0
                    assert cli_calls[0]["bundle_dir"] is None and cli_calls[0]["allow_builder_suffix"] is False
                    assert cli_calls[1]["bundle_dir"] == cert_mod.default_archive_dir_for_arm("stack05_m30_up_v2") and cli_calls[1]["allow_builder_suffix"] is True
                finally:
                    cert_mod.verify_bundle = orig_vb  # type: ignore[assignment]
                try:
                    cert_mod.publish_certifier_prefix_bundle(
                        src_dir=b2,
                        checkout_root=b2,
                        archive_dir=b2 / "stack05_m30_up_v1",
                        arm_name="stack05_m30_up_v2",
                    )
                    raise AssertionError("expected refusal on cross-arm archive target")
                except cert_mod.OperationalHoldError as exc:
                    assert "cross-arm" in str(exc)
                # Custom archive dir containing foreign v1 scores file must also be refused before writing!
                custom_arc = b2 / "custom_arc"
                custom_arc.mkdir()
                (custom_arc / cert_mod.CANONICAL_SCORES_NAME).write_bytes(b"v1-scores")
                try:
                    cert_mod.publish_certifier_prefix_bundle(
                        src_dir=b2,
                        checkout_root=b2,
                        archive_dir=custom_arc,
                        arm_name="stack05_m30_up_v2",
                    )
                    raise AssertionError("expected refusal on foreign scores file in custom archive")
                except cert_mod.OperationalHoldError as exc:
                    assert "unexpected file" in str(exc)
                # Builder must also reject a hash-consistent v2 PASS bundle carrying platt_ev instead of raw_top5!
                from build_certified_sota_books import _authenticate_stack05_pass_inputs
                b_bad_proto = b2 / "bad_v2_proto"
                b_bad_proto.mkdir()
                dos_bad = copy.deepcopy(dos_v2)
                dos_bad["verdict"] = "PASS"
                dos_bad["all_5_gates_passed"] = True
                dos_bad["drift_check_passed"] = True
                for g_k in ("G1_cpcv", "G2_placebo", "G3_entry_delay", "G4_sign_null", "G5_payout"):
                    dos_bad[g_k]["passed"] = True
                dos_bad["G4_sign_null"]["verdict"] = "DESCRIPTIVE_RANK_DIAGNOSTIC_PASS"
                dos_bad["preregistration_payload"] = {"schema": "test", "arm_name": "stack05_m30_up_v2"}  # missing raw_top5!
                dos_bad_b = cert_mod.pretty_json_bytes(dos_bad)
                rcpt_bad_b = cert_mod.pretty_json_bytes({
                    "schema": cert_mod.RECEIPT_SCHEMA,
                    "book_id": cert_mod.BOOK_ID,
                    "arm_name": "stack05_m30_up_v2",
                    "dossier_sha256": cert_mod.sha256_bytes(dos_bad_b),
                    "certifier_fit_ledger_prefix_sha256": cert_mod.sha256_bytes(ldg2),
                    "preregistration_sha256": prereg_v2_sha,
                    "certifier_attempt_count": 1,
                    "verdict": "PASS",
                })
                (b_bad_proto / nm2["dossier"]).write_bytes(dos_bad_b)
                (b_bad_proto / nm2["receipt"]).write_bytes(rcpt_bad_b)
                (b_bad_proto / nm2["ledger"]).write_bytes(ldg2)
                try:
                    _authenticate_stack05_pass_inputs(
                        expected_receipt_sha256=cert_mod.sha256_bytes(rcpt_bad_b),
                        repo_root=b2,
                        bundle_dir=b_bad_proto,
                        arm_name="stack05_m30_up_v2",
                    )
                    raise AssertionError("expected builder refusal for v2 PASS bundle with platt_ev")
                except SotaBookError as exc:
                    assert "requires g4_mode='raw_top5'" in str(exc)
                # Copy v2 bundle under v1 filenames to verify verify_bundle rejects arm_name mismatch
                b_cross = b2 / "cross_arm"
                b_cross.mkdir()
                nm1 = cert_mod.artifact_names_for_arm("stack05_m30_up_v1")
                for k_n in ("scores", "ledger", "dossier", "receipt"):
                    (b_cross / nm1[k_n]).write_bytes((b2 / nm2[k_n]).read_bytes())
                try:
                    cert_mod.verify_bundle(
                        expected_receipt_sha256=cert_mod.sha256_bytes(rcpt2_b),
                        bundle_dir=b_cross,
                        skip_closure_check=True,
                        arm_name="stack05_m30_up_v1",
                        _injected_data=injected,
                    )
                    raise AssertionError("expected arm_name mismatch refusal in verify_bundle")
                except cert_mod.OperationalHoldError as exc:
                    assert "arm_name mismatch" in str(exc)

            # (f) G4 raw_top5 PASS case, BLOCKER real-path Platt-refusal symmetry test, & independent comparator refusals!
            # Construct full 16-shift support-ok synthetic specs so all 16 shifts are readable (>=12).
            all_sup_specs = copy.deepcopy(role_specs)
            real0_spec = next(s for s in all_sup_specs if s["role"] == "real_0_1")
            for sp in all_sup_specs:
                if sp["kind"] == "null" and not sp["support_ok"]:
                    sp["support_ok"] = True
                    sp["failure_reason"] = None
                    sp["val_idx"] = real0_spec["val_idx"].copy()
                    sp["test_idx"] = real0_spec["test_idx"].copy()
                    sp["role_indices_sha256"] = real0_spec["role_indices_sha256"]

            ts_syn = df_syn["decision_ts"].to_numpy(dtype=np.int64)
            def _make_scores_for_wr(spec_obj: dict[str, Any], target_wr: float) -> tuple[np.ndarray, np.ndarray]:
                n_v = len(spec_obj["val_idx"])
                v_s = np.linspace(0.40, 0.70, n_v, dtype=np.float64)
                t_idx = spec_obj["test_idx"]
                r_t = spec_obj["ret_arr"][t_idx]
                pos_l = np.flatnonzero(r_t > 0.0)
                neg_l = np.flatnonzero(r_t <= 0.0)
                t_s = np.full(len(t_idx), 0.45, dtype=np.float64)
                # Place 36 well-spaced (>=1800s) candidate bars at score 0.90 matching target_wr
                used_ts: list[int] = []
                cand_w: list[int] = []
                n_tot = 36
                n_w = int(round(n_tot * target_wr))
                for idx_c in pos_l:
                    t_c = int(ts_syn[t_idx[idx_c]])
                    if all(abs(t_c - u) >= 1800 for u in used_ts):
                        used_ts.append(t_c)
                        cand_w.append(int(idx_c))
                        if len(cand_w) >= n_w:
                            break
                cand_l: list[int] = []
                for idx_c in neg_l:
                    t_c = int(ts_syn[t_idx[idx_c]])
                    if all(abs(t_c - u) >= 1800 for u in used_ts):
                        used_ts.append(t_c)
                        cand_l.append(int(idx_c))
                        if len(cand_l) >= (n_tot - len(cand_w)):
                            break
                for i_c in cand_w + cand_l:
                    t_s[i_c] = 0.90
                return v_s, t_s

            def _run_g4_matrix(real_wrs: list[float], real_cal_ok: list[bool], null_wrs_by_w: dict[int, float], *, platt_high_subset: bool = False) -> dict[str, Any]:
                sc_m = copy.deepcopy(scores_v2)
                cal_m = copy.deepcopy(cal_v2)
                real_only = [s for s in all_sup_specs if s["kind"] == "real"]
                for idx_rp, sp in enumerate(real_only):
                    rname = sp["role"]
                    v_s, t_s = _make_scores_for_wr(sp, real_wrs[idx_rp])
                    if platt_high_subset:
                        # Give winning bars score 0.95 and losing bars score 0.72 so Platt EV>0 filters out losing bars -> high Platt WR, low raw WR!
                        t_idx = sp["test_idx"]
                        r_t = sp["ret_arr"][t_idx]
                        high = t_s > 0.80
                        t_s = np.where(high & (r_t > 0.0), 0.95, np.where(high, 0.72, 0.45))
                    sc_m[f"{rname}_val"] = v_s
                    sc_m[f"{rname}_test"] = t_s
                    thr_v = float(np.percentile(np.abs(v_s - 0.5), 95.0, method="linear"))
                    if real_cal_ok[idx_rp]:
                        cal_m[rname] = {
                            "cal_admissible": True,
                            "failure_reason": None,
                            "n_val_oos": len(v_s),
                            "conf_thr": thr_v,
                            "platt_coef": 2.0 if platt_high_subset else 1.5,
                            "platt_intercept": -3.5 if platt_high_subset else 1.2,
                        }
                    else:
                        cal_m[rname] = {
                            "cal_admissible": False,
                            "failure_reason": "nonpositive_platt_slope",
                            "n_val_oos": len(v_s),
                            "conf_thr": thr_v,
                            "platt_coef": -0.2,
                            "platt_intercept": 0.1,
                        }
                for sp in all_sup_specs:
                    if sp["kind"] == "null":
                        rname = sp["role"]
                        w_sh = int(sp["week_shift"])
                        v_s, t_s = _make_scores_for_wr(sp, null_wrs_by_w[w_sh])
                        sc_m[f"{rname}_val"] = v_s
                        sc_m[f"{rname}_test"] = t_s
                        cal_m[rname] = {
                            "cal_admissible": False,
                            "failure_reason": "nonpositive_platt_slope",
                            "n_val_oos": len(v_s),
                            "conf_thr": float(np.percentile(np.abs(v_s - 0.5), 95.0, method="linear")),
                            "platt_coef": -0.1,
                            "platt_intercept": 0.0,
                        }
                return cert_mod.evaluate_all_gates_from_scores(
                    df_dev=df_syn,
                    fcols=fcols_syn,
                    tick_ts=tk_ts,
                    tick_px=tk_px,
                    ret_fwd_true=ret_t,
                    valid_true=val_t,
                    entry_true=ent_t,
                    exit_true=ext_t,
                    eligible_idx=elig_syn,
                    role_specs=all_sup_specs,
                    scores_dict=sc_m,
                    cal_by_role=cal_m,
                    peer_tie_info=peer_tie_info,
                    preregistration_payload=prereg_v2,
                    preregistration_sha256=prereg_v2_sha,
                    local_source_closure_sha256="b" * 64,
                    final_fit_expected_identity=exp_id,
                    arm_name="stack05_m30_up_v2",
                    g4_mode="raw_top5",
                )

            # (f1) Passing 16/16 readable raw_top5 G4 case
            dos_pass_g4 = _run_g4_matrix([0.70] * 15, [True] * 15, {w: 0.48 for w in cert_mod.NULL_SHIFTS_WEEKS})
            assert dos_pass_g4["G4_sign_null"]["passed"] is True
            assert dos_pass_g4["G4_sign_null"]["verdict"] == "DESCRIPTIVE_RANK_DIAGNOSTIC_PASS"
            assert dos_pass_g4["G4_sign_null"]["readable_null_shifts"] == 16
            assert dos_pass_g4["G4_sign_null"]["real_raw_top5_paths_counted"] == 15

            # (f2) BLOCKER regression: 13 Platt-admissible real paths @ 0.70 + 2 Platt-inadmissible raw real paths @ 0.35 vs 16 null shifts @ 0.50 -> MUST include the 2 raw real paths & FAIL G4!
            dos_sym_fail = _run_g4_matrix([0.70] * 13 + [0.35, 0.35], [True] * 13 + [False, False], {w: 0.50 for w in cert_mod.NULL_SHIFTS_WEEKS})
            assert dos_sym_fail["G1_cpcv"]["paths_counted"] == 13  # Platt eligibility for G1 unchanged
            assert dos_sym_fail["G4_sign_null"]["real_raw_top5_paths_counted"] == 15  # Raw comparator includes all 15!
            assert dos_sym_fail["G4_sign_null"]["n_null_ge_real_raw"] > 1
            assert dos_sym_fail["G4_sign_null"]["passed"] is False

            # (f3) Independent comparator refusal: n_null_ge_real_raw > 1 while n_null_ge_real_platt == 0 -> FAIL!
            dos_raw_only_fail = _run_g4_matrix([0.45] * 15, [True] * 15, {w: 0.52 for w in cert_mod.NULL_SHIFTS_WEEKS}, platt_high_subset=True)
            assert dos_raw_only_fail["G4_sign_null"]["n_null_ge_real_raw"] > 1
            assert dos_raw_only_fail["G4_sign_null"]["n_null_ge_real_platt"] == 0
            assert dos_raw_only_fail["G4_sign_null"]["passed"] is False

            # (f3b) Opposite independent comparator refusal: n_null_ge_real_platt > 1 while n_null_ge_real_raw == 0 -> FAIL!
            # Real raw top-5% has 70% WR, but Platt keeps only the losing top subset (score 0.95) -> Platt p10 < 0.50 < null 0.52 < raw 0.70!
            sc_rev = copy.deepcopy(scores_v2)
            cal_rev = copy.deepcopy(cal_v2)
            for sp in all_sup_specs:
                rname = sp["role"]
                if sp["kind"] == "real":
                    v_s, t_s = _make_scores_for_wr(sp, 0.70)
                    r_t = sp["ret_arr"][sp["test_idx"]]
                    high = t_s > 0.80
                    # Wins sit at 0.72 (above raw conf_thr ~0.185, rejected by Platt intercept -3.5), losses + a few wins sit at 0.95 (admitted by Platt -> ~0.30 Platt WR)
                    win_hi = np.flatnonzero(high & (r_t > 0.0))
                    loss_hi = np.flatnonzero(high & (r_t <= 0.0))
                    t_s2 = np.full(len(t_s), 0.45, dtype=np.float64)
                    t_s2[win_hi] = 0.72
                    t_s2[loss_hi] = 0.95
                    # Add enough wins at 0.95 only to stay < 0.40 Platt WR while keeping >=25 Platt trades (need >=25 losses or high subset)
                    # Easier: use target_wr=0.60 with 60 candidate bars if available, or place 26 losses at 0.95 and 34 wins at 0.72 -> raw 34/60=0.567 > 0.52, Platt 0/26=0.0 < 0.52!
                    pos_l = np.flatnonzero(r_t > 0.0)
                    neg_l = np.flatnonzero(r_t <= 0.0)
                    used_t: list[int] = []
                    w_i: list[int] = []
                    for ic in pos_l:
                        tc = int(ts_syn[sp["test_idx"][ic]])
                        if all(abs(tc - u) >= 1800 for u in used_t):
                            used_t.append(tc)
                            w_i.append(int(ic))
                            if len(w_i) >= 36:
                                break
                    l_i: list[int] = []
                    for ic in neg_l:
                        tc = int(ts_syn[sp["test_idx"][ic]])
                        if all(abs(tc - u) >= 1800 for u in used_t):
                            used_t.append(tc)
                            l_i.append(int(ic))
                            if len(l_i) >= 26:
                                break
                    t_s2 = np.full(len(t_s), 0.45, dtype=np.float64)
                    for ic in w_i:
                        t_s2[ic] = 0.72
                    for ic in l_i:
                        t_s2[ic] = 0.95
                    sc_rev[f"{rname}_val"] = v_s
                    sc_rev[f"{rname}_test"] = t_s2
                    cal_rev[rname] = {
                        "cal_admissible": True,
                        "failure_reason": None,
                        "n_val_oos": len(v_s),
                        "conf_thr": float(np.percentile(np.abs(v_s - 0.5), 95.0, method="linear")),
                        "platt_coef": 2.0,
                        "platt_intercept": -3.5,
                    }
                elif sp["kind"] == "null":
                    v_s, t_s = _make_scores_for_wr(sp, 0.50)
                    sc_rev[f"{rname}_val"] = v_s
                    sc_rev[f"{rname}_test"] = t_s
                    cal_rev[rname] = {
                        "cal_admissible": False,
                        "failure_reason": "nonpositive_platt_slope",
                        "n_val_oos": len(v_s),
                        "conf_thr": float(np.percentile(np.abs(v_s - 0.5), 95.0, method="linear")),
                        "platt_coef": -0.1,
                        "platt_intercept": 0.0,
                    }
            dos_platt_only_fail = cert_mod.evaluate_all_gates_from_scores(
                df_dev=df_syn,
                fcols=fcols_syn,
                tick_ts=tk_ts,
                tick_px=tk_px,
                ret_fwd_true=ret_t,
                valid_true=val_t,
                entry_true=ent_t,
                exit_true=ext_t,
                eligible_idx=elig_syn,
                role_specs=all_sup_specs,
                scores_dict=sc_rev,
                cal_by_role=cal_rev,
                peer_tie_info=peer_tie_info,
                preregistration_payload=prereg_v2,
                preregistration_sha256=prereg_v2_sha,
                local_source_closure_sha256="b" * 64,
                final_fit_expected_identity=exp_id,
                arm_name="stack05_m30_up_v2",
                g4_mode="raw_top5",
            )
            assert dos_platt_only_fail["G4_sign_null"]["n_null_ge_real_raw"] == 0
            assert dos_platt_only_fail["G4_sign_null"]["n_null_ge_real_platt"] > 1
            assert dos_platt_only_fail["G4_sign_null"]["passed"] is False

            # (f4) Replay O_NOFOLLOW & dossier_path allowlist refusal (review MAJOR #4)
            import os
            import replay_sota_portfolio as rsp_mod
            with tempfile.TemporaryDirectory() as td_rp:
                r_root = Path(td_rp)
                (r_root / "books" / "USDJPY.sota_stack05_m30_up.v1").mkdir(parents=True)
                (r_root / "books" / "USDJPY.sota_stack05_m30_up.v1" / "USDJPY.sota_stack05_m30_up.v1.manifest.json").write_text(
                    json.dumps({"evidence_binding": {"dossier_sha256": "a" * 64, "dossier_path": "/etc/passwd"}}), encoding="utf-8"
                )
                try:
                    rsp_mod._load_and_validate_dossiers(r_root)
                    raise AssertionError("expected refusal on unapproved manifest dossier_path")
                except RuntimeError as exc:
                    assert "unapproved stack05 manifest dossier_path" in str(exc)
                (r_root / "results" / "json").mkdir(parents=True)
                sym_target = r_root / "outside.json"
                sym_target.write_text("{}", encoding="utf-8")
                os.symlink(sym_target, r_root / "results" / "json" / "deriv_5gate_USDJPY_sota_stack05_m30_up_v2_result.json")
                try:
                    rsp_mod._read_repo_file_nofollow(r_root, "results/json/deriv_5gate_USDJPY_sota_stack05_m30_up_v2_result.json")
                    raise AssertionError("expected O_NOFOLLOW refusal on symlink")
                except RuntimeError as exc:
                    assert "failed to safely read" in str(exc)
    finally:
        cert_mod.split_train_val = orig_split  # type: ignore[assignment]


def test_phase1_tick_warmup_and_standalone_consumer() -> None:
    from deriv_sota_tick_stream import (
        LiveTickBuffer,
        build_pair_decision_snapshot,
        read_tick_store_watermark,
    )
    from deriv_sota_executor import SotaDerivAsyncClient
    import certify_sota_stack05 as cert_mod

    # Load pinned DEV USDJPY parquet & real ticks for all 7 majors over a slice covering all 4 spec DEV epochs:
    # 1756123200, 1755698400, 1766757600, 1767362400
    target_epochs = [1755698400, 1756123200, 1766757600, 1767362400]
    dev_dir = Path("/mnt/data/deriv-sota-lab/cache/dataset_dev_v0.1")
    ticks_root = Path("/mnt/data/deriv/ticks")
    if not (dev_dir / "manifest.json").is_file():
        return  # Skip DEV archive check only if running in an environment without /mnt/data
    man = cert_mod.load_pinned_dev_manifest(dev_dir)
    df_usdjpy = cert_mod.load_pinned_dev_parquet("USDJPY", dev_dir)
    ts_col = df_usdjpy["decision_ts"].to_numpy(np.int64)
    repo = Path(__file__).resolve().parents[1]
    demo_books = load_enabled_sota_books(repo_root=repo, account_mode="demo")
    check_books = [
        b
        for b in demo_books
        if b.book_id in {"USDJPY.sota_ens5_m30_up.v1", "USDJPY.sota_ens5_m15_up.v1", "USDJPY.sota_stack05_m30_up.v1"}
    ]
    assert len(check_books) >= 2
    fcols = check_books[0].feature_cols

    # Build a helper that reads only the exact DEV daily tick files needed around each epoch (4-day window <= epoch)
    # via the O_NOFOLLOW loader so this test runs in ~3 seconds while exercising REAL pinned DEV ticks!
    def _load_window_ticks(epoch_s: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        lo_s = epoch_s - 5 * 86400
        d_lo = datetime.fromtimestamp(lo_s, tz=timezone.utc).strftime("%Y-%m-%d")
        d_hi = datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%d")
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p in MAJORS:
            ts_parts, px_parts = [], []
            for ent in man["inputs"][p]:
                day_str = ent["file"][len(p) + 1 : len(p) + 11]
                if d_lo <= day_str <= d_hi:
                    raw = cert_mod.read_verified_file_nofollow(
                        ticks_root, [p, ent["file"]], expected_bytes=int(ent["bytes"]), expected_sha256=str(ent["sha256"])
                    )
                    import io
                    tdf = pd.read_parquet(io.BytesIO(raw), columns=["datetime_utc", "price"])
                    t_ns = tdf["datetime_utc"].astype("int64").to_numpy()
                    t_s = (t_ns // 1_000_000_000).astype(np.int64)
                    px = tdf["price"].to_numpy(np.float64)
                    m = (t_s >= lo_s) & (t_s < epoch_s)
                    if m.any():
                        ts_parts.append(t_s[m])
                        px_parts.append(px[m])
            if ts_parts:
                t_cat = np.concatenate(ts_parts)
                p_cat = np.concatenate(px_parts)
                ord_i = np.argsort(t_cat, kind="mergesort")
                out[p] = (t_cat[ord_i], p_cat[ord_i])
            else:
                out[p] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
        return out

    # Serve 1,000s ticks_history pages through REAL SotaDerivAsyncClient.request_public_read over a fake WS!
    class _HistWS:
        def __init__(self, sym_to_ticks: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
            self.sym_to_ticks = sym_to_ticks
            self.inbox: asyncio.Queue[str] = asyncio.Queue()
            self.sent: list[dict[str, Any]] = []

        async def send(self, text: str) -> None:
            req = json.loads(text)
            self.sent.append(req)
            rid = req["req_id"]
            if "ticks_history" in req:
                sym = req["ticks_history"]
                s_ep = int(req["start"])
                e_ep = int(req["end"])
                ts_a, px_a = self.sym_to_ticks[sym]
                m = (ts_a >= s_ep) & (ts_a <= e_ep)
                resp = {"req_id": rid, "history": {"times": ts_a[m].tolist(), "prices": px_a[m].tolist()}}
                await self.inbox.put(json.dumps(resp))
            else:
                await self.inbox.put(json.dumps({"req_id": rid, "echo_req": req}))

        async def recv(self) -> str:
            return await self.inbox.get()

        async def close(self) -> None:
            return None

    async def _run_warmup_proofs() -> None:
        sym_map_inv = {SOTA_DERIV_SYMBOLS[p]: p for p in MAJORS}
        for ep in target_epochs:
            win_ticks = _load_window_ticks(ep)
            sym_ticks = {SOTA_DERIV_SYMBOLS[p]: win_ticks[p] for p in MAJORS}
            fws = _HistWS(sym_ticks)
            with tempfile.TemporaryDirectory() as td_w:
                buf = LiveTickBuffer(pairs=["USDJPY"], store_dir=Path(td_w) / "store", ring_seconds=345600)
                async with SotaDerivAsyncClient(
                    "wss://api.derivws.com/trading/v1/options/ws/public",
                    allow_buy=False,
                    ws_opener=lambda _u: fws,
                ) as scli:
                    # Warmup via SotaDerivAsyncClient.request_public_read (1,000s chunks, 36h/1600 active bars/5d!)
                    await buf.warmup_from_public_ws(
                        scli,
                        lookback_hours=36,
                        min_bars=1600,
                        request_spacing_s=0.0,
                        history_request_fn=scli.request_public_read,
                        now_epoch=ep,
                    )

                assert any("ticks_history" in m for m in fws.sent)
                snap = buf.snapshot_ticks()
                frow = build_pair_decision_snapshot("USDJPY", snap, ep, fcols, min_active_bars=1600)
                # Compare against reference DEV parquet row at exact epoch ep!
                idx_pos = int(np.searchsorted(ts_col, ep))
                assert idx_pos < len(ts_col) and int(ts_col[idx_pos]) == ep
                ref_row = df_usdjpy.iloc[idx_pos][fcols].astype(np.float64)
                got_row = frow.row[fcols].astype(np.float64)
                assert np.array_equal(np.isnan(got_row.to_numpy()), np.isnan(ref_row.to_numpy())), f"NaN mask drift at {ep}"
                fin_m = np.isfinite(ref_row.to_numpy())
                max_diff = float(np.max(np.abs(got_row.to_numpy()[fin_m] - ref_row.to_numpy()[fin_m])))
                assert max_diff <= 1e-5, f"feature drift {max_diff} > 1e-5 at epoch {ep}"
                # Exact score_row() direction & gate agreement across incumbents (+ candidate when frozen)!
                for b in check_books:
                    sc_ref = b.score_row(ref_row, ep)
                    sc_got = b.score_row(got_row, ep)
                    assert sc_got.direction == sc_ref.direction and sc_got.gate_passed == sc_ref.gate_passed, (
                        f"score_row mismatch on {b.book_id} at {ep}: {sc_got} vs {sc_ref}"
                    )

                # Restart persistence & standalone watermark consumer check (on first epoch)!
                if ep == target_epochs[0]:
                    buf.persist_snapshot(minute_boundary_epoch=ep)
                    wm = read_tick_store_watermark(Path(td_w) / "store")
                    assert int(wm["minute_boundary_epoch"]) == ep
                    buf_reloaded = LiveTickBuffer(pairs=["USDJPY"], store_dir=Path(td_w) / "store")
                    buf_reloaded.load_persisted()
                    frow2 = build_pair_decision_snapshot("USDJPY", buf_reloaded.snapshot_ticks(), ep, fcols, min_active_bars=1600)
                    assert np.allclose(frow2.row[fcols].fillna(-999.0), got_row.fillna(-999.0), atol=1e-12)

                    # Missing-peer scenario -> fails closed with SotaFeatureError!
                    snap_no_peer = dict(snap)
                    snap_no_peer["EURUSD"] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
                    _expect_raises(SotaFeatureError, build_pair_decision_snapshot, "USDJPY", snap_no_peer, ep, fcols, min_active_bars=1600)

                    # Insufficient active bars (< 1600) -> fails closed SotaFeatureError!
                    short_snap = {p: (t[-50:], px[-50:]) for p, (t, px) in snap.items()}
                    _expect_raises(SotaFeatureError, build_pair_decision_snapshot, "USDJPY", short_snap, ep, fcols, min_active_bars=1600)

        # Standalone run_stream_daemon compatibility: plain public client.request callable (NOT SotaDerivAsyncClient)!
        ep0 = target_epochs[0]
        win0 = _load_window_ticks(ep0)
        sym0 = {SOTA_DERIV_SYMBOLS[p]: win0[p] for p in MAJORS}
        pub_calls = 0

        class _StandalonePubClient:
            async def request(self, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
                nonlocal pub_calls
                pub_calls += 1
                sym = payload["ticks_history"]
                ts_a, px_a = sym0[sym]
                m = (ts_a >= int(payload["start"])) & (ts_a <= int(payload["end"]))
                return {"history": {"times": ts_a[m].tolist(), "prices": px_a[m].tolist()}}

        with tempfile.TemporaryDirectory() as td_st:
            st_dir = Path(td_st) / "ext_store"
            buf_ext = LiveTickBuffer(pairs=["USDJPY"], store_dir=st_dir)
            # Omitting history_request_fn defaults to standalone client.request!
            await buf_ext.warmup_from_public_ws(
                _StandalonePubClient(),
                lookback_hours=36,
                min_bars=1600,
                request_spacing_s=0.0,
                now_epoch=ep0,
            )
            assert pub_calls > 0
            buf_ext.persist_snapshot(minute_boundary_epoch=ep0)
            wm_ext = read_tick_store_watermark(st_dir)
            assert int(wm_ext["minute_boundary_epoch"]) == ep0
            # External executor consumes persisted store + watermark!
            ext_reader = LiveTickBuffer(pairs=["USDJPY"], store_dir=st_dir)
            ext_reader.load_persisted()
            frow_ext = build_pair_decision_snapshot("USDJPY", ext_reader.snapshot_ticks(), ep0, fcols, min_active_bars=1600)
            assert frow_ext.decision_epoch == ep0

    asyncio.run(_run_warmup_proofs())


def test_phase1_sota_client_and_buy_intent_recovery() -> None:
    from deriv_client import DerivEnv
    from deriv_sota_executor import (
        SotaDerivAsyncClient,
        _WireDecimal,
        check_exact_rational_quote_floor,
        connect_sota_queue_v3,
        create_v3_queue_schema_atomic,
        is_safety_latch_set,
        strict_json_loads_wire,
    )

    # 1. Exact wire JSON decoding: _WireDecimal raw token, duplicate-key & non-finite rejection, exact rational floor!
    from deriv_client import DerivAPIError
    parsed_w = strict_json_loads_wire('{"ask_price": 1.0, "payout": 1.7799999999}')
    assert isinstance(parsed_w["payout"], _WireDecimal) and str(parsed_w["payout"]) == "1.7799999999"
    _expect_raises(DerivAPIError, strict_json_loads_wire, '{"a": 1, "a": 2}')
    _expect_raises(DerivAPIError, strict_json_loads_wire, '{"a": NaN}')
    _expect_raises(DerivAPIError, strict_json_loads_wire, '{"a": Infinity}')
    _, _, _, err_1779 = check_exact_rational_quote_floor(parsed_w, min_payout_ratio=1.78)
    assert err_1779 == "payout_below_exact_rational_floor"
    _, _, _, err_1780 = check_exact_rational_quote_floor(strict_json_loads_wire('{"ask_price": 1.0, "payout": 1.78}'), min_payout_ratio=1.78)
    assert err_1780 is None

    # 2. Fake WS testing ALL 5 capability classes, both options_otp bootstrap balance AND v3_authorize,
    #    generation invalidation, allow_buy=False blocking buy & sell (0 bytes!), durable buy_intent & recovery!
    class _FakeWS:
        def __init__(self, handler: Any) -> None:
            self.handler = handler
            self.inbox: asyncio.Queue[str] = asyncio.Queue()
            self.raw_sent: list[str] = []

        async def send(self, text: str) -> None:
            self.raw_sent.append(text)
            req = json.loads(text)
            resp = self.handler(req)
            if isinstance(resp, BaseException):
                raise resp
            if isinstance(resp, str):
                await self.inbox.put(resp.replace("__REQ_ID__", str(req["req_id"])))
            elif resp is not None:
                resp["req_id"] = req["req_id"]
                await self.inbox.put(json.dumps(resp))

        async def recv(self) -> str:
            return await self.inbox.get()

        async def close(self) -> None:
            return None

    async def _run_client_tests() -> None:
        # (a) options_otp bootstrap balance + venue time + allow_buy=False blocking BOTH buy & sell (0 bytes!)
        def _otp_handler(req: dict[str, Any]) -> dict[str, Any]:
            if "balance" in req:
                return {"balance": {"loginid": "VRTC123456", "currency": "USD", "balance": 1000.0}}
            if "time" in req:
                return {"time": 1784124000}
            if "portfolio" in req:
                return {"portfolio": {"contracts": []}}
            if "proposal" in req:
                return {"proposal": {"id": "p-otp-1", "ask_price": 1.0, "payout": 1.82, "currency": "USD"}}
            return {"echo_req": req}

        fws_otp = _FakeWS(_otp_handler)
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: fws_otp,
        ) as cli:
            # Generic request() MUST refuse!
            try:
                await cli.request({"balance": 1})
                raise AssertionError("generic request() must be refused")
            except ExecutorError:
                pass
            # Unverified account_read/proposal MUST refuse with 0 bytes!
            sent_before = len(fws_otp.raw_sent)
            try:
                await cli.request_account_read({"portfolio": 1})
                raise AssertionError("unverified account_read must fail")
            except ExecutorError:
                pass
            assert len(fws_otp.raw_sent) == sent_before

            # Establish options_otp identity (bootstrap balance + time)
            v_ep = await cli.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp")
            assert v_ep == 1784124000 and cli.is_identity_verified()
            # Second bootstrap balance on same generation MUST refuse!
            try:
                await cli.request_identity({"balance": 1})
                raise AssertionError("second bootstrap balance on same generation must fail")
            except ExecutorError:
                pass
            # Verified account_read & proposal succeed!
            await cli.request_account_read({"portfolio": 1})
            await cli.request_proposal({"proposal": 1, "amount": 1.0})
            # allow_buy=False MUST refuse BOTH buy AND sell with ZERO bytes sent!
            n_before_mut = len(fws_otp.raw_sent)
            for mut_payload in ({"buy": "p-otp-1", "price": 1.0}, {"sell": 12345, "price": 0}):
                try:
                    await cli.request_trade_mutation(mut_payload)
                    raise AssertionError(f"allow_buy=False failed to block {mut_payload}")
                except ExecutorError:
                    pass
            assert len(fws_otp.raw_sent) == n_before_mut, "allow_buy=False sent bytes on buy/sell!"
            # Stale generation refused with 0 bytes!
            try:
                await cli.request_proposal({"proposal": 1}, expected_generation=cli.generation + 99)
                raise AssertionError("stale generation must fail")
            except ExecutorError:
                pass
            assert len(fws_otp.raw_sent) == n_before_mut

        # (b) Reject conflicting/missing OTP bootstrap loginid, conflicting is_virtual=0, AND failed time clearing verification!
        fws_bad_otp = _FakeWS(lambda req: {"balance": {"loginid": "VRTC999999", "currency": "USD"}} if "balance" in req else {"time": 1784124000})
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: fws_bad_otp,
        ) as cli_bad:
            try:
                await cli_bad.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp")
                raise AssertionError("mismatched OTP loginid must fail")
            except ExecutorError:
                pass
            assert not cli_bad.is_identity_verified()

        fws_bad_virt = _FakeWS(lambda req: {"balance": {"loginid": "VRTC123456", "currency": "USD", "is_virtual": 0}} if "balance" in req else {"time": 1784124000})
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: fws_bad_virt,
        ) as cli_bv:
            try:
                await cli_bv.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp")
                raise AssertionError("OTP conflicting is_virtual=0 on demo must fail")
            except ExecutorError:
                pass
            assert not cli_bv.is_identity_verified()

        fws_bad_time = _FakeWS(lambda req: {"balance": {"loginid": "VRTC123456", "currency": "USD", "is_virtual": 1}} if "balance" in req else {"time": "not-an-int"})
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: fws_bad_time,
        ) as cli_bt:
            try:
                await cli_bt.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp")
                raise AssertionError("invalid venue time during bootstrap must fail")
            except ExecutorError:
                pass
            assert not cli_bt.is_identity_verified(), "failed venue time MUST clear identity verification!"

        # (c) v3_authorize + SotaTradeExecutor on v3 queue:
        #     - 1.7799999999 payout & 1.0000000000000001 ask rejected with 0 buy bytes
        #     - pre-handoff refusal & stop latch set AT handoff-lock acquisition -> 0 buy bytes
        #     - post-handoff failure -> buy_unknown + blocks new buys + fails closed if POC unavailable + recovers via portfolio + authoritative POC!
        #     - live same-generation venue clock refresh clears cooldown without reconnect!
        #     - two 30m books open at same bar close without false same_pair_horizon_cooldown!
        #     - unwritable 0500 log_dir still allows SotaTradeExecutor construction & reconciliation!
        #     - differing venue buy_price trips phase1_safety_latch atomically!
        with tempfile.TemporaryDirectory() as td_ex:
            import os
            import sqlite3
            from deriv_sota_executor import commit_safety_latch
            root = Path(td_ex)
            db_p = root / "sota_trade_queue_demo.sqlite"
            raw_c = sqlite3.connect(str(db_p), isolation_level=None)
            raw_c.execute("PRAGMA foreign_keys=ON")
            raw_c.execute("PRAGMA journal_mode=WAL")
            create_v3_queue_schema_atomic(raw_c, account_id="VRTC123456", account_mode="demo")
            raw_c.close()
            conn = connect_sota_queue_v3(db_p, expected_account_id="VRTC123456", expected_account_mode="demo")
            t0 = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)
            ep0 = int(t0.timestamp())

            mode_state: dict[str, Any] = {
                "ask_token": "1.0",
                "payout_token": "1.7799999999",
                "venue_time": ep0 + 2,
                "fail_buy": False,
                "fail_poc": False,
                "omit_poc_money": False,
                "buy_price": 1.0,
                "poc_buy_price": 1.0,
                "contract_seq": 7000,
                "portfolio": [],
            }

            def _v3_handler(req: dict[str, Any]) -> Any:
                if "authorize" in req:
                    return {"authorize": {"loginid": "VRTC123456", "currency": "USD", "is_virtual": 1}}
                if "time" in req:
                    return {"time": mode_state["venue_time"]}
                if "proposal" in req:
                    return (
                        f'{{"req_id": __REQ_ID__, "proposal": {{"id": "prop-{req["req_id"]}", '
                        f'"ask_price": {mode_state["ask_token"]}, "payout": {mode_state["payout_token"]}, "currency": "USD"}}}}'
                    )
                if "buy" in req:
                    if mode_state["fail_buy"]:
                        raise RuntimeError("simulated post-handoff transport loss")
                    mode_state["contract_seq"] += 1
                    cid_n = mode_state["contract_seq"]
                    return {
                        "buy": {
                            "contract_id": cid_n,
                            "buy_price": mode_state["buy_price"],
                            "payout": float(mode_state["payout_token"]),
                            "start_time": mode_state["venue_time"],
                            "expiry_time": mode_state["venue_time"] + 1800,
                        }
                    }
                if "portfolio" in req:
                    return {"portfolio": {"contracts": list(mode_state["portfolio"])}}
                if "statement" in req:
                    return {"statement": {"transactions": []}}
                if "proposal_open_contract" in req:
                    if mode_state["fail_poc"]:
                        raise RuntimeError("simulated POC read failure")
                    poc_obj: dict[str, Any] = {
                        "contract_id": req["contract_id"],
                        "is_sold": 1,
                        "status": "won",
                        "buy_price": mode_state["poc_buy_price"],
                        "payout": 1.82,
                        "date_start": ep0 + 2,
                        "date_expiry": ep0 + 1802,
                        "underlying_symbol": "frxUSDJPY",
                        "contract_type": "CALL",
                    }
                    if not mode_state["omit_poc_money"]:
                        poc_obj["sell_price"] = 1.82
                        poc_obj["profit"] = 0.82
                    return {"proposal_open_contract": poc_obj}
                return {"echo_req": req}

            fws_v3 = _FakeWS(_v3_handler)
            env_t = DerivEnv(app_id="1089", pat="tok", account_id="VRTC123456")
            ex = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=1.0,
                db_path=db_p,
                log_dir=root / "logs",
                risk_cfg=RiskBreakerConfig(max_stake_usd=5.0, max_daily_loss_usd=25.0, max_drawdown_usd=50.0, max_open_contracts=3, max_usd_factor_open=3, max_jpy_factor_open=3),
                ev_margin=0.005,
                env=env_t,
            )
            ex.transport_kind = "v3_authorize"
            handoff_lp = root / "sota_handoff.lock"
            async with SotaDerivAsyncClient(
                "wss://ws.derivws.com/websockets/v3?app_id=1089",
                allow_buy=True,
                expected_account_id="VRTC123456",
                handoff_lock_path=handoff_lp,
                ws_opener=lambda _u: fws_v3,
            ) as cli_v3:
                ex.client = cli_v3
                # 1.7799999999 MUST be rejected with 0 buy bytes!
                sig1 = {
                    "book_id": "USDJPY.sota_ens5_m30_up.v1",
                    "pair": "USDJPY",
                    "horizon_minutes": 30,
                    "side": "UP",
                    "lane": "wall",
                    "offset_id": 0,
                    "signal_close_utc": t0.isoformat(),
                    "effective_floor": 0.57,
                    "calibrated_win_prob": 0.59,
                    "min_payout_ratio": 1.78,
                    "book_content_id": "c8d0b13768a4c649",
                }
                _, sid1 = enqueue_sota_signal(conn, sig1)
                r1 = await ex.process_one_signal(conn, sid1, sig1, now_utc=t0 + timedelta(seconds=2))
                assert r1["reason"] == "payout_below_exact_rational_floor"
                assert not any('"buy"' in s for s in fws_v3.raw_sent)

                # Raw ask 1.0000000000000001 MUST be rejected with 0 buy bytes (BLOCKER #2)!
                mode_state["ask_token"] = "1.0000000000000001"
                mode_state["payout_token"] = "1.82"
                sig_ask = {**sig1, "offset_id": 99}
                _, sid_ask = enqueue_sota_signal(conn, sig_ask)
                r_ask = await ex.process_one_signal(conn, sid_ask, sig_ask, now_utc=t0 + timedelta(seconds=2))
                assert r_ask["reason"] == "ask_price_not_exact_whole_cents", f"unexpected ask rejection: {r_ask}"
                assert not any('"buy"' in s for s in fws_v3.raw_sent)
                mode_state["ask_token"] = "1.0"

                # Pre-handoff refusal when allow_buy=False -> buy_refused_pre_send & 0 buy bytes!
                cli_v3.allow_buy = False
                sig2 = {**sig1, "offset_id": 1}
                _, sid2 = enqueue_sota_signal(conn, sig2)
                r2 = await ex.process_one_signal(conn, sid2, sig2, now_utc=t0 + timedelta(seconds=2))
                assert r2["status"] == "buy_refused_pre_send"
                assert not any('"buy"' in s for s in fws_v3.raw_sent)

                # Stop latch committed AT handoff lock acquisition MUST abort inside sota_handoff lock with 0 buy bytes (BLOCKER #2)!
                cli_v3.allow_buy = True
                import deriv_sota_executor as ex_mod
                orig_flock = ex_mod.acquire_sota_flock
                from contextlib import contextmanager

                @contextmanager
                def _trip_latch_at_handoff(path_l: Path, *a: Any, **kw: Any):
                    with orig_flock(path_l, *a, **kw):
                        if path_l == handoff_lp:
                            handoff_hits[0] += 1
                            # Trip latch on the 2nd handoff lock acquisition (the BUY frame, AFTER proposal succeeded!)
                            if handoff_hits[0] == 2 and is_safety_latch_set(conn) is None:
                                commit_safety_latch(conn, "mid_handoff_stop_latch")
                        yield

                handoff_hits = [0]
                ex_mod.acquire_sota_flock = _trip_latch_at_handoff  # type: ignore[assignment]
                try:
                    sig_lat = {**sig1, "offset_id": 98}
                    _, sid_lat = enqueue_sota_signal(conn, sig_lat)
                    r_lat = await ex.process_one_signal(conn, sid_lat, sig_lat, now_utc=t0 + timedelta(seconds=2))
                    db_lat_reason = str(conn.execute("SELECT reason FROM sota_signals WHERE signal_id=?", (sid_lat,)).fetchone()[0])
                    assert handoff_hits[0] == 2, f"expected proposal+buy handoff hits, got {handoff_hits[0]}"
                    assert r_lat["status"] == "buy_refused_pre_send" and r_lat["reason"] == "pre_send_refused", f"unexpected: {r_lat}"
                    assert "latch_or_kill_detected_under_handoff_lock" in db_lat_reason, f"unexpected db reason: {db_lat_reason}"
                    assert not any('"buy"' in s for s in fws_v3.raw_sent), "buy frame crossed handoff after latch committed!"
                finally:
                    ex_mod.acquire_sota_flock = orig_flock  # type: ignore[assignment]
                    conn.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")

                # Post-handoff failure -> buy_unknown, blocks new buy until authoritative POC confirms!
                mode_state["fail_buy"] = True
                sig3 = {**sig1, "offset_id": 2}
                _, sid3 = enqueue_sota_signal(conn, sig3)
                r3 = await ex.process_one_signal(conn, sid3, sig3, now_utc=t0 + timedelta(seconds=2))
                assert r3["status"] == "buy_unknown"
                # Next signal blocked by unresolved_buy_uncertainty_halt
                sig_blk = {**sig1, "book_id": "USDJPY.sota_stack05_m30_up.v1", "offset_id": 2}
                _, sid_blk = enqueue_sota_signal(conn, sig_blk)
                r_blk = await ex.process_one_signal(conn, sid_blk, sig_blk, now_utc=t0 + timedelta(seconds=2))
                assert r_blk["reason"] == "unresolved_buy_uncertainty_halt"
                # BLOCKER #3: Ambiguous duplicate candidates MUST refuse & set safety latch (leaving buy_unknown)!
                mode_state["portfolio"] = [
                    {"contract_id": 7999, "buy_price": 1.0, "payout": 1.82, "date_start": ep0 + 2, "expiry_time": ep0 + 1802, "passthrough": {"sota_signal_id": sid3}},
                    {"contract_id": 7998, "buy_price": 1.0, "payout": 1.82, "date_start": ep0 + 2, "expiry_time": ep0 + 1802, "passthrough": {"sota_signal_id": sid3}},
                ]
                await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31))
                assert conn.execute("SELECT status FROM sota_signals WHERE signal_id=?", (sid3,)).fetchone()[0] == "buy_unknown"
                assert is_safety_latch_set(conn) is not None
                conn.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")

                # BLOCKER #3: If POC fails during recovery, signal MUST remain buy_unknown (never clear uncertainty on inferred cost)!
                mode_state["portfolio"] = [{"contract_id": 7999, "buy_price": 1.0, "payout": 1.82, "date_start": ep0 + 2, "expiry_time": ep0 + 1802, "passthrough": {"sota_signal_id": sid3}}]
                mode_state["fail_poc"] = True
                await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31))
                assert conn.execute("SELECT status FROM sota_signals WHERE signal_id=?", (sid3,)).fetchone()[0] == "buy_unknown"
                # Now allow POC, but omit sell_price/profit AND buy_price first -> adopts as cost_unknown=1 + latched, stays open!
                mode_state["fail_poc"] = False
                mode_state["omit_poc_money"] = True
                mode_state["poc_buy_price"] = None
                await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31))
                c7999_u = conn.execute("SELECT status, cost_unknown, buy_price_cents FROM sota_contracts WHERE contract_id='7999'").fetchone()
                assert c7999_u["status"] == "open" and int(c7999_u["cost_unknown"]) == 1 and c7999_u["buy_price_cents"] is None
                assert is_safety_latch_set(conn) is not None
                conn.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")
                # Now supply authoritative POC buy_price + sell_price + profit -> settles cleanly & resolves cost_unknown=0!
                mode_state["poc_buy_price"] = 1.0
                mode_state["omit_poc_money"] = False
                await ex.reconcile_open_contracts(conn, now_utc=t0 + timedelta(minutes=31, seconds=5))
                c7999 = conn.execute("SELECT status, cost_unknown, buy_price_cents, venue_underlying_symbol, venue_contract_type, profit_cents FROM sota_contracts WHERE contract_id='7999'").fetchone()
                assert c7999["status"] == "won" and int(c7999["cost_unknown"]) == 0 and int(c7999["buy_price_cents"]) == 100 and c7999["venue_underlying_symbol"] == "frxUSDJPY" and c7999["venue_contract_type"] == "CALL" and int(c7999["profit_cents"]) == 82

                # Two distinct 30m books (ens5_m30 & stack05_m30) BOTH open at same bar close t1 using FRESH same-generation venue clock (MAJOR #1)!
                mode_state["fail_buy"] = False
                mode_state["portfolio"] = []
                t1 = t0 + timedelta(hours=1)
                # Do NOT touch ex.last_venue_time_epoch manually; advance server venue_time to prove live clock refresh clears cooldown!
                mode_state["venue_time"] = int(t1.timestamp()) + 2
                sig_a = {**sig1, "signal_close_utc": t1.isoformat(), "offset_id": 0}
                sig_b = {**sig1, "book_id": "USDJPY.sota_stack05_m30_up.v1", "signal_close_utc": t1.isoformat(), "offset_id": 0}
                ok_a, sid_a = enqueue_sota_signal(conn, sig_a)
                ok_b, sid_b = enqueue_sota_signal(conn, sig_b)
                assert ok_a and ok_b  # UNIQUE(book_id, ...) allows both!
                ra = await ex.process_one_signal(conn, sid_a, sig_a, now_utc=t1 + timedelta(seconds=2))
                rb = await ex.process_one_signal(conn, sid_b, sig_b, now_utc=t1 + timedelta(seconds=2))
                assert ra["status"] == "bought" and rb["status"] == "bought", f"both 30m books should open: {ra}, {rb}"

                # Differing venue buy_price (1.50 != 1.00) trips phase1_safety_latch atomically!
                mode_state["buy_price"] = 1.50
                sig_m = {**sig1, "book_id": "USDJPY.sota_ens5_m15_up.v1", "horizon_minutes": 15, "min_payout_ratio": 1.76, "signal_close_utc": t1.isoformat(), "offset_id": 0}
                _, sid_m = enqueue_sota_signal(conn, sig_m)
                rm = await ex.process_one_signal(conn, sid_m, sig_m, now_utc=t1 + timedelta(seconds=2))
                assert rm["status"] == "bought"
                assert is_safety_latch_set(conn) is not None

                # MAJOR #2: Unwritable 0500 log_dir MUST NOT break SotaTradeExecutor construction or reconcile_open_contracts!
                ro_log_d = root / "ro_exec_logs"
                ro_log_d.mkdir(mode=0o500)
                try:
                    ex_ro = SotaTradeExecutor(
                        account_mode="demo",
                        stake_usd=1.0,
                        db_path=db_p,
                        log_dir=ro_log_d,
                        risk_cfg=RiskBreakerConfig(max_stake_usd=5.0, max_daily_loss_usd=25.0, max_drawdown_usd=50.0),
                        env=env_t,
                    )
                    ex_ro.client = cli_v3
                    await ex_ro.reconcile_open_contracts(conn, now_utc=t1 + timedelta(minutes=35))
                finally:
                    os.chmod(ro_log_d, 0o700)
            conn.close()

    asyncio.run(_run_client_tests())


def test_phase1_v3_queue_and_6shape_adoption() -> None:
    import hashlib
    import os
    import sqlite3
    import deriv_sota_executor as ex_mod
    from deriv_sota_executor import (
        adopt_legacy_account,
        canonical_sota_lock_paths,
        clear_stale_legacy_lock,
        connect_sota_queue_v3,
        detect_predecessor_shape,
        export_legacy_ownership_preimage,
        init_v3_queue_first_use,
        is_safety_latch_set,
        prepare_coherent_predecessor_backup,
        request_stop_latch,
    )

    def _make_receipt(p: Path, acct: str = "VRTC123456") -> Path:
        p.write_text(
            json.dumps(
                {
                    "schema": "sota-credential-isolation-receipt/v1",
                    "account_id": acct,
                    "account_mode": "demo",
                    "legacy_credentials_revoked": True,
                    "dedicated_sota_credentials_provisioned": True,
                    "attested_by": "owner",
                    "attested_utc": "2026-11-25T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        return p

    # 1. --init-queue --reason first_use (absent, empty v0, idempotent empty v3, PRAGMA assertions)
    with tempfile.TemporaryDirectory() as td_i:
        root = Path(td_i)
        pw_home = root / "home"
        pw_home.mkdir()
        rcpt = _make_receipt(root / "rcpt.json")
        fur = root / "fur.json"
        fur.write_text(json.dumps({"schema": "sota-first-use-record/v1", "account_id": "VRTC123456", "account_mode": "demo"}), encoding="utf-8")
        q_db = root / "runtime" / "sota_trade_queue_demo.sqlite"
        r1 = init_v3_queue_first_use(queue_db=q_db, account_id="VRTC123456", account_mode="demo", first_use_record_path=fur, receipt_path=rcpt, pw_home=pw_home)
        assert r1["status"] == "initialized_v3"
        # Idempotent retry on empty v3
        r2 = init_v3_queue_first_use(queue_db=q_db, account_id="VRTC123456", account_mode="demo", first_use_record_path=fur, receipt_path=rcpt, pw_home=pw_home)
        assert r2["status"] == "idempotent_empty_v3"

        # 1b. Demo-only single_host_units_masked credential mode (positive + 5 adversarial refusals)
        import os as _os_m
        from deriv_sota_executor import (
            CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED,
            DEMO_ENV_ACCOUNT_SENTINEL,
            LEGACY_MASKED_UNIT_NAMES,
            validate_credential_isolation_receipt,
        )
        m_root = root / "masked_mode"
        m_home = m_root / "home"
        m_systemd = m_home / ".config" / "systemd" / "user"
        m_systemd.mkdir(parents=True)
        for u_name in LEGACY_MASKED_UNIT_NAMES:
            _os_m.symlink("/dev/null", m_systemd / u_name)
        m_rcpt = m_root / "rcpt_masked.json"
        m_rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "credential_isolation_mode": CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED,
                "account_id": DEMO_ENV_ACCOUNT_SENTINEL,
                "account_mode": "demo",
                "legacy_credentials_revoked": False,
                "legacy_units_masked": list(LEGACY_MASKED_UNIT_NAMES),
                "attested_by": "owner_demo",
                "attested_utc": "2026-11-26T18:22:00Z",
            }),
            encoding="utf-8",
        )
        m_fur = m_root / "fur_masked.json"
        m_fur.write_text(
            json.dumps({"schema": "sota-first-use-record/v1", "account_id": DEMO_ENV_ACCOUNT_SENTINEL, "account_mode": "demo"}),
            encoding="utf-8",
        )
        m_db = m_root / "runtime" / "sota_trade_queue_demo.sqlite"
        # Positive: Demo VRTC* + all 4 /dev/null mask symlinks + systemd probe passes receipt & first_use init!
        ok_states = {u: {"Id": u, "LoadState": "masked", "UnitFileState": "masked", "ActiveState": "inactive"} for u in LEGACY_MASKED_UNIT_NAMES}
        validate_credential_isolation_receipt(
            m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home,
            systemd_state_probe=lambda _units: ok_states,
        )
        rm1 = init_v3_queue_first_use(queue_db=m_db, account_id="VRTC999999", account_mode="demo", first_use_record_path=m_fur, receipt_path=m_rcpt, pw_home=m_home)
        assert rm1["status"] == "initialized_v3"
        # Negative 1: Live / non-VRTC account unconditionally refused (including live receipt hitting Demo-only guard)!
        live_rcpt = m_root / "rcpt_masked_live.json"
        live_rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "credential_isolation_mode": CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED,
                "account_id": "CR123456",
                "account_mode": "live",
                "legacy_credentials_revoked": False,
                "legacy_units_masked": list(LEGACY_MASKED_UNIT_NAMES),
                "attested_by": "owner_demo",
                "attested_utc": "2026-11-26T18:22:00Z",
            }),
            encoding="utf-8",
        )
        try:
            validate_credential_isolation_receipt(live_rcpt, expected_account_id="CR123456", expected_account_mode="live", pw_home=m_home)
            raise AssertionError("expected Demo-only refusal for live receipt")
        except ExecutorError as exc:
            assert "ONLY for Demo accounts" in str(exc) and "CR123456" not in str(exc)
        # Positive 1b: Deriv Options v1 D[A-Z]{2}[0-9]+ Demo ID passes receipt, first_use init, options_otp identity, and scrubbing!
        validate_credential_isolation_receipt(
            m_rcpt, expected_account_id="DMO12345678", expected_account_mode="demo", pw_home=m_home,
            systemd_state_probe=lambda _units: ok_states,
        )
        m_db_opt = m_root / "runtime" / "sota_trade_queue_demo_opt.sqlite"
        rm_opt = init_v3_queue_first_use(queue_db=m_db_opt, account_id="DMO12345678", account_mode="demo", first_use_record_path=m_fur, receipt_path=m_rcpt, pw_home=m_home)
        assert rm_opt["status"] == "initialized_v3"
        import deriv_sota_executor as _ex_scr
        assert "DMO12345678" not in _ex_scr._scrub_secret_text("err DMO12345678 VRW87654321 MF12345")
        assert "VRW87654321" not in _ex_scr._scrub_secret_text("err DMO12345678 VRW87654321 MF12345")
        assert "MF12345" not in _ex_scr._scrub_secret_text("err DMO12345678 VRW87654321 MF12345")
        # Standalone revoked receipt MUST refuse live-prefix MF* in demo mode!
        mf_rcpt = m_root / "rcpt_mf_demo.json"
        mf_rcpt.write_text(json.dumps({"schema": "sota-credential-isolation-receipt/v1", "account_id": "MF123456", "account_mode": "demo", "legacy_credentials_revoked": True, "attested_by": "owner_demo", "attested_utc": "2026-11-26T18:22:00Z"}), encoding="utf-8")
        try:
            validate_credential_isolation_receipt(mf_rcpt, expected_account_id="MF123456", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal for MF* in demo revoked receipt")
        except ExecutorError:
            pass
        # Offline config validator MUST reject Options-only DMO* when DERIV_WS_TRANSPORT=v3_authorize!
        fx_repo_dmo = m_root / "fx_repo"
        fx_repo_dmo.mkdir(parents=True, exist_ok=True)
        orig_tr = _os_m.environ.get("DERIV_WS_TRANSPORT")
        try:
            _os_m.environ["DERIV_WS_TRANSPORT"] = "v3_authorize"
            try:
                _ex_scr.resolve_and_validate_sota_runtime_config(
                    account_mode="demo", account_id="DMO12345678",
                    book_ids_raw="USDJPY.sota_ens5_m30_up.v1",
                    stake_raw="1.0", max_stake_usd=5.0, max_daily_loss_usd=25.0, max_drawdown_usd=50.0,
                    max_open_contracts=3, max_usd_factor_open=3, max_jpy_factor_open=3,
                    absolute_breakeven_ceiling=0.60, ev_margin=0.005, max_buy_dispatch_delay_s=4.0,
                    queue_db_raw="deriv_data/runtime/sota_trade_queue_demo.sqlite", log_dir_raw="logs/sota_runtime",
                    credential_isolation_receipt_raw=str(m_rcpt),
                    fixture_home=m_home, fixture_repo_root=fx_repo_dmo, allow_fixture=True,
                )
                raise AssertionError("expected refusal for DMO* with v3_authorize")
            except ExecutorError as exc:
                assert "DERIV_WS_TRANSPORT" in str(exc)
            # And options_otp with relative queue_db_raw MUST pass!
            _os_m.environ["DERIV_WS_TRANSPORT"] = "options_otp"
            cfg_rel = _ex_scr.resolve_and_validate_sota_runtime_config(
                account_mode="demo", account_id="DMO12345678",
                book_ids_raw="USDJPY.sota_ens5_m30_up.v1",
                stake_raw="1.0", max_stake_usd=5.0, max_daily_loss_usd=25.0, max_drawdown_usd=50.0,
                max_open_contracts=3, max_usd_factor_open=3, max_jpy_factor_open=3,
                absolute_breakeven_ceiling=0.60, ev_margin=0.005, max_buy_dispatch_delay_s=4.0,
                queue_db_raw="deriv_data/runtime/sota_trade_queue_demo.sqlite", log_dir_raw="logs/sota_runtime",
                credential_isolation_receipt_raw=str(m_rcpt),
                fixture_home=m_home, fixture_repo_root=fx_repo_dmo, allow_fixture=True,
            )
            assert cfg_rel.queue_db == (fx_repo_dmo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite")
        finally:
            if orig_tr is None:
                _os_m.environ.pop("DERIV_WS_TRANSPORT", None)
            else:
                _os_m.environ["DERIV_WS_TRANSPORT"] = orig_tr
        # Mocked options_otp identity with DMO12345678 passes, while v3_authorize with DMO12345678 refuses!
        async def _check_dmo_identity() -> None:
            class _MiniWS:
                def __init__(self, responder: Any) -> None:
                    self._r = responder
                    self.inbox: asyncio.Queue[str] = asyncio.Queue()
                async def send(self, text: str) -> None:
                    req = json.loads(text)
                    res = dict(self._r(req))
                    res["req_id"] = req["req_id"]
                    await self.inbox.put(json.dumps(res))
                async def recv(self) -> str:
                    return await self.inbox.get()
                async def close(self) -> None:
                    return None
            ws_dmo = _MiniWS(lambda req: {"balance": {"loginid": "DMO12345678", "currency": "USD", "is_virtual": 1}} if "balance" in req else {"time": 1784124000})
            async with _ex_scr.SotaDerivAsyncClient("wss://api.derivws.com/trading/v1/options/ws/demo", allow_buy=False, expected_account_id="DMO12345678", ws_opener=lambda _u: ws_dmo) as c_ok:
                vt = await c_ok.establish_identity(account_id="DMO12345678", account_mode="demo", transport_kind="options_otp")
                assert vt == 1784124000
            ws_v3_bad = _MiniWS(lambda req: {"authorize": {"loginid": "DMO12345678", "currency": "USD", "is_virtual": 1}} if "authorize" in req else {"time": 1784124000})
            async with _ex_scr.SotaDerivAsyncClient("wss://ws.derivws.com/websockets/v3?app_id=1089", allow_buy=False, expected_account_id="DMO12345678", ws_opener=lambda _u: ws_v3_bad) as c_bad:
                try:
                    await c_bad.establish_identity(account_id="DMO12345678", account_mode="demo", transport_kind="v3_authorize", pat="tok")
                    raise AssertionError("expected v3_authorize refusal for DMO12345678")
                except ExecutorError:
                    pass
        asyncio.run(_check_dmo_identity())
        for bad_acct, bad_mode in (("CR123456", "demo"), ("VRTC999999", "live")):
            try:
                validate_credential_isolation_receipt(m_rcpt, expected_account_id=bad_acct, expected_account_mode=bad_mode, pw_home=m_home)
                raise AssertionError(f"expected refusal for {bad_acct}/{bad_mode}")
            except ExecutorError as exc:
                assert bad_acct not in str(exc)
        # Negative 1c: VRTC_FROM_ENV as expected_account_id refused everywhere (revoked, masked, config, first_use)!
        for r_path in (rcpt, m_rcpt):
            try:
                validate_credential_isolation_receipt(r_path, expected_account_id=DEMO_ENV_ACCOUNT_SENTINEL, expected_account_mode="demo", pw_home=m_home)
                raise AssertionError("expected refusal when expected_account_id is sentinel VRTC_FROM_ENV")
            except ExecutorError:
                pass
        try:
            init_v3_queue_first_use(queue_db=m_root / "runtime" / "s2.sqlite", account_id=DEMO_ENV_ACCOUNT_SENTINEL, account_mode="demo", first_use_record_path=m_fur, receipt_path=m_rcpt, pw_home=m_home)
            raise AssertionError("expected refusal for sentinel expected account in init_v3_queue_first_use")
        except ExecutorError:
            pass
        # Negative 1d: systemd user manager overrides (LoadState=loaded, ActiveState=active, UnitFileState=masked-runtime) refused!
        for field_k, bad_v in (("LoadState", "loaded"), ("ActiveState", "active"), ("UnitFileState", "masked-runtime")):
            bad_st = {u: dict(v) for u, v in ok_states.items()}
            bad_st[LEGACY_MASKED_UNIT_NAMES[0]][field_k] = bad_v
            try:
                validate_credential_isolation_receipt(
                    m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home,
                    systemd_state_probe=lambda _units, _st=bad_st: _st,
                )
                raise AssertionError(f"expected systemd probe refusal for {field_k}={bad_v}")
            except ExecutorError as exc:
                assert "LoadState=masked" in str(exc)
        # Negative 2: Contradictory legacy_credentials_revoked=True refused!
        bad_rev = m_root / "rcpt_bad_rev.json"
        bad_rev.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "credential_isolation_mode": CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED,
                "account_id": DEMO_ENV_ACCOUNT_SENTINEL,
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "legacy_units_masked": list(LEGACY_MASKED_UNIT_NAMES),
                "attested_by": "owner_demo",
                "attested_utc": "2026-11-26T18:22:00Z",
            }),
            encoding="utf-8",
        )
        try:
            validate_credential_isolation_receipt(bad_rev, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal when legacy_credentials_revoked=true in single_host_units_masked")
        except ExecutorError as exc:
            assert "legacy_credentials_revoked=false" in str(exc)
        # Negative 3: VRTC_FROM_ENV refused under default revoked mode!
        bad_sent = m_root / "rcpt_bad_sent.json"
        bad_sent.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": DEMO_ENV_ACCOUNT_SENTINEL,
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "owner_demo",
                "attested_utc": "2026-11-26T18:22:00Z",
            }),
            encoding="utf-8",
        )
        try:
            validate_credential_isolation_receipt(bad_sent, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal for VRTC_FROM_ENV under revoked mode")
        except ExecutorError as exc:
            assert "VRTC999999" not in str(exc)
        # Negative 3b: Non-string & _WireDecimal attested_by, explicit null mode, duplicate unit names,
        # duplicate-key receipt, symlinked receipt parent & symlink+.. traversal, secret in first_use_record!
        for bad_name, bad_obj in (
            ("bad_att", {"schema": "sota-credential-isolation-receipt/v1", "account_id": "VRTC999999", "account_mode": "demo", "legacy_credentials_revoked": True, "attested_by": {"user": "sean"}, "attested_utc": "2026-11-26T18:22:00Z"}),
            ("dec_att", {"schema": "sota-credential-isolation-receipt/v1", "account_id": "VRTC999999", "account_mode": "demo", "legacy_credentials_revoked": True, "attested_by": 1.25, "attested_utc": "2026-11-26T18:22:00Z"}),
            ("null_mode", {"schema": "sota-credential-isolation-receipt/v1", "credential_isolation_mode": None, "account_id": "VRTC999999", "account_mode": "demo", "legacy_credentials_revoked": True, "attested_by": "owner_demo", "attested_utc": "2026-11-26T18:22:00Z"}),
            ("dup_units", {"schema": "sota-credential-isolation-receipt/v1", "credential_isolation_mode": CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED, "account_id": DEMO_ENV_ACCOUNT_SENTINEL, "account_mode": "demo", "legacy_credentials_revoked": False, "legacy_units_masked": [LEGACY_MASKED_UNIT_NAMES[0], LEGACY_MASKED_UNIT_NAMES[0], LEGACY_MASKED_UNIT_NAMES[1], LEGACY_MASKED_UNIT_NAMES[2]], "attested_by": "owner_demo", "attested_utc": "2026-11-26T18:22:00Z"}),
        ):
            bp = m_root / f"{bad_name}.json"
            bp.write_text(json.dumps(bad_obj), encoding="utf-8")
            try:
                validate_credential_isolation_receipt(bp, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
                raise AssertionError(f"expected refusal for {bad_name}")
            except ExecutorError:
                pass
        dup_key_rcpt = m_root / "dup_key_rcpt.json"
        dup_key_rcpt.write_text('{"LEAK_KEY_NAME": 1, "LEAK_KEY_NAME": 2}', encoding="utf-8")
        try:
            validate_credential_isolation_receipt(dup_key_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal for duplicate-key receipt")
        except ExecutorError as exc:
            assert "LEAK_KEY_NAME" not in str(exc)
        sym_parent = m_root / "sym_rcpt_dir"
        _os_m.symlink(m_root, sym_parent)
        for bad_sym_p in (sym_parent / "rcpt_masked.json", sym_parent / ".." / "masked_mode" / "rcpt_masked.json"):
            try:
                validate_credential_isolation_receipt(bad_sym_p, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
                raise AssertionError(f"expected refusal for symlink path {bad_sym_p}")
            except ExecutorError:
                pass
        # Negative 3c: Redirected XDG_CONFIG_HOME (including trailing space!) refused on real-host check!
        import deriv_sota_executor as _ex_xdg
        orig_pw_fn = _ex_xdg.canonical_pw_home
        orig_xdg = _os_m.environ.get("XDG_CONFIG_HOME")
        try:
            _ex_xdg.canonical_pw_home = lambda: m_home  # type: ignore[assignment]
            for bad_xdg in (f"{m_home / '.config'} ", str(m_root / "alt_cfg")):
                _os_m.environ["XDG_CONFIG_HOME"] = bad_xdg
                try:
                    validate_credential_isolation_receipt(
                        m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo",
                        pw_home=m_home, systemd_state_probe=lambda _u: ok_states,
                    )
                    raise AssertionError(f"expected refusal for XDG_CONFIG_HOME={bad_xdg!r}")
                except ExecutorError as exc:
                    assert "XDG_CONFIG_HOME" in str(exc)
        finally:
            _ex_xdg.canonical_pw_home = orig_pw_fn  # type: ignore[assignment]
            if orig_xdg is None:
                _os_m.environ.pop("XDG_CONFIG_HOME", None)
            else:
                _os_m.environ["XDG_CONFIG_HOME"] = orig_xdg
        bad_fur_sec = m_root / "fur_secret.json"
        bad_fur_sec.write_text(json.dumps({"schema": "sota-first-use-record/v1", "account_id": "VRTC999999", "account_mode": "demo", "token": "TOPSECRET_SHOULD_NOT_ECHO"}), encoding="utf-8")
        try:
            init_v3_queue_first_use(queue_db=m_root / "runtime" / "s3.sqlite", account_id="VRTC999999", account_mode="demo", first_use_record_path=bad_fur_sec, receipt_path=m_rcpt, pw_home=m_home)
            raise AssertionError("expected refusal for secret key in first_use_record")
        except ExecutorError as exc:
            assert "TOPSECRET_SHOULD_NOT_ECHO" not in str(exc) and "VRTC999999" not in str(exc)
        # Negative 4: Relative mask symlink (../../dev/null), unmasked regular file, and symlinked systemd dir refused!
        (m_systemd / LEGACY_MASKED_UNIT_NAMES[0]).unlink()
        _os_m.symlink("../../../../../dev/null", m_systemd / LEGACY_MASKED_UNIT_NAMES[0])
        try:
            validate_credential_isolation_receipt(m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal for relative /dev/null symlink")
        except ExecutorError as exc:
            assert "/dev/null" in str(exc)
        (m_systemd / LEGACY_MASKED_UNIT_NAMES[0]).unlink()
        (m_systemd / LEGACY_MASKED_UNIT_NAMES[0]).write_text("[Unit]\n", encoding="utf-8")
        try:
            validate_credential_isolation_receipt(m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal when one legacy unit is unmasked")
        except ExecutorError as exc:
            assert "/dev/null" in str(exc)
        sym_home = m_root / "sym_home"
        (sym_home / ".config" / "systemd").mkdir(parents=True)
        _os_m.symlink(m_systemd, sym_home / ".config" / "systemd" / "user")
        try:
            validate_credential_isolation_receipt(m_rcpt, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=sym_home)
            raise AssertionError("expected refusal for symlinked .config/systemd/user directory")
        except ExecutorError as exc:
            assert "non-symlink directory" in str(exc)
        # Negative 5: Unknown credential_isolation_mode refused!
        bad_mode_p = m_root / "rcpt_bad_mode.json"
        bad_mode_p.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "credential_isolation_mode": "bogus_mode",
                "account_id": "VRTC999999",
                "account_mode": "demo",
                "legacy_credentials_revoked": False,
                "attested_by": "owner_demo",
                "attested_utc": "2026-11-26T18:22:00Z",
            }),
            encoding="utf-8",
        )
        try:
            validate_credential_isolation_receipt(bad_mode_p, expected_account_id="VRTC999999", expected_account_mode="demo", pw_home=m_home)
            raise AssertionError("expected refusal for unknown credential_isolation_mode")
        except ExecutorError as exc:
            assert "unsupported credential_isolation_mode" in str(exc) and "bogus_mode" not in str(exc)
        # Negative 6: Maintenance CLIs (--init-queue, --adopt-legacy-account, --register-cohort-anchor)
        # validate BEFORE any network call (for non-demo account, bad receipt, AND bad first_use record),
        # and CLI stdout redacts raw account_id!
        import contextlib as _ctx_cli
        import deriv_sota_executor as _ex_pre
        import io as _io_cli
        net_calls: list[str] = []
        orig_env_fn = _ex_pre.DerivEnv.from_env
        orig_ws_fn = _ex_pre.request_authenticated_ws_url
        try:
            _ex_pre.request_authenticated_ws_url = lambda *a, **kw: (net_calls.append("called") or ("wss://x", "options_otp"))  # type: ignore[assignment]
            # 6a. CR* account refused pre-network across ALL 3 maintenance CLIs
            _ex_pre.DerivEnv.from_env = classmethod(lambda cls: type("E", (), {"account_id": "CR999999", "pat": "tok", "app_id": "1089"})())  # type: ignore[assignment]
            for bad_argv in (
                ["--init-queue", "--reason", "first_use", "--first-use-record-json", str(m_fur), "--credential-isolation-receipt", str(m_rcpt), "--account-mode", "demo"],
                ["--adopt-legacy-account", "--maintenance-quarantine-dir", str(m_root / "q"), "--staged-v3-dir", str(m_root / "s"), "--ownership-proof-json", str(m_root / "p.json"), "--credential-isolation-receipt", str(m_rcpt), "--account-mode", "demo"],
                ["--register-cohort-anchor", "--book-id", "USDJPY.sota_ens5_m30_up.v1", "--cohort-start-utc", "2026-12-01T00:00:00Z", "--credential-isolation-receipt", str(m_rcpt), "--account-mode", "demo"],
            ):
                try:
                    _ex_pre.main(bad_argv)
                    raise AssertionError(f"expected pre-network refusal for {bad_argv}")
                except ExecutorError:
                    pass
            # 6b. Concrete VRTC* account with bad receipt OR bad first_use_record refused pre-network!
            cli_rcpt = m_root / "rcpt_cli_ok.json"
            cli_rcpt.write_text(
                json.dumps({
                    "schema": "sota-credential-isolation-receipt/v1",
                    "account_id": "VRTC999999",
                    "account_mode": "demo",
                    "legacy_credentials_revoked": True,
                    "attested_by": "owner_demo",
                    "attested_utc": "2026-11-26T18:22:00Z",
                }),
                encoding="utf-8",
            )
            _ex_pre.DerivEnv.from_env = classmethod(lambda cls: type("E", (), {"account_id": "VRTC999999", "pat": "tok", "app_id": "1089"})())  # type: ignore[assignment]
            for bad_argv, exp_sub in (
                (["--init-queue", "--reason", "first_use", "--first-use-record-json", str(m_fur), "--credential-isolation-receipt", str(bad_mode_p), "--account-mode", "demo"], "unsupported credential_isolation_mode"),
                (["--init-queue", "--reason", "first_use", "--first-use-record-json", str(bad_fur_sec), "--credential-isolation-receipt", str(cli_rcpt), "--account-mode", "demo"], "first_use record"),
                (["--adopt-legacy-account", "--maintenance-quarantine-dir", str(m_root / "q"), "--staged-v3-dir", str(m_root / "s"), "--ownership-proof-json", str(m_root / "p.json"), "--credential-isolation-receipt", str(bad_mode_p), "--account-mode", "demo"], "unsupported credential_isolation_mode"),
                (["--register-cohort-anchor", "--book-id", "USDJPY.sota_ens5_m30_up.v1", "--cohort-start-utc", "2026-12-01T00:00:00Z", "--credential-isolation-receipt", str(bad_mode_p), "--account-mode", "demo"], "unsupported credential_isolation_mode"),
            ):
                try:
                    _ex_pre.main(bad_argv)
                    raise AssertionError(f"expected pre-network refusal for {bad_argv}")
                except ExecutorError as exc:
                    assert exp_sub in str(exc), f"expected {exp_sub!r} in {exc!r}"
            assert len(net_calls) == 0, f"network call happened before validation: {net_calls}"
            # 6c. Redacted CLI stdout for --init-queue and --register-cohort-anchor (mocked venue + isolated queue/pw_home)
            cli_fur = m_root / "fur_cli_ok.json"
            cli_fur.write_text(
                json.dumps({"schema": "sota-first-use-record/v1", "account_id": "VRTC999999", "account_mode": "demo"}),
                encoding="utf-8",
            )
            cli_q = m_root / "runtime" / "cli_redacted_demo.sqlite"
            orig_canon_q = _ex_pre.canonical_sota_queue_path
            orig_pw_cli = _ex_pre.canonical_pw_home
            orig_cli_cls = _ex_pre.SotaDerivAsyncClient
            class _FakeCli:
                def __init__(self, *a: Any, **kw: Any) -> None:
                    pass
                async def __aenter__(self) -> "_FakeCli":
                    return self
                async def __aexit__(self, *a: Any) -> None:
                    return None
                async def establish_identity(self, **kw: Any) -> int:
                    return 1784124000
            try:
                _ex_pre.canonical_sota_queue_path = lambda _m, repo_root=None: cli_q  # type: ignore[assignment]
                _ex_pre.canonical_pw_home = lambda: m_home  # type: ignore[assignment]
                _ex_pre.request_authenticated_ws_url = lambda *a, **kw: ("wss://demo.test", "options_otp")  # type: ignore[assignment]
                _ex_pre.SotaDerivAsyncClient = _FakeCli  # type: ignore[assignment]
                b_init = _io_cli.StringIO()
                with _ctx_cli.redirect_stdout(b_init):
                    assert _ex_pre.main(["--init-queue", "--reason", "first_use", "--first-use-record-json", str(cli_fur), "--credential-isolation-receipt", str(cli_rcpt), "--account-mode", "demo"]) == 0
                assert "VRTC999999" not in b_init.getvalue() and "account_id_sha256" in b_init.getvalue()
                b_anc = _io_cli.StringIO()
                with _ctx_cli.redirect_stdout(b_anc):
                    assert _ex_pre.main(["--register-cohort-anchor", "--book-id", "USDJPY.sota_ens5_m30_up.v1", "--cohort-start-utc", "2026-12-01T00:00:00Z", "--credential-isolation-receipt", str(cli_rcpt), "--account-mode", "demo"]) == 0
                assert "VRTC999999" not in b_anc.getvalue() and "account_id_sha256" in b_anc.getvalue()
                # Queue binding mismatch error must also redact both raw account IDs!
                try:
                    connect_sota_queue_v3(cli_q, expected_account_id="VRTC888888", expected_account_mode="demo")
                    raise AssertionError("expected binding mismatch")
                except ExecutorError as exc:
                    assert "VRTC999999" not in str(exc) and "VRTC888888" not in str(exc) and "sha256:" in str(exc)
            finally:
                _ex_pre.canonical_sota_queue_path = orig_canon_q  # type: ignore[assignment]
                _ex_pre.canonical_pw_home = orig_pw_cli  # type: ignore[assignment]
                _ex_pre.SotaDerivAsyncClient = orig_cli_cls  # type: ignore[assignment]
        finally:
            _ex_pre.DerivEnv.from_env = orig_env_fn  # type: ignore[assignment]
            _ex_pre.request_authenticated_ws_url = orig_ws_fn  # type: ignore[assignment]
        conn_v3 = connect_sota_queue_v3(q_db, expected_account_id="VRTC123456", expected_account_mode="demo")
        assert int(conn_v3.execute("PRAGMA foreign_keys").fetchone()[0]) == 1
        assert str(conn_v3.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

        # Unbounded Python int risk sum (> 2**62 cents!) + direct venue-time cooldown!
        t_c = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-big','b1','USDJPY',30,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-big',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        # Direct venue-time cooldown: venue_end_epoch = 1784125800 -> venue_time 1784125800 blocked, 1784125801 allowed!
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-big','s-big','b1','cid1','VRTC123456','demo','USDJPY',30,'UP','risefall',0,0,100,182,182,82,1,1784124000,1784125800,?,'won',?,?,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        cfg_r = RiskBreakerConfig(max_stake_usd=5.0, max_daily_loss_usd=25.0, max_drawdown_usd=50.0, same_book_min_gap_seconds=0)
        assert check_risk_and_exposure(conn_v3, book_id="b1", pair="USDJPY", horizon_minutes=30, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1784125800) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b1", pair="USDJPY", horizon_minutes=30, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1784125801) is None

        # Same-book open-contract + COALESCE(venue_end_epoch, venue_start_epoch + horizon_minutes * 60) cooldown boundary guards:
        # (a) Open contract with venue_end_epoch IS NULL blocks same book_id at, past, or without venue_time_epoch, while allowing a different book on the same pair!
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-open-null','b_open_null','USDJPY',60,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-open-null',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-open-null','s-open-null','b_open_null','cid_on','VRTC123456','demo','USDJPY',60,'UP','risefall',0,0,100,182,NULL,NULL,1,1796062082,NULL,?,'open',?,NULL,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        assert check_risk_and_exposure(conn_v3, book_id="b_open_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065682) == "same_book_open_contract_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_open_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065683) == "same_book_open_contract_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_open_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=None) == "same_book_open_contract_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_other_usdjpy", pair="USDJPY", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065682) is None
        # Once settled with venue_end_epoch == 1796065682: exact boundary still blocked by venue_clock_cooldown_active, +1s strictly allowed!
        conn_v3.execute(
            "UPDATE sota_contracts SET status='won', sell_price_cents=182, profit_cents=82, venue_end_epoch=1796065682, closed_utc=? WHERE contract_id='c-open-null'",
            (t_c.isoformat(),),
        )
        assert check_risk_and_exposure(conn_v3, book_id="b_open_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065682) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_open_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065683) is None

        # (b) Settled contract missing venue_end_epoch falls back to venue_start_epoch + horizon_minutes * 60!
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-set-null','b_set_null','USDJPY',60,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-set-null',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-set-null','s-set-null','b_set_null','cid_sn','VRTC123456','demo','USDJPY',60,'UP','risefall',0,0,100,182,182,82,1,1796062082,NULL,?,'won',?,?,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        assert check_risk_and_exposure(conn_v3, book_id="b_set_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065682) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_set_null", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065683) is None

        # (c) Settled contract whose authoritative venue_end_epoch exceeds venue_start_epoch + horizon_minutes * 60 uses venue_end_epoch!
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-set-late','b_set_late','USDJPY',60,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-set-late',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-set-late','s-set-late','b_set_late','cid_sl','VRTC123456','demo','USDJPY',60,'UP','risefall',0,0,100,182,182,82,1,1796062082,1796065684,?,'won',?,?,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        assert check_risk_and_exposure(conn_v3, book_id="b_set_late", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065684) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_set_late", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065685) is None

        # (d) Early-sold contract whose authoritative venue_end_epoch precedes venue_start_epoch + horizon_minutes * 60 uses venue_end_epoch (COALESCE, not MAX)!
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-set-early','b_set_early','USDJPY',60,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-set-early',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-set-early','s-set-early','b_set_early','cid_se','VRTC123456','demo','USDJPY',60,'UP','risefall',0,0,100,182,120,20,1,1796062082,1796063000,?,'sold',?,?,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        assert check_risk_and_exposure(conn_v3, book_id="b_set_early", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796063000) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_set_early", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796063001) is None

        # (e) End-to-end reconcile_open_contracts settlement with NO date_start/date_expiry clocks MUST preserve recorded venue_start_epoch via COALESCE!
        conn_v3.execute(
            "INSERT INTO sota_signals VALUES ('s-rec-nc','b_rec_nc','USDJPY',60,'UP','wall',0,?,0.57,0.60,'{}','bought',NULL,'c-rec-nc',NULL,?,?)",
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )
        conn_v3.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-rec-nc','s-rec-nc','b_rec_nc','cid_rn','VRTC123456','demo','USDJPY',60,'UP','risefall',0,0,100,182,NULL,NULL,1,1796062082,NULL,?,'open',?,NULL,?)
            """,
            (t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
        )

        class _ClocklessSettleClient:
            async def request(self, payload: dict[str, Any], timeout: float = 6.0) -> dict[str, Any]:
                assert payload.get("proposal_open_contract") == 1
                return {
                    "proposal_open_contract": {
                        "contract_id": "c-rec-nc",
                        "status": "won",
                        "is_sold": 1,
                        "buy_price": "1.00",
                        "sell_price": "1.82",
                        "payout": "1.82",
                        "profit": "0.82",
                    }
                }

        ex_rec_nc = SotaTradeExecutor(
            account_mode="demo",
            stake_usd=1.0,
            db_path=q_db,
            log_dir=root / "rec_nc_logs",
            risk_cfg=cfg_r,
        )
        ex_rec_nc.client = _ClocklessSettleClient()  # type: ignore[assignment]
        ex_rec_nc._authorized = True
        asyncio.run(ex_rec_nc.reconcile_open_contracts(conn_v3, now_utc=t_c + timedelta(hours=2)))
        rec_row = conn_v3.execute(
            "SELECT status, venue_start_epoch, venue_end_epoch FROM sota_contracts WHERE contract_id='c-rec-nc'"
        ).fetchone()
        assert (rec_row["status"], rec_row["venue_start_epoch"], rec_row["venue_end_epoch"]) == ("won", 1796062082, None), dict(rec_row)
        assert check_risk_and_exposure(conn_v3, book_id="b_rec_nc", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065682) == "venue_clock_cooldown_active"
        assert check_risk_and_exposure(conn_v3, book_id="b_rec_nc", pair="USDJPY", horizon_minutes=60, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c + timedelta(hours=2), venue_time_epoch=1796065683) is None

        # Unbounded Python int risk sum (> 2**62 cents across two huge losses without SQLite 64-bit SUM overflow!)
        big_loss = -(2**62)
        for k_idx in range(2):
            conn_v3.execute(
                "INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',?, ?,0.57,0.60,'{}','bought',NULL,?,NULL,?,?)",
                (f"s-ov-{k_idx}", "b2", "EURUSD", 15, "UP", k_idx, t_c.isoformat(), f"c-ov-{k_idx}", t_c.isoformat(), t_c.isoformat()),
            )
            conn_v3.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    signal_close_utc, status, opened_utc, closed_utc, updated_utc
                ) VALUES (?,?,'b2','cid2','VRTC123456','demo','EURUSD',15,'UP','risefall',0,0,100,182,0,?,0,?,'cancelled',?,?,?)
                """,
                (f"c-ov-{k_idx}", f"s-ov-{k_idx}", big_loss, t_c.isoformat(), t_c.isoformat(), t_c.isoformat(), t_c.isoformat()),
            )
        assert check_risk_and_exposure(conn_v3, book_id="b3", pair="GBPUSD", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=cfg_r, now_utc=t_c) == "daily_loss_circuit_breaker"
        conn_v3.close()

        # --request-stop-latch under unwritable 0500 log_dir MUST succeed & commit phase1_safety_latch!
        ro_logs = root / "ro_logs"
        ro_logs.mkdir(mode=0o500)
        try:
            lat = request_stop_latch(queue_db=q_db, account_id="VRTC123456", account_mode="demo", reason="operator_halt", log_dir=ro_logs, pw_home=pw_home)
            assert lat["reason"] == "operator_halt"
            c_chk = connect_sota_queue_v3(q_db, expected_account_id="VRTC123456", expected_account_mode="demo")
            assert is_safety_latch_set(c_chk) is not None
            c_chk.close()
        finally:
            os.chmod(ro_logs, 0o700)

        # --clear-stale-legacy-lock: clears dead PID, refuses live PID (current os.getpid())!
        from deriv_runtime_core_v2 import executor_lock_path, sota_account_lock_key
        lroot = root / "legacy_locks"
        lroot.mkdir(mode=0o700)
        lp = executor_lock_path(lroot, sota_account_lock_key("VRTC123456", "demo"))
        lp.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        _expect_raises(ExecutorError, clear_stale_legacy_lock, account_id="VRTC123456", account_mode="demo", lock_root=lroot)
        lp.write_text(json.dumps({"pid": 9999999}), encoding="utf-8")
        clr = clear_stale_legacy_lock(account_id="VRTC123456", account_mode="demo", lock_root=lroot)
        assert clr["cleared"] is True and not lp.exists()

    # 2. ALL 6 source-derived predecessor shapes + B6 multiplier payout_cents=0->NULL & absent/null signal_close_utc backfill
    #    + uncheckpointed -wal coherent backup (0 bytes written to canonical!) + real `--adopt-legacy-account` command crash-recovery!
    def _build_predecessor_db(db_path: Path, shape_idx: int, *, leave_uncheckpointed_wal: bool = False) -> None:
        conn = sqlite3.connect(str(db_path), isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        neutral_chk = "('UP','DOWN','NEUTRAL')" if shape_idx >= 3 else "('UP','DOWN')"
        conn.execute(
            f"""
            CREATE TABLE sota_signals (
                signal_id TEXT PRIMARY KEY, book_id TEXT NOT NULL, pair TEXT NOT NULL,
                horizon_minutes INTEGER NOT NULL, side TEXT NOT NULL CHECK (side IN {neutral_chk}),
                lane TEXT NOT NULL DEFAULT 'wall', offset_id INTEGER NOT NULL DEFAULT 0,
                signal_close_utc TEXT NOT NULL, effective_floor REAL NOT NULL, calibrated_win_prob REAL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('queued','claimed','buy_intent','bought','contract_closed','terminal_skip','signal_expired','buy_blocked_risk','buy_unknown')),
                reason TEXT, created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL
            )
            """
        )
        extra_cols = []
        if shape_idx >= 2:
            extra_cols.append("signal_close_utc TEXT")
        if shape_idx >= 3:
            extra_cols.append("contract_family TEXT NOT NULL DEFAULT 'risefall'")
        if shape_idx >= 4:
            extra_cols.append("sell_ack_cents INTEGER DEFAULT NULL")
        if shape_idx >= 5:
            extra_cols.append("account_mode TEXT NOT NULL DEFAULT 'demo'")
        if shape_idx >= 6:
            extra_cols.append("book_content_id TEXT DEFAULT NULL")
        extra_ddl = (",\n" + ",\n".join(extra_cols)) if extra_cols else ""
        conn.execute(
            f"""
            CREATE TABLE sota_contracts (
                contract_id TEXT PRIMARY KEY, signal_id TEXT NOT NULL UNIQUE REFERENCES sota_signals(signal_id),
                book_id TEXT NOT NULL, pair TEXT NOT NULL, horizon_minutes INTEGER NOT NULL,
                side TEXT NOT NULL CHECK (side IN {neutral_chk}), proposal_id TEXT NOT NULL,
                buy_price_cents INTEGER NOT NULL, payout_cents INTEGER NOT NULL,
                sell_price_cents INTEGER NOT NULL DEFAULT 0, profit_cents INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK (status IN ('open','won','lost','sold','expired','cancelled','unknown')),
                opened_utc TEXT NOT NULL, expected_expiry_utc TEXT NOT NULL, closed_utc TEXT, raw_hash TEXT NOT NULL
                {extra_ddl}
            )
            """
        )
        t_s = "2026-07-15T14:00:00+00:00"
        conn.execute("INSERT INTO sota_signals VALUES ('s1','USDJPY.sota_ens5_m30_up.v1','USDJPY',30,'UP','wall',0,?,0.58,0.60,'{}','contract_closed',NULL,?,?)", (t_s, t_s, t_s))
        if shape_idx >= 3:
            # Also include a legacy NEUTRAL expired signal (allowed in signals!) and a settled multiplier row (500/640/140, payout_cents=0 -> NULL!)
            conn.execute("INSERT INTO sota_signals VALUES ('s-neu','EURGBP.r.v1','EURGBP',1440,'NEUTRAL','wall',0,?,0.58,0.60,'{}','signal_expired',NULL,?,?)", (t_s, t_s, t_s))
            conn.execute("INSERT INTO sota_signals VALUES ('s-m','USDJPY.mult100.v1','USDJPY',30,'UP','wall',1,?,0.0,NULL,'{}','contract_closed',NULL,?,?)", (t_s, t_s, t_s))

        # Insert risefall contract (with NULL signal_close_utc on shape2 to test backfill!)
        base_vals = ["c1", "s1", "USDJPY.sota_ens5_m30_up.v1", "USDJPY", 30, "UP", "p1", 100, 182, 182, 82, "won", t_s, t_s, t_s, "h1"]
        if shape_idx >= 2:
            base_vals.append(None if shape_idx == 2 else t_s)
        if shape_idx >= 3:
            base_vals.append("risefall")
        if shape_idx >= 4:
            base_vals.append(None)
        if shape_idx >= 5:
            base_vals.append("demo")
        if shape_idx >= 6:
            base_vals.append("c8d0b13768a4c649")
        conn.execute(f"INSERT INTO sota_contracts VALUES ({','.join('?' * len(base_vals))})", tuple(base_vals))

        if shape_idx >= 3:
            # Settled multiplier row with payout_cents=0, buy=500, sell=640, profit=140, NULL signal_close_utc!
            m_vals: list[Any] = ["c-mult", "s-m", "USDJPY.mult100.v1", "USDJPY", 30, "UP", "pm", 500, 0, 640, 140, "won", t_s, t_s, t_s, "hm", None, "multiplier"]
            if shape_idx >= 4:
                m_vals.append(640)
            if shape_idx >= 5:
                m_vals.append("demo")
            if shape_idx >= 6:
                m_vals.append(None)
            conn.execute(f"INSERT INTO sota_contracts VALUES ({','.join('?' * len(m_vals))})", tuple(m_vals))

        if leave_uncheckpointed_wal:
            # MAJOR #5: Produce a REAL non-empty uncheckpointed committed WAL-only row ('c-wal') on disk with 0 open connections!
            import shutil as _sh
            src_tmp = db_path.parent / f".src_wal_{db_path.name}"
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.close()
            _sh.copy2(db_path, src_tmp)
            r_hold = sqlite3.connect(str(src_tmp), isolation_level=None)
            r_hold.execute("PRAGMA journal_mode=WAL")
            r_hold.execute("BEGIN")
            r_hold.execute("SELECT COUNT(*) FROM sota_contracts").fetchone()
            w_wal = sqlite3.connect(str(src_tmp), isolation_level=None)
            w_wal.execute("PRAGMA wal_autocheckpoint=0")
            w_wal.execute("INSERT INTO sota_signals VALUES ('s-wal','USDJPY.sota_ens5_m30_up.v1','USDJPY',30,'UP','wall',9,?,0.58,0.60,'{}','contract_closed',NULL,?,?)", (t_s, t_s, t_s))
            w_vals: list[Any] = ["c-wal", "s-wal", "USDJPY.sota_ens5_m30_up.v1", "USDJPY", 30, "UP", "pw", 100, 182, 182, 82, "won", t_s, t_s, t_s, "hw"]
            if shape_idx >= 2:
                w_vals.append(t_s)
            if shape_idx >= 3:
                w_vals.append("risefall")
            if shape_idx >= 4:
                w_vals.append(None)
            if shape_idx >= 5:
                w_vals.append("demo")
            if shape_idx >= 6:
                w_vals.append("c8d0b13768a4c649")
            w_wal.execute(f"INSERT INTO sota_contracts VALUES ({','.join('?' * len(w_vals))})", tuple(w_vals))
            # Snapshot exact db + non-empty -wal + -shm while r_hold keeps checkpoint blocked!
            for sfx in ("", "-wal", "-shm"):
                sp = Path(f"{src_tmp}{sfx}")
                dp = Path(f"{db_path}{sfx}")
                if sp.exists():
                    _sh.copy2(sp, dp)
            w_wal.close()
            r_hold.close()
            for sfx in ("", "-wal", "-shm"):
                Path(f"{src_tmp}{sfx}").unlink(missing_ok=True)
        else:
            conn.close()

    # Test ALL 6 shapes detect cleanly and adopt cleanly!
    for shape_i in range(1, 7):
        with tempfile.TemporaryDirectory() as td_s:
            root = Path(td_s)
            pw_h = root / "home"
            pw_h.mkdir()
            rt_dir = root / "repo" / "deriv_data" / "runtime"
            (rt_dir / "locks").mkdir(parents=True)
            idx_lock = rt_dir / "locks" / "sota_index.lock"
            idx_lock.write_text("preserve-me\n", encoding="utf-8")
            cdb = rt_dir / "sota_trade_queue_demo.sqlite"
            _build_predecessor_db(cdb, shape_i)
            ro_chk = ex_mod.open_sota_queue_readonly(cdb)
            got_shape = detect_predecessor_shape(ro_chk)
            ro_chk.close()
            assert got_shape.startswith(f"shape{shape_i}_"), f"wrong shape {got_shape} for {shape_i}"

            qdir = root / "new_a" / "new_b" / "quarantine"
            sdir = root / "new_c" / "new_d" / "staged"
            rcpt = _make_receipt(root / "rcpt.json")
            bak_info = prepare_coherent_predecessor_backup(cdb, qdir, durable_ancestor=root)
            preimg = export_legacy_ownership_preimage(qdir)
            assert preimg["backup_sha256"] == bak_info["backup_sha256"]
            proof_p = root / "proof.json"
            proof_p.write_text(
                json.dumps(
                    {
                        "backup_sha256": preimg["backup_sha256"],
                        "account_id": "VRTC123456",
                        "contract_ownership_records": [
                            {"contract_id": c["contract_id"], "account_id": "VRTC123456", "verified_against_venue": True}
                            for c in preimg["contracts"]
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_ad = adopt_legacy_account(
                canonical_db=cdb,
                quarantine_dir=qdir,
                staged_v3_dir=sdir,
                ownership_proof_path=proof_p,
                receipt_path=rcpt,
                account_id="VRTC123456",
                pw_home=pw_h,
                durable_ancestor=root,
            )
            assert res_ad["status"] == "adopted_v3_installed"
            assert idx_lock.read_text(encoding="utf-8") == "preserve-me\n"
            c_new = connect_sota_queue_v3(cdb, expected_account_id="VRTC123456", expected_account_mode="demo")
            c1 = c_new.execute("SELECT signal_close_utc, is_migrated_legacy FROM sota_contracts WHERE contract_id='c1'").fetchone()
            assert c1["signal_close_utc"] == "2026-07-15T14:00:00+00:00" and int(c1["is_migrated_legacy"]) == 1
            if shape_i >= 3:
                cm = c_new.execute("SELECT contract_family, buy_price_cents, payout_cents, sell_price_cents, profit_cents, signal_close_utc FROM sota_contracts WHERE contract_id='c-mult'").fetchone()
                assert cm["contract_family"] == "multiplier" and int(cm["buy_price_cents"]) == 500 and cm["payout_cents"] is None and int(cm["sell_price_cents"]) == 640 and int(cm["profit_cents"]) == 140 and cm["signal_close_utc"] == "2026-07-15T14:00:00+00:00"
            c_new.close()

    # 3. REAL `--adopt-legacy-account` command crash-recovery across EVERY crash point + newly created nested dirs fsync
    #    + single-file v3 dual-dir re-sync + unexpected sidecar hold without unlinking v3!
    for crash_pt in ("after_intent_before_unlink", "mid_canonical_removal", "after_sync_predecessor_removals", "after_rename_before_dir_fsync"):
        with tempfile.TemporaryDirectory() as td_cr:
            root = Path(td_cr)
            pw_h = root / "home"
            pw_h.mkdir()
            rt_dir = root / "repo" / "deriv_data" / "runtime"
            (rt_dir / "locks").mkdir(parents=True)
            idx_lock = rt_dir / "locks" / "sota_index.lock"
            idx_lock.write_text("lock-untouched\n", encoding="utf-8")
            cdb = rt_dir / "sota_trade_queue_demo.sqlite"
            _build_predecessor_db(cdb, 6, leave_uncheckpointed_wal=True)
            # Authentic non-empty uncheckpointed -wal containing committed row 'c-wal'!
            wal_p = Path(f"{cdb}-wal")
            shm_p = Path(f"{cdb}-shm")
            assert wal_p.is_file() and wal_p.stat().st_size > 0, "expected real non-empty uncheckpointed -wal file"
            pre_cdb_sha = hashlib.sha256(cdb.read_bytes()).hexdigest()
            pre_wal_sha = hashlib.sha256(wal_p.read_bytes()).hexdigest()

            qdir = root / "nested_q1" / "nested_q2" / "quarantine"
            sdir = root / "nested_s1" / "nested_s2" / "staged"
            rcpt = _make_receipt(root / "rcpt.json")
            bak_info = prepare_coherent_predecessor_backup(cdb, qdir, durable_ancestor=root)
            # Backup MUST NOT mutate canonical predecessor (.sqlite OR -wal)!
            assert hashlib.sha256(cdb.read_bytes()).hexdigest() == pre_cdb_sha
            assert hashlib.sha256(wal_p.read_bytes()).hexdigest() == pre_wal_sha
            preimg = export_legacy_ownership_preimage(qdir)
            # Assert real uncheckpointed WAL-only row 'c-wal' was captured in coherent backup!
            assert any(c["contract_id"] == "c-wal" for c in preimg["contracts"]), "coherent backup missed uncheckpointed WAL-only row 'c-wal'!"
            proof_p = root / "proof.json"
            proof_p.write_text(
                json.dumps(
                    {
                        "backup_sha256": preimg["backup_sha256"],
                        "account_id": "VRTC123456",
                        "contract_ownership_records": [
                            {"contract_id": c["contract_id"], "account_id": "VRTC123456", "verified_against_venue": True}
                            for c in preimg["contracts"]
                        ],
                    }
                ),
                encoding="utf-8",
            )

            class _SimCrash(RuntimeError):
                pass

            def _hook(pt: str) -> None:
                if pt == crash_pt:
                    raise _SimCrash(pt)

            # Trigger simulated crash in first pass
            try:
                adopt_legacy_account(
                    canonical_db=cdb,
                    quarantine_dir=qdir,
                    staged_v3_dir=sdir,
                    ownership_proof_path=proof_p,
                    receipt_path=rcpt,
                    account_id="VRTC123456",
                    pw_home=pw_h,
                    durable_ancestor=root,
                    crash_hook=_hook,
                )
                raise AssertionError(f"expected _SimCrash at {crash_pt}")
            except _SimCrash:
                pass

            # Now invoke REAL `deriv_sota_executor.main(["--adopt-legacy-account", ...])` to recover from install_intent.json!
            import sota_book_freeze as sbf_mod
            synced_dirs_r: list[str] = []
            orig_qpath = ex_mod.canonical_sota_queue_path
            orig_pwhome = ex_mod.canonical_pw_home
            orig_env = ex_mod.DerivEnv.from_env
            orig_ws_url = ex_mod.request_authenticated_ws_url
            orig_scli = ex_mod.SotaDerivAsyncClient
            orig_fd = ex_mod.fsync_dir
            orig_sbf_fd = sbf_mod.fsync_dir
            orig_proc = ex_mod._check_no_legacy_buyers_proc

            class _OkIdCli:
                def __init__(self, *a: Any, **kw: Any) -> None:
                    pass
                async def __aenter__(self) -> "_OkIdCli":
                    return self
                async def __aexit__(self, *a: Any) -> None:
                    return None
                async def establish_identity(self, **kw: Any) -> int:
                    return 1784124000

            try:
                ex_mod.canonical_sota_queue_path = lambda mode, repo_root=None: cdb  # type: ignore[assignment]
                ex_mod.canonical_pw_home = lambda **kw: pw_h  # type: ignore[assignment]
                ex_mod.DerivEnv.from_env = classmethod(lambda cls: type("E", (), {"account_id": "VRTC123456", "pat": "tok", "app_id": "1089"})())  # type: ignore[assignment]
                ex_mod.request_authenticated_ws_url = lambda env, mode: ("wss://api.derivws.com/trading/v1/options/ws/demo", "options_otp")  # type: ignore[assignment]
                ex_mod.SotaDerivAsyncClient = _OkIdCli  # type: ignore[assignment]
                ex_mod._check_no_legacy_buyers_proc = lambda: None  # type: ignore[assignment]
                def _spy_ex_fd(p: Path) -> None:
                    synced_dirs_r.append(str(p.resolve()))
                    orig_sbf_fd(p)
                ex_mod.fsync_dir = _spy_ex_fd  # type: ignore[assignment]
                sbf_mod.fsync_dir = _spy_ex_fd  # type: ignore[assignment]

                rc_ad = ex_mod.main(
                    [
                        "--adopt-legacy-account",
                        "--account-mode", "demo",
                        "--maintenance-quarantine-dir", str(qdir),
                        "--staged-v3-dir", str(sdir),
                        "--ownership-proof-json", str(proof_p),
                        "--credential-isolation-receipt", str(rcpt),
                    ]
                )
                assert rc_ad == 0
                # Assert BOTH rename directories synced on completion (and nested dirs synced on pre-install retry!)
                assert str(sdir.resolve()) in synced_dirs_r and str(rt_dir.resolve()) in synced_dirs_r
                if crash_pt != "after_rename_before_dir_fsync":
                    assert str((root / "nested_q1").resolve()) in synced_dirs_r
                    assert str((root / "nested_s1").resolve()) in synced_dirs_r
                assert idx_lock.read_text(encoding="utf-8") == "lock-untouched\n"
                assert hashlib.sha256((qdir / "predecessor_coherent_backup.sqlite").read_bytes()).hexdigest() == bak_info["backup_sha256"]

                # On after_rename_before_dir_fsync: also verify unexpected -wal sidecar HOLDS without unlinking installed v3!
                if crash_pt == "after_rename_before_dir_fsync":
                    v3_sha = hashlib.sha256(cdb.read_bytes()).hexdigest()
                    wal_p.write_bytes(b"rogue-wal")
                    _expect_raises(
                        ExecutorError,
                        ex_mod.main,
                        [
                            "--adopt-legacy-account",
                            "--account-mode", "demo",
                            "--maintenance-quarantine-dir", str(qdir),
                            "--staged-v3-dir", str(sdir),
                            "--ownership-proof-json", str(proof_p),
                            "--credential-isolation-receipt", str(rcpt),
                        ],
                    )
                    assert cdb.is_file() and hashlib.sha256(cdb.read_bytes()).hexdigest() == v3_sha
            finally:
                ex_mod.canonical_sota_queue_path = orig_qpath  # type: ignore[assignment]
                ex_mod.canonical_pw_home = orig_pwhome  # type: ignore[assignment]
                ex_mod.DerivEnv.from_env = orig_env  # type: ignore[assignment]
                ex_mod.request_authenticated_ws_url = orig_ws_url  # type: ignore[assignment]
                ex_mod.SotaDerivAsyncClient = orig_scli  # type: ignore[assignment]
                ex_mod.fsync_dir = orig_fd  # type: ignore[assignment]
                sbf_mod.fsync_dir = orig_sbf_fd  # type: ignore[assignment]
                ex_mod._check_no_legacy_buyers_proc = orig_proc  # type: ignore[assignment]


    # 4. BLOCKER #4 extra checks: unexpected extra table rejected by detect_predecessor_shape,
    #    and cross-FS staging (st_dev mismatch) refused BEFORE unlinking canonical DB!
    with tempfile.TemporaryDirectory() as td_ex4:
        root4 = Path(td_ex4)
        extra_db = root4 / "extra_tbl.sqlite"
        _build_predecessor_db(extra_db, 6)
        ec = sqlite3.connect(str(extra_db))
        ec.execute("CREATE TABLE rogue_table (id INTEGER PRIMARY KEY)")
        ec.commit()
        ec.close()
        ro_e = ex_mod.open_sota_queue_readonly(extra_db)
        try:
            _expect_raises(ExecutorError, detect_predecessor_shape, ro_e)
        finally:
            ro_e.close()

        # Cross-FS staging refusal before any unlink
        pw4 = root4 / "home"
        pw4.mkdir()
        rt4 = root4 / "repo" / "deriv_data" / "runtime"
        rt4.mkdir(parents=True)
        cdb4 = rt4 / "sota_trade_queue_demo.sqlite"
        _build_predecessor_db(cdb4, 6)
        qdir4 = root4 / "q4"
        sdir4 = root4 / "s4"
        rcpt4 = _make_receipt(root4 / "rcpt4.json")
        prepare_coherent_predecessor_backup(cdb4, qdir4, durable_ancestor=root4)
        preimg4 = export_legacy_ownership_preimage(qdir4)
        proof4 = root4 / "proof4.json"
        proof4.write_text(
            json.dumps(
                {
                    "backup_sha256": preimg4["backup_sha256"],
                    "account_id": "VRTC123456",
                    "contract_ownership_records": [
                        {"contract_id": c["contract_id"], "account_id": "VRTC123456", "verified_against_venue": True}
                        for c in preimg4["contracts"]
                    ],
                }
            ),
            encoding="utf-8",
        )
        orig_stat = ex_mod.os.stat
        sdir4_str = str(sdir4.resolve())

        def _fake_cross_dev_stat(path_s: Any, *a: Any, **kw: Any):
            st = orig_stat(path_s, *a, **kw)
            if isinstance(path_s, (str, Path)) and str(path_s) == sdir4_str:
                return type("_FakeStat", (), {"st_dev": st.st_dev + 999, "st_size": st.st_size, "st_mode": st.st_mode})()
            return st

        ex_mod.os.stat = _fake_cross_dev_stat  # type: ignore[assignment]
        try:
            _expect_raises(
                ExecutorError,
                adopt_legacy_account,
                canonical_db=cdb4,
                quarantine_dir=qdir4,
                staged_v3_dir=sdir4,
                ownership_proof_path=proof4,
                receipt_path=rcpt4,
                account_id="VRTC123456",
                pw_home=pw4,
                durable_ancestor=root4,
            )
            assert cdb4.is_file(), "canonical DB was unlinked despite cross-FS st_dev refusal!"
        finally:
            ex_mod.os.stat = orig_stat  # type: ignore[assignment]


def test_phase1_prospective_g6_and_preflight() -> None:
    import shutil
    import sqlite3
    from fractions import Fraction
    from deriv_live_pnl_ledger import exact_fraction_bootstrap_ci95
    from deriv_sota_executor import (
        SotaDerivAsyncClient,
        canonical_sota_lock_paths,
        connect_sota_queue_v3,
        create_v3_queue_schema_atomic,
        register_cohort_anchor,
    )
    import vps_preflight as vp_mod

    repo_real = Path(__file__).resolve().parents[1]
    ens30 = load_sota_book("USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real, allow_demo_canary=True)

    # 1. Exact Fraction bootstrap (s[124] + 39*s[125]) / (40 * n * 100) + huge-integer (>2**61) overflow safety (MAJOR #4)!
    profits = [82] * 35 + [-100] * 15
    lo_f, hi_f = exact_fraction_bootstrap_ci95(profits, stake_cents=100, n_boot=5000, seed=7)
    rng_v = np.random.default_rng(7)
    arr_p = np.asarray(profits, dtype=np.int64)
    sums_v = sorted(int(arr_p[rng_v.integers(0, 50, 50)].sum()) for _ in range(5000))
    assert lo_f == Fraction(sums_v[124] + 39 * sums_v[125], 40 * 50 * 100)
    assert hi_f == Fraction(39 * sums_v[4874] + sums_v[4875], 40 * 50 * 100)
    assert lo_f > 0
    big_lo, big_hi = exact_fraction_bootstrap_ci95([2**61] * 10, stake_cents=100, n_boot=100, seed=1)
    assert big_lo == Fraction(2**61, 100) and big_hi == Fraction(2**61, 100)

    # 2. Prospective G6 cohort anchor, boundary-crossing exclusion, contract-spec & POC venue-field checks, canonical DB enforcement!
    with tempfile.TemporaryDirectory() as td_g6:
        root = Path(td_g6)
        pw_h = root / "home"
        pw_h.mkdir()
        rt_dir = root / "repo" / "deriv_data" / "runtime"
        rt_dir.mkdir(parents=True)
        q_db = rt_dir / "sota_trade_queue_demo.sqlite"
        raw_c = sqlite3.connect(str(q_db), isolation_level=None)
        raw_c.execute("PRAGMA foreign_keys=ON")
        raw_c.execute("PRAGMA journal_mode=WAL")
        create_v3_queue_schema_atomic(raw_c, account_id="VRTC123456", account_mode="demo")
        raw_c.close()
        rcpt = root / "rcpt.json"
        rcpt.write_text(
            json.dumps(
                {
                    "schema": "sota-credential-isolation-receipt/v1",
                    "account_id": "VRTC123456",
                    "account_mode": "demo",
                    "legacy_credentials_revoked": True,
                    "dedicated_sota_credentials_provisioned": True,
                    "attested_by": "owner",
                    "attested_utc": "2026-11-25T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        v_reg = 1785000000
        coh_start_ep = v_reg + 3600
        coh_start_iso = datetime.fromtimestamp(coh_start_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Past/equal start refused; future whole-second accepted; exact retry idempotent!
        _expect_raises(
            ExecutorError,
            register_cohort_anchor,
            queue_db=q_db, account_id="VRTC123456", account_mode="demo", book_id=ens30.book_id,
            cohort_start_utc=datetime.fromtimestamp(v_reg, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            venue_time_epoch=v_reg, receipt_path=rcpt, repo_root=repo_real, pw_home=pw_h,
        )
        ra1 = register_cohort_anchor(
            queue_db=q_db, account_id="VRTC123456", account_mode="demo", book_id=ens30.book_id,
            cohort_start_utc=coh_start_iso, venue_time_epoch=v_reg, receipt_path=rcpt, repo_root=repo_real, pw_home=pw_h,
        )
        assert ra1["status"] == "registered"
        ra2 = register_cohort_anchor(
            queue_db=q_db, account_id="VRTC123456", account_mode="demo", book_id=ens30.book_id,
            cohort_start_utc=coh_start_iso, venue_time_epoch=v_reg + 10, receipt_path=rcpt, repo_root=repo_real, pw_home=pw_h,
        )
        assert ra2["status"] == "idempotent_existing_anchor"

        conn = connect_sota_queue_v3(q_db, expected_account_id="VRTC123456", expected_account_mode="demo")
        # Insert 1 boundary-crossing contract (started BEFORE cohort_start_ep, closed AFTER!) -> MUST be excluded!
        bc_start = coh_start_ep - 600
        bc_close = datetime.fromtimestamp(coh_start_ep + 1200, tz=timezone.utc).isoformat()
        bc_sig = datetime.fromtimestamp(bc_start - 2, tz=timezone.utc).isoformat()
        conn.execute("INSERT INTO sota_signals VALUES ('sig-bc',?,'USDJPY',30,'UP','wall',0,?,0.58,0.60,'{}','bought',NULL,'c-bc',NULL,?,?)", (ens30.book_id, bc_sig, bc_sig, bc_sig))
        conn.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, venue_terminal_status, venue_underlying_symbol, venue_contract_type,
                signal_close_utc, status, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-bc','sig-bc',?,?,'VRTC123456','demo','USDJPY',30,'UP','risefall',0,0,100,182,0,-100,1,?,?,'lost','frxUSDJPY','CALL',?,'lost',?,?,?)
            """,
            (ens30.book_id, ens30.content_id, bc_start, bc_start + 1800, bc_sig, bc_sig, bc_close, bc_close),
        )
        # Insert 52 clean prospective settled contracts (38 wins, 14 losses -> strong positive CI95!)
        for k in range(52):
            s_ep = coh_start_ep + k * 3600 + 2
            e_ep = s_ep + 1800
            sig_iso = datetime.fromtimestamp(s_ep - 2, tz=timezone.utc).isoformat()
            cl_iso = datetime.fromtimestamp(e_ep, tz=timezone.utc).isoformat()
            is_win = (k % 4) != 0
            st_k = "won" if is_win else "lost"
            sp_k = 182 if is_win else 0
            pf_k = 82 if is_win else -100
            conn.execute("INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',?, ?,0.58,0.60,'{}','bought',NULL,?,NULL,?,?)", (f"sg-{k}", ens30.book_id, "USDJPY", 30, "UP", k, sig_iso, f"cg-{k}", sig_iso, sig_iso))
            conn.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, venue_terminal_status, venue_underlying_symbol, venue_contract_type,
                    signal_close_utc, status, opened_utc, closed_utc, updated_utc
                ) VALUES (?,?,?,?,'VRTC123456','demo','USDJPY',30,'UP','risefall',0,0,100,182,?,?,1,?,?,?,'frxUSDJPY','CALL',?,?,?, ?,?)
                """,
                (f"cg-{k}", f"sg-{k}", ens30.book_id, ens30.content_id, sp_k, pf_k, s_ep, e_ep, st_k, sig_iso, st_k, sig_iso, cl_iso, cl_iso),
            )
        eval_iso = datetime.fromtimestamp(coh_start_ep + 60 * 3600, tz=timezone.utc).isoformat()

        rep_ok = summarize_settled_queue(
            q_db,
            min_settled_for_promotion=50,
            book_id=ens30.book_id,
            repo_root=repo_real,
            require_registered_book=True,
            cohort_start_utc=coh_start_iso,
            expected_account_id="VRTC123456",
            expected_stake_usd="1.00",
            eval_now_utc=eval_iso,
            canonical_db_path=q_db,
            enforce_canonical_db=True,
        )
        assert rep_ok["promotion_eligible"] is True and rep_ok["settled_contracts"] == 52 and rep_ok["by_book"][ens30.book_id]["n"] == 52
        assert rep_ok["by_book"][ens30.book_id]["excluded_pre_anchor"] == 1

        # Non-canonical diagnostic DB path MUST return promotion_eligible: False!
        rep_noncanon = summarize_settled_queue(
            q_db,
            min_settled_for_promotion=50,
            book_id=ens30.book_id,
            repo_root=repo_real,
            cohort_start_utc=coh_start_iso,
            expected_account_id="VRTC123456",
            expected_stake_usd="1.00",
            eval_now_utc=eval_iso,
            canonical_db_path=root / "other.sqlite",
            enforce_canonical_db=True,
        )
        assert rep_noncanon["promotion_eligible"] is False and "non_canonical_db_diagnostic_only" in rep_noncanon["reasons"]

        # Corrupt ONE contract's venue_contract_type ('PUT' != 'CALL') -> MUST refuse promotion!
        conn.execute("UPDATE sota_contracts SET venue_contract_type='PUT' WHERE contract_id='cg-0'")
        rep_bad_poc = summarize_settled_queue(
            q_db,
            min_settled_for_promotion=50,
            book_id=ens30.book_id,
            repo_root=repo_real,
            cohort_start_utc=coh_start_iso,
            expected_account_id="VRTC123456",
            expected_stake_usd="1.00",
            eval_now_utc=eval_iso,
            canonical_db_path=q_db,
            enforce_canonical_db=True,
        )
        assert rep_bad_poc["promotion_eligible"] is False
        assert any("venue_symbol_or_contract_type_mismatch" in r for r in rep_bad_poc["reasons"])
        conn.close()

        # BLOCKER #5: CLI --db --book-id WITHOUT cohort args MUST NOT promote retrospective data!
        import deriv_live_pnl_ledger as pnl_mod
        import io as _io
        from contextlib import redirect_stdout
        buf_cli = _io.StringIO()
        with redirect_stdout(buf_cli):
            rc_pnl = pnl_mod.main(["--db", str(q_db), "--book-id", ens30.book_id])
        assert rc_pnl == 0
        cli_rep = json.loads(buf_cli.getvalue())
        assert cli_rep["promotion_eligible"] is False

        # 3. vps_preflight.py negative & positive controls:
        #    - Mutually exclusive --offline-only + --live-smoke -> RC 2
        assert vp_mod.main(["--offline-only", "--live-smoke"]) == 2
        #    - Fixture flags refused on --live-smoke and on deriv_sota_executor.py!
        assert vp_mod.main(["--live-smoke", "--fixture-home", str(pw_h), "--fixture-repo-root", str(root / "repo")]) == 2
        import deriv_sota_executor as ex_mod
        _expect_raises(ExecutorError, ex_mod.main, ["--run", "--fixture-home", str(pw_h), "--fixture-repo-root", str(root / "repo")])
        #    - Fixture root pointing at real repo -> refused!
        #    - BLOCKER #1: Omitting --phase1-policy STILL enforces Phase 1 admission, AND empty --fixture-home "" is refused!
        import os
        orig_acct = os.environ.get("DERIV_ACCOUNT_ID")
        try:
            os.environ["DERIV_ACCOUNT_ID"] = "VRTC123456"
            assert vp_mod.main(["--offline-only", "--account-mode", "demo", "--book-ids", "USDJPY.sota_ens5_m30_up.v1"]) != 0
            assert vp_mod.main(
                [
                    "--offline-only", "--fixture-home", "", "--fixture-repo-root", str(root / "repo"),
                    "--allow-unprovisioned-queue", "--account-mode", "demo", "--book-ids", "USDJPY.sota_ens5_m30_up.v1",
                ]
            ) != 0
            rc_real_ref = vp_mod.main(
                [
                    "--offline-only", "--phase1-policy", "--require-explicit-book-ids",
                    "--fixture-home", str(pw_h), "--fixture-repo-root", str(repo_real),
                    "--account-mode", "demo", "--book-ids", "USDJPY.sota_ens5_m30_up.v1",
                    "--queue-db", str(repo_real / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"),
                    "--credential-isolation-receipt", str(rcpt),
                ]
            )
            assert rc_real_ref != 0

            # Valid disposable fixture root with copied books & bound v3 DB passes --offline-only;
            # sota_activation.hold present fails; missing DB with --allow-unprovisioned-queue passes!
            fix_repo = root / "repo"
            (fix_repo / "books").mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo_real / "books" / "SOTA_INDEX.json", fix_repo / "books" / "SOTA_INDEX.json")
            for b_id in ("USDJPY.sota_ens5_m30_up.v1", "USDJPY.sota_ens5_m15_up.v1"):
                shutil.copytree(repo_real / "books" / b_id, fix_repo / "books" / b_id, symlinks=False)
            base_argv = [
                "--offline-only", "--phase1-policy", "--require-explicit-book-ids",
                "--fixture-home", str(pw_h), "--fixture-repo-root", str(fix_repo),
                "--account-mode", "demo",
                "--book-ids", "USDJPY.sota_ens5_m30_up.v1,USDJPY.sota_ens5_m15_up.v1",
                "--stake", "1.0", "--max-stake-usd", "5.0", "--max-daily-loss-usd", "25.0", "--max-drawdown-usd", "50.0",
                "--max-open-contracts", "3", "--max-usd-factor-open", "3", "--max-jpy-factor-open", "3",
                "--absolute-breakeven-ceiling", "0.60", "--ev-margin", "0.005", "--max-buy-dispatch-delay-s", "4.0",
                "--queue-db", str(q_db), "--log-dir", str(root / "logs"),
                "--credential-isolation-receipt", str(rcpt),
            ]
            import contextlib as _ctx_m
            import io as _io_m
            buf_bound = _io_m.StringIO()
            with _ctx_m.redirect_stdout(buf_bound):
                assert vp_mod.main(base_argv) == 0
            out_bound = buf_bound.getvalue()
            assert "VRTC123456" not in out_bound and "account_id_sha256" in out_bound and "bound_account_sha256" in out_bound
            # sota_activation.hold present MUST refuse!
            locks_fx = canonical_sota_lock_paths(q_db, pw_home=pw_h)
            locks_fx["hold"].parent.mkdir(parents=True, exist_ok=True)
            locks_fx["hold"].write_text("hold\n", encoding="utf-8")
            assert vp_mod.main(base_argv) != 0
            locks_fx["hold"].unlink()
            # Missing DB with --allow-unprovisioned-queue passes inside validated fixture root!
            q_db.unlink()
            assert vp_mod.main(base_argv) != 0
            assert vp_mod.main(base_argv + ["--allow-unprovisioned-queue"]) == 0

            # End-to-end 3-book --offline-only preflight under single_host_units_masked + VRTC_FROM_ENV
            shutil.copytree(
                repo_real / "books" / "USDJPY.sota_stack05_m30_up.v1",
                fix_repo / "books" / "USDJPY.sota_stack05_m30_up.v1",
                symlinks=False,
            )
            masked_dir = pw_h / ".config" / "systemd" / "user"
            masked_dir.mkdir(parents=True, exist_ok=True)
            for u_name in ex_mod.LEGACY_MASKED_UNIT_NAMES:
                (masked_dir / u_name).symlink_to("/dev/null")
            rcpt_masked = root / "rcpt_masked_preflight.json"
            rcpt_masked.write_text(
                json.dumps({
                    "schema": "sota-credential-isolation-receipt/v1",
                    "credential_isolation_mode": ex_mod.CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED,
                    "account_id": ex_mod.DEMO_ENV_ACCOUNT_SENTINEL,
                    "account_mode": "demo",
                    "legacy_credentials_revoked": False,
                    "legacy_units_masked": list(ex_mod.LEGACY_MASKED_UNIT_NAMES),
                    "attested_by": "owner_demo",
                    "attested_utc": "2026-11-26T18:22:00Z",
                }),
                encoding="utf-8",
            )
            masked_argv = [
                "--offline-only", "--phase1-policy", "--require-explicit-book-ids", "--enforce-3book-cutover",
                "--allow-unprovisioned-queue",
                "--fixture-home", str(pw_h), "--fixture-repo-root", str(fix_repo),
                "--account-mode", "demo",
                "--book-ids", "USDJPY.sota_ens5_m30_up.v1,USDJPY.sota_stack05_m30_up.v1,USDJPY.sota_ens5_m15_up.v1",
                "--stake", "1.0", "--max-stake-usd", "5.0", "--max-daily-loss-usd", "25.0", "--max-drawdown-usd", "50.0",
                "--max-open-contracts", "3", "--max-usd-factor-open", "3", "--max-jpy-factor-open", "3",
                "--absolute-breakeven-ceiling", "0.60", "--ev-margin", "0.005", "--max-buy-dispatch-delay-s", "4.0",
                "--queue-db", str(q_db), "--log-dir", str(root / "logs"),
                "--credential-isolation-receipt", str(rcpt_masked),
            ]
            import contextlib as _ctx_m
            import io as _io_m
            buf_masked = _io_m.StringIO()
            with _ctx_m.redirect_stdout(buf_masked):
                rc_m = vp_mod.main(masked_argv)
            assert rc_m == 0
            out_m = buf_masked.getvalue()
            assert "VRTC123456" not in out_m and "account_id_sha256" in out_m
            # Removing one /dev/null mask symlink MUST fail preflight immediately!
            (masked_dir / ex_mod.LEGACY_MASKED_UNIT_NAMES[0]).unlink()
            assert vp_mod.main(masked_argv) != 0
        finally:
            if orig_acct is None:
                os.environ.pop("DERIV_ACCOUNT_ID", None)
            else:
                os.environ["DERIV_ACCOUNT_ID"] = orig_acct

    # 4. --live-smoke negative test: valid-shaped m30 proposal at 1.7799999999 FAILS with 0 buy/sell frames + wall timeout!
    async def _run_smoke_1779_and_timeout() -> None:
        class _SmokeWS:
            def __init__(self, delay_s: float = 0.0) -> None:
                self.delay_s = delay_s
                self.inbox: asyncio.Queue[str] = asyncio.Queue()
                self.raw_sent: list[str] = []

            async def send(self, text: str) -> None:
                self.raw_sent.append(text)
                req = json.loads(text)
                if self.delay_s > 0 and "proposal" in req:
                    await asyncio.sleep(self.delay_s)
                rid = req["req_id"]
                if "balance" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "balance": {"loginid": "VRTC123456", "currency": "USD"}}))
                elif "time" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "time": 1784124000}))
                elif "proposal" in req:
                    # Emit exact literal JSON token 1.7799999999 (below 1.78!)
                    await self.inbox.put(f'{{"req_id": {rid}, "proposal": {{"id": "p-1779", "ask_price": 1.0, "payout": 1.7799999999, "currency": "USD"}}}}')

            async def recv(self) -> str:
                return await self.inbox.get()

            async def close(self) -> None:
                return None

        ws_1779 = _SmokeWS(delay_s=0.0)
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_1779,
        ) as cli_sm:
            sm_res = await vp_mod.run_network_proposal_smoke(
                "demo", [ens30], 1.0, client_override=cli_sm, transport_kind_override="options_otp", pace_s=0.0
            )
            assert len(sm_res) == 1
            assert sm_res[0]["proposal_received"] is True
            assert sm_res[0]["gate_passed_at_floor"] is False
            assert sm_res[0]["smoke_passed"] is False
            assert sm_res[0]["gate_reason"] == "payout_below_exact_rational_floor"
            assert sm_res[0]["row_calibrated_evidence"] is False
            assert sm_res[0]["decision5_satisfied"] is False
            assert not any('"buy"' in s or '"sell"' in s for s in ws_1779.raw_sent)

        # MAJOR #3: Missing "currency" in proposal MUST be rejected!
        class _NoCcyWS(_SmokeWS):
            async def send(self, text: str) -> None:
                self.raw_sent.append(text)
                req = json.loads(text)
                rid = req["req_id"]
                if "balance" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "balance": {"loginid": "VRTC123456", "currency": "USD"}}))
                elif "time" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "time": 1784124000}))
                elif "proposal" in req:
                    await self.inbox.put(f'{{"req_id": {rid}, "proposal": {{"id": "p-noccy", "ask_price": 1.0, "payout": 1.82}}}}')

        ws_noccy = _NoCcyWS()
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_noccy,
        ) as cli_nc:
            sm_nc = await vp_mod.run_network_proposal_smoke(
                "demo", [ens30], 1.0, client_override=cli_nc, transport_kind_override="options_otp", pace_s=0.0
            )
            assert sm_nc[0]["smoke_passed"] is False and sm_nc[0]["gate_reason"] == "missing_or_non_usd_proposal_currency"

        # Bounded wall timeout (--smoke-timeout-s) covering BOTH slow proposal AND slow OTP!
        ws_slow = _SmokeWS(delay_s=2.0)
        async with SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_slow,
        ) as cli_sl:
            try:
                await vp_mod.run_network_proposal_smoke(
                    "demo", [ens30], 1.0, smoke_timeout_s=0.15, client_override=cli_sl, transport_kind_override="options_otp", pace_s=0.0
                )
                raise AssertionError("expected asyncio.TimeoutError on bounded smoke_timeout_s")
            except asyncio.TimeoutError:
                pass

        # OTP hang timeout check (verify outer wait_for bounds request_authenticated_ws_url!)
        orig_non_us = vp_mod.assert_non_us_deriv_host
        orig_req_ws2 = vp_mod.request_authenticated_ws_url
        orig_val2 = vp_mod.validate_account_mode
        import time as _tm
        try:
            vp_mod.assert_non_us_deriv_host = lambda *a, **kw: None  # type: ignore[assignment]
            vp_mod.validate_account_mode = lambda **kw: None  # type: ignore[assignment]
            def _slow_otp(env_o: Any, mode_o: str):
                _tm.sleep(0.5)
                return ("wss://api.derivws.com/trading/v1/options/ws/demo", "options_otp")
            vp_mod.request_authenticated_ws_url = _slow_otp  # type: ignore[assignment]
            from deriv_client import DerivEnv as _DE
            try:
                await vp_mod.run_network_proposal_smoke(
                    "demo", [ens30], 1.0, smoke_timeout_s=0.1, env_override=_DE(app_id="1089", pat="tok", account_id="VRTC123456"), pace_s=0.0
                )
                raise AssertionError("expected asyncio.TimeoutError on hung OTP")
            except asyncio.TimeoutError:
                pass
        finally:
            vp_mod.assert_non_us_deriv_host = orig_non_us  # type: ignore[assignment]
            vp_mod.request_authenticated_ws_url = orig_req_ws2  # type: ignore[assignment]
            vp_mod.validate_account_mode = orig_val2  # type: ignore[assignment]

    asyncio.run(_run_smoke_1779_and_timeout())


def test_phase1_portfolio_replay_fixtures_a_to_f() -> None:
    from replay_sota_portfolio import (
        PATH_YEARS,
        PAYOUT_POLICY,
        compute_pareto_flags,
        reduce_scenario_paths,
        simulate_path_events,
    )

    # Fixture A: initial_cash=2.0, cap=1, flat_1usd, R=1.82
    fa = simulate_path_events(
        [(0, 0, 1800, 0, 1.82), (0, 2, 900, 1, 1.82), (1800, 2, 900, 1, 1.82)],
        max_open_cap=1,
        sizing_family="flat",
        initial_cash=2.0,
        path_years=PATH_YEARS,
    )
    assert fa["trades"] == 2 and fa["wins"] == 1 and fa["skipped_cap"] == 1 and fa["skipped_cash"] == 0
    assert abs(fa["final_cash"] - 1.82) < 1e-12 and fa["ruined"] is False and abs(fa["path_max_dd"] - 0.5) < 1e-12
    assert abs(fa["path_log_growth"] - (-0.2911012029031342)) < 1e-12

    # Fixture B: 3rd event win=0 -> ruined
    fb = simulate_path_events(
        [(0, 0, 1800, 0, 1.82), (0, 2, 900, 1, 1.82), (1800, 2, 900, 0, 1.82)],
        max_open_cap=1,
        sizing_family="flat",
        initial_cash=2.0,
        path_years=PATH_YEARS,
    )
    assert fb["final_cash"] == 0.0 and fb["ruined"] is True and fb["path_max_dd"] == 1.0 and fb["path_log_growth"] is None
    rb = reduce_scenario_paths(["0_1"], [fb])
    assert rb["status"] == "ruined" and rb["any_ruined"] is True and rb["pareto_efficient"] is False

    # Fixture C: initial_cash=1.0, cap=2, flat_1usd -> cash debited at admission, 2nd event skipped_cash
    fc = simulate_path_events(
        [(0, 0, 1800, 0, 1.82), (60, 2, 900, 1, 1.82)],
        max_open_cap=2,
        sizing_family="flat",
        initial_cash=1.0,
        path_years=PATH_YEARS,
    )
    assert fc["trades"] == 1 and fc["skipped_cash"] == 1 and fc["final_cash"] == 0.0 and fc["ruined"] is True

    # Fixture D: empty intersection -> status="empty_intersection", any_ruined=False
    rd = reduce_scenario_paths([], [])
    assert rd["status"] == "empty_intersection" and rd["any_ruined"] is False and rd["n_paths"] == 0 and rd["pareto_efficient"] is False

    # Fixture E: direct (p10_g, p90_dd) Pareto + cross-multiplier dominance in "kelly" + cross-family isolation ("flat" vs "kelly")!
    def _sc(p10: float, dd90: float, fam: str = "kelly", mult: float | None = 0.20) -> dict[str, Any]:
        return {
            "status": "ok",
            "path_ids": ["0_1"],
            "payout_policy": [list(x) for x in PAYOUT_POLICY],
            "sizing_family": fam,
            "kelly_multiplier": mult,
            "scope": "certified_phase1",
            "p10_g": p10,
            "p90_dd": dd90,
        }

    fe_sc = [
        _sc(0.20, 0.10, "kelly", 0.15),
        _sc(0.15, 0.12, "kelly", 0.20),  # dominated by kelly 0.15 across multipliers!
        _sc(0.25, 0.15, "kelly", 0.25),
        _sc(0.20, 0.10, "kelly", 0.20),  # tie -> stays True!
        _sc(0.05, 0.50, "flat", None),   # isolated in "flat" -> NOT dominated by "kelly"!
    ]
    assert compute_pareto_flags(fe_sc) == [True, False, True, True, True]

    # Fixture F: 5-path aggregation rejecting mean-growth or worst-DD substitutes!
    s1_paths = [
        {"ruined": False, "path_log_growth": g, "path_max_dd": d}
        for g, d in zip([0.05, 0.50, 0.50, 0.50, 0.50], [0.10, 0.10, 0.10, 0.10, 0.50])
    ]
    s2_paths = [
        {"ruined": False, "path_log_growth": g, "path_max_dd": d}
        for g, d in zip([0.25, 0.30, 0.30, 0.30, 0.30], [0.35, 0.35, 0.35, 0.35, 0.35])
    ]
    pids5 = ["0_1", "0_2", "0_3", "0_4", "0_5"]
    rs1 = reduce_scenario_paths(pids5, s1_paths)
    rs2 = reduce_scenario_paths(pids5, s2_paths)
    assert abs(rs1["p10_g"] - 0.23) < 1e-12 and abs(rs1["mean_g"] - 0.41) < 1e-12 and abs(rs1["p90_dd"] - 0.34) < 1e-12 and abs(rs1["worst_path_max_dd"] - 0.50) < 1e-12
    assert abs(rs2["p10_g"] - 0.27) < 1e-12 and abs(rs2["mean_g"] - 0.29) < 1e-12 and abs(rs2["p90_dd"] - 0.35) < 1e-12 and abs(rs2["worst_path_max_dd"] - 0.35) < 1e-12
    for obj in (rs1, rs2):
        obj["path_ids"] = pids5
        obj["payout_policy"] = [list(x) for x in PAYOUT_POLICY]
        obj["sizing_family"] = "kelly"
        obj["scope"] = "certified_phase1"
    assert compute_pareto_flags([rs1, rs2]) == [True, True]


def test_portfolio_mvt_validator_and_options_proposal_ccy() -> None:
    import contextlib as _ctx_v
    import inspect as _insp_v
    import io as _io_v
    import os as _os_v
    import shutil as _sh_v
    import sqlite3 as _sq_v
    import deriv_live_pnl_ledger as pnl_mod
    import deriv_sota_executor as ex_mod
    import vps_preflight as vp_mod

    # 1. Options v1 proposal omitting top-level currency passes when echo_req.currency == "USD",
    #    while explicit null, missing both, non-USD, padded, or conflicting currency in EITHER fails closed
    #    in BOTH fixed-payout and multiplier branches!
    from types import SimpleNamespace as _SNS
    repo_real = Path(__file__).resolve().parents[1]
    ens30 = load_sota_book("USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real, allow_demo_canary=True)
    mult_bk = _SNS(
        book_id="USDJPY.test_mult.v1", pair="USDJPY", horizon_minutes=30, allowed_sides=("UP",),
        contract_family="multiplier", ev_floors={"UP": 0.15}, payout_edge_margin=0.005,
        certified_commission_frac=0.0, max_commission_frac=0.20, min_stop_out_rel_dist=0.0008,
    )
    ok_opt = vp_mod.evaluate_live_smoke_proposal_result(
        ens30, {"id": "p-opt-1", "ask_price": "1.00", "payout": "1.82"}, echo_req={"currency": "USD"},
    )
    assert ok_opt["smoke_passed"] is True and ok_opt["gate_reason"] is None
    for bad_prop, bad_echo in (
        ({"id": "p-2", "ask_price": "1.00", "payout": "1.82"}, None),
        ({"id": "p-2b", "ask_price": "1.00", "payout": "1.82", "currency": "USD"}, None),
        ({"id": "p-3", "ask_price": "1.00", "payout": "1.82", "currency": None}, {"currency": "USD"}),
        ({"id": "p-4", "ask_price": "1.00", "payout": "1.82", "currency": "USD"}, {"currency": "EUR"}),
        ({"id": "p-5", "ask_price": "1.00", "payout": "1.82", "currency": "EUR"}, {"currency": "USD"}),
        ({"id": "p-6", "ask_price": "1.00", "payout": "1.82"}, {"currency": " usd "}),
    ):
        r_bad_rf = vp_mod.evaluate_live_smoke_proposal_result(ens30, bad_prop, echo_req=bad_echo)
        assert r_bad_rf["smoke_passed"] is False and r_bad_rf["gate_reason"] == "missing_or_non_usd_proposal_currency", (bad_prop, bad_echo, r_bad_rf)
        mp = {"id": "m-1", "ask_price": "10.00", "spot": "150.00", "commission": "0.10", "limit_order": {"stop_out": {"value": "149.00"}}}
        if "currency" in bad_prop:
            mp["currency"] = bad_prop["currency"]
        r_bad_m = vp_mod.evaluate_live_smoke_proposal_result(mult_bk, mp, echo_req=bad_echo)
        assert r_bad_m["smoke_passed"] is False and r_bad_m["gate_reason"] == "missing_or_non_usd_proposal_currency", (bad_prop, bad_echo, r_bad_m)
    # Multiplier accepts omitted prop currency + exact USD echo_req
    r_ok_m = vp_mod.evaluate_live_smoke_proposal_result(
        mult_bk, {"id": "m-ok", "ask_price": "10.00", "spot": "150.00", "commission": "0.10", "limit_order": {"stop_out": {"value": "149.00"}}},
        echo_req={"currency": "USD"},
    )
    assert r_ok_m["smoke_passed"] is True and r_ok_m["gate_reason"] is None

    # Malformed non-dict echo_req in proposal response MUST fail closed!
    class _BadEchoClient:
        allow_buy = False
        expected_account_id = "VRTC999999"
        def is_identity_verified(self) -> bool:
            return True
        async def request_proposal(self, *_a, **_kw):
            return {"proposal": {"id": "p-mal-echo", "ask_price": "1.00", "payout": "1.82", "currency": "USD"}, "echo_req": "malformed"}
    bad_echo_res = asyncio.run(vp_mod.run_network_proposal_smoke("demo", [ens30], 1.0, client_override=_BadEchoClient(), pace_s=0.0))
    assert bad_echo_res[0]["smoke_passed"] is False and bad_echo_res[0]["gate_reason"] == "missing_or_non_usd_proposal_currency"

    # Preflight run_network_proposal_smoke MUST NOT leak raw exception / secret text
    class _SecretErrClient:
        allow_buy = False
        expected_account_id = "VRTC999999"
        def is_identity_verified(self) -> bool:
            return True
        async def request_proposal(self, *_a, **_kw):
            raise RuntimeError("venue rejected secret_pat_LEAK_999 for VRTC999999")
    err_smoke = asyncio.run(vp_mod.run_network_proposal_smoke("demo", [ens30], 1.0, client_override=_SecretErrClient(), pace_s=0.0))
    assert err_smoke[0]["smoke_passed"] is False and "secret_pat_LEAK_999" not in json.dumps(err_smoke) and err_smoke[0]["error"] == "proposal_request_failed"

    # 2. Pure path-wise Wald SPRT & Payout Horizon Parity math checks
    s_acc = pnl_mod.evaluate_wald_sprt(14, 14, p0=0.50, p1=0.625, alpha=0.05, beta=0.10, outcomes=[True] * 14)
    assert s_acc["status"] == "ACCEPT_H1" and s_acc["min_consecutive_wins_to_accept"] == 0 and s_acc["stopped_at_n"] == 13
    # Path-wise stopping: 8 losses cross ln_b -> permanently REJECT_TO_H0 even if 24 wins follow!
    s_path_rej = pnl_mod.evaluate_wald_sprt(0, 0, p0=0.50, p1=0.625, alpha=0.05, beta=0.10, outcomes=[False] * 8 + [True] * 24)
    assert s_path_rej["status"] == "REJECT_TO_H0" and s_path_rej["stopped_at_n"] == 8
    s_cont = pnl_mod.evaluate_wald_sprt(5, 8, p0=0.50, p1=0.625, alpha=0.05, beta=0.10, outcomes=[True]*5 + [False]*3)
    assert s_cont["status"] == "CONTINUE" and s_cont["min_consecutive_wins_to_accept"] >= 1

    # Exact identical-payout floor check (30 identical 1.76 MUST pass 1.76 floor with zero float drift!)
    pay_176 = pnl_mod.evaluate_payout_horizon_parity([1.76] * 30, min_payout_ratio=1.76, min_fills=15)
    assert pay_176["passed"] is True and pay_176["ratio_ci99_lo"] == 1.76
    pay_low = pnl_mod.evaluate_payout_horizon_parity([1.70] * 20, min_payout_ratio=1.76, min_fills=15)
    assert pay_low["passed"] is False
    pay_few = pnl_mod.evaluate_payout_horizon_parity([1.82] * 14, min_payout_ratio=1.78, min_fills=15)
    assert pay_few["passed"] is False

    # 3. End-to-end read-only evaluate_portfolio_mvt across all 4 verdicts + redaction!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pw_h = root / "home"
        q_db = root / "repo" / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        q_db.parent.mkdir(parents=True, exist_ok=True)
        log_d = root / "logs"
        log_d.mkdir(parents=True, exist_ok=True)
        rcpt = root / "rcpt.json"
        rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": "DMO99887766",
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-11-26T18:00:00Z",
            }),
            encoding="utf-8",
        )
        fur = root / "fur.json"
        fur.write_text(
            json.dumps({"schema": "sota-first-use-record/v1", "account_id": "DMO99887766", "account_mode": "demo"}),
            encoding="utf-8",
        )
        ex_mod.init_v3_queue_first_use(
            queue_db=q_db, account_id="DMO99887766", account_mode="demo",
            first_use_record_path=fur, receipt_path=rcpt, pw_home=pw_h,
        )
        coh_start = "2026-11-26T20:05:00Z"
        coh_ep = 1795723500
        for bid in pnl_mod.DEFAULT_PHASE1_PORTFOLIO_BOOKS:
            ex_mod.register_cohort_anchor(
                queue_db=q_db, account_id="DMO99887766", account_mode="demo",
                book_id=bid, cohort_start_utc=coh_start, venue_time_epoch=coh_ep - 300,
                receipt_path=rcpt, repo_root=repo_real, pw_home=pw_h,
            )

        # 3a. Empty anchored queue -> HOLD_COLLECTING & zero raw account ID leak!
        r_empty = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-01T00:00:00Z", log_dir=log_d,
        )
        assert r_empty["verdict"] == "HOLD_COLLECTING"
        assert r_empty["live_trading_authorized"] is False
        assert "DMO99887766" not in json.dumps(r_empty) and str(r_empty["account_id_sha256"]).startswith("sha256:")

        # Helper to insert clean settled post-anchor fills
        reg_books = {b: load_sota_book(b, repo_root=repo_real, allow_demo_canary=True) for b in pnl_mod.DEFAULT_PHASE1_PORTFOLIO_BOOKS}
        def _insert_fills(specs: list[tuple[str, int, int, bool]]) -> None:
            conn = ex_mod.connect_sota_queue_v3(q_db, expected_account_id="DMO99887766", expected_account_mode="demo")
            try:
                conn.execute("BEGIN IMMEDIATE")
                for idx_f, (bid, offset_s, payout_cents, won) in enumerate(specs):
                    bk = reg_books[bid]
                    v_st = coh_ep + offset_s
                    v_en = v_st + bk.horizon_minutes * 60
                    sc_iso = datetime.fromtimestamp(v_st - 2, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    op_iso = datetime.fromtimestamp(v_st, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    cl_iso = datetime.fromtimestamp(v_en, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    sid = f"sig-{bid}-{idx_f}-{v_st}"
                    cid = f"con-{bid}-{idx_f}-{v_st}"
                    sp = payout_cents if won else 0
                    pf = sp - 100
                    st = "won" if won else "lost"
                    conn.execute(
                        "INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',0,?,0.58,0.62,'{}','bought',NULL,?,NULL,?,?)",
                        (sid, bid, "USDJPY", bk.horizon_minutes, "UP", sc_iso, cid, op_iso, cl_iso),
                    )
                    conn.execute(
                        """
                        INSERT INTO sota_contracts (
                            contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                            pair, horizon_minutes, side, contract_family, is_migrated_legacy,
                            cost_unknown, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                            stake_authoritative, venue_start_epoch, venue_end_epoch, venue_terminal_status,
                            venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                            opened_utc, closed_utc, updated_utc
                        ) VALUES (?,?,?,?,?,?,?,?,'UP','risefall',0,0,100,?,?,?,1,?,?,?,'frxUSDJPY','CALL',?,?,?,?,?)
                        """,
                        (cid, sid, bid, bk.content_id, "DMO99887766", "demo", "USDJPY", bk.horizon_minutes,
                         payout_cents, sp, pf, v_st, v_en, st, sc_iso, st, op_iso, cl_iso, cl_iso),
                    )
                conn.execute("COMMIT")
            finally:
                conn.close()

        # 3b. Insert 15 NON-OVERLAPPING m15 fills (12W/3L @ 1.80) followed by 15 NON-OVERLAPPING m30 fills (12W/3L @ 1.82)
        #     PLUS 2 intentionally overlapping stack05 fills that MUST be excluded from independent Bernoulli inference!
        fills_30: list[tuple[str, int, int, bool]] = []
        for i in range(15):
            fills_30.append(("USDJPY.sota_ens5_m15_up.v1", 3600 * (i + 1), 180, i < 12))
        for i in range(15):
            fills_30.append(("USDJPY.sota_ens5_m30_up.v1", 3600 * 20 + 7200 * (i + 1), 182, i < 12))
        # Add 2 cross-book overlapping wins inside m30 windows -> counted in accounting (32), excluded from independent (30)!
        fills_30.append(("USDJPY.sota_stack05_m30_up.v1", 3600 * 20 + 7200 * 1 + 60, 182, True))
        fills_30.append(("USDJPY.sota_stack05_m30_up.v1", 3600 * 20 + 7200 * 2 + 60, 182, True))
        _insert_fills(fills_30)
        # Write adversarial JSONL with non-object lines and a fake account ID as event name -> MUST be bucketed to other_events!
        (log_d / "adv.jsonl").write_text('null\n[]\n{"event":"DMO99887766"}\n{"event":"buy_confirmed"}\n', encoding="utf-8")
        # Verify ZERO WAL/SHM sidecar creation in DB dir during read-only MVT evaluation!
        db_dir_before = sorted(_os_v.listdir(q_db.parent))
        r_ready = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert sorted(_os_v.listdir(q_db.parent)) == db_dir_before
        assert "DMO99887766" not in json.dumps(r_ready)
        assert r_ready["log_dir_canonical"] is True
        assert r_ready["pillar1_execution_and_parity"]["passed"] is True
        assert r_ready["pillar1_execution_and_parity"]["n_total_accounting_settled"] == 32
        assert r_ready["pillar1_execution_and_parity"]["n_independent_settled"] == 30
        assert r_ready["pillar1_execution_and_parity"]["n_cross_book_overlaps_excluded_from_inference"] == 2
        assert r_ready["pillar2_live_payout_parity"]["passed"] is True
        assert r_ready["pillar2_live_payout_parity"]["by_horizon"]["30m"]["n"] == 15
        assert r_ready["pillar2_live_payout_parity"]["by_horizon"]["30m"]["n_overlaps_excluded"] == 2
        assert r_ready["pillar3_portfolio_sequential_wr"]["sprt_broken_execution"]["status"] == "ACCEPT_H1"
        assert r_ready["pillar3_portfolio_sequential_wr"]["sprt_positive_ev"]["status"] == "CONTINUE"
        assert r_ready["pillar3_portfolio_sequential_wr"]["all_books_strict_g6_eligible"] is False
        assert r_ready["verdict"] == "READY_FOR_OWNER_MICRO_LIVE_REVIEW_G6_PENDING"
        assert r_ready["live_trading_authorized"] is False

        # Lowered OR raised min_horizon_fills/min_parity_fills MUST NEVER produce READY_*!
        r_low = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d, min_horizon_fills=2,
        )
        assert r_low["verdict"] == "DIAGNOSTIC_ONLY_NOT_PORTFOLIO_READY" and "diagnostic_policy_override" in r_low["reasons"]
        r_raised = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d, min_parity_fills=20,
        )
        assert r_raised["verdict"] == "DIAGNOSTIC_ONLY_NOT_PORTFOLIO_READY" and "diagnostic_policy_override" in r_raised["reasons"]

        # Unrelated empty alternate --log-dir MUST NOT produce READY_* (diagnostic only), AND KILL in canonical log dir MUST still HALT!
        alt_empty_log = root / "alt_empty_logs"
        alt_empty_log.mkdir()
        r_alt_log = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=alt_empty_log,
        )
        assert r_alt_log["log_dir_canonical"] is False and r_alt_log["verdict"] == "DIAGNOSTIC_ONLY_NOT_PORTFOLIO_READY"
        assert "diagnostic_non_canonical_log_dir" in r_alt_log["reasons"]
        (log_d / "KILL").write_text("canonical kill\n", encoding="utf-8")
        r_alt_kill = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=alt_empty_log,
        )
        assert r_alt_kill["verdict"] == "HALT_INVESTIGATE" and "kill_marker_present" in r_alt_kill["reasons"]
        (log_d / "KILL").unlink()

        # Add 12 more independent wins on ens5_m30 -> sprt_positive_ev ALSO accepts H1!
        extra_12 = [("USDJPY.sota_ens5_m30_up.v1", 3600 * 80 + 7200 * (i + 1), 182, True) for i in range(12)]
        _insert_fills(extra_12)
        r_ev_ready = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_ev_ready["pillar3_portfolio_sequential_wr"]["sprt_positive_ev"]["status"] == "ACCEPT_H1"
        assert r_ev_ready["verdict"] == "READY_FOR_OWNER_MVT_EV_REVIEW_G6_PENDING"
        assert r_ev_ready["live_trading_authorized"] is False

        # Diagnostic subset (1 book alone clearing all 3 pillars) MUST NEVER produce READY_*!
        r_sub = pnl_mod.evaluate_portfolio_mvt(
            q_db, book_ids=("USDJPY.sota_ens5_m30_up.v1",), repo_root=repo_real,
            canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True, eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_sub["verdict"] == "DIAGNOSTIC_ONLY_NOT_PORTFOLIO_READY" and "diagnostic_non_canonical_book_set" in r_sub["reasons"]

        # 3c. Malformed safety latch row, root/nested KILL, symlinked ancestor/subdir, missing-DB+KILL,
        #     CR* live account, future venue_end with earlier closed_utc, and corrupt table schema MUST HALT!
        c_lat = ex_mod.connect_sota_queue_v3(q_db, expected_account_id="DMO99887766", expected_account_mode="demo")
        try:
            c_lat.execute("BEGIN IMMEDIATE")
            c_lat.execute("INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('phase1_safety_latch', '{bad-json', '2026-12-10T00:00:00Z')")
            c_lat.execute("COMMIT")
        finally:
            c_lat.close()
        r_mal_latch = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert r_mal_latch["verdict"] == "HALT_INVESTIGATE" and r_mal_latch["pillar1_execution_and_parity"]["safety_latch_active"] is True
        c_lat = ex_mod.connect_sota_queue_v3(q_db, expected_account_id="DMO99887766", expected_account_mode="demo")
        try:
            c_lat.execute("BEGIN IMMEDIATE")
            c_lat.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")
            c_lat.execute("COMMIT")
        finally:
            c_lat.close()

        # Root KILL with missing DB -> MUST HALT_INVESTIGATE (not HOLD_COLLECTING)!
        (log_d / "KILL").write_text("manual halt\n", encoding="utf-8")
        r_kill_miss = pnl_mod.evaluate_portfolio_mvt(root / "no_such.sqlite", repo_root=repo_real, log_dir=log_d)
        assert r_kill_miss["verdict"] == "HALT_INVESTIGATE" and "kill_marker_present" in r_kill_miss["reasons"]
        r_halt = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert r_halt["verdict"] == "HALT_INVESTIGATE"
        (log_d / "KILL").unlink()

        # Symlinked sota_executor_demo subdir inside log_dir -> HALT_INVESTIGATE!
        ext_d = root / "ext_target"
        ext_d.mkdir()
        (log_d / "sota_executor_demo").symlink_to(ext_d)
        r_sub_sym = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert r_sub_sym["verdict"] == "HALT_INVESTIGATE" and "log_dir_symlink_refused" in r_sub_sym["reasons"]
        (log_d / "sota_executor_demo").unlink()

        # Symlinked DB leaf AND symlinked DB parent ancestor MUST both fail closed!
        sym_db = root / "sym_queue.sqlite"
        sym_db.symlink_to(q_db)
        assert pnl_mod.evaluate_portfolio_mvt(sym_db, repo_root=repo_real, canonical_db_path=sym_db, enforce_canonical_db=True)["verdict"] == "HALT_INVESTIGATE"
        sym_parent = root / "sym_parent"
        sym_parent.symlink_to(q_db.parent)
        assert pnl_mod.evaluate_portfolio_mvt(sym_parent / q_db.name, repo_root=repo_real, canonical_db_path=sym_parent / q_db.name, enforce_canonical_db=True)["verdict"] == "HALT_INVESTIGATE"

        # Legacy summarize_settled_queue missing-DB preserves exact 'queue_db_missing' reason & has no preloaded_snapshot param!
        assert "preloaded_snapshot" not in _insp_v.signature(pnl_mod.summarize_settled_queue).parameters
        miss_g6 = pnl_mod.summarize_settled_queue(root / "absent.sqlite")
        assert miss_g6["reasons"] == ["queue_db_missing"]

        # Corrupt required table schema -> sanitized HALT_INVESTIGATE (never raises)!
        bad_schema_db = root / "bad_schema.sqlite"
        con_b = _sq_v.connect(str(bad_schema_db))
        con_b.execute("CREATE TABLE sota_contracts (id INT)")
        con_b.execute("CREATE TABLE sota_signals (id INT)")
        con_b.commit()
        con_b.close()
        r_bad_sch = pnl_mod.evaluate_portfolio_mvt(bad_schema_db, repo_root=repo_real, canonical_db_path=bad_schema_db, enforce_canonical_db=True, log_dir=log_d)
        assert r_bad_sch["verdict"] == "HALT_INVESTIGATE"

        # Synthetic CR* binding with VALID eval_now_utc MUST HALT on queue_account_binding_invalid_or_non_demo!
        cr_db = root / "cr_live_test.sqlite"
        _sh_v.copy2(q_db, cr_db)
        con_cr = _sq_v.connect(str(cr_db))
        con_cr.execute("UPDATE sota_risk_state SET value_json=? WHERE key='queue_account_binding'", (json.dumps({"account_id": "CR1234567", "account_mode": "demo"}),))
        con_cr.execute("UPDATE sota_contracts SET account_id='CR1234567'")
        con_cr.commit()
        con_cr.close()
        r_cr = pnl_mod.evaluate_portfolio_mvt(
            cr_db, repo_root=repo_real, canonical_db_path=cr_db, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_cr["verdict"] == "HALT_INVESTIGATE" and "queue_account_binding_invalid_or_non_demo" in r_cr["reasons"]
        assert "CR1234567" not in json.dumps(r_cr)

        # Separately verify invalid eval_now_utc token is never echoed and halts!
        r_bad_ev = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, enforce_canonical_db=True,
            eval_now_utc="SECRET_TOKEN_EVAL_999", log_dir=log_d,
        )
        assert r_bad_ev["verdict"] == "HALT_INVESTIGATE" and "invalid_eval_now_utc" in r_bad_ev["reasons"]
        assert "SECRET_TOKEN_EVAL_999" not in json.dumps(r_bad_ev)

        # Future venue_end_epoch > eval_now_utc WITH consistent closed_utc == venue_end -> excluded post-eval (NOT admitted)!
        r_early_eval = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-11-26T20:10:00Z", log_dir=log_d,
        )
        assert r_early_eval["verdict"] == "HOLD_COLLECTING" and r_early_eval["pillar1_execution_and_parity"]["n_independent_settled"] == 0

        # Forged closed_utc << venue_end_epoch -> integrity anomaly HALT_INVESTIGATE + secret cid NOT leaked!
        fut_db = root / "fut_venue.sqlite"
        _sh_v.copy2(q_db, fut_db)
        con_f = _sq_v.connect(str(fut_db))
        con_f.execute("UPDATE sota_contracts SET contract_id='SECRET_CID_LEAK_777', venue_start_epoch=1900000000, venue_end_epoch=1900001800 WHERE rowid=1")
        con_f.commit()
        con_f.close()
        r_fut = pnl_mod.evaluate_portfolio_mvt(
            fut_db, repo_root=repo_real, canonical_db_path=fut_db, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert r_fut["verdict"] == "HALT_INVESTIGATE" and "closed_utc_precedes_venue_end" in json.dumps(r_fut)
        assert "SECRET_CID_LEAK_777" not in json.dumps(r_fut)

        # Overlapping 30m quotes across ens5_m30 and stack05_m30 MUST be de-overlapped for Pillar 2 CI99!
        dup_db = root / "dup_payout.sqlite"
        ex_mod.init_v3_queue_first_use(
            queue_db=dup_db, account_id="DMO99887766", account_mode="demo",
            first_use_record_path=fur, receipt_path=rcpt, pw_home=pw_h,
        )
        for bid in pnl_mod.DEFAULT_PHASE1_PORTFOLIO_BOOKS:
            ex_mod.register_cohort_anchor(
                queue_db=dup_db, account_id="DMO99887766", account_mode="demo",
                book_id=bid, cohort_start_utc=coh_start, venue_time_epoch=coh_ep - 300,
                receipt_path=rcpt, repo_root=repo_real, pw_home=pw_h,
            )
        con_d = ex_mod.connect_sota_queue_v3(dup_db, expected_account_id="DMO99887766", expected_account_mode="demo")
        try:
            con_d.execute("BEGIN IMMEDIATE")
            # 15 m15 wins @ 1.80, plus 15 marginal m30 quotes (eight 1.82 + seven 1.77 -> ci99_lo < 1.78 at n=15, > 1.78 if duplicated to n=30!)
            m30_pays = [182] * 8 + [177] * 7
            specs_d = [("USDJPY.sota_ens5_m15_up.v1", 3600 * (i + 1), 180, True) for i in range(15)]
            for i, pay_c in enumerate(m30_pays):
                off = 3600 * 20 + 7200 * (i + 1)
                specs_d.append(("USDJPY.sota_ens5_m30_up.v1", off, pay_c, True))
                specs_d.append(("USDJPY.sota_stack05_m30_up.v1", off + 60, pay_c, True))
            for idx_f, (bid, offset_s, payout_cents, won) in enumerate(specs_d):
                bk = reg_books[bid]
                v_st = coh_ep + offset_s
                v_en = v_st + bk.horizon_minutes * 60
                sc_iso = datetime.fromtimestamp(v_st - 2, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                op_iso = datetime.fromtimestamp(v_st, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                cl_iso = datetime.fromtimestamp(v_en, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                sid = f"dsig-{bid}-{idx_f}-{v_st}"
                cid = f"dcon-{bid}-{idx_f}-{v_st}"
                con_d.execute(
                    "INSERT INTO sota_signals VALUES (?,?,?,?,?,'wall',0,?,0.58,0.62,'{}','bought',NULL,?,NULL,?,?)",
                    (sid, bid, "USDJPY", bk.horizon_minutes, "UP", sc_iso, cid, op_iso, cl_iso),
                )
                con_d.execute(
                    """
                    INSERT INTO sota_contracts (
                        contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                        pair, horizon_minutes, side, contract_family, is_migrated_legacy,
                        cost_unknown, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                        stake_authoritative, venue_start_epoch, venue_end_epoch, venue_terminal_status,
                        venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                        opened_utc, closed_utc, updated_utc
                    ) VALUES (?,?,?,?,?,?,?,?,'UP','risefall',0,0,100,?,?,?,1,?,?,?,'frxUSDJPY','CALL',?,?,?,?,?)
                    """,
                    (cid, sid, bid, bk.content_id, "DMO99887766", "demo", "USDJPY", bk.horizon_minutes,
                     payout_cents, payout_cents, payout_cents - 100, v_st, v_en, "won", sc_iso, "won", op_iso, cl_iso, cl_iso),
                )
            con_d.execute("COMMIT")
        finally:
            con_d.close()
        # Note: verify raw n=30 duplicated WOULD have cleared 1.78, while de-overlapped n=15 FAILS 1.78!
        raw_30_ci = pnl_mod.evaluate_payout_horizon_parity([p / 100.0 for p in m30_pays] * 2, min_payout_ratio=1.78, min_fills=15)
        raw_15_ci = pnl_mod.evaluate_payout_horizon_parity([p / 100.0 for p in m30_pays], min_payout_ratio=1.78, min_fills=15)
        assert raw_30_ci["passed"] is True and raw_15_ci["passed"] is False, (raw_30_ci, raw_15_ci)
        r_dup = pnl_mod.evaluate_portfolio_mvt(
            dup_db, repo_root=repo_real, canonical_db_path=dup_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-20T00:00:00Z", log_dir=log_d,
        )
        assert r_dup["pillar2_live_payout_parity"]["by_horizon"]["30m"]["n"] == 15
        assert r_dup["pillar2_live_payout_parity"]["by_horizon"]["30m"]["n_overlaps_excluded"] == 15
        assert r_dup["pillar2_live_payout_parity"]["by_horizon"]["30m"]["passed"] is False
        assert r_dup["verdict"] == "HOLD_COLLECTING"

        # Absent log_dir OR enforce_canonical_db=False MUST NEVER produce READY_*!
        r_no_log = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_db_path=q_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=root / "absent_logs",
        )
        assert r_no_log["verdict"] == "HOLD_COLLECTING" and "runtime_log_dir_missing_or_unverified" in r_no_log["reasons"]
        r_off_canon = pnl_mod.evaluate_portfolio_mvt(
            q_db, repo_root=repo_real, canonical_log_dir=log_d, enforce_canonical_db=False,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_off_canon["db_canonical"] is False and r_off_canon["verdict"] == "DIAGNOSTIC_ONLY_NOT_PORTFOLIO_READY"

        # Unregistered regex-shaped book_id token MUST NOT be echoed!
        r_unreg = pnl_mod.evaluate_portfolio_mvt(root / "no_such.sqlite", book_ids=("SECRET_BOOK_TOKEN_42",), repo_root=repo_real, canonical_log_dir=log_d, log_dir=log_d)
        assert r_unreg["verdict"] == "HALT_INVESTIGATE" and "SECRET_BOOK_TOKEN_42" not in json.dumps(r_unreg)

        # Real executor 1s NTP skew (closed_utc = venue_end - 1s with venue_end <= eval_now_utc) MUST be admitted cleanly,
        # while closed_utc <= eval_now_utc < venue_end_epoch (within allowed skew) MUST be excluded post-eval!
        skew_db = root / "skew_ok.sqlite"
        _sh_v.copy2(q_db, skew_db)
        con_sk = _sq_v.connect(str(skew_db))
        r1 = con_sk.execute("SELECT contract_id, venue_end_epoch FROM sota_contracts ORDER BY venue_end_epoch ASC LIMIT 1").fetchone()
        con_sk.execute(
            "UPDATE sota_contracts SET closed_utc=? WHERE contract_id=?",
            (datetime.fromtimestamp(int(r1[1]) - 10, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), r1[0]),
        )
        con_sk.commit()
        con_sk.close()
        r_skew = pnl_mod.evaluate_portfolio_mvt(
            skew_db, repo_root=repo_real, canonical_db_path=skew_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_skew["verdict"] == "READY_FOR_OWNER_MVT_EV_REVIEW_G6_PENDING"
        # Evaluate at eval_now_utc = venue_end - 5s: closed_utc (venue_end - 10s) <= eval_now_utc < venue_end_epoch -> MUST be excluded!
        r_skew_cut = pnl_mod.evaluate_portfolio_mvt(
            skew_db, repo_root=repo_real, canonical_db_path=skew_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc=datetime.fromtimestamp(int(r1[1]) - 5, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), log_dir=log_d,
        )
        assert r_skew_cut["pillar1_execution_and_parity"]["n_independent_settled"] == 0

        # Status='lost' with positive profit MUST HALT (settlement_status_profit_mismatch), AND 'sold' stays in accounting
        # while excluded from fixed-payout Bernoulli sample!
        bad_lost_db = root / "bad_lost.sqlite"
        _sh_v.copy2(q_db, bad_lost_db)
        con_bl = _sq_v.connect(str(bad_lost_db))
        con_bl.execute("UPDATE sota_contracts SET status='lost', venue_terminal_status='lost', sell_price_cents=180, profit_cents=80 WHERE rowid=1")
        con_bl.commit()
        con_bl.close()
        r_bl = pnl_mod.evaluate_portfolio_mvt(
            bad_lost_db, repo_root=repo_real, canonical_db_path=bad_lost_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_bl["verdict"] == "HALT_INVESTIGATE" and "settlement_status_profit_mismatch" in json.dumps(r_bl)

        sold_db = root / "early_sold.sqlite"
        _sh_v.copy2(q_db, sold_db)
        con_sd = _sq_v.connect(str(sold_db))
        # Exact executor-mapped zero-profit sold row (status='sold', venue_terminal_status='sold', sell==buy, profit==0)
        con_sd.execute(
            "UPDATE sota_contracts SET status='sold', venue_terminal_status='sold', sell_price_cents=100, profit_cents=0 WHERE contract_id=?",
            (r1[0],),
        )
        con_sd.commit()
        con_sd.close()
        r_sd = pnl_mod.evaluate_portfolio_mvt(
            sold_db, repo_root=repo_real, canonical_db_path=sold_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_sd["pillar1_execution_and_parity"]["n_total_accounting_settled"] == 44
        assert r_sd["pillar1_execution_and_parity"]["n_early_sold_excluded_from_bernoulli"] == 1
        assert r_sd["pillar1_execution_and_parity"]["n_independent_settled"] == 41

        # Executor-mapped profitable early sell (status='won', venue_terminal_status='sold', sell<payout) MUST HALT!
        sold_win_db = root / "sold_win.sqlite"
        _sh_v.copy2(q_db, sold_win_db)
        con_sw = _sq_v.connect(str(sold_win_db))
        con_sw.execute(
            "UPDATE sota_contracts SET status='won', venue_terminal_status='sold', sell_price_cents=120, profit_cents=20 WHERE contract_id=?",
            (r1[0],),
        )
        con_sw.commit()
        con_sw.close()
        r_sw = pnl_mod.evaluate_portfolio_mvt(
            sold_win_db, repo_root=repo_real, canonical_db_path=sold_win_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_sw["verdict"] == "HALT_INVESTIGATE"

        # Missing required tables in standalone legacy v2 AND prospective mode emit 'missing_required_queue_tables'!
        empty_tbl_db = root / "empty_tables.sqlite"
        con_et = _sq_v.connect(str(empty_tbl_db))
        con_et.execute("CREATE TABLE unrelated (id INT)")
        con_et.commit()
        con_et.close()
        g6_miss_leg = pnl_mod.summarize_settled_queue(empty_tbl_db, book_id="USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real)
        assert g6_miss_leg["promotion_eligible"] is False and "missing_required_queue_tables" in g6_miss_leg["reasons"]

        # CLI with custom DERIV_SOTA_LOG_DIR containing KILL MUST HALT even when explicit --log-dir points to a clean dir!
        cfg_log_d = root / "configured_env_logs"
        cfg_log_d.mkdir()
        (cfg_log_d / "KILL").write_text("configured halt\n", encoding="utf-8")
        orig_log_env = _os_v.environ.get("DERIV_SOTA_LOG_DIR")
        try:
            _os_v.environ["DERIV_SOTA_LOG_DIR"] = str(cfg_log_d)
            buf_env_kill = _io_v.StringIO()
            with _ctx_v.redirect_stdout(buf_env_kill):
                assert pnl_mod.main(["--portfolio-mvt-report", "--db", str(q_db), "--log-dir", str(log_d), "--eval-now-utc", "2026-12-20T00:00:00Z"]) == 0
            rep_env_kill = json.loads(buf_env_kill.getvalue())
            assert rep_env_kill["verdict"] == "HALT_INVESTIGATE" and "kill_marker_present" in rep_env_kill["reasons"]
        finally:
            if orig_log_env is None:
                _os_v.environ.pop("DERIV_SOTA_LOG_DIR", None)
            else:
                _os_v.environ["DERIV_SOTA_LOG_DIR"] = orig_log_env

        # Standalone summarize_settled_queue MUST fail closed on symlinked canonical path AND on missing schema columns (both modes)!
        sym_canon_g6 = root / "sym_canon_g6.sqlite"
        sym_canon_g6.symlink_to(q_db)
        g6_sym = pnl_mod.summarize_settled_queue(
            q_db, book_id="USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real,
            require_registered_book=True, cohort_start_utc=coh_start, expected_account_id="DMO99887766",
            expected_stake_usd="1.00", eval_now_utc="2026-12-28T00:00:00Z",
            canonical_db_path=sym_canon_g6, enforce_canonical_db=True,
        )
        assert g6_sym["promotion_eligible"] is False and "non_canonical_db_diagnostic_only" in g6_sym["reasons"]
        g6_bad_sch_leg = pnl_mod.summarize_settled_queue(bad_schema_db, book_id="USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real)
        assert g6_bad_sch_leg["promotion_eligible"] is False and "queue_schema_error" in g6_bad_sch_leg["reasons"]
        g6_bad_sch_pro = pnl_mod.summarize_settled_queue(
            bad_schema_db, book_id="USDJPY.sota_ens5_m30_up.v1", repo_root=repo_real,
            cohort_start_utc=coh_start, canonical_db_path=bad_schema_db, enforce_canonical_db=True,
        )
        assert g6_bad_sch_pro["promotion_eligible"] is False and "queue_schema_error" in g6_bad_sch_pro["reasons"]

        # Post-accept SPRT degradation preserves first_decision & stopped_at_n separately from degraded_at_n!
        s_post_deg = pnl_mod.evaluate_wald_sprt(0, 0, p0=0.50, p1=0.625, alpha=0.05, beta=0.10, outcomes=[True] * 25 + [False] * 40)
        assert s_post_deg["first_decision"] == "ACCEPT_H1"
        assert s_post_deg["post_accept_degradation"] is True
        assert s_post_deg["status"] == "REJECT_TO_H0"
        assert s_post_deg["stopped_at_n"] is not None and s_post_deg["degraded_at_n"] is not None
        assert s_post_deg["stopped_at_n"] < s_post_deg["degraded_at_n"]

        txt_db = root / "text_payout.sqlite"
        _sh_v.copy2(q_db, txt_db)
        con_tx = _sq_v.connect(str(txt_db))
        con_tx.execute("UPDATE sota_contracts SET payout_cents='bad_text_cents' WHERE rowid=1")
        con_tx.commit()
        con_tx.close()
        r_txt = pnl_mod.evaluate_portfolio_mvt(
            txt_db, repo_root=repo_real, canonical_db_path=txt_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_txt["verdict"] == "HALT_INVESTIGATE" and "bad_text_cents" not in json.dumps(r_txt)

        spoof_db = root / "spoof_cid.sqlite"
        _sh_v.copy2(q_db, spoof_db)
        con_sp = _sq_v.connect(str(spoof_db))
        con_sp.execute("UPDATE sota_contracts SET contract_id='insufficient_prospective_trades:spoof', book_content_id='wrong_cid' WHERE rowid=1")
        con_sp.commit()
        con_sp.close()
        r_sp = pnl_mod.evaluate_portfolio_mvt(
            spoof_db, repo_root=repo_real, canonical_db_path=spoof_db, canonical_log_dir=log_d, enforce_canonical_db=True,
            eval_now_utc="2026-12-28T00:00:00Z", log_dir=log_d,
        )
        assert r_sp["verdict"] == "HALT_INVESTIGATE" and "book_content_id_mismatch" in json.dumps(r_sp)

        # 3d. CLI --portfolio-mvt-report outputs valid redacted JSON!
        buf_mvt = _io_v.StringIO()
        with _ctx_v.redirect_stdout(buf_mvt):
            assert pnl_mod.main(["--portfolio-mvt-report", "--db", str(q_db), "--eval-now-utc", "2026-12-20T00:00:00Z"]) == 0
        cli_mvt = json.loads(buf_mvt.getvalue())
        assert cli_mvt["schema"] == "deriv-sota-portfolio-mvt-validator/v1"
        assert "DMO99887766" not in buf_mvt.getvalue()
        assert str(q_db) not in buf_mvt.getvalue()
        assert cli_mvt["verdict"] == "HALT_INVESTIGATE"  # non-canonical --db alias refused!


def _create_bound_v3_test_db(db_path: Path, account_id: str) -> Any:
    import sqlite3 as _sq_c
    import deriv_sota_executor as _ex_c

    db_path.parent.mkdir(parents=True, exist_ok=True)
    c = _sq_c.connect(str(db_path), timeout=5.0, isolation_level=None)
    c.row_factory = _sq_c.Row
    _ex_c._configure_writable_pragmas_outside_txn(c)
    _ex_c.create_v3_queue_schema_atomic(c, account_id=account_id, account_mode="demo")
    return c


def _stage_test_rolling_vintage(
    book_v_dir: Path,
    policy: Any,
    *,
    sched_ep: int,
    pub_ep: int,
    seed: int = 0,
    platt_coef: float = 0.25,
    platt_intercept: float = 0.40,
    trusted_root: Path | None = None,
) -> dict[str, Any]:
    import hashlib as _hl_r
    import io as _io_r
    import sota_rolling_runtime as _srr
    from sota_book_freeze import atomic_write_file_bytes
    from sota_book_runtime import compute_sota_content_id_from_buffers

    rng = np.random.default_rng(seed)
    k = int(policy.policy_dict.get("n_seeds", 5))
    d = len(policy.feature_cols)
    m = int(policy.policy_dict.get("n_components", 500))
    gamma_v = float(policy.policy_dict.get("gamma", 1.0 / d))
    arrays: dict[str, np.ndarray] = {
        "med": np.zeros(d, dtype=np.float64),
        "mu": np.zeros(d, dtype=np.float64),
        "sd": np.ones(d, dtype=np.float64),
        "n_seeds": np.asarray([k], dtype=np.int64),
    }
    for i in range(k):
        arrays[f"s{i}_nys_components"] = rng.normal(0.0, 0.05, size=(m, d)).astype(np.float64)
        arrays[f"s{i}_nys_normalization"] = np.eye(m, dtype=np.float64) * 0.05
        arrays[f"s{i}_nys_gamma"] = np.asarray([gamma_v], dtype=np.float64)
        arrays[f"s{i}_sgd_coef"] = rng.normal(0.0, 0.02, size=(m,)).astype(np.float64)
        arrays[f"s{i}_sgd_intercept"] = np.asarray([0.65], dtype=np.float64)

    buf = _io_r.BytesIO()
    np.savez(buf, **arrays)
    w_bytes = buf.getvalue()
    vf_ep = max(int(pub_ep), int(sched_ep))
    vu_ep = int(sched_ep) + int(policy.max_vintage_age_days) * 86400
    sched_iso = datetime.fromtimestamp(sched_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    vf_iso = datetime.fromtimestamp(vf_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    vu_iso = datetime.fromtimestamp(vu_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    strat_obj = {
        "book_id": policy.book_id,
        "policy_content_id": policy.content_id,
        "pair": policy.pair,
        "horizon_minutes": policy.horizon_minutes,
        "allowed_sides": list(policy.allowed_sides),
        "model_kind": policy.model_kind,
        "contract_family": policy.contract_family,
        "feature_cols": list(policy.feature_cols),
        "coverage": policy.coverage,
        "confidence_threshold": 0.05,
        "rolling_oos_p10_floors": dict(policy.rolling_oos_p10_floors),
        "payout_edge_margin": policy.payout_edge_margin,
        "min_payout_ratio": policy.min_payout_ratio,
        "drop_ny_16h": policy.drop_ny_16h,
        "platt_calibration": {"UP": {"coef": float(platt_coef), "intercept": float(platt_intercept)}},
        "scheduled_refit_utc": sched_iso,
        "valid_from_utc": vf_iso,
        "valid_until_utc": vu_iso,
    }
    s_bytes = (json.dumps(strat_obj, sort_keys=True, indent=2) + "\n").encode("utf-8")
    s_name = f"{policy.book_id}_strategy.json"
    w_name = f"{policy.book_id}_weights.npz"
    vcid = compute_sota_content_id_from_buffers([(s_name, s_bytes), (w_name, w_bytes)])
    vid = f"{datetime.fromtimestamp(sched_ep, tz=timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{vcid}"
    v_dir = book_v_dir / "vintages" / vid
    v_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_file_bytes(v_dir / s_name, s_bytes, mode=0o600, sync_parent=True)
    atomic_write_file_bytes(v_dir / w_name, w_bytes, mode=0o600, sync_parent=True)
    v_man = {
        "schema": _srr.SOTA_ROLLING_VINTAGE_MANIFEST_SCHEMA,
        "book_id": policy.book_id,
        "policy_content_id": policy.content_id,
        "vintage_id": vid,
        "vintage_content_id": vcid,
        "scheduled_refit_utc": sched_iso,
        "valid_from_utc": vf_iso,
        "valid_until_utc": vu_iso,
        "artifacts": [
            {"file": s_name, "sha256": _hl_r.sha256(s_bytes).hexdigest(), "bytes": len(s_bytes)},
            {"file": w_name, "sha256": _hl_r.sha256(w_bytes).hexdigest(), "bytes": len(w_bytes)},
        ],
    }
    m_bytes = (json.dumps(v_man, sort_keys=True, indent=2) + "\n").encode("utf-8")
    atomic_write_file_bytes(v_dir / "vintage.manifest.json", m_bytes, mode=0o600, sync_parent=True)
    return _srr.commit_rolling_transition(
        book_v_dir,
        policy=policy,
        status="active",
        published_epoch=pub_ep,
        scheduled_refit_epoch=sched_ep,
        next_refit_epoch=vu_ep,
        vintage_id=vid,
        vintage_content_id=vcid,
        vintage_manifest_sha256=_hl_r.sha256(m_bytes).hexdigest(),
        valid_from_epoch=vf_ep,
        valid_until_epoch=vu_ep,
        train_window_utc=["2026-07-01T00:00:00Z", sched_iso],
        platt_coef=platt_coef,
        platt_intercept=platt_intercept,
        trusted_root=trusted_root,
    )


def test_rolling_policy_index_journal_and_watermark() -> None:
    import os as _os_r
    import shutil as _sh_r
    import sqlite3 as _sq_r
    import deriv_sota_executor as _ex_r
    import sota_rolling_runtime as _srr

    repo_real = Path(__file__).resolve().parents[1]
    bid = "USDJPY.sota_roll14d_m60_up.v1"

    # 1. Static loader remains completely isolated from SOTA_ROLLING_INDEX.json
    static_books = load_enabled_sota_books(repo_root=repo_real, account_mode="demo")
    static_ids = {b.book_id for b in static_books}
    assert bid not in static_ids and "AUDNZD.sota_ens30_m15_up.v1" in static_ids and len(static_books) == 6

    # 2. Tracked rolling policy loads in demo, unconditionally refused in live
    r_idx = _srr.load_rolling_index(repo_root=repo_real)
    assert bid in r_idx
    pol = _srr.load_rolling_policy(bid, repo_root=repo_real, allow_demo_canary=True)
    assert pol.content_id == "c0bc05ed06e288c1" and pol.pair == "USDJPY" and pol.horizon_minutes == 60
    assert len(pol.feature_cols) == 66 and pol.min_payout_ratio == 1.78
    _expect_raises(_srr.RollingVintageError, _srr.load_rolling_policy, bid, repo_root=repo_real, allow_demo_canary=False)
    _expect_raises(_srr.RollingVintageError, _srr.load_enabled_sota_books_any, repo_root=repo_real, account_mode="live", book_ids=[bid])

    # 3. Tampered manifest/policy checks (missing G1_rolling_oos, missing protocol_amendment, refit_cpcv_p10_floors, bad sha)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_repo = root / "repo"
        _sh_r.copytree(repo_real / "books", fake_repo / "books")
        pol_path = fake_repo / "books" / bid / f"{bid}_policy.json"
        man_path = fake_repo / "books" / bid / f"{bid}.manifest.json"
        orig_pol = pol_path.read_bytes()
        orig_man = man_path.read_bytes()

        # 3a. Tampered policy SHA refused
        pol_path.write_bytes(orig_pol + b"\n")
        _expect_raises(_srr.RollingVintageError, _srr.load_rolling_policy, bid, repo_root=fake_repo, allow_demo_canary=True)
        pol_path.write_bytes(orig_pol)

        # 3b. Missing protocol_amendment or missing G1_rolling_oos refused
        bad_m = json.loads(orig_man.decode("utf-8"))
        bad_m["protocol_amendment"] = ""
        man_path.write_text(json.dumps(bad_m), encoding="utf-8")
        _expect_raises(_srr.RollingVintageError, _srr.load_rolling_policy, bid, repo_root=fake_repo, allow_demo_canary=True)
        bad_m2 = json.loads(orig_man.decode("utf-8"))
        bad_m2["gate_certificates"].pop("G1_rolling_oos")
        man_path.write_text(json.dumps(bad_m2), encoding="utf-8")
        _expect_raises(_srr.RollingVintageError, _srr.load_rolling_policy, bid, repo_root=fake_repo, allow_demo_canary=True)
        man_path.write_bytes(orig_man)

        # 4. Hash-chained transitions.jsonl + crash-lagged state.json repair + durable SQLite watermark + zero fallback
        v_root = fake_repo / "deriv_data" / "runtime" / "rolling_vintages"
        book_v_dir = v_root / bid
        t0 = 1795564800  # 2026-11-25T00:00:00Z
        rec1 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t0, pub_ep=t0 + 60, seed=1, trusted_root=fake_repo)
        rec2 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t0 + 14 * 86400, pub_ep=t0 + 14 * 86400 + 60, seed=2, trusted_root=fake_repo)
        assert rec1["seq"] == 1 and rec2["seq"] == 2 and rec2["prev_transition_sha256"] == rec1["transition_sha256"]

        # Create bound v3 queue DB for durable watermark tests
        q_db = fake_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        conn = _create_bound_v3_test_db(q_db, "VRTC998877")
        try:
            handle = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_ok, tr_ok, rsn_ok = handle.resolve_active_vintage(t0 + 14 * 86400 + 120, conn=conn, persist_watermark=True)
            assert b_ok is not None and tr_ok is not None and rsn_ok is None and tr_ok["seq"] == 2
            wm = _srr.read_rolling_watermark(conn, bid, pol.content_id)
            assert wm is not None and wm["max_seq"] == 2 and wm["last_transition_sha256"] == rec2["transition_sha256"]

            # Crash-lagged state.json (points to seq=1 while transitions.jsonl has seq=2):
            # runtime reader MUST fail closed (no fallback to seq=1!); repair_state_mirror_from_journal repairs it!
            (book_v_dir / "state.json").write_bytes(_srr._canonical_json_bytes(rec1) + b"\n")
            b_lag, _, rsn_lag = handle.resolve_active_vintage(t0 + 14 * 86400 + 180, conn=conn, persist_watermark=False)
            assert b_lag is None and rsn_lag == "rolling_state_mirror_mismatch" and handle._active_book is None
            _srr.repair_state_mirror_from_journal(
                book_v_dir, expected_book_id=bid, expected_policy_cid=pol.content_id, max_vintage_age_days=14, trusted_root=fake_repo
            )
            b_rep, tr_rep, rsn_rep = handle.resolve_active_vintage(t0 + 14 * 86400 + 240, conn=conn, persist_watermark=True)
            assert b_rep is not None and tr_rep is not None and rsn_rep is None

            # Restart rollback attack #1a: truncate transitions.jsonl while writer_watermark.json intact -> refused BEFORE SQLite!
            j_orig = (book_v_dir / "transitions.jsonl").read_bytes()
            s_orig = (book_v_dir / "state.json").read_bytes()
            w_orig_wm = (book_v_dir / "writer_watermark.json").read_bytes()
            (book_v_dir / "transitions.jsonl").write_bytes(_srr._canonical_json_bytes(rec1) + b"\n")
            h_wr = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_wr, _, rsn_wr = h_wr.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=None, persist_watermark=False)
            assert b_wr is None and "rolling_writer_watermark_seq_rollback" in str(rsn_wr)

            # Restart rollback attack #1b: delete writer_watermark.json while state.json still at seq=2 ->
            # repair_state_mirror_from_journal MUST REFUSE (never overwrite ahead state.json with truncated seq=1)!
            (book_v_dir / "writer_watermark.json").unlink()
            _expect_raises(
                _srr.RollingVintageError,
                _srr.repair_state_mirror_from_journal,
                book_v_dir,
                expected_book_id=bid,
                expected_policy_cid=pol.content_id,
                max_vintage_age_days=14,
                trusted_root=fake_repo,
            )
            assert (book_v_dir / "state.json").read_bytes() == s_orig, "mirror repair overwrote ahead state.json!"

            # Restart rollback attack #1c: truncate transitions.jsonl + state.json + remove writer_watermark -> SQLite watermark catches it!
            (book_v_dir / "state.json").write_bytes(_srr._canonical_json_bytes(rec1) + b"\n")
            h_restart = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_rb, _, rsn_rb = h_restart.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=conn, persist_watermark=False)
            assert b_rb is None and "rolling_watermark_seq_rollback" in str(rsn_rb)

            # Restart rollback attack #2: equal-seq hash substitution (rewrite seq=2 with different seed/hash) -> refused!
            (book_v_dir / "transitions.jsonl").write_bytes(_srr._canonical_json_bytes(rec1) + b"\n")
            (book_v_dir / "state.json").write_bytes(_srr._canonical_json_bytes(rec1) + b"\n")
            if (book_v_dir / "writer_watermark.json").exists():
                (book_v_dir / "writer_watermark.json").unlink()
            rec2_alt = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t0 + 14 * 86400, pub_ep=t0 + 14 * 86400 + 61, seed=99, trusted_root=fake_repo)
            assert rec2_alt["transition_sha256"] != rec2["transition_sha256"]
            h_sub = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_sub, _, rsn_sub = h_sub.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=conn, persist_watermark=False)
            assert b_sub is None and "rolling_watermark_chain_fork" in str(rsn_sub)

            # Restart rollback attack #3: chain fork (seq=3 built on substituted seq=2) -> refused!
            _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t0 + 28 * 86400, pub_ep=t0 + 28 * 86400 + 60, seed=100, trusted_root=fake_repo)
            h_fork = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_fk, _, rsn_fk = h_fork.resolve_active_vintage(t0 + 28 * 86400 + 120, conn=conn, persist_watermark=False)
            assert b_fk is None and "rolling_watermark_chain_fork" in str(rsn_fk)

            # Restore genuine chain & verify wall-clock rollback > 60s refused!
            (book_v_dir / "transitions.jsonl").write_bytes(j_orig)
            (book_v_dir / "state.json").write_bytes(s_orig)
            (book_v_dir / "writer_watermark.json").write_bytes(w_orig_wm)
            h_clk = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_clk, _, rsn_clk = h_clk.resolve_active_vintage(t0 + 14 * 86400 + 100, conn=conn, persist_watermark=False)
            assert b_clk is None and "rolling_clock_rollback_detected" in str(rsn_clk)

            # Expiry & abstention unload in-memory weights immediately (zero fallback!)
            h_exp = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_exp0, _, _ = h_exp.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=conn, persist_watermark=False)
            assert b_exp0 is not None and h_exp._active_book is not None
            b_exp, _, rsn_exp = h_exp.resolve_active_vintage(int(rec2["valid_until_epoch"]), conn=conn, persist_watermark=False)
            assert b_exp is None and rsn_exp == "rolling_vintage_expired" and h_exp._active_book is None

            # Symlink refusal on transitions.jsonl & weights.npz (O_NOFOLLOW)
            sym_j = book_v_dir / "transitions.jsonl"
            real_j_copy = root / "real_j.jsonl"
            real_j_copy.write_bytes(j_orig)
            sym_j.unlink()
            _os_r.symlink(real_j_copy, sym_j)
            b_sym, _, rsn_sym = handle.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=conn, persist_watermark=False)
            assert b_sym is None and "symlink" in str(rsn_sym)
            sym_j.unlink()
            sym_j.write_bytes(j_orig)

            # Corrupt weights.npz -> single-read SHA-256 refusal & unload
            w_path = book_v_dir / "vintages" / rec2["vintage_id"] / f"{bid}_weights.npz"
            w_orig = w_path.read_bytes()
            w_path.write_bytes(w_orig[:-4] + b"XXXX")
            h_tam = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=fake_repo)
            b_tam, _, rsn_tam = h_tam.resolve_active_vintage(t0 + 14 * 86400 + 300, conn=conn, persist_watermark=False)
            assert b_tam is None and "rolling_vintage_corrupt" in str(rsn_tam)
            w_path.write_bytes(w_orig)

            # Abstention commit -> unloads immediately, refuses signals with zero fallback
            _srr.commit_rolling_transition(
                book_v_dir,
                policy=pol,
                status="abstained",
                published_epoch=t0 + 14 * 86400 + 360,
                scheduled_refit_epoch=t0 + 14 * 86400,
                next_refit_epoch=t0 + 28 * 86400,
                platt_coef=-0.15,
                platt_intercept=0.10,
                reason="platt_slope_nonpositive",
                trusted_root=fake_repo,
            )
            b_ab, tr_ab, rsn_ab = handle.resolve_active_vintage(t0 + 14 * 86400 + 400, conn=conn, persist_watermark=True)
            assert b_ab is None and tr_ab is not None and str(rsn_ab).startswith("rolling_vintage_abstained:")
        finally:
            conn.close()


def test_rolling_midflight_revocation_lock_and_send_timeout() -> None:
    import deriv_sota_executor as _ex_m
    import sota_rolling_runtime as _srr
    from deriv_client import DerivEnv

    repo_real = Path(__file__).resolve().parents[1]
    bid = "USDJPY.sota_roll14d_m60_up.v1"
    pol = _srr.load_rolling_policy(bid, repo_root=repo_real, allow_demo_canary=True)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        v_root = root / "rolling_vintages"
        book_v_dir = v_root / bid
        # Pick NY trading hour timestamp: 2026-11-25 14:00:00Z (09:00 EST)
        t_sched = int(datetime(2026, 11, 25, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_sig = int(datetime(2026, 11, 25, 14, 0, 0, tzinfo=timezone.utc).timestamp())
        rec = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_sched, pub_ep=t_sched + 60, seed=7, trusted_root=root)

        q_db = root / "sota_queue.sqlite"
        log_d = root / "logs"
        handoff_lock = root / "handoff.flock"
        conn = _create_bound_v3_test_db(q_db, "VRTC554433")
        r_handle = _srr.RollingSotaBookHandle(pol, runtime_vintage_root=v_root, trusted_root=root)

        # Fake WS supporting injected revocation mid-proposal, rejected quote, and slow ws.send timeout
        class _MidFlightWS:
            def __init__(self) -> None:
                self.sent_msgs: list[dict[str, Any]] = []
                self.in_q: asyncio.Queue[str] = asyncio.Queue()
                self.on_proposal_cb: Any = None
                self.proposal_payout: str = "1.82"
                self.buy_send_delay_s: float = 0.0
                self.venue_time_ep: int = t_sig + 2
                self.cid_seq: int = 9000

            async def send(self, text: str) -> None:
                obj = json.loads(text)
                if "buy" in obj and self.buy_send_delay_s > 0.0:
                    await asyncio.sleep(self.buy_send_delay_s)
                self.sent_msgs.append(obj)
                rid = obj["req_id"]
                if "balance" in obj:
                    resp = {"req_id": rid, "balance": {"loginid": "VRTC554433", "currency": "USD", "balance": 1000.0}}
                elif "time" in obj:
                    resp = {"req_id": rid, "time": self.venue_time_ep}
                elif "proposal" in obj:
                    resp = {
                        "req_id": rid,
                        "echo_req": {"currency": "USD"},
                        "proposal": {
                            "id": f"prop-{rid}",
                            "ask_price": "1.00",
                            "payout": self.proposal_payout,
                            "currency": "USD",
                            "spot": 154.25,
                        },
                    }
                    if self.on_proposal_cb is not None:
                        cb = self.on_proposal_cb
                        self.on_proposal_cb = None
                        asyncio.get_running_loop().call_soon(cb)
                elif "buy" in obj:
                    self.cid_seq += 1
                    resp = {
                        "req_id": rid,
                        "buy": {
                            "contract_id": self.cid_seq,
                            "buy_price": "1.00",
                            "payout": self.proposal_payout,
                            "start_time": self.venue_time_ep,
                            "expiry_time": self.venue_time_ep + 3600,
                        },
                    }
                else:
                    resp = {"req_id": rid}
                await self.in_q.put(json.dumps(resp))

            async def recv(self) -> str:
                return await self.in_q.get()

            def __aiter__(self) -> "_MidFlightWS":
                return self

            async def __anext__(self) -> str:
                return await self.in_q.get()

            async def close(self) -> None:
                return None

        def _make_sig(sig_ep: int, tr: dict[str, Any], *, book_id_s: str = bid, horizon_m: int = 60) -> dict[str, Any]:
            base = {
                "book_id": book_id_s,
                "pair": "USDJPY",
                "horizon_minutes": horizon_m,
                "side": "UP",
                "lane": "wall",
                "offset_id": 0,
                "signal_close_utc": datetime.fromtimestamp(sig_ep, tz=timezone.utc).isoformat(),
                "effective_floor": 0.567332,
                "calibrated_win_prob": 0.63,
                "min_payout_ratio": 1.78,
                "drop_ny_16h": False,
                "contract_family": "risefall",
                "book_content_id": tr["vintage_content_id"] if book_id_s == bid else "c8d0b13768a4c649",
            }
            if book_id_s == bid:
                base.update(
                    {
                        "book_mode": _srr.ROLLING_BOOK_MODE,
                        "policy_content_id": pol.content_id,
                        "vintage_id": tr["vintage_id"],
                        "transition_seq": int(tr["seq"]),
                        "transition_sha256": tr["transition_sha256"],
                        "vintage_valid_from_epoch": int(tr["valid_from_epoch"]),
                        "vintage_valid_until_epoch": int(tr["valid_until_epoch"]),
                    }
                )
            return base

        async def _run_cases() -> None:
            ws = _MidFlightWS()
            env = DerivEnv(app_id="1089", pat="tok", account_id="VRTC554433")
            cli = _ex_m.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/demo",
                allow_buy=True,
                expected_account_id="VRTC554433",
                handoff_lock_path=handoff_lock,
                ws_opener=lambda _u: ws,
            )
            ex = SotaTradeExecutor(
                account_mode="demo",
                stake_usd=1.0,
                db_path=q_db,
                log_dir=log_d,
                risk_cfg=RiskBreakerConfig(max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, same_book_min_gap_seconds=0),
                env=env,
                rolling_handles={bid: r_handle},
            )
            ex.client = cli
            await cli.connect()
            try:
                # Case (d): Rejected quote (1.75 < 1.78) followed by nearby passing candidate (1.82 >= 1.78)
                ws.proposal_payout = "1.75"
                s_rej = _make_sig(t_sig, rec)
                ok1, sid1 = enqueue_sota_signal(conn, s_rej)
                assert ok1
                res_rej = await ex.process_one_signal(conn, sid1, s_rej, now_utc=datetime.fromtimestamp(t_sig + 2, tz=timezone.utc))
                assert res_rej["status"] == "rejected" and "payout_below_exact_rational_floor" in res_rej["reason"]

                ws.proposal_payout = "1.82"
                ws.venue_time_ep = t_sig + 62
                s_pass = _make_sig(t_sig + 60, rec)
                ok2, sid2 = enqueue_sota_signal(conn, s_pass)
                assert ok2
                res_pass = await ex.process_one_signal(conn, sid2, s_pass, now_utc=datetime.fromtimestamp(t_sig + 62, tz=timezone.utc))
                assert res_pass["status"] == "bought"
                # Watermark MUST be persisted in SQLite!
                wm_chk = _srr.read_rolling_watermark(conn, bid, pol.content_id)
                assert wm_chk is not None and wm_chk["max_seq"] == 1
                # Close that contract so next tests don't hit same-book cooldown
                conn.execute(
                    "UPDATE sota_contracts SET status='won', sell_price_cents=182, profit_cents=82, venue_end_epoch=? WHERE signal_id=?",
                    (t_sig + 100, sid2),
                )

                # Case (b): Active .transition.flock LOCK_EX blocks rolling proposal/buy with 0 WS bytes sent,
                # while static book send succeeds unaffected!
                ws.venue_time_ep = t_sig + 3700
                s_busy = _make_sig(t_sig + 3700, rec)
                ok3, sid3 = enqueue_sota_signal(conn, s_busy)
                assert ok3
                pre_props = sum(1 for m in ws.sent_msgs if "proposal" in m)
                with _srr.acquire_rolling_transition_lock(book_v_dir, exclusive=True, nonblocking=True, trusted_root=root):
                    res_busy = await ex.process_one_signal(conn, sid3, s_busy, now_utc=datetime.fromtimestamp(t_sig + 3702, tz=timezone.utc))
                    assert res_busy["status"] == "rejected" and "rolling_vintage_pre_proposal_refused" in res_busy["reason"]
                    assert sum(1 for m in ws.sent_msgs if "proposal" in m) == pre_props, "rolling proposal sent while .transition.flock locked!"
                    # Static book MUST succeed unaffected while rolling .transition.flock is held!
                    s_stat = _make_sig(t_sig + 3700, rec, book_id_s="USDJPY.sota_ens5_m30_up.v1", horizon_m=30)
                    ok_st, sid_st = enqueue_sota_signal(conn, s_stat)
                    assert ok_st
                    res_st = await ex.process_one_signal(conn, sid_st, s_stat, now_utc=datetime.fromtimestamp(t_sig + 3702, tz=timezone.utc))
                    assert res_st["status"] == "bought"

                # Case (a): Mid-flight revocation BETWEEN proposal response and buy -> rejected / buy_refused_pre_send with 0 buy WS bytes!
                t_sched_ny = int(datetime(2026, 11, 25, 16, 0, 0, tzinfo=timezone.utc).timestamp())
                rec_ny = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_sched_ny, pub_ep=t_sig + 7400, seed=8, trusted_root=root)
                vu_ny = int(rec_ny["valid_until_epoch"])  # 2026-12-09T16:00:00Z (11:00 EST -> inside NY session!)
                ws.venue_time_ep = t_sig + 7500
                pre_buys = sum(1 for m in ws.sent_msgs if "buy" in m)

                def _revoke_midflight() -> None:
                    _srr.commit_rolling_transition(
                        book_v_dir,
                        policy=pol,
                        status="revoked",
                        published_epoch=t_sig + 7501,
                        scheduled_refit_epoch=t_sched_ny,
                        next_refit_epoch=vu_ny,
                        reason="midflight_operator_revoke",
                        trusted_root=root,
                    )

                ws.on_proposal_cb = _revoke_midflight
                s_rev = _make_sig(t_sig + 7500, rec_ny)
                ok_rv, sid_rv = enqueue_sota_signal(conn, s_rev)
                assert ok_rv
                res_rv = await ex.process_one_signal(conn, sid_rv, s_rev, now_utc=datetime.fromtimestamp(t_sig + 7502, tz=timezone.utc))
                assert res_rv["status"] in ("rejected", "buy_refused_pre_send") and "rolling_vintage_revoked" in str(res_rv["reason"])
                assert sum(1 for m in ws.sent_msgs if "buy" in m) == pre_buys, "buy frame sent after mid-flight revocation!"

                # Also verify revocation right AFTER buy_intent commit and BEFORE trade_mutation send -> exact buy_refused_pre_send, 0 buy bytes!
                rec_ny2 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_sched_ny + 3600, pub_ep=t_sig + 11000, seed=9, trusted_root=root)
                ws.venue_time_ep = t_sig + 11500
                pre_buys2 = sum(1 for m in ws.sent_msgs if "buy" in m)
                orig_call_typed = ex._call_typed
                revoked_once = [False]

                async def _revoke_right_before_trade_send(send_class: str, payload_arg: dict[str, Any], **kw: Any) -> dict[str, Any]:
                    if send_class == "trade_mutation" and not revoked_once[0]:
                        revoked_once[0] = True
                        _srr.commit_rolling_transition(
                            book_v_dir,
                            policy=pol,
                            status="revoked",
                            published_epoch=t_sig + 11501,
                            scheduled_refit_epoch=t_sched_ny + 3600,
                            next_refit_epoch=int(rec_ny2["valid_until_epoch"]),
                            reason="handoff_lock_revoke",
                            trusted_root=root,
                        )
                    return await orig_call_typed(send_class, payload_arg, **kw)

                ex._call_typed = _revoke_right_before_trade_send  # type: ignore[method-assign]
                try:
                    s_hrev = _make_sig(t_sig + 11500, rec_ny2)
                    ok_hr, sid_hr = enqueue_sota_signal(conn, s_hrev)
                    assert ok_hr
                    res_hr = await ex.process_one_signal(conn, sid_hr, s_hrev, now_utc=datetime.fromtimestamp(t_sig + 11502, tz=timezone.utc))
                    assert res_hr["status"] == "buy_refused_pre_send", f"expected buy_refused_pre_send, got {res_hr}"
                    assert sum(1 for m in ws.sent_msgs if "buy" in m) == pre_buys2, "buy bytes leaked after handoff revocation!"
                finally:
                    ex._call_typed = orig_call_typed  # type: ignore[method-assign]

                # Case (c): Suspended ws.send exceeding remaining vintage validity -> DerivAPIError -> buy_unknown (NEVER buy_refused_pre_send)!
                rec_ny3 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_sched_ny + 7200, pub_ep=t_sig + 15000, seed=10, trusted_root=root)
                vu_ny3 = int(rec_ny3["valid_until_epoch"])  # 2026-12-09T18:00:00Z (13:00 EST -> inside NY session!)
                ws.venue_time_ep = vu_ny3 - 2
                ex._post_quote_clock_fn = lambda: datetime.fromtimestamp(float(vu_ny3) - 0.55, tz=timezone.utc)  # type: ignore[attr-defined]
                ws.buy_send_delay_s = 0.75
                s_slow_ny = _make_sig(vu_ny3 - 10, rec_ny3)
                ok_sl, sid_sl = enqueue_sota_signal(conn, s_slow_ny)
                assert ok_sl
                res_sl = await ex.process_one_signal(conn, sid_sl, s_slow_ny, now_utc=datetime.fromtimestamp(vu_ny3 - 2, tz=timezone.utc))
                assert res_sl["status"] == "buy_unknown", f"expected buy_unknown on ws.send timeout, got {res_sl}"
                ex._post_quote_clock_fn = None  # type: ignore[attr-defined]
                ws.buy_send_delay_s = 0.0

                # Case (e): Pre-send lock OSError BEFORE ws.send -> buy_refused_pre_send (0 buy bytes sent, NEVER false buy_unknown!)
                conn.execute("UPDATE sota_signals SET status='rejected' WHERE signal_id=?", (sid_sl,))
                conn.commit()
                rec_ny4 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=vu_ny3 + 120, pub_ep=vu_ny3 + 180, seed=12, trusted_root=root)
                t_os = vu_ny3 + 240  # 2026-12-09T18:04:00Z (13:04 EST -> inside NY session, strictly monotonic > vu_ny3!)
                pre_buys_os = sum(1 for m in ws.sent_msgs if "buy" in m)
                orig_hold = r_handle.hold_transition_read_lock

                def _broken_lock(*_a: Any, **_kw: Any) -> Any:
                    raise OSError("synthetic_lock_io_error")

                # Trigger on trade_mutation ONLY (let proposal succeed first!)
                orig_call2 = ex._call_typed

                async def _break_lock_on_buy(send_class: str, payload_arg: dict[str, Any], **kw: Any) -> dict[str, Any]:
                    if send_class == "trade_mutation":
                        kw["extra_send_lock_ctx"] = _broken_lock
                    return await orig_call2(send_class, payload_arg, **kw)

                ex._call_typed = _break_lock_on_buy  # type: ignore[method-assign]
                try:
                    ws.venue_time_ep = t_os + 2
                    s_os = _make_sig(t_os, rec_ny4)
                    ok_os, sid_os = enqueue_sota_signal(conn, s_os)
                    assert ok_os
                    res_os = await ex.process_one_signal(conn, sid_os, s_os, now_utc=datetime.fromtimestamp(t_os + 2, tz=timezone.utc))
                    assert res_os["status"] == "buy_refused_pre_send", f"pre-send lock OSError must refuse pre-send, got {res_os}"
                    assert sum(1 for m in ws.sent_msgs if "buy" in m) == pre_buys_os
                finally:
                    ex._call_typed = orig_call2  # type: ignore[method-assign]
                    r_handle.hold_transition_read_lock = orig_hold  # type: ignore[method-assign]

                # Case (f): Corrupt transitions.jsonl AND mismatched payload validity epochs refused cleanly (never crossing authenticated expiry!)
                s_bad_win = _make_sig(t_os + 60, rec_ny4)
                s_bad_win["vintage_valid_until_epoch"] = int(rec_ny4["valid_until_epoch"]) + 99999
                _expect_raises(_srr.RollingVintageError, r_handle.verify_vintage_active_for_signal, s_bad_win, float(t_os + 62), conn=conn, persist_watermark=False)

                j_save = (book_v_dir / "transitions.jsonl").read_bytes()
                (book_v_dir / "transitions.jsonl").write_bytes(b"{broken-json\n")
                try:
                    t_cor = vu_ny3 + 300
                    ws.venue_time_ep = t_cor + 2
                    s_cor = _make_sig(t_cor, rec_ny4)
                    ok_cor, sid_cor = enqueue_sota_signal(conn, s_cor)
                    assert ok_cor
                    res_cor = await ex.process_one_signal(conn, sid_cor, s_cor, now_utc=datetime.fromtimestamp(t_cor + 2, tz=timezone.utc))
                    assert res_cor["status"] == "rejected" and "rolling_vintage_inactive" in str(res_cor["reason"])
                finally:
                    (book_v_dir / "transitions.jsonl").write_bytes(j_save)

                # Case (g): End-to-end buy_unknown recovery + settlement on rolling book through reconcile_open_contracts!
                conn.execute("UPDATE sota_signals SET status='buy_unknown', reason='proposal_id:p-rec|buy_transport_uncertain' WHERE signal_id=?", (sid_sl,))
                conn.commit()
                rec_cid = "777888999"
                rec_start_ep = vu_ny3 - 8
                rec_end_ep = rec_start_ep + 3600
                orig_ws_send = ws.send

                async def _recovery_ws_send(text: str) -> None:
                    obj = json.loads(text)
                    rid = obj["req_id"]
                    if "portfolio" in obj:
                        r = {
                            "req_id": rid,
                            "portfolio": {
                                "contracts": [
                                    {
                                        "contract_id": int(rec_cid),
                                        "proposal_id": "p-rec",
                                        "passthrough": {"sota_signal_id": sid_sl},
                                        "symbol": "frxUSDJPY",
                                        "contract_type": "CALL",
                                        "date_start": rec_start_ep,
                                        "expiry_time": rec_end_ep,
                                        "buy_price": "1.00",
                                        "payout": "1.82",
                                    }
                                ]
                            },
                        }
                        await ws.in_q.put(json.dumps(r))
                        return
                    if "statement" in obj:
                        await ws.in_q.put(json.dumps({"req_id": rid, "statement": {"transactions": []}}))
                        return
                    if "profit_table" in obj:
                        await ws.in_q.put(json.dumps({"req_id": rid, "profit_table": {"transactions": []}}))
                        return
                    if "proposal_open_contract" in obj:
                        r = {
                            "req_id": rid,
                            "proposal_open_contract": {
                                "contract_id": int(rec_cid),
                                "underlying_symbol": "frxUSDJPY",
                                "contract_type": "CALL",
                                "date_start": rec_start_ep,
                                "date_expiry": rec_end_ep,
                                "buy_price": "1.00",
                                "payout": "1.82",
                                "sell_price": "1.82",
                                "profit": "0.82",
                                "status": "won",
                                "is_sold": 1,
                                "is_settled": 1,
                            },
                        }
                        await ws.in_q.put(json.dumps(r))
                        return
                    await orig_ws_send(text)

                ws.send = _recovery_ws_send  # type: ignore[method-assign]
                try:
                    # 1st reconcile recovers buy_unknown -> open contract; 2nd settles it -> won!
                    await ex.reconcile_open_contracts(conn, now_utc=datetime.fromtimestamp(rec_end_ep + 5, tz=timezone.utc))
                    await ex.reconcile_open_contracts(conn, now_utc=datetime.fromtimestamp(rec_end_ep + 10, tz=timezone.utc))
                    st_rec_row = conn.execute(
                        "SELECT status, book_content_id, payout_cents, profit_cents, venue_start_epoch, venue_end_epoch FROM sota_contracts WHERE contract_id=?",
                        (rec_cid,),
                    ).fetchone()
                    assert st_rec_row is not None and st_rec_row["status"] == "won"
                    assert st_rec_row["book_content_id"] == rec_ny3["vintage_content_id"]
                    assert st_rec_row["payout_cents"] == 182 and st_rec_row["profit_cents"] == 82
                    assert st_rec_row["venue_start_epoch"] == rec_start_ep and st_rec_row["venue_end_epoch"] == rec_end_ep
                finally:
                    ws.send = orig_ws_send  # type: ignore[method-assign]
            finally:
                await cli.close()
                conn.close()

        asyncio.run(_run_cases())


def test_rolling_4book_cutover_config_and_preflight() -> None:
    import contextlib as _ctx_p
    import fcntl as _fc_p
    import io as _io_p
    import os as _os_p
    import shutil as _sh_p
    import deriv_sota_executor as _ex_p
    import sota_rolling_runtime as _srr
    import vps_preflight as _pf_p

    repo_real = Path(__file__).resolve().parents[1]
    bid4 = "USDJPY.sota_roll14d_m60_up.v1"
    books3 = ",".join(_ex_p.PHASE1_ORDERED_BOOK_IDS)
    books4 = ",".join(_ex_p.PHASE1_4BOOK_ORDERED_BOOK_IDS)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        f_home = root / "home"
        f_home.mkdir()
        f_repo = root / "repo"
        _sh_p.copytree(repo_real / "books", f_repo / "books")
        (f_repo / "deriv_data" / "runtime").mkdir(parents=True)
        (f_repo / "logs" / "sota_runtime").mkdir(parents=True)
        rcpt = f_home / "rcpt.json"
        rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": "VRTC123456",
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-11-26T00:00:00Z",
            }),
            encoding="utf-8",
        )
        base_kw: dict[str, Any] = dict(
            account_mode="demo",
            account_id="VRTC123456",
            stake_raw="1.0",
            max_stake_usd=5.0,
            max_daily_loss_usd=25.0,
            max_drawdown_usd=50.0,
            absolute_breakeven_ceiling=0.60,
            ev_margin=0.005,
            max_buy_dispatch_delay_s=4.0,
            queue_db_raw="",
            log_dir_raw="logs/sota_runtime",
            credential_isolation_receipt_raw=str(rcpt),
            fixture_home=f_home,
            fixture_repo_root=f_repo,
            allow_fixture=True,
        )

        # 1. Default & --enforce-3book-cutover MUST refuse rolling 4th book and cap=4!
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, **base_kw)
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books3, max_open_contracts=4, max_usd_factor_open=3, max_jpy_factor_open=3, **base_kw)
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_3book_cutover=True, **base_kw)
        # Mutual exclusion
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_3book_cutover=True, enforce_4book_cutover=True, **base_kw)
        # --enforce-4book-cutover refuses 3/3/3 caps, wrong order, non-canonical rolling_vintage_dir, and '..'
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=3, max_usd_factor_open=3, max_jpy_factor_open=3, enforce_4book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books3, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, rolling_vintage_dir_raw="/tmp/alt_vintages", **base_kw)
        _expect_raises(ExecutorError, _ex_p.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, rolling_vintage_dir_raw="../escape", **base_kw)

        # Valid 4-book config succeeds
        cfg4 = _ex_p.resolve_and_validate_sota_runtime_config(
            book_ids_raw=books4, max_open_contracts=4, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, **base_kw
        )
        assert cfg4.enforce_4book_cutover is True and cfg4.book_ids == _ex_p.PHASE1_4BOOK_ORDERED_BOOK_IDS

        # 2. vps_preflight 4-book cutoff enforcement + dual rolling modes + static isolation from bad rolling index!
        q_db = f_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        conn = _create_bound_v3_test_db(q_db, "VRTC123456")
        # Unsealed queue MUST fail assert_4book_cutover_cutoff_sealed!
        _expect_raises(ExecutorError, _ex_p.assert_4book_cutover_cutoff_sealed, conn, expected_account_id="VRTC123456")
        conn.close()
        orig_acct = _os_p.environ.get("DERIV_ACCOUNT_ID")
        try:
            _os_p.environ["DERIV_ACCOUNT_ID"] = "VRTC123456"
            common_argv = [
                "--offline-only", "--phase1-policy", "--require-explicit-book-ids", "--enforce-4book-cutover",
                "--account-mode", "demo", "--book-ids", books4,
                "--max-open-contracts", "4", "--max-usd-factor-open", "4", "--max-jpy-factor-open", "4",
                "--credential-isolation-receipt", str(rcpt),
                "--fixture-home", str(f_home), "--fixture-repo-root", str(f_repo),
            ]
            # 2.0 Unsealed 3-book cutoff MUST fail 4-book preflight!
            buf_unsealed = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_unsealed):
                rc_uns = _pf_p.main(common_argv)
            rep_uns = json.loads(buf_unsealed.getvalue())
            assert rc_uns == 1 and rep_uns["passed"] is False
            cut_chk_u = [c for c in rep_uns["checks"] if c["check"] == "three_book_cohort_cutoff_sealed"][0]
            assert cut_chk_u["passed"] is False

            # Future cutoff MUST be refused by seal_3book_cohort_cutoff!
            now_ep = int(datetime.now(timezone.utc).timestamp())
            fut_iso = datetime.fromtimestamp(now_ep + 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _expect_raises(
                ExecutorError,
                _ex_p.seal_3book_cohort_cutoff,
                queue_db=q_db,
                account_id="VRTC123456",
                account_mode="demo",
                cutoff_utc=fut_iso,
                reason="future_rejected",
                receipt_path=rcpt,
                pw_home=f_home,
            )
            # Future-dated cutoff (even with cutoff == sealed_utc in 2099!) MUST be rejected by validate_3book_cohort_cutoff_record!
            _expect_raises(
                ExecutorError,
                _ex_p.validate_3book_cohort_cutoff_record,
                {
                    "schema": "sota-3book-cohort-cutoff/v1",
                    "account_id": "VRTC123456",
                    "cutoff_utc": "2099-01-01T00:00:00Z",
                    "cutoff_epoch": 4070908800,
                    "reason": "future_2099",
                    "sealed_utc": "2099-01-01T00:00:00Z",
                },
                expected_account_id="VRTC123456",
            )
            # Seal valid past cutoff!
            past_iso = datetime.fromtimestamp(now_ep - 60, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _ex_p.seal_3book_cohort_cutoff(
                queue_db=q_db,
                account_id="VRTC123456",
                account_mode="demo",
                cutoff_utc=past_iso,
                reason="preflight_4book_cutover_test",
                receipt_path=rcpt,
                pw_home=f_home,
            )

            # 2a. Uninitialized rolling vintage: default restart mode PASSES, --strict-rolling-vintage-state FAILS!
            buf_def = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_def):
                rc_def = _pf_p.main(common_argv)
            rep_def = json.loads(buf_def.getvalue())
            assert rc_def == 0 and rep_def["passed"] is True
            rv_chk = [c for c in rep_def["checks"] if c["check"] == "rolling_vintage_state"][0]
            assert rv_chk["strict_mode"] is False and rv_chk["strict_passed"] is False

            buf_st = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_st):
                rc_st = _pf_p.main(common_argv + ["--strict-rolling-vintage-state"])
            rep_st = json.loads(buf_st.getvalue())
            assert rc_st == 1 and rep_st["passed"] is False

            # 2b. Expired abstention AND future abstention MUST FAIL --strict-rolling-vintage-state!
            pol = _srr.load_rolling_policy(bid4, repo_root=f_repo, allow_demo_canary=True)
            book_v_dir = f_repo / "deriv_data" / "runtime" / "rolling_vintages" / bid4
            _srr.commit_rolling_transition(
                book_v_dir,
                policy=pol,
                status="abstained",
                published_epoch=now_ep - 20 * 86400,
                scheduled_refit_epoch=now_ep - 20 * 86400,
                next_refit_epoch=now_ep - 6 * 86400,
                platt_coef=-0.10,
                platt_intercept=0.05,
                reason="expired_abstention",
                trusted_root=f_repo,
            )
            buf_exp_ab = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_exp_ab):
                rc_exp_ab = _pf_p.main(common_argv + ["--strict-rolling-vintage-state"])
            assert rc_exp_ab == 1 and json.loads(buf_exp_ab.getvalue())["passed"] is False

            # Current-block abstention -> --strict-rolling-vintage-state PASSES!
            _srr.commit_rolling_transition(
                book_v_dir,
                policy=pol,
                status="abstained",
                published_epoch=now_ep - 60,
                scheduled_refit_epoch=now_ep - 120,
                next_refit_epoch=(now_ep - 120) + 14 * 86400,
                platt_coef=-0.10,
                platt_intercept=0.05,
                reason="platt_slope_nonpositive",
                trusted_root=f_repo,
            )
            buf_ab = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_ab):
                rc_ab = _pf_p.main(common_argv + ["--strict-rolling-vintage-state"])
            rep_ab = json.loads(buf_ab.getvalue())
            assert rc_ab == 0 and rep_ab["passed"] is True

            # Future-dated abstention -> --strict-rolling-vintage-state FAILS!
            _srr.commit_rolling_transition(
                book_v_dir,
                policy=pol,
                status="abstained",
                published_epoch=now_ep + 300,
                scheduled_refit_epoch=now_ep + 300,
                next_refit_epoch=now_ep + 300 + 14 * 86400,
                platt_coef=-0.10,
                platt_intercept=0.05,
                reason="future_abstention",
                trusted_root=f_repo,
            )
            buf_fut_ab = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_fut_ab):
                rc_fut_ab = _pf_p.main(common_argv + ["--strict-rolling-vintage-state"])
            assert rc_fut_ab == 1 and json.loads(buf_fut_ab.getvalue())["passed"] is False

            # Reset journal & stage active valid vintage -> --strict-rolling-vintage-state PASSES!
            for fn_rst in ("transitions.jsonl", "state.json", "writer_watermark.json"):
                if (book_v_dir / fn_rst).exists():
                    (book_v_dir / fn_rst).unlink()
            _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=now_ep - 30, pub_ep=now_ep - 10, seed=11, trusted_root=f_repo)
            buf_act = _io_p.StringIO()
            with _ctx_p.redirect_stdout(buf_act):
                rc_act = _pf_p.main(common_argv + ["--strict-rolling-vintage-state"])
            rep_act = json.loads(buf_act.getvalue())
            assert rc_act == 0 and rep_act["passed"] is True

            # 2d. Corrupt SOTA_ROLLING_INDEX.json MUST NOT break static-only 3-book preflight or load_sota_book_any!
            r_idx_p = f_repo / "books" / "SOTA_ROLLING_INDEX.json"
            orig_r_idx = r_idx_p.read_bytes()
            r_idx_p.write_bytes(b"{corrupt-rolling-index")
            try:
                buf_st3 = _io_p.StringIO()
                with _ctx_p.redirect_stdout(buf_st3):
                    rc_st3 = _pf_p.main([
                        "--offline-only", "--phase1-policy", "--require-explicit-book-ids", "--enforce-3book-cutover",
                        "--account-mode", "demo", "--book-ids", books3,
                        "--max-open-contracts", "3", "--max-usd-factor-open", "3", "--max-jpy-factor-open", "3",
                        "--credential-isolation-receipt", str(rcpt),
                        "--fixture-home", str(f_home), "--fixture-repo-root", str(f_repo),
                    ])
                assert rc_st3 == 0 and json.loads(buf_st3.getvalue())["passed"] is True
                sb_any = _srr.load_enabled_sota_books_any(repo_root=f_repo, account_mode="demo", book_ids=list(_ex_p.PHASE1_ORDERED_BOOK_IDS))
                assert len(sb_any) == 3
            finally:
                r_idx_p.write_bytes(orig_r_idx)
        finally:
            if orig_acct is None:
                _os_p.environ.pop("DERIV_ACCOUNT_ID", None)
            else:
                _os_p.environ["DERIV_ACCOUNT_ID"] = orig_acct

        # 3. Verify default_smoke_timeout_s scales to >=20.0s for 4 books (covering 3*2.6s pacing + network allowance)
        assert _pf_p.default_smoke_timeout_s(3) == 10.0
        assert _pf_p.default_smoke_timeout_s(4) >= 20.0

        # 4-book --live-smoke quotes ALL 4 books (including abstained rolling book via policy metadata) with 0 buy/sell!
        books_loaded = _srr.load_enabled_sota_books_any(
            repo_root=f_repo, account_mode="demo", book_ids=list(_ex_p.PHASE1_4BOOK_ORDERED_BOOK_IDS),
            runtime_vintage_root=f_repo / "deriv_data" / "runtime" / "rolling_vintages",
        )
        assert len(books_loaded) == 4 and isinstance(books_loaded[-1], _srr.RollingSotaBookHandle)

        class _Smoke4WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.sent: list[dict[str, Any]] = []

            async def send(self, text: str) -> None:
                obj = json.loads(text)
                self.sent.append(obj)
                rid = obj["req_id"]
                if "balance" in obj:
                    r = {"req_id": rid, "balance": {"loginid": "VRTC123456", "currency": "USD", "balance": 1000.0}}
                elif "time" in obj:
                    r = {"req_id": rid, "time": int(datetime.now(timezone.utc).timestamp())}
                elif "proposal" in obj:
                    r = {"req_id": rid, "echo_req": {"currency": "USD"}, "proposal": {"id": f"p{rid}", "ask_price": "1.00", "payout": "1.82", "currency": "USD"}}
                else:
                    r = {"req_id": rid}
                await self.q.put(json.dumps(r))

            async def recv(self) -> str:
                return await self.q.get()

            def __aiter__(self) -> "_Smoke4WS":
                return self

            async def __anext__(self) -> str:
                return await self.q.get()

            async def close(self) -> None:
                return None

        async def _smoke4() -> list[dict[str, Any]]:
            sws = _Smoke4WS()
            scli = _ex_p.SotaDerivAsyncClient("wss://api.derivws.com/trading/v1/options/ws/demo", allow_buy=False, expected_account_id="VRTC123456", ws_opener=lambda _u: sws)
            await scli.connect()
            try:
                res = await _pf_p.run_network_proposal_smoke(
                    "demo", books_loaded, 1.0, client_override=scli, pace_s=0.0, smoke_timeout_s=15.0
                )
                assert all("buy" not in m and "sell" not in m for m in sws.sent)
                return res
            finally:
                await scli.close()

        smoke4_res = asyncio.run(_smoke4())
        assert len(smoke4_res) == 4 and all(x["smoke_passed"] is True for x in smoke4_res)

        # 4. maybe_host_connection_lock creates missing VPS lock atomically, enforces LOCK_EX|LOCK_NB, and respects admission cooldown!
        vps_lock, vps_adm = _srr.canonical_vps_connection_paths(pw_home=f_home)
        assert not vps_lock.exists()
        with _pf_p.maybe_host_connection_lock(pw_home=f_home):
            assert vps_lock.is_file()
            # Second concurrent caller MUST see busy while first holds lock!
            try:
                with _pf_p.maybe_host_connection_lock(pw_home=f_home):
                    raise AssertionError("expected RuntimeError when VPS host connection lock held")
            except RuntimeError as exc:
                assert "host connection lock busy" in str(exc)
        # Active rate-limit cooldown in admission JSON MUST block --live-smoke!
        import time as _tm_p
        cur_bid_t = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        vps_adm.write_text(
            json.dumps({
                "boot_id": cur_bid_t,
                "not_before_boot": _tm_p.clock_gettime(_tm_p.CLOCK_BOOTTIME) + 300.0,
                "not_before_utc": _tm_p.time() + 300.0,
            }),
            encoding="utf-8",
        )
        try:
            with _pf_p.maybe_host_connection_lock(pw_home=f_home):
                raise AssertionError("expected RuntimeError on active host admission cooldown")
        except RuntimeError as exc:
            assert "cooldown active" in str(exc)
        vps_adm.unlink()

        # 5. Verify systemd 4-book cutover drop-in pins 4-book CLI flags directly (never relying on Environment= beaten by EnvironmentFile=)!
        cutover_conf = (repo_real / "ops" / "deriv-sota-4book-cutover.conf").read_text(encoding="utf-8")
        assert "\nEnvironment=" not in cutover_conf
        assert cutover_conf.count("USDJPY.sota_roll14d_m60_up.v1") >= 2
        assert cutover_conf.count("--max-open-contracts 4 --max-usd-factor-open 4 --max-jpy-factor-open 4") == 2


def test_rolling_refitter_downloader_and_4book_g6_mvt_e2e() -> None:
    import fcntl as _fc_e
    import hashlib as _hl_e
    import os as _os_e
    import shutil as _sh_e
    import sqlite3 as _sq_e
    import deriv_live_pnl_ledger as _pnl_e
    import deriv_sota_executor as _ex_e
    import deriv_sota_rolling_refit as _ref_e
    import deriv_ticks_download_vps as _dl_e
    import sota_rolling_runtime as _srr

    repo_real = Path(__file__).resolve().parents[1]
    bid4 = "USDJPY.sota_roll14d_m60_up.v1"

    # --- PART A: Vendored Archive Downloader 1.7 safety checks ---
    with tempfile.TemporaryDirectory() as td_dl:
        dl_root = Path(td_dl)
        orig_jur = _os_e.environ.get("DERIV_HOST_JURISDICTION")
        orig_clk = _dl_e.CONNECTION_LOCK
        orig_cad = _dl_e.CONNECTION_ADMISSION
        try:
            _dl_e.CONNECTION_LOCK = dl_root / "conn.lock"
            _dl_e.CONNECTION_ADMISSION = dl_root / "conn.admission.json"
            _os_e.environ["DERIV_HOST_JURISDICTION"] = "us_workstation"
            _expect_raises(ExecutorError, _dl_e.main, ["--data-dir", str(dl_root / "arch"), "--symbols", "frxUSDJPY", "--rolling-days", "2"])
            _os_e.environ["DERIV_HOST_JURISDICTION"] = "mexico_vps"
            # Non-pinned URL, window > 1000, per-minute > 24, research roots, traversal symbols & bad log-file all refused with SystemExit(2)!
            for bad_dl_argv in (
                ["--data-dir", str(dl_root / "arch"), "--url", "wss://evil.example/ws"],
                ["--data-dir", str(dl_root / "arch"), "--window", "1500"],
                ["--data-dir", str(dl_root / "arch"), "--per-minute", "30.0"],
                ["--data-dir", "/mnt/data/deriv/ticks"],
                ["--data-dir", str(dl_root / "arch"), "--symbols", "../escape"],
                ["--data-dir", str(dl_root / "arch"), "--log-file", "/mnt/data/deriv/evil.log"],
            ):
                try:
                    _dl_e.main(bad_dl_argv)
                    raise AssertionError(f"expected SystemExit(2) for {bad_dl_argv}")
                except SystemExit as exc:
                    assert exc.code == 2, f"expected exit 2 for {bad_dl_argv}, got {exc.code}"
            _expect_raises(ValueError, _dl_e.validate_vps_archive_dir, Path("/mnt/data/deriv/ticks"))
            _expect_raises(ValueError, _dl_e.validate_vps_archive_dir, Path("/mnt/data/deriv-sota-lab/cache"))
            # Verify TickDownloader day_needs_fetch retries interrupted parquet_sha256_next and skips gaps_reconfirmed!
            arch_dn = dl_root / "arch_dn"
            dl_obj = _dl_e.TickDownloader(arch_dn, _dl_e.PUBLIC_WS_URL, 20.0, window_seconds=1000)
            p_dn = dl_obj.meta_for("frxUSDJPY", "2026-10-01")
            p_dn.parent.mkdir(parents=True, exist_ok=True)
            p_dn.write_text(json.dumps({"tool": _dl_e.TOOL_VERSION, "complete": True, "parquet_sha256_next": "a" * 64}), encoding="utf-8")
            assert dl_obj.day_needs_fetch("frxUSDJPY", "2026-10-01") is True
            p_dn.write_text(json.dumps({"tool": _dl_e.TOOL_VERSION, "complete": False, "gaps_reconfirmed": True, "gaps_first_seen": "2026-10-02T00:00:00+00:00", "gaps_final_check": True}), encoding="utf-8")
            assert dl_obj.day_needs_fetch("frxUSDJPY", "2026-10-01") is False
            # Lock busy -> exit 75 (verified directly on both acquire_lock and acquire_connection_lock)!
            arch_d = dl_root / "arch_busy"
            arch_d.mkdir()
            lkp = arch_d / ".download.lock"
            lkp.write_text("", encoding="utf-8")
            lfd = _os_e.open(str(lkp), _os_e.O_RDWR)
            try:
                _fc_e.flock(lfd, _fc_e.LOCK_EX | _fc_e.LOCK_NB)
                try:
                    _dl_e.acquire_lock(lkp)
                    raise AssertionError("expected SystemExit(75) when .download.lock held")
                except SystemExit as exc:
                    assert exc.code == 75, f"expected exit 75, got {exc.code}"
            finally:
                _fc_e.flock(lfd, _fc_e.LOCK_UN)
                _os_e.close(lfd)

            # AdmissionState round-trip persistence + connection-lock contention exit 75!
            clk = _dl_e.acquire_connection_lock(_dl_e.CONNECTION_LOCK)
            try:
                try:
                    _dl_e.acquire_connection_lock(_dl_e.CONNECTION_LOCK)
                    raise AssertionError("expected SystemExit(75) on held connection lock")
                except SystemExit as exc:
                    assert exc.code == 75, f"expected exit 75, got {exc.code}"
                st_a = _dl_e.AdmissionState(clk)
                st_a.rest(120.0)
                nb_a = st_a.not_before
                st_b = _dl_e.AdmissionState(clk)
                assert abs(st_b.not_before - nb_a) < 1e-3 and st_b.wait(3.0) > 100.0
            finally:
                clk.close()
        finally:
            _dl_e.CONNECTION_LOCK = orig_clk
            _dl_e.CONNECTION_ADMISSION = orig_cad
            if orig_jur is None:
                _os_e.environ.pop("DERIV_HOST_JURISDICTION", None)
            else:
                _os_e.environ["DERIV_HOST_JURISDICTION"] = orig_jur

    # --- PART B: Offline Rolling Refitter (deriv_sota_rolling_refit.py) ---
    with tempfile.TemporaryDirectory() as td_rf:
        rf_root = Path(td_rf)
        f_repo = rf_root / "repo"
        _sh_e.copytree(repo_real / "books", f_repo / "books")
        pol = _srr.load_rolling_policy(bid4, repo_root=f_repo, allow_demo_canary=True)
        arch_dir = f_repo / "deriv_data" / "rolling_ticks_archive"
        v_root = f_repo / "deriv_data" / "runtime" / "rolling_vintages"

        # Synthesize minimal 130-day Downloader 1.7 archive across 7 MAJORS (with 1 holiday early close on a weekday!)
        # Use exact current 14-day block: origin 2025-08-11 + 33*14d = 2026-11-16T00:00:00Z (next refit 2026-11-30T00:00:00Z)!
        sched_ep = pol.cadence_origin_utc_epoch + 33 * 14 * 86400
        sched_dt = datetime.fromtimestamp(sched_ep, tz=timezone.utc)
        start_day = (sched_dt - timedelta(days=129)).date()
        end_day = (sched_dt - timedelta(days=1)).date()

        rng_t = np.random.default_rng(42)
        base_px = {"USDJPY": 150.0, "EURUSD": 1.08, "GBPUSD": 1.27, "USDCHF": 0.88, "USDCAD": 1.38, "AUDUSD": 0.65, "NZDUSD": 0.60}
        day_list: list[Any] = []
        d_cur = start_day
        while d_cur <= end_day:
            if d_cur.weekday() < 5:
                day_list.append(d_cur)
            d_cur = d_cur + timedelta(days=1)
        holiday_early = day_list[20]

        for p_idx, pair in enumerate(MAJORS):
            p_dir = arch_dir / "ticks" / pair
            p_dir.mkdir(parents=True, exist_ok=True)
            px = base_px[pair]
            for d_i in day_list:
                d_s = d_i.isoformat()
                t0_d = int(datetime(d_i.year, d_i.month, d_i.day, 0, 0, 0, tzinfo=timezone.utc).timestamp())
                # 1 tick/min (1440/day; holiday early close ends at 18:00Z = 1080 ticks) so settle_with_intervals(tol_s=60) settles cleanly!
                n_pts = 1080 if d_i == holiday_early else 1440
                step_s = 60
                eps = np.arange(t0_d, t0_d + n_pts * step_s, step_s, dtype=np.int64)
                deltas = rng_t.normal(0.0, px * 0.0004, size=n_pts)
                mids = px + np.cumsum(deltas)
                px = float(mids[-1])
                pq_p = p_dir / f"{pair}_{d_s}_ticks.parquet"
                import pyarrow as _pa_e
                import pyarrow.parquet as _pq_e

                tbl_t = _pa_e.Table.from_arrays(
                    [
                        _pa_e.array((eps * 1_000_000_000).astype(np.int64), type=_pa_e.timestamp("ns", tz="UTC")),
                        _pa_e.array(mids.astype(np.float64), type=_pa_e.float64()),
                    ],
                    schema=_dl_e.TICK_SCHEMA,
                )
                _pq_e.write_table(tbl_t, pq_p)
                sha_d = _hl_e.sha256(pq_p.read_bytes()).hexdigest()
                sc_obj: dict[str, Any] = {
                    "symbol": f"frx{pair}",
                    "date": d_s,
                    "complete": True,
                    "market_closed": False,
                    "gaps_reconfirmed": False,
                    "clipped_by_retention": False,
                    "clipped_by_now": False,
                    "ticks": n_pts,
                    "parquet_sha256": sha_d,
                }
                (p_dir / f"{pair}_{d_s}_ticks.meta.json").write_text(json.dumps(sc_obj), encoding="utf-8")

        # Test archive confinement refusal (outside deriv_data/)
        _expect_raises(
            ValueError,
            _ref_e.run_rolling_refit,
            book_id=bid4,
            archive_dir=rf_root / "outside_archive",
            vintage_root=v_root,
            repo_root=f_repo,
            now_epoch=sched_ep + 120,
        )

        # Test shared .download.lock contention -> ArchiveLockBusyError (and main() exits 75)!
        dl_lock = arch_dir / ".download.lock"
        dl_lock.write_text("", encoding="utf-8")
        dfd = _os_e.open(str(dl_lock), _os_e.O_RDWR)
        try:
            _fc_e.flock(dfd, _fc_e.LOCK_EX | _fc_e.LOCK_NB)
            _expect_raises(
                _ref_e.ArchiveLockBusyError,
                _ref_e.run_rolling_refit,
                book_id=bid4,
                archive_dir=arch_dir,
                vintage_root=v_root,
                repo_root=f_repo,
                now_epoch=sched_ep + 120,
            )
        finally:
            _fc_e.flock(dfd, _fc_e.LOCK_UN)
            _os_e.close(dfd)

        # Test unfinished downloader crash marker (parquet_sha256_next), wrong symbol, and clipped_by_retention refusal!
        bad_meta_p = arch_dir / "ticks" / "USDJPY" / f"USDJPY_{day_list[0].isoformat()}_ticks.meta.json"
        orig_bad_meta = bad_meta_p.read_text(encoding="utf-8")
        for mut_k, mut_v in (("parquet_sha256_next", "0" * 64), ("symbol", "frxEURUSD"), ("clipped_by_retention", True)):
            bm_obj = json.loads(orig_bad_meta)
            bm_obj[mut_k] = mut_v
            bad_meta_p.write_text(json.dumps(bm_obj), encoding="utf-8")
            _expect_raises(
                _ref_e.ArchiveIncompleteError,
                _ref_e._audit_and_plan_pair_files,
                arch_dir / "ticks",
                "USDJPY",
                first_day=start_day,
                last_day=end_day,
                trusted_root=f_repo,
            )
        bad_meta_p.write_text(orig_bad_meta, encoding="utf-8")

        # Run refitter with deterministic fast trainer stub verifying active publish + <1e-11 reload parity + --if-due + Platt abstention lockout + fit_ok=False (ModelFitFailedError)!
        def _mk_fake_fit_res(
            X_all_arg: np.ndarray,
            pool_idx_arg: np.ndarray,
            *,
            platt_coef: float,
            platt_ok: bool,
            fit_ok: bool,
        ) -> dict[str, Any]:
            if not fit_ok:
                return {"ok": False, "reason": "synthetic_fit_fail", "n_fit": 0, "n_val": 0}
            d_f = X_all_arg.shape[1]
            v_idx = pool_idx_arg[-32:] if len(pool_idx_arg) >= 32 else pool_idx_arg
            X_val_s = np.nan_to_num(X_all_arg[v_idx].astype(np.float64), nan=0.0)
            med = np.zeros(d_f, dtype=np.float64)
            mu = np.zeros(d_f, dtype=np.float64)
            sd = np.ones(d_f, dtype=np.float64)
            X_val_s = np.clip((X_val_s - mu) / sd, -5.0, 5.0)
            n_seeds_f = int(pol.policy_dict.get("n_seeds", 5))
            n_comp_f = min(int(pol.policy_dict.get("n_components", 500)), len(X_val_s))
            gamma_f = 1.0 / d_f
            y_f = np.arange(len(X_val_s)) % 2
            ny_list = []
            sgd_list = []
            probs = []
            for sd_i in range(n_seeds_f):
                ny = Nystroem(kernel="rbf", gamma=gamma_f, n_components=n_comp_f, random_state=int(sd_i)).fit(X_val_s)
                Z = ny.transform(X_val_s)
                clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=50, random_state=int(sd_i)).fit(Z, y_f)
                ny_list.append(ny)
                sgd_list.append(clf)
                probs.append(clf.predict_proba(Z)[:, 1])
            return {
                "ok": True,
                "platt_ok": platt_ok,
                "med": med,
                "mu": mu,
                "sd": sd,
                "ny_list": ny_list,
                "sgd_list": sgd_list,
                "conf_thr": 0.05,
                "platt_coef": platt_coef,
                "platt_intercept": 0.25,
                "n_fit": int(len(pool_idx_arg)),
                "n_val": int(len(v_idx)),
                "val_idx": v_idx,
                "p_val": np.mean(probs, axis=0),
            }

        orig_fit_fn = _ref_e.fit_rolling_window_ens5
        try:
            # 1. Active publish (verifies <1e-11 reload parity inside _stage_immutable_vintage_dir!)
            _ref_e.fit_rolling_window_ens5 = lambda X_a, dec_t, ent, ext, ret, pidx, *a, **kw: _mk_fake_fit_res(X_a, pidx, platt_coef=0.42, platt_ok=True, fit_ok=True)  # type: ignore[assignment]
            out_ok = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=sched_ep + 120
            )
            assert out_ok["status"] == "published_active" and out_ok["vintage_id"]

            # 2. --if-due skips cleanly on same schedule slot
            out_due = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=sched_ep + 180, if_due=True
            )
            assert out_due["status"] == "skipped_not_due"

            # 3. fit_ok=False -> raises ModelFitFailedError (exit 5 in CLI) WITHOUT overwriting active state!
            _ref_e.fit_rolling_window_ens5 = lambda X_a, dec_t, ent, ext, ret, pidx, *a, **kw: _mk_fake_fit_res(X_a, pidx, platt_coef=0.0, platt_ok=False, fit_ok=False)  # type: ignore[assignment]
            _expect_raises(
                _ref_e.ModelFitFailedError,
                _ref_e.run_rolling_refit,
                book_id=bid4,
                archive_dir=arch_dir,
                vintage_root=v_root,
                repo_root=f_repo,
                now_epoch=sched_ep + 200,
                force=True,
            )

            # 3b. Durable manual revocation via CLI --revoke-reason: blocks --if-due AND --force until explicit --resume-after-revoke!
            import contextlib as _ctx_rf
            import io as _io_rf
            from unittest import mock as _mock_rf
            orig_ref_root = _ref_e.REPO_ROOT
            _ref_e.REPO_ROOT = f_repo
            try:
                buf_rev = _io_rf.StringIO()
                with _mock_rf.patch.object(_ref_e.time, "time", return_value=float(sched_ep + 210)):
                    with _ctx_rf.redirect_stdout(buf_rev):
                        rc_rev = _ref_e.main([
                            "--book-id", bid4,
                            "--vintage-root", str(v_root),
                            "--revoke-reason", "operator_emergency_halt",
                        ])
                assert rc_rev == 0
                rev_cli_out = json.loads(buf_rev.getvalue())
                assert rev_cli_out["status"] == "revoked" and rev_cli_out["reason"] == "operator_emergency_halt"
            finally:
                _ref_e.REPO_ROOT = orig_ref_root
            # Ensure subsequent refit timestamps sit strictly >= CLI revocation's wall-clock published_epoch
            rev_pub_ep = int(_srr.load_verified_transitions(v_root / bid4, expected_book_id=bid4, expected_policy_cid=pol.content_id, max_vintage_age_days=14, trusted_root=f_repo)[0][-1]["published_epoch"])
            test_now_after_rev = max(sched_ep + 220, rev_pub_ep + 5)
            # Re-align sched_ep window if CLI wall clock was earlier/later; here sched_ep is 2026-11-30 > 2026-11-26 so sched_ep + 220 > rev_pub_ep!
            assert test_now_after_rev >= rev_pub_ep
            _ref_e.fit_rolling_window_ens5 = lambda X_a, dec_t, ent, ext, ret, pidx, *a, **kw: _mk_fake_fit_res(X_a, pidx, platt_coef=0.55, platt_ok=True, fit_ok=True)  # type: ignore[assignment]
            out_rev_due = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=test_now_after_rev, if_due=True
            )
            assert out_rev_due["status"] == "skipped_manual_revocation_active"
            out_rev_force = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=test_now_after_rev + 5, force=True
            )
            assert out_rev_force["status"] == "skipped_manual_revocation_active"
            out_resumed = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=test_now_after_rev + 10, resume_after_revoke=True
            )
            assert out_resumed["status"] == "published_active"

            # 3c. Intervening revocation mid-fit MUST cause active commit to fail closed (rolling_journal_head_changed_during_fit)!
            def _fit_with_concurrent_revoke(X_a: Any, dec_t: Any, ent: Any, ext: Any, ret: Any, pidx: Any, *a: Any, **kw: Any) -> dict[str, Any]:
                _srr.commit_rolling_transition(
                    v_root / bid4,
                    policy=pol,
                    status="revoked",
                    published_epoch=test_now_after_rev + 15,
                    scheduled_refit_epoch=sched_ep,
                    next_refit_epoch=sched_ep + 14 * 86400,
                    reason="concurrent_midfit_revoke",
                    trusted_root=f_repo,
                )
                return _mk_fake_fit_res(X_a, pidx, platt_coef=0.60, platt_ok=True, fit_ok=True)

            _ref_e.fit_rolling_window_ens5 = _fit_with_concurrent_revoke  # type: ignore[assignment]
            _expect_raises(
                _srr.RollingVintageError,
                _ref_e.run_rolling_refit,
                book_id=bid4,
                archive_dir=arch_dir,
                vintage_root=v_root,
                repo_root=f_repo,
                now_epoch=test_now_after_rev + 16,
                force=True,
            )

            # 4. platt_coef <= 0 -> commits abstained; subsequent refit EVEN AFTER revocation + --resume-after-revoke MUST stay locked out!
            _ref_e.fit_rolling_window_ens5 = lambda X_a, dec_t, ent, ext, ret, pidx, *a, **kw: _mk_fake_fit_res(X_a, pidx, platt_coef=-0.25, platt_ok=False, fit_ok=True)  # type: ignore[assignment]
            out_ab = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=test_now_after_rev + 20, resume_after_revoke=True
            )
            assert out_ab["status"] == "abstained"
            # Appending a manual revocation in the same block MUST NOT clear the abstention lockout!
            _srr.commit_rolling_transition(
                v_root / bid4,
                policy=pol,
                status="revoked",
                published_epoch=test_now_after_rev + 30,
                scheduled_refit_epoch=sched_ep,
                next_refit_epoch=sched_ep + 14 * 86400,
                reason="revoke_after_abstention",
                trusted_root=f_repo,
            )
            _ref_e.fit_rolling_window_ens5 = lambda X_a, dec_t, ent, ext, ret, pidx, *a, **kw: _mk_fake_fit_res(X_a, pidx, platt_coef=0.99, platt_ok=True, fit_ok=True)  # type: ignore[assignment]
            out_locked = _ref_e.run_rolling_refit(
                book_id=bid4, archive_dir=arch_dir, vintage_root=v_root, repo_root=f_repo, now_epoch=test_now_after_rev + 40, force=True, resume_after_revoke=True
            )
            assert out_locked["status"] == "skipped_abstained_block_locked", f"expected lockout after revoke, got {out_locked}"
        finally:
            _ref_e.fit_rolling_window_ens5 = orig_fit_fn  # type: ignore[assignment]

    # --- PART C: Rotating-Vintage G6 + 4-Book Demo MVT + Persisted 3-Book Cutoff E2E ---
    with tempfile.TemporaryDirectory() as td_g6:
        root = Path(td_g6)
        f_home = root / "home"
        f_home.mkdir()
        f_repo = root / "repo"
        _sh_e.copytree(repo_real / "books", f_repo / "books")
        v_root = f_repo / "deriv_data" / "runtime" / "rolling_vintages"
        book_v_dir = v_root / bid4
        log_d = f_repo / "logs" / "sota_runtime"
        log_d.mkdir(parents=True)
        q_db = f_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        q_db.parent.mkdir(parents=True, exist_ok=True)
        rcpt = f_home / "rcpt.json"
        rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": "DMO55667788",
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-11-26T00:00:00Z",
            }),
            encoding="utf-8",
        )
        pol = _srr.load_rolling_policy(bid4, repo_root=f_repo, allow_demo_canary=True)

        # Past timeline (< 2026-11-26 so cutoff sealing obeys cutoff <= now!):
        # Pre-cutover 3-book era: 2026-09-15..2026-09-30; Cutoff sealed at 2026-10-01T00:00:00Z!
        # Post-cutover 4-book era: V1 active Oct 1..15; V2 active Oct 15..29; Revoked at Oct 28T00:00:00Z.
        t_pre = int(datetime(2026, 9, 15, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_cut = int(datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_v1 = t_cut
        t_v2 = t_v1 + 14 * 86400
        t_rev = t_v2 + 13 * 86400  # Oct 28 00:00Z
        cut_iso = "2026-10-01T00:00:00Z"
        eval_end_iso = "2026-10-29T00:00:00Z"
        tr_v1 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_v1, pub_ep=t_v1 + 60, seed=21, trusted_root=f_repo)
        tr_v2 = _stage_test_rolling_vintage(book_v_dir, pol, sched_ep=t_v2, pub_ep=t_v2 + 60, seed=22, trusted_root=f_repo)
        tr_rev = _srr.commit_rolling_transition(
            book_v_dir,
            policy=pol,
            status="revoked",
            published_epoch=t_rev,
            scheduled_refit_epoch=t_v2,
            next_refit_epoch=t_v2 + 14 * 86400,
            reason="end_of_test_revoke",
            trusted_root=f_repo,
        )

        # Register prospective cohort anchors for ALL 4 books (3 static starting Sep 15 + 1 rolling starting Oct 1)
        conn = _create_bound_v3_test_db(q_db, "DMO55667788")
        conn.close()
        coh_start_static = "2026-09-15T00:00:00Z"
        coh_start = cut_iso
        for b_anc in _ex_e.PHASE1_ORDERED_BOOK_IDS:
            _ex_e.register_cohort_anchor(
                queue_db=q_db,
                account_id="DMO55667788",
                account_mode="demo",
                book_id=b_anc,
                cohort_start_utc=coh_start_static,
                venue_time_epoch=t_pre - 120,
                receipt_path=rcpt,
                repo_root=f_repo,
                pw_home=f_home,
            )
        _ex_e.register_cohort_anchor(
            queue_db=q_db,
            account_id="DMO55667788",
            account_mode="demo",
            book_id=bid4,
            cohort_start_utc=coh_start,
            venue_time_epoch=t_v1 - 120,
            receipt_path=rcpt,
            repo_root=f_repo,
            pw_home=f_home,
        )

        # Helper to insert one settled contract + signal
        conn = _ex_e.connect_sota_queue_v3(q_db, expected_account_id="DMO55667788", expected_account_mode="demo")
        reg_map = _pnl_e._load_registered_books(f_repo)
        # Advance durable SQLite rolling watermark to seq=3 (rev)
        _srr.verify_and_update_rolling_watermark(
            conn,
            book_id=bid4,
            policy_content_id=pol.content_id,
            transitions=[tr_v1, tr_v2, tr_rev],
            now_epoch=t_rev + 60,
            persist=True,
        )

        def _ins_trade(
            conn_i: Any,
            b_id: str,
            trade_tag: str,
            cur_ep_i: int,
            *,
            won: bool,
            tr_use: dict[str, Any] | None = None,
            po_override: int | None = None,
            portfolio_mode: str = "4book",
        ) -> int:
            hm = int(reg_map[b_id]["horizon_minutes"])
            v_st = cur_ep_i + 2
            v_en = v_st + hm * 60
            sig_iso = datetime.fromtimestamp(cur_ep_i, tz=timezone.utc).isoformat()
            cls_iso = datetime.fromtimestamp(v_en + 1, tz=timezone.utc).isoformat()
            if b_id == bid4:
                assert tr_use is not None
                cid_b = str(tr_use["vintage_content_id"])
                spj_obj: dict[str, Any] = {
                    "book_id": b_id,
                    "book_mode": _srr.ROLLING_BOOK_MODE,
                    "portfolio_mode": portfolio_mode,
                    "pair": "USDJPY",
                    "side": "UP",
                    "horizon_minutes": hm,
                    "contract_family": "risefall",
                    "signal_close_utc": sig_iso,
                    "policy_content_id": pol.content_id,
                    "book_content_id": cid_b,
                    "vintage_id": tr_use["vintage_id"],
                    "transition_seq": int(tr_use["seq"]),
                    "transition_sha256": tr_use["transition_sha256"],
                    "vintage_valid_from_epoch": int(tr_use["valid_from_epoch"]),
                    "vintage_valid_until_epoch": int(tr_use["valid_until_epoch"]),
                }
            else:
                cid_b = str(reg_map[b_id]["content_id"])
                spj_obj = {"book_id": b_id, "book_content_id": cid_b, "portfolio_mode": portfolio_mode}
            sid_t = f"sig-{b_id}-{trade_tag}"
            cid_t = f"con-{b_id}-{trade_tag}"
            st_str = "won" if won else "lost"
            po_c = po_override if po_override is not None else (180 if hm == 15 else 182)
            sp_c = po_c if won else 0
            pf_c = (po_c - 100) if won else -100
            conn_i.execute(
                """
                INSERT INTO sota_signals (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, contract_id, proposal_id, created_utc, updated_utc
                ) VALUES (?, ?, 'USDJPY', ?, 'UP', 'wall', 0, ?, 0.56, 0.63, ?, 'bought', 'buy_confirmed', ?, 'p1', ?, ?)
                """,
                (sid_t, b_id, hm, sig_iso, json.dumps(spj_obj, sort_keys=True), cid_t, sig_iso, cls_iso),
            )
            conn_i.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, venue_terminal_status,
                    venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                    proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
                ) VALUES (?, ?, ?, ?, 'DMO55667788', 'demo', 'USDJPY', ?, 'UP', 'risefall', 0, 0,
                          100, ?, ?, ?, 1, ?, ?, ?, 'frxUSDJPY', 'CALL', ?, ?, 'p1', ?, 'rh', ?, ?, ?)
                """,
                (cid_t, sid_t, b_id, cid_b, hm, po_c, sp_c, pf_c, v_st, v_en, st_str, sig_iso, st_str, cls_iso, sig_iso, cls_iso, cls_iso),
            )
            return v_en + 120

        # Populate 50 pre-cutoff settled trades on each of the 3 static books (in [Sep 15, Oct 1), portfolio_mode='3book')
        cur_pre = t_pre + 3600
        for i_pre in range(50):
            for b_st in _ex_e.PHASE1_ORDERED_BOOK_IDS:
                cur_pre = _ins_trade(conn, b_st, f"pre-{i_pre}", cur_pre, won=(i_pre % 5 != 0), portfolio_mode="3book")
        assert cur_pre < t_cut
        # Populate 55 post-cutoff rolling trades spanning V1 (28) + V2 (27), portfolio_mode='4book'
        cur_post = t_v1 + 3600
        for i_rl in range(55):
            if i_rl == 28 and cur_post < t_v2 + 3600:
                cur_post = t_v2 + 3600
            tr_use = tr_v1 if i_rl < 28 else tr_v2
            cur_post = _ins_trade(conn, bid4, str(i_rl), cur_post, won=(i_rl % 5 != 0), tr_use=tr_use, portfolio_mode="4book")
        conn.commit()
        conn.close()

        # 0. Unsealed 4-book MVT MUST HALT_INVESTIGATE with missing_or_invalid_3book_cohort_cutoff!
        mvt4_unsealed = _pnl_e.evaluate_portfolio_mvt(
            q_db,
            book_ids=_pnl_e.DEFAULT_PHASE1_4BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo,
            canonical_db_path=q_db,
            canonical_log_dir=log_d,
            rolling_vintage_root=v_root,
            canonical_rolling_vintage_root_path=v_root,
            enforce_canonical_db=True,
            eval_now_utc=eval_end_iso,
            log_dir=log_d,
        )
        assert mvt4_unsealed["verdict"] == "HALT_INVESTIGATE" and "missing_or_invalid_3book_cohort_cutoff" in mvt4_unsealed["reasons"]

        # Seal 3-book cohort cutoff via CLI --seal-3book-cohort-cutoff (verifying redacted account_id_sha256 output)!
        import contextlib as _ctx_cl
        import io as _io_cl
        orig_q_fn = _ex_e.canonical_sota_queue_path
        orig_pw_fn = _ex_e.canonical_pw_home
        orig_env_cli = {k: _os_e.environ.get(k) for k in ("DERIV_ACCOUNT_ID", "DERIV_APP_ID", "DERIV_PAT")}
        _ex_e.canonical_sota_queue_path = lambda _m, repo_root=None: q_db  # type: ignore[assignment]
        _ex_e.canonical_pw_home = lambda: f_home  # type: ignore[assignment]
        _os_e.environ["DERIV_ACCOUNT_ID"] = "DMO55667788"
        _os_e.environ["DERIV_APP_ID"] = "1089"
        _os_e.environ["DERIV_PAT"] = "dummy-pat"
        try:
            buf_seal = _io_cl.StringIO()
            with _ctx_cl.redirect_stdout(buf_seal):
                rc_seal = _ex_e.main([
                    "--seal-3book-cohort-cutoff",
                    "--cutoff-utc", cut_iso,
                    "--reason", "pre_4book_cutover_test",
                    "--account-mode", "demo",
                    "--credential-isolation-receipt", str(rcpt),
                ])
            assert rc_seal == 0
            seal_cli_txt = buf_seal.getvalue()
            assert "DMO55667788" not in seal_cli_txt
            sealed = json.loads(seal_cli_txt)
            assert sealed["status"] == "sealed" and sealed["cutoff"]["cutoff_utc"] == cut_iso
        finally:
            _ex_e.canonical_sota_queue_path = orig_q_fn  # type: ignore[assignment]
            _ex_e.canonical_pw_home = orig_pw_fn  # type: ignore[assignment]
            for k_e, v_e in orig_env_cli.items():
                if v_e is None:
                    _os_e.environ.pop(k_e, None)
                else:
                    _os_e.environ[k_e] = v_e
        sealed2 = _ex_e.seal_3book_cohort_cutoff(
            queue_db=q_db,
            account_id="DMO55667788",
            account_mode="demo",
            cutoff_utc=cut_iso,
            reason="pre_4book_cutover_test",
            receipt_path=rcpt,
            pw_home=f_home,
        )
        assert sealed2["status"] == "idempotent_existing_cutoff"
        _expect_raises(
            ExecutorError,
            _ex_e.seal_3book_cohort_cutoff,
            queue_db=q_db,
            account_id="DMO55667788",
            account_mode="demo",
            cutoff_utc="2026-10-02T00:00:00Z",
            reason="conflict",
            receipt_path=rcpt,
            pw_home=f_home,
        )

        # 0b. 4-book MVT with 150 PRE-cutoff static fills and 0 POST-cutoff static fills MUST stay HOLD_COLLECTING (NEVER FULL_G6)!
        mvt4_zero_post_static = _pnl_e.evaluate_portfolio_mvt(
            q_db,
            book_ids=_pnl_e.DEFAULT_PHASE1_4BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo,
            canonical_db_path=q_db,
            canonical_log_dir=log_d,
            rolling_vintage_root=v_root,
            canonical_rolling_vintage_root_path=v_root,
            enforce_canonical_db=True,
            eval_now_utc=eval_end_iso,
            log_dir=log_d,
        )
        assert mvt4_zero_post_static["verdict"] == "HOLD_COLLECTING", f"expected HOLD_COLLECTING with 0 post-cutoff static fills, got {mvt4_zero_post_static['verdict']}"
        assert mvt4_zero_post_static["pillar2_live_payout_parity"]["by_horizon"]["15m"]["n"] == 0
        assert mvt4_zero_post_static["pillar2_live_payout_parity"]["by_horizon"]["30m"]["n"] == 0
        assert mvt4_zero_post_static["pillar2_live_payout_parity"]["by_horizon"]["60m"]["n"] == 55

        # Now add 20 post-cutoff settled trades on each of the 3 static books (portfolio_mode='4book')
        # PLUS 5 post-rollback 3-book static trades (portfolio_mode='3book') that MUST be excluded from the 4-book pool!
        conn = _ex_e.connect_sota_queue_v3(q_db, expected_account_id="DMO55667788", expected_account_mode="demo")
        cur_post_st = cur_post + 3600
        for i_pst in range(20):
            for b_st in _ex_e.PHASE1_ORDERED_BOOK_IDS:
                cur_post_st = _ins_trade(conn, b_st, f"post-{i_pst}", cur_post_st, won=(i_pst % 5 != 0), portfolio_mode="4book")
        for i_rb in range(5):
            cur_post_st = _ins_trade(conn, "USDJPY.sota_ens5_m15_up.v1", f"rb3-{i_rb}", cur_post_st, won=True, portfolio_mode="3book")
        conn.commit()
        conn.close()

        # 1. Single-book rolling G6: demo_rolling_g6_passed=True, promotion_eligible=False, live_real_money_eligible=False!
        g6_roll = _pnl_e.summarize_settled_queue(
            q_db,
            min_settled_for_promotion=50,
            book_id=bid4,
            repo_root=f_repo,
            require_registered_book=True,
            cohort_start_utc=coh_start,
            expected_account_id="DMO55667788",
            expected_stake_usd="1.00",
            eval_now_utc=eval_end_iso,
            canonical_db_path=q_db,
            enforce_canonical_db=True,
            rolling_vintage_root=v_root,
            canonical_rolling_vintage_root_path=v_root,
        )
        assert g6_roll["demo_rolling_g6_passed"] is True, f"rolling G6 failed: {g6_roll}"
        assert g6_roll["promotion_eligible"] is False
        assert g6_roll["promotion_eligible_books"] == []
        assert g6_roll["live_real_money_eligible"] is False
        assert g6_roll["settled_contracts"] == 55

        # 1b. Legacy v2 summarize_settled_queue MUST unconditionally veto rolling book (BOTH with repo_root and repo_root=None)!
        v2_db = root / "v2_veto.sqlite"
        _sh_e.copy2(q_db, v2_db)
        c_v2 = _sq_e.connect(str(v2_db))
        c_v2.execute("UPDATE sota_contracts SET book_content_id=? WHERE book_id=?", (pol.content_id, bid4))
        c_v2.commit()
        c_v2.close()
        for rr_arg in (f_repo, None):
            v2_rep = _pnl_e.summarize_settled_queue(v2_db, min_settled_for_promotion=50, book_id=bid4, repo_root=rr_arg)
            assert v2_rep["promotion_eligible"] is False and bid4 not in v2_rep["promotion_eligible_books"]
            assert "rolling_book_demo_only_never_live_eligible" in v2_rep["reasons"]

        # 2. Negative rolling G6: alternate non-canonical vintage dir refused EVEN WHEN enforce_canonical_db=False!
        alt_v_root = root / "alt_vintages"
        _sh_e.copytree(v_root, alt_v_root)
        g6_alt = _pnl_e.summarize_settled_queue(
            q_db,
            min_settled_for_promotion=50,
            book_id=bid4,
            repo_root=f_repo,
            require_registered_book=True,
            cohort_start_utc=coh_start,
            expected_account_id="DMO55667788",
            expected_stake_usd="1.00",
            eval_now_utc=eval_end_iso,
            enforce_canonical_db=False,
            rolling_vintage_root=alt_v_root,
        )
        assert g6_alt["demo_rolling_g6_passed"] is False and "rolling_journal_non_canonical" in g6_alt["reasons"]

        # 3. Negative rolling G6: post-revocation fill (v_start >= t_rev) refused with rolling_vintage_window_violation!
        post_rev_db = root / "post_rev.sqlite"
        _sh_e.copy2(q_db, post_rev_db)
        c_pr = _sq_e.connect(str(post_rev_db))
        pr_sig_iso = datetime.fromtimestamp(t_rev + 58, tz=timezone.utc).isoformat()
        c_pr.execute(
            "UPDATE sota_contracts SET venue_start_epoch=?, venue_end_epoch=?, signal_close_utc=?, closed_utc=? WHERE contract_id=?",
            (t_rev + 60, t_rev + 3660, pr_sig_iso, datetime.fromtimestamp(t_rev + 3661, tz=timezone.utc).isoformat(), f"con-{bid4}-54"),
        )
        old_p = json.loads(c_pr.execute("SELECT payload_json FROM sota_signals WHERE signal_id=?", (f"sig-{bid4}-54",)).fetchone()[0])
        old_p["signal_close_utc"] = pr_sig_iso
        c_pr.execute("UPDATE sota_signals SET signal_close_utc=?, payload_json=? WHERE signal_id=?", (pr_sig_iso, json.dumps(old_p), f"sig-{bid4}-54"))
        c_pr.commit()
        c_pr.close()
        g6_pr = _pnl_e.summarize_settled_queue(
            post_rev_db, min_settled_for_promotion=50, book_id=bid4, repo_root=f_repo, require_registered_book=True,
            cohort_start_utc=coh_start, expected_account_id="DMO55667788", expected_stake_usd="1.00", eval_now_utc=eval_end_iso,
            canonical_db_path=post_rev_db, enforce_canonical_db=True, rolling_vintage_root=v_root, canonical_rolling_vintage_root_path=v_root,
        )
        assert g6_pr["demo_rolling_g6_passed"] is False and any("rolling_vintage_window_violation" in r for r in g6_pr["reasons"])

        # 4a. Negative rolling G6: stale SQLite watermark (max_seq=1 while fills cite seq=2) -> rolling_watermark_sequence_not_covered!
        stale_wm_db = root / "stale_wm.sqlite"
        _sh_e.copy2(q_db, stale_wm_db)
        c_sw = _sq_e.connect(str(stale_wm_db))
        wm_k = _srr.rolling_watermark_key(bid4, pol.content_id)
        c_sw.execute(
            "UPDATE sota_risk_state SET value_json=? WHERE key=?",
            (json.dumps({
                "schema": "sota-rolling-watermark/v1", "book_id": bid4, "policy_content_id": pol.content_id,
                "max_seq": 1, "last_transition_sha256": tr_v1["transition_sha256"],
                "max_seen_epoch": t_v1 + 120, "updated_utc": tr_v1["published_utc"],
            }), wm_k),
        )
        c_sw.commit()
        c_sw.close()
        g6_sw = _pnl_e.summarize_settled_queue(
            stale_wm_db, min_settled_for_promotion=50, book_id=bid4, repo_root=f_repo, require_registered_book=True,
            cohort_start_utc=coh_start, expected_account_id="DMO55667788", expected_stake_usd="1.00", eval_now_utc=eval_end_iso,
            canonical_db_path=stale_wm_db, enforce_canonical_db=True, rolling_vintage_root=v_root, canonical_rolling_vintage_root_path=v_root,
        )
        assert g6_sw["demo_rolling_g6_passed"] is False and any("rolling_watermark_sequence_not_covered" in r for r in g6_sw["reasons"])

        # 4b. Negative rolling G6: below-floor rolling payout ($1.77 < 1.78) -> payout_below_min_floor!
        low_po_db = root / "low_po.sqlite"
        _sh_e.copy2(q_db, low_po_db)
        c_lp = _sq_e.connect(str(low_po_db))
        c_lp.execute("UPDATE sota_contracts SET payout_cents=177, sell_price_cents=177, profit_cents=77 WHERE contract_id=?", (f"con-{bid4}-1",))
        c_lp.commit()
        c_lp.close()
        g6_lp = _pnl_e.summarize_settled_queue(
            low_po_db, min_settled_for_promotion=50, book_id=bid4, repo_root=f_repo, require_registered_book=True,
            cohort_start_utc=coh_start, expected_account_id="DMO55667788", expected_stake_usd="1.00", eval_now_utc=eval_end_iso,
            canonical_db_path=low_po_db, enforce_canonical_db=True, rolling_vintage_root=v_root, canonical_rolling_vintage_root_path=v_root,
        )
        assert g6_lp["demo_rolling_g6_passed"] is False and any("payout_below_min_floor" in r for r in g6_lp["reasons"])

        # 4c. Negative rolling G6: contradictory sig_payload_json (book_mode='static') -> rolling_vintage_provenance_mismatch!
        bad_spj_db = root / "bad_spj.sqlite"
        _sh_e.copy2(q_db, bad_spj_db)
        c_bs = _sq_e.connect(str(bad_spj_db))
        p0 = json.loads(c_bs.execute("SELECT payload_json FROM sota_signals WHERE signal_id=?", (f"sig-{bid4}-0",)).fetchone()[0])
        p0["book_mode"] = "static"
        c_bs.execute("UPDATE sota_signals SET payload_json=? WHERE signal_id=?", (json.dumps(p0), f"sig-{bid4}-0"))
        c_bs.commit()
        c_bs.close()
        g6_bs = _pnl_e.summarize_settled_queue(
            bad_spj_db, min_settled_for_promotion=50, book_id=bid4, repo_root=f_repo, require_registered_book=True,
            cohort_start_utc=coh_start, expected_account_id="DMO55667788", expected_stake_usd="1.00", eval_now_utc=eval_end_iso,
            canonical_db_path=bad_spj_db, enforce_canonical_db=True, rolling_vintage_root=v_root, canonical_rolling_vintage_root_path=v_root,
        )
        assert g6_bs["demo_rolling_g6_passed"] is False and any("rolling_vintage_provenance_mismatch" in r for r in g6_bs["reasons"])

        # 5. Full 4-book --portfolio-mvt-report emits strictly Demo-only verdict DEMO_4BOOK_FULL_G6_REVIEW_PENDING_OWNER!
        mvt4 = _pnl_e.evaluate_portfolio_mvt(
            q_db,
            book_ids=_pnl_e.DEFAULT_PHASE1_4BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo,
            canonical_db_path=q_db,
            canonical_log_dir=log_d,
            rolling_vintage_root=v_root,
            canonical_rolling_vintage_root_path=v_root,
            enforce_canonical_db=True,
            eval_now_utc=eval_end_iso,
            log_dir=log_d,
        )
        assert mvt4["verdict"] == "DEMO_4BOOK_FULL_G6_REVIEW_PENDING_OWNER", f"unexpected 4-book verdict: {mvt4}"
        assert "LIVE" not in mvt4["verdict"]
        assert mvt4["four_book_cohort_start_utc"] == cut_iso
        assert mvt4["pillar3_portfolio_sequential_wr"]["all_books_strict_g6_eligible"] is False
        assert mvt4["pillar3_portfolio_sequential_wr"]["all_books_demo_g6_eligible"] is True
        assert mvt4["pillar3_portfolio_sequential_wr"]["rolling_book_live_real_money_eligible"] is False
        assert mvt4["by_book"][bid4]["demo_rolling_g6_passed"] is True and mvt4["by_book"][bid4]["g6_promotion_eligible"] is False
        assert "60m" in mvt4["pillar2_live_payout_parity"]["by_horizon"]
        # Post-rollback 3-book fills (portfolio_mode='3book') MUST NOT enter the 4-book 15m horizon pool (exact 20, not 25)!
        assert mvt4["pillar2_live_payout_parity"]["by_horizon"]["15m"]["n"] == 20

        # 6. Sealed 3-book MVT stays clean even when a post-cutoff open static fill AND post-cutoff buy_intent exist!
        open_post_db = root / "open_post.sqlite"
        _sh_e.copy2(q_db, open_post_db)
        c_op = _sq_e.connect(str(open_post_db))
        t_open_sig = t_cut + 7200
        open_sig_iso = datetime.fromtimestamp(t_open_sig, tz=timezone.utc).isoformat()
        c_op.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, reason, contract_id, proposal_id, created_utc, updated_utc
            ) VALUES ('sig-post-open', 'USDJPY.sota_ens5_m30_up.v1', 'USDJPY', 30, 'UP', 'wall', 0, ?, 0.56, 0.63, '{}', 'bought', 'buy_confirmed', 'con-post-open', 'p1', ?, ?)
            """,
            (open_sig_iso, open_sig_iso, open_sig_iso),
        )
        c_op.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, signal_close_utc, status,
                proposal_id, expected_expiry_utc, raw_hash, opened_utc, updated_utc
            ) VALUES ('con-post-open', 'sig-post-open', 'USDJPY.sota_ens5_m30_up.v1', ?, 'DMO55667788', 'demo', 'USDJPY', 30, 'UP', 'risefall', 0, 0,
                      100, 182, 1, ?, ?, ?, 'open', 'p1', ?, 'rh', ?, ?)
            """,
            (reg_map["USDJPY.sota_ens5_m30_up.v1"]["content_id"], t_open_sig + 2, t_open_sig + 1802, open_sig_iso, open_sig_iso, open_sig_iso, open_sig_iso),
        )
        c_op.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, reason, created_utc, updated_utc
            ) VALUES ('sig-post-intent', ?, 'USDJPY', 60, 'UP', 'wall', 0, ?, 0.56, 0.63, '{}', 'buy_intent', 'p2', ?, ?)
            """,
            (bid4, open_sig_iso, open_sig_iso, open_sig_iso),
        )
        c_op.commit()
        c_op.close()

        mvt3_capped = _pnl_e.evaluate_portfolio_mvt(
            open_post_db,
            book_ids=_pnl_e.DEFAULT_PHASE1_PORTFOLIO_BOOKS,
            repo_root=f_repo,
            canonical_db_path=open_post_db,
            canonical_log_dir=log_d,
            enforce_canonical_db=True,
            eval_now_utc=eval_end_iso,
            log_dir=log_d,
        )
        assert mvt3_capped["verdict"] != "HALT_INVESTIGATE", f"post-cutoff open fill poisoned sealed 3-book MVT: {mvt3_capped}"
        assert mvt3_capped["three_book_cohort_cutoff_utc"] == cut_iso
        assert mvt3_capped["eval_now_utc"] == cut_iso
        assert mvt3_capped["by_book"]["USDJPY.sota_ens5_m30_up.v1"]["n"] == 50
        assert mvt3_capped["pillar1_execution_and_parity"]["unresolved_signals"] == 0
        assert mvt3_capped["pillar1_execution_and_parity"]["live_unresolved_signals_total"] == 1


def test_weekend_market_closed_standby_and_reopen() -> None:
    """Comprehensive regression suite covering weekend MarketIsClosed standby, continuity repair, and adversarial failure modes."""
    import os as _os_w
    import shutil as _sh_w
    import sqlite3 as _sq_w
    import time as _tm_w
    import websockets.exceptions as _ws_exc
    import deriv_sota_executor as _ex_w
    import deriv_sota_tick_stream as _ts_w
    from deriv_client import DerivAPIError

    repo_real = Path(__file__).resolve().parents[1]

    # 1. Verify ops/deriv-sota-4book-cutover.conf carries 4-book memory headroom (measured 563.9 MiB > 512M base)
    cutover_conf = (repo_real / "ops" / "deriv-sota-4book-cutover.conf").read_text(encoding="utf-8")
    assert "\nMemoryHigh=1G\n" in cutover_conf
    assert "\nMemoryMax=1536M" in cutover_conf

    # 2. Structured classifier & weekend clock schedule boundary tests (Finding #1: NEVER spoofable via error prose!)
    closed_msg = (
        "Deriv error for req_id=8: {'code': 'MarketIsClosed', "
        "'message': 'This market is presently closed. Market will open at 2026-11-30 00:00:00.', "
        "'subscription': {'id': 'a1312eeb-24a4-41cc-aa5b-5101f327342c'}}"
    )
    assert _ex_w.is_market_closed_error(DerivAPIError("closed", code="MarketIsClosed")) is True
    assert _ex_w.is_market_closed_error("MarketIsClosed") is True
    assert _ex_w.is_market_closed_error(DerivAPIError("{'code': 'MarketIsClosed'}", code="RateLimit")) is False
    assert _ex_w.is_market_closed_error(DerivAPIError("{'code': 'MarketIsClosed'}", code=None)) is False
    assert _ex_w.is_market_closed_error("resubscribe failed: {'code': 'MarketIsClosed'}") is False
    assert _ex_w.is_market_closed_error("resubscribe failed: {'code': 'InvalidSymbol', 'message': 'bad'}") is False
    assert _ex_w.is_market_closed_error(None) is False

    expected_open = int(datetime(2026, 11, 30, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    assert _ex_w.parse_market_open_epoch(closed_msg) == expected_open
    assert _ex_w.parse_market_open_epoch("no hint here") is None

    fri_close = datetime(2026, 11, 27, 20, 56, 0, tzinfo=timezone.utc).timestamp()
    assert _ex_w.compute_market_closed_next_probe_epoch(fri_close, expected_open) == fri_close + 1800.0
    sun_2345 = datetime(2026, 11, 29, 23, 45, 0, tzinfo=timezone.utc).timestamp()
    assert _ex_w.compute_market_closed_next_probe_epoch(sun_2345, expected_open) == float(expected_open - 60)
    sun_2359 = datetime(2026, 11, 29, 23, 59, 0, tzinfo=timezone.utc).timestamp()
    assert _ex_w.compute_market_closed_next_probe_epoch(sun_2359, expected_open) == float(expected_open + 5)
    mon_0010s = datetime(2026, 11, 30, 0, 0, 10, tzinfo=timezone.utc).timestamp()
    assert _ex_w.compute_market_closed_next_probe_epoch(mon_0010s, expected_open) == mon_0010s + 30.0
    assert _ex_w.compute_market_closed_next_probe_epoch(fri_close, None) == fri_close + 300.0
    assert _ex_w.compute_market_closed_next_probe_epoch(fri_close, int(fri_close - 3600)) == fri_close + 300.0
    assert _ex_w.compute_market_closed_next_probe_epoch(fri_close, int(fri_close + 10 * 86400)) == fri_close + 300.0

    # 3. Transport hardening tests (Finding #4b blocked ws.send timeout & Finding #6 partial reconnect timeout)
    async def _run_transport_hardening_tests() -> None:
        class _BlockedSendWS:
            def __init__(self) -> None:
                self.inbox: asyncio.Queue[str] = asyncio.Queue()

            async def send(self, _text: str) -> None:
                await asyncio.sleep(5.0)

            async def recv(self) -> str:
                return await self.inbox.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                return None

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: _BlockedSendWS()
        ) as cli_blk:
            t0_b = _tm_w.monotonic()
            try:
                await cli_blk.request_public_read({"ticks_history": "frxAUDUSD"}, timeout=0.06)
                raise AssertionError("blocked ws.send must fail within request timeout")
            except DerivAPIError as exc:
                assert "ws_send_timeout_uncertain" in str(exc)
            assert (_tm_w.monotonic() - t0_b) < 0.40

        # Finding #6: partial reconnect timeout (AUDUSD resubscribes, USDJPY times out -> USDJPY.error MUST be set!)
        open_idx = 0

        class _PartialResubWS:
            def __init__(self, conn_num: int) -> None:
                self.conn_num = conn_num
                self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()
                self.sent: list[dict[str, Any]] = []

            async def send(self, text: str) -> None:
                req = json.loads(text)
                self.sent.append(req)
                rid = req["req_id"]
                sym = req.get("ticks")
                if self.conn_num == 1:
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "subscription": {"id": f"c1-{sym}"},
                        "tick": {"epoch": 1795812900, "quote": 150.0, "symbol": sym},
                    }))
                    if len(self.sent) == 2:
                        asyncio.get_running_loop().call_later(
                            0.02, self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None)
                        )
                else:
                    # Only reply for AUDUSD; leave USDJPY hanging past request_timeout!
                    if sym == "frxAUDUSD":
                        await self.inbox.put(json.dumps({
                            "req_id": rid,
                            "subscription": {"id": f"c2-{sym}"},
                            "tick": {"epoch": 1795812901, "quote": 0.65, "symbol": sym},
                        }))

            async def recv(self) -> str:
                item = await self.inbox.get()
                if isinstance(item, BaseException):
                    raise item
                return item

            async def close(self, *a: Any, **kw: Any) -> None:
                await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

        def _open_partial(_u: str) -> _PartialResubWS:
            nonlocal open_idx
            open_idx += 1
            return _PartialResubWS(open_idx)

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL,
            allow_buy=False,
            request_timeout=0.08,
            reconnect_base_s=0.01,
            reconnect_cap_s=0.02,
            ws_opener=_open_partial,
        ) as cli_pr:
            sub_aud = await cli_pr.subscribe({"ticks": "frxAUDUSD", "subscribe": 1})
            sub_jpy = await cli_pr.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            await asyncio.sleep(0.25)
            assert sub_aud.error is None and sub_aud.resubscribes >= 1
            assert sub_jpy.error is not None and "resubscribe incomplete" in sub_jpy.error
            assert getattr(sub_jpy, "error_code", None) is None

        # R2 Finding #5: _send_lock wait bounded by request deadline + CancelledError during ws.send pops _pending[rid]
        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: _BlockedSendWS()
        ) as cli_lk:
            await cli_lk._send_lock.acquire()
            t0_lk = _tm_w.monotonic()
            try:
                await cli_lk.request_public_read({"ticks_history": "frxAUDUSD"}, timeout=0.04)
                raise AssertionError("expected send-lock timeout")
            except DerivAPIError as exc:
                assert "send lock" in str(exc)
            finally:
                cli_lk._send_lock.release()
            assert (_tm_w.monotonic() - t0_lk) < 0.20

            send_task = asyncio.create_task(cli_lk.request_public_read({"ticks_history": "frxAUDUSD"}, timeout=5.0))
            await asyncio.sleep(0.03)
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass
            assert len(cli_lk._pending) == 0, f"cancelled ws.send leaked pending futures: {cli_lk._pending}"

        # R2 Finding #3 & #4: pre-sub RateLimit replayed in subscribe(), same-lane MarketIsClosed->RateLimit->MarketIsClosed
        # sticky non-closure error, AND unresolved reconnect clears stale MarketIsClosed code!
        class _PreSubErrWS:
            def __init__(self) -> None:
                self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                await self.inbox.put(json.dumps({
                    "req_id": rid,
                    "subscription": {"id": "ps-1"},
                    "tick": {"epoch": 1795812900, "quote": 0.65},
                }))
                # Immediately queue a pre-sub RateLimit frame before subscribe() resumes to register self._subs!
                await self.inbox.put(json.dumps({
                    "subscription": {"id": "ps-1"},
                    "error": {"code": "RateLimit", "message": "too many requests"},
                }))

            async def recv(self) -> str:
                item = await self.inbox.get()
                if isinstance(item, BaseException):
                    raise item
                return item

            async def close(self, *a: Any, **kw: Any) -> None:
                await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: _PreSubErrWS()
        ) as cli_ps:
            sub_ps = await cli_ps.subscribe({"ticks": "frxAUDUSD", "subscribe": 1})
            await asyncio.sleep(0.02)
            assert sub_ps.error is not None and getattr(sub_ps, "non_closed_error", None) is not None
            assert cli_ps._sticky_non_closed_error is not None and cli_ps._background_failed.is_set()
            # Sending a subsequent MarketIsClosed on the SAME lane MUST NOT clear the sticky non-closed error!
            cli_ps._dispatch({"subscription": {"id": "ps-1"}, "error": {"code": "MarketIsClosed", "message": "closed"}})
            assert cli_ps._sticky_non_closed_error is not None
            assert getattr(sub_ps, "non_closed_error", None) is not None

        # R2 Finding #4: stale MarketIsClosed on sub MUST be overwritten with resubscribe incomplete + error_code=None on timeout!
        stale_open_idx = 0

        class _StaleClosedResubWS:
            def __init__(self, cnum: int) -> None:
                self.cnum = cnum
                self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                if self.cnum == 1:
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "subscription": {"id": "st-1"},
                        "tick": {"epoch": 1795812900, "quote": 150.0},
                    }))
                    # First stamp MarketIsClosed via stream error, then drop socket so reconnect gets NO reply!
                    loop = asyncio.get_running_loop()
                    loop.call_later(
                        0.02,
                        self.inbox.put_nowait,
                        json.dumps({"subscription": {"id": "st-1"}, "error": {"code": "MarketIsClosed", "message": "closed"}}),
                    )
                    loop.call_later(0.04, self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None))
                # cnum >= 2: intentionally silent -> resubscribe timeout!

            async def recv(self) -> str:
                item = await self.inbox.get()
                if isinstance(item, BaseException):
                    raise item
                return item

            async def close(self, *a: Any, **kw: Any) -> None:
                await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

        def _open_stale(_u: str) -> _StaleClosedResubWS:
            nonlocal stale_open_idx
            stale_open_idx += 1
            return _StaleClosedResubWS(stale_open_idx)

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL,
            allow_buy=False,
            request_timeout=0.07,
            reconnect_base_s=0.01,
            reconnect_cap_s=0.02,
            ws_opener=_open_stale,
        ) as cli_st:
            sub_st = await cli_st.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            await asyncio.sleep(0.25)
            assert sub_st.error is not None and "resubscribe incomplete" in sub_st.error
            assert getattr(sub_st, "error_code", None) is None
            assert cli_st._sticky_non_closed_error is not None

        # R3 Finding #4a: pre-sub RateLimit buffered BEFORE resubscribe ack MUST be replayed & become sticky!
        resub_pre_idx = 0

        class _ResubPreSubErrWS:
            def __init__(self, cnum: int) -> None:
                self.cnum = cnum
                self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                if self.cnum == 1:
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "subscription": {"id": "rp-1"},
                        "tick": {"epoch": 1795812900, "quote": 150.0},
                    }))
                    asyncio.get_running_loop().call_later(
                        0.02, self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None)
                    )
                else:
                    # Send stream error for new sub id rp-2 BEFORE the resubscribe ack arrives!
                    await self.inbox.put(json.dumps({
                        "subscription": {"id": "rp-2"},
                        "error": {"code": "RateLimit", "message": "buffered before resub ack"},
                    }))
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "subscription": {"id": "rp-2"},
                        "tick": {"epoch": 1795812905, "quote": 150.0},
                    }))

            async def recv(self) -> str:
                item = await self.inbox.get()
                if isinstance(item, BaseException):
                    raise item
                return item

            async def close(self, *a: Any, **kw: Any) -> None:
                await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

        def _open_resub_pre(_u: str) -> _ResubPreSubErrWS:
            nonlocal resub_pre_idx
            resub_pre_idx += 1
            return _ResubPreSubErrWS(resub_pre_idx)

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL,
            allow_buy=False,
            request_timeout=0.2,
            reconnect_base_s=0.01,
            reconnect_cap_s=0.02,
            ws_opener=_open_resub_pre,
        ) as cli_rp:
            sub_rp = await cli_rp.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            await asyncio.sleep(0.15)
            assert sub_rp.error is not None and getattr(sub_rp, "non_closed_error", None) is not None
            assert cli_rp._sticky_non_closed_error is not None and cli_rp._background_failed.is_set()

        # R4b Major #3: subscribe ack whose transport rotated before registration MUST be rejected (no stale sub_id!)
        rot_sub_idx = 0

        class _RotBeforeSubRegWS:
            def __init__(self, cnum: int) -> None:
                self.cnum = cnum
                self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                if self.cnum == 1:
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "subscription": {"id": "stale-gen1-id"},
                        "tick": {"epoch": 1795812900, "quote": 150.0},
                    }))
                    # Disconnect immediately so _read_loop increments _generation before subscribe() registers!
                    await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

            async def recv(self) -> str:
                item = await self.inbox.get()
                if isinstance(item, BaseException):
                    raise item
                return item

            async def close(self, *a: Any, **kw: Any) -> None:
                await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

        def _open_rot_sub(_u: str) -> _RotBeforeSubRegWS:
            nonlocal rot_sub_idx
            rot_sub_idx += 1
            return _RotBeforeSubRegWS(rot_sub_idx)

        async with _ex_w.SotaDerivAsyncClient(
            _ex_w.PUBLIC_WS_URL,
            allow_buy=False,
            request_timeout=0.2,
            reconnect_base_s=0.0,
            reconnect_cap_s=0.0,
            ws_opener=_open_rot_sub,
        ) as cli_rs:
            try:
                await cli_rs.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
                # Only valid if rotation happened after registration; if rotation beat registration, DerivAPIError must fire!
                assert cli_rs.generation == 1 or "stale-gen1-id" not in cli_rs._subs
            except DerivAPIError as exc:
                assert "generation rotated before registration" in str(exc)
                assert "stale-gen1-id" not in cli_rs._subs and len(cli_rs._registry) == 0

    asyncio.run(_run_transport_hardening_tests())

    # 4. Controlled-clock end-to-end run_integrated_vps_loop() harness with REAL history reads (NO no-op warmup!)
    class _ScriptedWS:
        def __init__(self, handler: Any) -> None:
            self.handler = handler
            self.inbox: asyncio.Queue[str | BaseException] = asyncio.Queue()
            self.closed = False
            self.sent: list[dict[str, Any]] = []

        async def send(self, text: str) -> None:
            req = json.loads(text)
            self.sent.append(req)
            out = self.handler(self, req)
            if asyncio.iscoroutine(out):
                out = await out
            if isinstance(out, list):
                for item in out:
                    await self.inbox.put(item if isinstance(item, (str, BaseException)) else json.dumps(item))
            elif out is not None:
                await self.inbox.put(out if isinstance(out, (str, BaseException)) else json.dumps(out))

        async def recv(self) -> str:
            item = await self.inbox.get()
            if isinstance(item, BaseException):
                raise item
            return item

        async def close(self, *a: Any, **kw: Any) -> None:
            self.closed = True
            await self.inbox.put(_ws_exc.ConnectionClosed(None, None))

    def _build_loop_fixture(
        root: Path,
        *,
        seed_end_epoch: int,
        with_open_contract: bool = False,
    ) -> tuple[Any, Path, Path, Path, Path, Path]:
        f_home = root / "home"
        f_home.mkdir()
        f_repo = root / "repo"
        _sh_w.copytree(repo_real / "books", f_repo / "books")
        q_db = f_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        q_db.parent.mkdir(parents=True, exist_ok=True)
        log_d = f_repo / "logs" / "sota_runtime"
        log_d.mkdir(parents=True, exist_ok=True)
        tick_d = f_repo / "deriv_data" / "sota_ticks_1s"
        tick_d.mkdir(parents=True, exist_ok=True)
        rcpt = f_home / "rcpt.json"
        rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": "DMO55667788",
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-11-27T00:00:00Z",
            }),
            encoding="utf-8",
        )
        # Pre-seed 1,650 distinct minutes ending at exact seed_end_epoch
        base_min = seed_end_epoch - 1649 * 60
        seed_ep = np.arange(base_min, seed_end_epoch + 1, 60, dtype=np.int64)
        seed_px = np.full(len(seed_ep), 150.0, dtype=np.float64)
        tbuf = _ts_w.LiveTickBuffer(pairs=["USDJPY"], store_dir=tick_d)
        for p in _ts_w.MAJORS:
            tbuf.merge_sorted_ticks(p, seed_ep, seed_px)
        tbuf.persist_snapshot(minute_boundary_epoch=(seed_end_epoch // 60) * 60)

        conn = _create_bound_v3_test_db(q_db, "DMO55667788")
        if with_open_contract:
            sig_iso = datetime.fromtimestamp(seed_end_epoch - 600, tz=timezone.utc).isoformat()
            exp_iso = datetime.fromtimestamp(seed_end_epoch - 60, tz=timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO sota_signals (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, contract_id, proposal_id, created_utc, updated_utc
                ) VALUES ('sig-open-1', 'USDJPY.sota_ens5_m15_up.v1', 'USDJPY', 15, 'UP', 'wall', 0, ?, 0.56, 0.63, '{}',
                          'bought', 'buy_confirmed', '99001122', 'p-open-1', ?, ?)
                """,
                (sig_iso, sig_iso, sig_iso),
            )
            conn.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, signal_close_utc, status,
                    proposal_id, expected_expiry_utc, raw_hash, opened_utc, updated_utc
                ) VALUES ('99001122', 'sig-open-1', 'USDJPY.sota_ens5_m15_up.v1', 'cid', 'DMO55667788', 'demo',
                          'USDJPY', 15, 'UP', 'risefall', 0, 0, 100, 182, 1, ?, ?, ?, 'open', 'p-open-1', ?, 'rh', ?, ?)
                """,
                (seed_end_epoch - 598, seed_end_epoch - 60, sig_iso, exp_iso, sig_iso, sig_iso),
            )
            conn.commit()
        conn.close()

        args = _ex_w.build_parser().parse_args([
            "--run",
            "--phase1-policy",
            "--require-explicit-book-ids",
            "--enforce-3book-cutover",
            "--account-mode", "demo",
            "--book-ids", ",".join(_ex_w.PHASE1_ORDERED_BOOK_IDS),
            "--tick-feed-mode", "integrated",
            "--public-tick-slots", "1",
            "--tick-store-dir", str(tick_d),
            "--stake", "1.0",
            "--queue-db", str(q_db),
            "--log-dir", str(log_d),
            "--credential-isolation-receipt", str(rcpt),
            "--duration-seconds", "1.0",
        ])
        return args, f_home, f_repo, q_db, log_d, tick_d

    def _run_patched_loop(
        root: Path,
        *,
        seed_end_epoch: int,
        wall_clock: list[float],
        pub_opener: Any,
        auth_handler: Any,
        with_open_contract: bool = False,
        duration_s: float = 0.8,
        pub_queue_maxsize: int | None = None,
        on_after_start: Any = None,
        cancel_after_s: float | None = None,
        probe_interval_s: float = 30.0,
    ) -> dict[str, Any]:
        args, f_home, f_repo, q_db, log_d, tick_d = _build_loop_fixture(
            root, seed_end_epoch=seed_end_epoch, with_open_contract=with_open_contract
        )
        args.duration_seconds = duration_s
        auth_url_calls = 0
        pub_clients: list[Any] = []
        auth_clients: list[Any] = []
        conns_opened: list[Any] = []
        orig_cls = _ex_w.SotaDerivAsyncClient
        orig_conn_fn = _ex_w.connect_sota_queue_v3

        class _InjectedSotaClient(orig_cls):
            def __init__(self, url: str = _ex_w.PUBLIC_WS_URL, **kw: Any) -> None:
                is_pub = (url == _ex_w.PUBLIC_WS_URL)
                kw["ws_opener"] = pub_opener if is_pub else (lambda _u: _ScriptedWS(auth_handler))
                if is_pub:
                    kw["reconnect_base_s"] = 0.01
                    kw["reconnect_cap_s"] = 0.02
                    if pub_queue_maxsize is not None:
                        kw["queue_maxsize"] = pub_queue_maxsize
                super().__init__(url=url, **kw)
                if is_pub:
                    pub_clients.append(self)
                else:
                    auth_clients.append(self)

        def _spy_conn(*a: Any, **kw: Any) -> Any:
            c = orig_conn_fn(*a, **kw)
            conns_opened.append(c)
            return c

        orig_time_fn = _tm_w.time
        orig_attrs = {
            "SotaDerivAsyncClient": _ex_w.SotaDerivAsyncClient,
            "connect_sota_queue_v3": _ex_w.connect_sota_queue_v3,
            "request_authenticated_ws_url": _ex_w.request_authenticated_ws_url,
            "assert_non_us_deriv_host": _ex_w.assert_non_us_deriv_host,
            "canonical_pw_home": _ex_w.canonical_pw_home,
            "canonical_sota_queue_path": _ex_w.canonical_sota_queue_path,
            "canonical_rolling_vintage_root": _ex_w.canonical_rolling_vintage_root,
            "LEXICAL_REPO_ROOT": _ex_w.LEXICAL_REPO_ROOT,
            "MARKET_CLOSED_FALLBACK_PROBE_S": _ex_w.MARKET_CLOSED_FALLBACK_PROBE_S,
            "MARKET_CLOSED_LONG_PROBE_S": _ex_w.MARKET_CLOSED_LONG_PROBE_S,
            "MARKET_CLOSED_REOPEN_RETRY_S": _ex_w.MARKET_CLOSED_REOPEN_RETRY_S,
            "RECONCILE_POLL_INTERVAL_S": _ex_w.RECONCILE_POLL_INTERVAL_S,
            "HISTORY_REQUEST_SPACING_S": _ex_w.HISTORY_REQUEST_SPACING_S,
            "LOOP_SLEEP_S": _ex_w.LOOP_SLEEP_S,
        }
        orig_env = {k: _os_w.environ.get(k) for k in ("DERIV_ACCOUNT_ID", "DERIV_APP_ID", "DERIV_PAT")}

        def _fake_auth_url(env_a: Any, mode_a: str, timeout: float = 10.0) -> tuple[str, str]:
            nonlocal auth_url_calls
            auth_url_calls += 1
            return "wss://api.derivws.com/trading/v1/options/ws/demo?otp=test", "options_otp"

        cancelled_caught = False
        rc: int | None = None
        try:
            _os_w.environ["DERIV_ACCOUNT_ID"] = "DMO55667788"
            _os_w.environ["DERIV_APP_ID"] = "1089"
            _os_w.environ["DERIV_PAT"] = "dummy-pat"
            _tm_w.time = lambda: float(wall_clock[0])  # type: ignore[assignment]
            _ex_w.SotaDerivAsyncClient = _InjectedSotaClient  # type: ignore[misc]
            _ex_w.connect_sota_queue_v3 = _spy_conn  # type: ignore[assignment]
            _ex_w.request_authenticated_ws_url = _fake_auth_url  # type: ignore[assignment]
            _ex_w.assert_non_us_deriv_host = lambda *a, **kw: None  # type: ignore[assignment]
            _ex_w.canonical_pw_home = lambda: f_home  # type: ignore[assignment]
            _ex_w.canonical_sota_queue_path = lambda _m, repo_root=None: q_db  # type: ignore[assignment]
            _ex_w.canonical_rolling_vintage_root = lambda repo_root=None: f_repo / "deriv_data" / "runtime" / "rolling_vintages"  # type: ignore[assignment]
            _ex_w.LEXICAL_REPO_ROOT = f_repo
            _ex_w.MARKET_CLOSED_FALLBACK_PROBE_S = probe_interval_s
            _ex_w.MARKET_CLOSED_LONG_PROBE_S = probe_interval_s
            _ex_w.MARKET_CLOSED_REOPEN_RETRY_S = probe_interval_s
            _ex_w.RECONCILE_POLL_INTERVAL_S = 0.03
            _ex_w.HISTORY_REQUEST_SPACING_S = 0.0
            _ex_w.LOOP_SLEEP_S = 0.015

            async def _runner() -> int | None:
                nonlocal cancelled_caught
                task = asyncio.create_task(_ex_w.run_integrated_vps_loop(args))
                if on_after_start is not None:
                    await on_after_start(log_d, pub_clients, auth_clients, wall_clock)
                if cancel_after_s is not None:
                    if asyncio.iscoroutinefunction(cancel_after_s) or callable(cancel_after_s):
                        await cancel_after_s()
                    else:
                        await asyncio.sleep(cancel_after_s)
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        cancelled_caught = True
                    return None
                return await task

            rc = asyncio.run(_runner())
        finally:
            _tm_w.time = orig_time_fn  # type: ignore[assignment]
            for k_a, v_a in orig_attrs.items():
                setattr(_ex_w, k_a, v_a)
            for k_e, v_e in orig_env.items():
                if v_e is None:
                    _os_w.environ.pop(k_e, None)
                else:
                    _os_w.environ[k_e] = v_e

        events: list[dict[str, Any]] = []
        for lf in sorted(log_d.rglob("*.jsonl")):
            for ln in lf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    events.append(json.loads(ln))
        return {
            "rc": rc,
            "cancelled": cancelled_caught,
            "auth_url_calls": auth_url_calls,
            "pub_clients": pub_clients,
            "auth_clients": auth_clients,
            "conns_opened": conns_opened,
            "events": events,
            "q_db": q_db,
            "log_d": log_d,
            "tick_d": tick_d,
        }

    def _std_auth_handler(settle_gate: dict[str, bool], venue_ep: int) -> Any:
        def _h(_ws: Any, req: dict[str, Any]) -> dict[str, Any]:
            rid = req["req_id"]
            if "balance" in req:
                return {"req_id": rid, "balance": {"loginid": "DMO55667788", "currency": "USD", "is_virtual": 1, "balance": 1000.0}}
            if "time" in req:
                return {"req_id": rid, "time": venue_ep}
            if "proposal_open_contract" in req:
                if settle_gate.get("ready"):
                    return {
                        "req_id": rid,
                        "proposal_open_contract": {
                            "contract_id": "99001122",
                            "status": "won",
                            "is_sold": 1,
                            "buy_price": "1.00",
                            "sell_price": "1.82",
                            "profit": "0.82",
                            "date_start": venue_ep - 598,
                            "date_expiry": venue_ep - 60,
                            "underlying": "frxUSDJPY",
                            "contract_type": "CALL",
                        },
                    }
                return {
                    "req_id": rid,
                    "proposal_open_contract": {
                        "contract_id": "99001122",
                        "status": "open",
                        "is_sold": 0,
                    },
                }
            return {"req_id": rid, "echo_req": req}
        return _h

    # Case 4a (Findings #2, #3, #5, #8): Live Friday close -> preserves closing-tail tick -> settles contract ONLY AFTER
    #          standby starts -> partial-open race (AUDUSD open at 00:00:05, USDJPY closed) -> history MarketIsClosed
    #          routes back to standby -> full reopen at 00:00:35 repairs opening interval + live beats history at overlap!
    with tempfile.TemporaryDirectory() as td_a:
        fri_end = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        mon_open = expected_open  # 2026-11-30 00:00:00 UTC
        clock_a = [float(fri_end + 12)]
        settle_gate_a = {"ready": False}
        pub_opens_a = 0
        opened_ws_a: list[_ScriptedWS] = []
        hist_reqs_a: list[dict[str, Any]] = []

        # Full history store covering Friday tail + Monday opening interval [mon_open..mon_open+35]
        hist_store: dict[str, tuple[list[int], list[float]]] = {}
        for p in _ts_w.MAJORS:
            sym = SOTA_DERIV_SYMBOLS[p]
            # Opening ticks every 5s: 00:00:01, 00:00:03, 00:00:05, 00:00:15, 00:00:25, 00:00:35
            ht = [mon_open + 1, mon_open + 3, mon_open + 5, mon_open + 15, mon_open + 25, mon_open + 35]
            hp = [150.11, 150.13, 150.15, 150.25, 150.35, 150.45]
            hist_store[sym] = (ht, hp)

        def _pub_open_a(_u: str) -> _ScriptedWS:
            nonlocal pub_opens_a
            pub_opens_a += 1
            conn_n = pub_opens_a

            def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    if conn_n == 1:
                        # Live Friday session: subscribe all 7, emit closing-tail tick at fri_end + 12s, then disconnect!
                        if len(ws_self.sent) == len(_ts_w.MAJORS):
                            asyncio.get_running_loop().call_later(
                                0.03, ws_self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None)
                            )
                        return {
                            "req_id": rid,
                            "subscription": {"id": f"c1-{sym}"},
                            "tick": {"epoch": fri_end + 12, "quote": 150.77, "symbol": sym},
                        }
                    if conn_n == 2:
                        # Reconnect right after Friday close -> ALL 7 return MarketIsClosed!
                        return {
                            "req_id": rid,
                            "error": {
                                "code": "MarketIsClosed",
                                "message": "This market is presently closed. Market will open at 2026-11-30 00:00:00.",
                                "subscription": {"id": f"closed-{sym}"},
                            },
                        }
                    if conn_n == 3:
                        # Sunday 23:59:00 probe -> ALL 7 still closed!
                        return {
                            "req_id": rid,
                            "error": {
                                "code": "MarketIsClosed",
                                "message": "This market is presently closed. Market will open at 2026-11-30 00:00:00.",
                            },
                        }
                    if conn_n == 4:
                        # Partial-open race at Mon 00:00:05: AUDUSD opens, USDJPY still closed!
                        if sym == "frxUSDJPY":
                            return {
                                "req_id": rid,
                                "error": {
                                    "code": "MarketIsClosed",
                                    "message": "This market is presently closed. Market will open at 2026-11-30 00:00:00.",
                                },
                            }
                        return {
                            "req_id": rid,
                            "subscription": {"id": f"p4-{sym}"},
                            "tick": {"epoch": mon_open + 5, "quote": 150.15, "symbol": sym},
                        }
                    if conn_n == 5:
                        # Finding #5: all 7 subscribe, then first ticks_history returns MarketIsClosed!
                        return {
                            "req_id": rid,
                            "subscription": {"id": f"p5-{sym}"},
                            "tick": {"epoch": mon_open + 35, "quote": 150.45, "symbol": sym},
                        }
                    # conn_n >= 6: full reopen at Mon 00:00:35!
                    # Emit live tick at mon_open+3 (earlier than history max +35!) AND live tick at mon_open+35 with 150.99!
                    return [
                        {
                            "req_id": rid,
                            "subscription": {"id": f"p6-{sym}"},
                            "tick": {"epoch": mon_open + 3, "quote": 150.33, "symbol": sym},
                        },
                        {
                            "subscription": {"id": f"p6-{sym}"},
                            "tick": {"epoch": mon_open + 35, "quote": 150.99, "symbol": sym},
                        },
                    ]
                if "ticks_history" in req:
                    hist_reqs_a.append(req)
                    if conn_n == 5:
                        return {
                            "req_id": rid,
                            "error": {
                                "code": "MarketIsClosed",
                                "message": "This market is presently closed. Market will open at 2026-11-30 00:00:00.",
                            },
                        }
                    sym = req["ticks_history"]
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    ht, hp = hist_store[sym]
                    ot = [t for t in ht if s_ep <= t <= e_ep]
                    op = [px for t, px in zip(ht, hp) if s_ep <= t <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            ws_i = _ScriptedWS(_h)
            opened_ws_a.append(ws_i)
            return ws_i

        async def _drive_weekend_clock(log_d: Path, _pubs: list[Any], _auths: list[Any], clk: list[float]) -> None:
            def _read_ev() -> list[str]:
                evs: list[str] = []
                for lf in sorted(log_d.rglob("*.jsonl")):
                    for ln in lf.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            evs.append(json.loads(ln)["event"])
                return evs

            # Wait until live Friday close enters market_closed_standby (conn_n == 2)
            for _ in range(80):
                if "market_closed_standby" in _read_ev():
                    break
                await asyncio.sleep(0.02)
            assert "market_closed_standby" in _read_ev()
            assert "contract_settled" not in _read_ev(), "contract must NOT have settled before standby!"
            # NOW allow contract to settle DURING standby!
            settle_gate_a["ready"] = True
            for _ in range(60):
                if "contract_settled" in _read_ev():
                    break
                await asyncio.sleep(0.02)
            assert "contract_settled" in _read_ev(), "open contract failed to settle during standby!"
            # Advance to Sun 23:59:00 (conn_n == 3: all 7 closed)
            clk[0] = float(mon_open - 60)
            for _ in range(50):
                if pub_opens_a >= 3:
                    break
                await asyncio.sleep(0.02)
            # Advance to Mon 00:00:05 (conn_n == 4: AUDUSD open, USDJPY closed!)
            await asyncio.sleep(0.04)
            clk[0] = float(mon_open + 5)
            for _ in range(50):
                if pub_opens_a >= 4:
                    break
                await asyncio.sleep(0.02)
            # Advance to Mon 00:00:35 (conn_n == 5 hits history MarketIsClosed -> standby; then conn_n == 6 succeeds!)
            await asyncio.sleep(0.04)
            clk[0] = float(mon_open + 35)
            for _ in range(50):
                if pub_opens_a >= 5:
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.04)
            clk[0] = float(mon_open + 70)
            for _ in range(80):
                if "market_reopened_resumed" in _read_ev():
                    break
                await asyncio.sleep(0.02)
            # R2 Row 8: push fresh minute-bar ticks across mon_open+120 and verify resumed book_scored runs!
            if opened_ws_a:
                clk[0] = float(mon_open + 122)
                live_ws = opened_ws_a[-1]
                for p_s in _ts_w.MAJORS:
                    sym_s = SOTA_DERIV_SYMBOLS[p_s]
                    live_ws.inbox.put_nowait(json.dumps({
                        "subscription": {"id": f"p6-{sym_s}"},
                        "tick": {"epoch": mon_open + 95, "quote": 150.55, "symbol": sym_s},
                    }))
                    live_ws.inbox.put_nowait(json.dumps({
                        "subscription": {"id": f"p6-{sym_s}"},
                        "tick": {"epoch": mon_open + 121, "quote": 150.58, "symbol": sym_s},
                    }))
                await asyncio.sleep(0.04)
                for _ in range(60):
                    if "book_scored" in _read_ev():
                        break
                    await asyncio.sleep(0.02)

        res_a = _run_patched_loop(
            Path(td_a),
            seed_end_epoch=fri_end,
            wall_clock=clock_a,
            pub_opener=_pub_open_a,
            auth_handler=_std_auth_handler(settle_gate_a, fri_end),
            with_open_contract=True,
            duration_s=2.0,
            on_after_start=_drive_weekend_clock,
            probe_interval_s=30.0,
        )
        assert res_a["rc"] == 0
        assert res_a["auth_url_calls"] == 1
        assert pub_opens_a >= 6
        ev_names_a = [e["event"] for e in res_a["events"]]
        assert ev_names_a.index("market_closed_standby") < ev_names_a.index("contract_settled")
        assert "market_reopened_resumed" in ev_names_a
        assert "book_scored" in ev_names_a and ev_names_a.index("market_reopened_resumed") < ev_names_a.index("book_scored")
        assert "feature_or_book_skip" not in ev_names_a
        # Verify closing-tail tick (fri_end + 12), opening interval ticks (+1, +3, +5, +15, +25, +35),
        # AND overlap rule (live 150.33 at +3, live 150.99 beats history 150.45 at +35) persisted for AUDUSD & USDJPY!
        for pair_chk in ("AUDUSD", "USDJPY"):
            df_chk = pd.read_parquet(res_a["tick_d"] / f"{pair_chk}_ticks.parquet")
            ep_map = dict(zip(df_chk["epoch"].tolist(), df_chk["price"].tolist()))
            assert fri_end + 12 in ep_map and abs(ep_map[fri_end + 12] - 150.77) < 1e-9, f"{pair_chk} lost closing-tail tick!"
            for off in (1, 3, 5, 15, 25, 35):
                assert (mon_open + off) in ep_map, f"{pair_chk} missed opening tick +{off}s!"
            assert abs(ep_map[mon_open + 3] - 150.33) < 1e-9, f"{pair_chk} lost live overlap tick at +3s!"
            assert abs(ep_map[mon_open + 35] - 150.99) < 1e-9, f"{pair_chk} history overwrote live quote at +35s!"
        # Verify all standby/rejected candidate sockets (conn 2..5; conn 1 was server-disconnected) were closed cleanly
        assert all(w.closed for w in opened_ws_a[1:5])

    # Case 4b (Finding #1): Stream MarketIsClosed on AUDUSD + RateLimit on EURUSD MUST raise ExecutorError (NEVER standby!)
    with tempfile.TemporaryDirectory() as td_b:
        t_b = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_b = [float(t_b)]

        def _pub_mixed_err(_u: str) -> _ScriptedWS:
            def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    sid_b = f"mix-{sym}"
                    if len(ws_self.sent) == len(_ts_w.MAJORS):
                        loop = asyncio.get_running_loop()
                        loop.call_later(
                            0.02,
                            ws_self.inbox.put_nowait,
                            json.dumps({
                                "subscription": {"id": "mix-frxAUDUSD"},
                                "error": {"code": "MarketIsClosed", "message": "closed"},
                            }),
                        )
                        loop.call_later(
                            0.02,
                            ws_self.inbox.put_nowait,
                            json.dumps({
                                "subscription": {"id": "mix-frxEURUSD"},
                                "error": {"code": "RateLimit", "message": "rate limit"},
                            }),
                        )
                    return {"req_id": rid, "subscription": {"id": sid_b}, "tick": {"epoch": t_b, "quote": 150.0, "symbol": sym}}
                if "ticks_history" in req:
                    return {"req_id": rid, "history": {"times": [], "prices": []}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        _expect_raises(
            ExecutorError,
            _run_patched_loop,
            Path(td_b),
            seed_end_epoch=t_b,
            wall_clock=clock_b,
            pub_opener=_pub_mixed_err,
            auth_handler=_std_auth_handler({"ready": False}, t_b),
            duration_s=0.6,
        )

    # Case 4c (Finding #2): Queue overflow MUST fail closed with ExecutorError!
    with tempfile.TemporaryDirectory() as td_c:
        t_c = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_c = [float(t_c)]

        def _pub_overflow(_u: str) -> _ScriptedWS:
            def _h(_ws: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    sid_c = f"ovf-{sym}"
                    frames = [{"req_id": rid, "subscription": {"id": sid_c}, "tick": {"epoch": t_c, "quote": 150.0, "symbol": sym}}]
                    if sym == "frxAUDUSD":
                        for k_i in range(1, 5):
                            frames.append({"subscription": {"id": sid_c}, "tick": {"epoch": t_c + k_i, "quote": 150.0, "symbol": sym}})
                    return frames
                if "ticks_history" in req:
                    return {"req_id": rid, "history": {"times": [], "prices": []}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        _expect_raises(
            ExecutorError,
            _run_patched_loop,
            Path(td_c),
            seed_end_epoch=t_c,
            wall_clock=clock_c,
            pub_opener=_pub_overflow,
            auth_handler=_std_auth_handler({"ready": False}, t_c),
            duration_s=0.6,
            pub_queue_maxsize=2,
        )

    # Case 4d (Finding #4): Held subscribe reply + KILL touched mid-probe -> IMMEDIATELY sets allow_buy=False,
    #          cancels probe task, closes candidate WS, AND keeps reconciling open contracts!
    with tempfile.TemporaryDirectory() as td_d:
        t_d = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_d = [float(t_d)]
        settle_gate_d = {"ready": False}
        held_ws_d: list[_ScriptedWS] = []

        def _pub_held(_u: str) -> _ScriptedWS:
            def _h(_ws: _ScriptedWS, _req: dict[str, Any]) -> Any:
                return None  # Hold reply indefinitely!

            w = _ScriptedWS(_h)
            held_ws_d.append(w)
            return w

        async def _kill_during_held_probe(log_d: Path, _pubs: list[Any], auths: list[Any], _clk: list[float]) -> None:
            for _ in range(40):
                if held_ws_d:
                    break
                await asyncio.sleep(0.01)
            assert held_ws_d, "probe did not start"
            # While subscribe reply is held, open contract MUST still settle AND touching KILL must cancel probe!
            settle_gate_d["ready"] = True
            await asyncio.sleep(0.08)
            (log_d / "KILL").write_text("operator_halt\n", encoding="utf-8")
            await asyncio.sleep(0.08)
            assert auths[0].allow_buy is False, "KILL did not immediately disable allow_buy while probe held!"
            assert held_ws_d[0].closed is True, "KILL did not cancel and close held candidate WS!"

        res_d = _run_patched_loop(
            Path(td_d),
            seed_end_epoch=t_d,
            wall_clock=clock_d,
            pub_opener=_pub_held,
            auth_handler=_std_auth_handler(settle_gate_d, t_d),
            with_open_contract=True,
            duration_s=0.4,
            on_after_start=_kill_during_held_probe,
        )
        assert res_d["rc"] == 0
        assert res_d["auth_clients"][0].allow_buy is False
        assert held_ws_d[0].closed is True
        assert any(e["event"] == "contract_settled" for e in res_d["events"])

    # Case 4e (Finding #7): CancelledError mid-warmup closes candidate WS AND closes SQLite conn cleanly!
    with tempfile.TemporaryDirectory() as td_e:
        t_e = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_e = [float(t_e + 10)]
        cand_ws_e: list[_ScriptedWS] = []
        hist_hit_e: list[bool] = [False]

        def _pub_slow_hist(_u: str) -> _ScriptedWS:
            def _h(_ws: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    return {"req_id": rid, "subscription": {"id": f"e-{sym}"}, "tick": {"epoch": t_e + 10, "quote": 150.0, "symbol": sym}}
                if "ticks_history" in req:
                    hist_hit_e[0] = True
                    return None  # Hang mid-history so task cancellation hits deterministically mid-warmup!
                return {"req_id": rid, "echo_req": req}

            w = _ScriptedWS(_h)
            cand_ws_e.append(w)
            return w

        async def _wait_hist_started() -> None:
            for _ in range(200):
                if hist_hit_e[0]:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("ticks_history never started before cancel timeout")

        res_e = _run_patched_loop(
            Path(td_e),
            seed_end_epoch=t_e,
            wall_clock=clock_e,
            pub_opener=_pub_slow_hist,
            auth_handler=_std_auth_handler({"ready": False}, t_e),
            duration_s=2.0,
            cancel_after_s=_wait_hist_started,  # type: ignore[arg-type]
        )
        assert res_e["cancelled"] is True
        assert cand_ws_e and cand_ws_e[0].closed is True, "CancelledError leaked candidate public WS!"
        assert len(res_e["conns_opened"]) == 1
        try:
            res_e["conns_opened"][0].execute("SELECT 1")
            raise AssertionError("SQLite conn was NOT closed after CancelledError!")
        except _sq_w.ProgrammingError:
            pass

    # Case 4f (R2 Finding #1): Transactional warmup staging — page 1 succeeds ([T-100..T]), page 2 hits MarketIsClosed ->
    #          buffer MUST NOT advance past missing older tick at T-1500; retry MUST commit T-1500 cleanly!
    with tempfile.TemporaryDirectory() as td_f:
        t_seed_f = int(datetime(2026, 11, 27, 19, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_f = t_seed_f + 2000
        clock_f = [float(t_now_f)]
        pub_opens_f = 0

        def _pub_stage_fail(_u: str) -> _ScriptedWS:
            nonlocal pub_opens_f
            pub_opens_f += 1
            conn_n = pub_opens_f
            hist_count = [0]

            def _h(_ws: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    return {"req_id": rid, "subscription": {"id": f"f-{conn_n}-{sym}"}, "tick": {"epoch": t_now_f, "quote": 150.0, "symbol": sym}}
                if "ticks_history" in req:
                    hist_count[0] += 1
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    # On attempt 1, let page 1 ([t_now_f-999, t_now_f]) succeed, then fail page 2 with MarketIsClosed!
                    if conn_n == 1 and hist_count[0] == 2:
                        return {
                            "req_id": rid,
                            "error": {"code": "MarketIsClosed", "message": "This market is presently closed."},
                        }
                    all_t = [t_now_f - 1500, t_now_f - 100]
                    all_p = [150.15, 150.90]
                    ot = [x for x in all_t if s_ep <= x <= e_ep]
                    op = [y for x, y in zip(all_t, all_p) if s_ep <= x <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        async def _advance_f(_log_d: Path, _pubs: list[Any], _auths: list[Any], clk: list[float]) -> None:
            for _ in range(80):
                if pub_opens_f >= 1:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.06)
            clk[0] = float(t_now_f + 40)

        res_f = _run_patched_loop(
            Path(td_f),
            seed_end_epoch=t_seed_f,
            wall_clock=clock_f,
            pub_opener=_pub_stage_fail,
            auth_handler=_std_auth_handler({"ready": False}, t_now_f),
            duration_s=0.6,
            on_after_start=_advance_f,
            probe_interval_s=30.0,
        )
        assert res_f["rc"] == 0 and pub_opens_f >= 2
        df_aud_f = pd.read_parquet(res_f["tick_d"] / "AUDUSD_ticks.parquet")
        eps_f = set(df_aud_f["epoch"].tolist())
        assert (t_now_f - 1500) in eps_f and (t_now_f - 100) in eps_f, "Failed warmup attempt skipped T-1500!"

    # Case 4g (R2 Finding #2): Mid-warmup disconnect/reconnect AND live-loop reconnect BOTH repair gap [T+25] before T+50!
    with tempfile.TemporaryDirectory() as td_g:
        t_seed_g = int(datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_g = t_seed_g + 10
        clock_g = [float(t_now_g)]
        open_g = [0]

        def _pub_reconnect_mid_warmup(_u: str) -> _ScriptedWS:
            open_g[0] += 1
            c_n = open_g[0]
            if c_n >= 2:
                clock_g[0] = max(clock_g[0], float(t_seed_g + 50))
            hist_calls = [0]

            async def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    ep_live = (t_seed_g + 5) if c_n == 1 else (t_seed_g + 50)
                    return {"req_id": rid, "subscription": {"id": f"g-{c_n}-{sym}"}, "tick": {"epoch": ep_live, "quote": 150.5, "symbol": sym}}
                if "ticks_history" in req:
                    hist_calls[0] += 1
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    if c_n == 1 and hist_calls[0] == 1:
                        # Return pair 1 history up to T+10, then immediately drop socket before pair 2 finishes!
                        resp1 = {"req_id": rid, "history": {"times": [], "prices": []}}
                        return [resp1, _ws_exc.ConnectionClosed(None, None)]
                    if c_n == 1 and hist_calls[0] >= 2:
                        await asyncio.sleep(0.05)
                    all_t = [t_seed_g + 25]
                    all_p = [150.25]
                    ot = [x for x in all_t if s_ep <= x <= e_ep]
                    op = [y for x, y in zip(all_t, all_p) if s_ep <= x <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        res_g = _run_patched_loop(
            Path(td_g),
            seed_end_epoch=t_seed_g,
            wall_clock=clock_g,
            pub_opener=_pub_reconnect_mid_warmup,
            auth_handler=_std_auth_handler({"ready": False}, t_now_g),
            duration_s=0.6,
        )
        assert res_g["rc"] == 0 and open_g[0] >= 2
        df_aud_g = pd.read_parquet(res_g["tick_d"] / "AUDUSD_ticks.parquet")
        eps_g = set(df_aud_g["epoch"].tolist())
        assert (t_seed_g + 25) in eps_g and (t_seed_g + 50) in eps_g, f"Mid-warmup reconnect dropped T+25! eps={sorted(eps_g)[-5:]}"

    # Case 4g2 (R2 Finding #2 live-loop path): Live steady-state disconnect/reconnect MUST NOT ingest post-reconnect T+50
    #           before repairing pre-drop gap T+25!
    with tempfile.TemporaryDirectory() as td_g2:
        t_seed_g2 = int(datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_g2 = t_seed_g2 + 10
        clock_g2 = [float(t_now_g2)]
        open_g2 = [0]

        def _pub_reconnect_live(_u: str) -> _ScriptedWS:
            open_g2[0] += 1
            c_n = open_g2[0]
            if c_n >= 2:
                clock_g2[0] = max(clock_g2[0], float(t_seed_g2 + 50))

            def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    ep_live = (t_seed_g2 + 5) if c_n == 1 else (t_seed_g2 + 50)
                    if c_n == 1 and len(ws_self.sent) == len(_ts_w.MAJORS):
                        # Drop socket AFTER initial warmup completes (during steady-state streaming)!
                        asyncio.get_running_loop().call_later(
                            0.08, ws_self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None)
                        )
                    return {"req_id": rid, "subscription": {"id": f"g2-{c_n}-{sym}"}, "tick": {"epoch": ep_live, "quote": 150.5, "symbol": sym}}
                if "ticks_history" in req:
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    all_t = [t_seed_g2 + 25] if c_n >= 2 else []
                    all_p = [150.25] if c_n >= 2 else []
                    ot = [x for x in all_t if s_ep <= x <= e_ep]
                    op = [y for x, y in zip(all_t, all_p) if s_ep <= x <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        res_g2 = _run_patched_loop(
            Path(td_g2),
            seed_end_epoch=t_seed_g2,
            wall_clock=clock_g2,
            pub_opener=_pub_reconnect_live,
            auth_handler=_std_auth_handler({"ready": False}, t_now_g2),
            duration_s=0.6,
        )
        assert res_g2["rc"] == 0 and open_g2[0] >= 3
        df_aud_g2 = pd.read_parquet(res_g2["tick_d"] / "AUDUSD_ticks.parquet")
        eps_g2 = set(df_aud_g2["epoch"].tolist())
        assert (t_seed_g2 + 25) in eps_g2 and (t_seed_g2 + 50) in eps_g2, f"Live reconnect dropped T+25! eps={sorted(eps_g2)[-5:]}"

    # Case 4h (R2 Findings #6 & #7): Slow public WS close (150ms) during KILL does NOT stall reconciliation (>90ms gap)
    #          AND closes a completed/unadopted candidate socket cleanly!
    with tempfile.TemporaryDirectory() as td_h:
        t_h = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_h = [float(t_h)]
        slow_ws_h: list[Any] = []
        recon_times: list[float] = []

        class _SlowCloseWS(_ScriptedWS):
            async def close(self, *a: Any, **kw: Any) -> None:
                await asyncio.sleep(0.15)
                await super().close(*a, **kw)

        def _pub_slow_close(_u: str) -> _SlowCloseWS:
            def _h(_ws: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    return {"req_id": rid, "subscription": {"id": f"h-{sym}"}, "tick": {"epoch": t_h, "quote": 150.0, "symbol": sym}}
                if "ticks_history" in req:
                    return {"req_id": rid, "history": {"times": [], "prices": []}}
                return {"req_id": rid, "echo_req": req}

            w = _SlowCloseWS(_h)
            slow_ws_h.append(w)
            return w

        def _auth_rec_spy(_ws: Any, req: dict[str, Any]) -> dict[str, Any]:
            rid = req["req_id"]
            if "balance" in req:
                return {"req_id": rid, "balance": {"loginid": "DMO55667788", "currency": "USD", "is_virtual": 1}}
            if "time" in req:
                return {"req_id": rid, "time": t_h}
            if "proposal_open_contract" in req:
                recon_times.append(_tm_w.monotonic())
                return {"req_id": rid, "proposal_open_contract": {"contract_id": "99001122", "status": "open", "is_sold": 0}}
            return {"req_id": rid, "echo_req": req}

        async def _kill_after_open(log_d: Path, _pubs: list[Any], _auths: list[Any], _clk: list[float]) -> None:
            for _ in range(80):
                if slow_ws_h and len(recon_times) >= 2:
                    break
                await asyncio.sleep(0.01)
            (log_d / "KILL").write_text("halt_slow_close\n", encoding="utf-8")

        res_h = _run_patched_loop(
            Path(td_h),
            seed_end_epoch=t_h,
            wall_clock=clock_h,
            pub_opener=_pub_slow_close,
            auth_handler=_auth_rec_spy,
            with_open_contract=True,
            duration_s=0.65,
            on_after_start=_kill_after_open,
        )
        assert res_h["rc"] == 0
        assert slow_ws_h and slow_ws_h[0].closed is True, "Slow-close public socket was NOT closed cleanly!"
        assert len(recon_times) >= 6, f"Expected continuous reconciliation during slow close, got {len(recon_times)}"
        max_rec_gap = max(b - a for a, b in zip(recon_times, recon_times[1:]))
        assert max_rec_gap < 0.11, f"Slow public close stalled reconciliation by {max_rec_gap:.3f}s!"

    # Case 4i (R3 Finding #3): In-flight disconnect BEFORE first ticks_history reply routes into bounded repair retry!
    with tempfile.TemporaryDirectory() as td_i:
        t_seed_i = int(datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_i = t_seed_i + 40
        clock_i = [float(t_now_i)]
        open_i = [0]

        def _pub_drop_inflight_hist(_u: str) -> _ScriptedWS:
            open_i[0] += 1
            c_n = open_i[0]

            def _h(_ws: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    ep_l = (t_seed_i + 10) if c_n == 1 else (t_seed_i + 40)
                    return {"req_id": rid, "subscription": {"id": f"i-{c_n}-{sym}"}, "tick": {"epoch": ep_l, "quote": 150.4, "symbol": sym}}
                if "ticks_history" in req:
                    if c_n == 1:
                        # Drop socket immediately BEFORE replying to the very first ticks_history request!
                        return _ws_exc.ConnectionClosed(None, None)
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    all_t = [t_seed_i + 25]
                    all_p = [150.25]
                    ot = [x for x in all_t if s_ep <= x <= e_ep]
                    op = [y for x, y in zip(all_t, all_p) if s_ep <= x <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        res_i = _run_patched_loop(
            Path(td_i),
            seed_end_epoch=t_seed_i,
            wall_clock=clock_i,
            pub_opener=_pub_drop_inflight_hist,
            auth_handler=_std_auth_handler({"ready": False}, t_now_i),
            duration_s=0.6,
        )
        assert res_i["rc"] == 0 and open_i[0] >= 2
        df_aud_i = pd.read_parquet(res_i["tick_d"] / "AUDUSD_ticks.parquet")
        eps_i = set(df_aud_i["epoch"].tolist())
        assert (t_seed_i + 25) in eps_i and (t_seed_i + 40) in eps_i, "In-flight history disconnect failed to repair T+25!"

    # Case 4j (R3 Finding #4b): MarketIsClosed followed by terminal reader death (transport exception) MUST raise ExecutorError!
    with tempfile.TemporaryDirectory() as td_j:
        t_j = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_j = [float(t_j)]

        def _pub_closed_then_dead(_u: str) -> _ScriptedWS:
            def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    sid_j = f"j-{sym}"
                    if len(ws_self.sent) == len(_ts_w.MAJORS):
                        loop = asyncio.get_running_loop()
                        loop.call_later(
                            0.02,
                            ws_self.inbox.put_nowait,
                            json.dumps({"subscription": {"id": sid_j}, "error": {"code": "MarketIsClosed", "message": "closed"}}),
                        )
                        # Unhandled transport exception crashes _read_loop -> marks client _dead!
                        loop.call_later(0.025, ws_self.inbox.put_nowait, RuntimeError("simulated terminal reader death"))
                    return {"req_id": rid, "subscription": {"id": sid_j}, "tick": {"epoch": t_j, "quote": 150.0, "symbol": sym}}
                if "ticks_history" in req:
                    return {"req_id": rid, "history": {"times": [], "prices": []}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        _expect_raises(
            ExecutorError,
            _run_patched_loop,
            Path(td_j),
            seed_end_epoch=t_j,
            wall_clock=clock_j,
            pub_opener=_pub_closed_then_dead,
            auth_handler=_std_auth_handler({"ready": False}, t_j),
            duration_s=0.6,
        )

    # Case 4k (R3 Finding #1b): Live rotation followed by MarketIsClosed MUST NOT persist post-rotation 1050 before repairing 1025!
    with tempfile.TemporaryDirectory() as td_k:
        t_seed_k = int(datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_k = t_seed_k + 10
        clock_k = [float(t_now_k)]
        open_k = [0]

        def _pub_rot_then_close(_u: str) -> _ScriptedWS:
            open_k[0] += 1
            c_n = open_k[0]
            if c_n == 2:
                clock_k[0] = max(clock_k[0], float(t_seed_k + 50))
            elif c_n >= 3:
                clock_k[0] = max(clock_k[0], float(t_seed_k + 90))

            def _h(ws_self: _ScriptedWS, req: dict[str, Any]) -> Any:
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    if c_n == 1:
                        if len(ws_self.sent) == len(_ts_w.MAJORS):
                            asyncio.get_running_loop().call_later(
                                0.05, ws_self.inbox.put_nowait, _ws_exc.ConnectionClosed(None, None)
                            )
                        return {"req_id": rid, "subscription": {"id": f"k1-{sym}"}, "tick": {"epoch": t_seed_k + 5, "quote": 150.0, "symbol": sym}}
                    if c_n == 2:
                        # Reconnect succeeds with post-gap tick +50, then immediately sends MarketIsClosed stream error!
                        sid_k = f"k2-{sym}"
                        if sym == "frxUSDJPY":
                            asyncio.get_running_loop().call_later(
                                0.005,
                                ws_self.inbox.put_nowait,
                                json.dumps({"subscription": {"id": sid_k}, "error": {"code": "MarketIsClosed", "message": "closed"}}),
                            )
                        return {"req_id": rid, "subscription": {"id": sid_k}, "tick": {"epoch": t_seed_k + 50, "quote": 150.5, "symbol": sym}}
                    return {"req_id": rid, "subscription": {"id": f"k3-{sym}"}, "tick": {"epoch": t_seed_k + 55, "quote": 150.6, "symbol": sym}}
                if "ticks_history" in req:
                    s_ep, e_ep = int(req["start"]), int(req["end"])
                    all_t = [t_seed_k + 25, t_seed_k + 50] if c_n >= 3 else []
                    all_p = [150.25, 150.50] if c_n >= 3 else []
                    ot = [x for x in all_t if s_ep <= x <= e_ep]
                    op = [y for x, y in zip(all_t, all_p) if s_ep <= x <= e_ep]
                    return {"req_id": rid, "history": {"times": ot, "prices": op}}
                return {"req_id": rid, "echo_req": req}

            return _ScriptedWS(_h)

        async def _advance_k(_log_d: Path, _pubs: list[Any], _auths: list[Any], clk: list[float]) -> None:
            for _ in range(80):
                if open_k[0] >= 2:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.08)
            clk[0] = float(t_seed_k + 90)

        res_k = _run_patched_loop(
            Path(td_k),
            seed_end_epoch=t_seed_k,
            wall_clock=clock_k,
            pub_opener=_pub_rot_then_close,
            auth_handler=_std_auth_handler({"ready": False}, t_now_k),
            duration_s=0.7,
            on_after_start=_advance_k,
            probe_interval_s=30.0,
        )
        assert res_k["rc"] == 0 and open_k[0] >= 3
        df_aud_k = pd.read_parquet(res_k["tick_d"] / "AUDUSD_ticks.parquet")
        eps_k = set(df_aud_k["epoch"].tolist())
        assert (t_seed_k + 25) in eps_k and (t_seed_k + 55) in eps_k, "Rotation+closure dropped pre-gap T+25!"

    # Case 4l (R3 Finding #5): KILL during rejected candidate's slow close MUST still complete candidate close handshake!
    with tempfile.TemporaryDirectory() as td_l:
        t_l = int(datetime(2026, 11, 27, 20, 55, 0, tzinfo=timezone.utc).timestamp())
        clock_l = [float(t_l)]
        slow_rej_ws: list[Any] = []

        class _SlowCloseRejWS(_ScriptedWS):
            async def close(self, *a: Any, **kw: Any) -> None:
                await asyncio.sleep(0.12)
                await super().close(*a, **kw)

        def _pub_slow_rej(_u: str) -> _SlowCloseRejWS:
            w = _SlowCloseRejWS(
                lambda _ws, req: {
                    "req_id": req["req_id"],
                    "error": {"code": "MarketIsClosed", "message": "closed"},
                }
            )
            slow_rej_ws.append(w)
            return w

        async def _kill_during_slow_rej(log_d: Path, _pubs: list[Any], _auths: list[Any], _clk: list[float]) -> None:
            for _ in range(80):
                if slow_rej_ws:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.03)  # Right in the middle of candidate's 120ms close()!
            (log_d / "KILL").write_text("kill_mid_close\n", encoding="utf-8")

        res_l = _run_patched_loop(
            Path(td_l),
            seed_end_epoch=t_l,
            wall_clock=clock_l,
            pub_opener=_pub_slow_rej,
            auth_handler=_std_auth_handler({"ready": False}, t_l),
            duration_s=0.45,
            on_after_start=_kill_during_slow_rej,
        )
        assert res_l["rc"] == 0
        assert slow_rej_ws and slow_rej_ws[0].closed is True, "KILL cancelled rejected candidate's only close handshake!"

    # Case 4m (R4b Major #1): Local ValueError during history ws.send MUST fail closed (NEVER misclassified as reconnect!)
    with tempfile.TemporaryDirectory() as td_m:
        t_seed_m = int(datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc).timestamp())
        t_now_m = t_seed_m + 20
        clock_m = [float(t_now_m)]
        open_m = [0]

        def _pub_valerr_send(_u: str) -> _ScriptedWS:
            open_m[0] += 1

            class _ValErrWS(_ScriptedWS):
                async def send(self, text: str) -> None:
                    req = json.loads(text)
                    if "ticks_history" in req:
                        raise ValueError("local serialization bug")
                    await super().send(text)

            return _ValErrWS(
                lambda _ws, req: {
                    "req_id": req["req_id"],
                    "subscription": {"id": f"m-{req.get('ticks')}"},
                    "tick": {"epoch": t_now_m, "quote": 150.0, "symbol": req.get("ticks")},
                }
            )

        _expect_raises(
            DerivAPIError,
            _run_patched_loop,
            Path(td_m),
            seed_end_epoch=t_seed_m,
            wall_clock=clock_m,
            pub_opener=_pub_valerr_send,
            auth_handler=_std_auth_handler({"ready": False}, t_now_m),
            duration_s=0.5,
        )
        assert open_m[0] == 1, f"Local ValueError should fail closed without retry, got opens={open_m[0]}"


def test_audnzd_5book_cutover_config_preflight_and_mvt() -> None:
    """Comprehensive positive & adversarial verification for 5-book Demo expansion (`AUDNZD.sota_ens30_m15_up.v1`)."""
    import contextlib as _ctx5
    import io as _io5
    import os as _os5
    import shutil as _sh5
    import sqlite3 as _sq5
    import deriv_live_pnl_ledger as _pnl5
    import deriv_sota_executor as _ex5
    import sota_rolling_runtime as _srr5
    import vps_preflight as _pf5
    from deriv_sota_tick_stream import LiveTickBuffer, build_sota_feature_frame_from_ticks

    repo_real = Path(__file__).resolve().parents[1]
    bid5 = "AUDNZD.sota_ens30_m15_up.v1"
    bid4 = "USDJPY.sota_roll14d_m60_up.v1"
    books3 = ",".join(_ex5.PHASE1_ORDERED_BOOK_IDS)
    books4 = ",".join(_ex5.PHASE1_4BOOK_ORDERED_BOOK_IDS)
    books5 = ",".join(_ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS)

    # 1. Frozen AUDNZD static book loads in demo, unconditionally refused in live, exact 70-feature contract
    an_book = load_sota_book(bid5, repo_root=repo_real, allow_demo_canary=True)
    assert an_book.pair == "AUDNZD" and an_book.horizon_minutes == 15 and an_book.allowed_sides == ("UP",)
    assert an_book.model_kind == "nystroem-ens" and len(an_book.feature_cols) == 70
    assert an_book.min_payout_ratio == 1.80 and an_book.lifecycle_status == "demo_venue_settled_canary"
    assert an_book.manifest["gate_certificates"]["G6_holdout_or_prospective"]["passed"] is False
    _expect_raises(SotaBookError, load_sota_book, bid5, repo_root=repo_real, allow_demo_canary=False)

    # 1b. LiveTickBuffer + build_sota_feature_frame_from_ticks produces exact 70 features for AUDNZD and scores cleanly
    with tempfile.TemporaryDirectory() as td_tk:
        buf8 = LiveTickBuffer(pairs=["USDJPY", "AUDNZD"], store_dir=Path(td_tk))
        assert len(buf8.pairs) == 8 and "AUDNZD" in buf8.pairs
        rng8 = np.random.default_rng(17)
        t0_ep = int(datetime(2026, 7, 15, 10, 0, 0, tzinfo=timezone.utc).timestamp())
        ep_grid = np.arange(t0_ep, t0_ep + 3600 * 5, 5, dtype=np.int64)
        ticks_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx_p, p_nm in enumerate(buf8.pairs):
            px_p = (1.08 + 0.01 * idx_p) * np.exp(np.cumsum(rng8.normal(0.0, 1e-4, len(ep_grid))))
            ticks_map[p_nm] = (ep_grid, px_p.astype(np.float64))
        frame_an = build_sota_feature_frame_from_ticks("AUDNZD", ticks_map, feature_cols=an_book.feature_cols)
        assert not frame_an.empty
        row_an = frame_an.iloc[-1][an_book.feature_cols]
        dec_ep = int(frame_an.iloc[-1]["decision_ts"])
        sc_an = an_book.score_row(row_an, dec_ep)
        assert math.isfinite(sc_an.proba_up_raw) and 0.0 < sc_an.proba_up_raw < 1.0
        assert sc_an.pair == "AUDNZD" and sc_an.horizon_minutes == 15

    # 2. Exact quote-specific conditional-null & heterogeneous-H1 Ville supermartingale verification
    for p0_chk in (0.50, 1.0 / 1.76, 1.0 / 1.78, 1.0 / 1.80, 1.0 / 1.82):
        for p1_chk in (0.625, 0.590):
            e_lr = p0_chk * (p1_chk / p0_chk) + (1.0 - p0_chk) * ((1.0 - p1_chk) / (1.0 - p0_chk))
            assert abs(e_lr - 1.0) < 1e-12
    # Fixed p0=1/1.78 at q=1/1.76 has E[LR]=1.001639 > 1, whereas quote-specific p0_t=1/1.76 has E[LR]=1.0 exactly!
    q_176 = 1.0 / 1.76
    e_fixed_bad = q_176 * (0.625 / (1.0 / 1.78)) + (1.0 - q_176) * ((1.0 - 0.625) / (1.0 - 1.0 / 1.78))
    assert e_fixed_bad > 1.0016
    # 100 outcomes at 59% WR on AUDNZD at 1.81: heterogeneous H1=0.590 + p0_t=1/1.81 + Ville ln_a=log(1/alpha)
    an_seq = [(i % 100) < 59 for i in range(100)]
    s_het = _pnl5.evaluate_wald_sprt(
        59, 100, p0=1.0 / 1.78, p1=0.625, alpha=0.05, beta=0.20, outcomes=an_seq,
        p0_per_outcome=[1.0 / 1.81] * 100, p1_per_outcome=[0.590] * 100, exact_anytime_alpha_bound=True,
    )
    s_hom = _pnl5.evaluate_wald_sprt(
        59, 100, p0=1.0 / 1.78, p1=0.625, alpha=0.05, beta=0.20, outcomes=an_seq
    )
    assert s_het["llr"] > 0.0 and s_het.get("heterogeneous_h1_martingale") is True
    assert s_het.get("quote_specific_null_p0") is True and s_het.get("exact_ville_anytime_bound") is True
    assert abs(s_het["upper_bound_ln_a"] - math.log(1.0 / 0.05)) < 1e-4 and s_het["upper_bound_ln_a"] > s_hom["upper_bound_ln_a"]
    assert s_hom["llr"] < 0.0 and "heterogeneous_h1_martingale" not in s_hom
    _expect_raises(
        ValueError,
        _pnl5.evaluate_wald_sprt,
        2, 2, p0=0.55, p1=0.625, outcomes=[True, True], p0_per_outcome=[0.58, 0.58], p1_per_outcome=[0.57, 0.625],
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        f_home = root / "home"
        f_home.mkdir()
        f_repo = root / "repo"
        _sh5.copytree(repo_real / "books", f_repo / "books")
        (f_repo / "deriv_data" / "runtime").mkdir(parents=True)
        log_d = f_repo / "logs" / "sota_runtime"
        log_d.mkdir(parents=True)
        rcpt = f_home / "rcpt.json"
        acct5 = "DMO99887766"
        rcpt.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": acct5,
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-11-29T00:00:00Z",
            }),
            encoding="utf-8",
        )
        base_kw: dict[str, Any] = dict(
            account_mode="demo",
            account_id=acct5,
            stake_raw="1.0",
            max_stake_usd=5.0,
            max_daily_loss_usd=25.0,
            max_drawdown_usd=50.0,
            absolute_breakeven_ceiling=0.60,
            ev_margin=0.005,
            max_buy_dispatch_delay_s=4.0,
            queue_db_raw="",
            log_dir_raw="logs/sota_runtime",
            credential_isolation_receipt_raw=str(rcpt),
            fixture_home=f_home,
            fixture_repo_root=f_repo,
            allow_fixture=True,
        )

        # 3. Config validator: 5th book strictly gated on --enforce-5book-cutover + 5/4/4 caps + mutual exclusion + CR/MF refusal
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_3book_cutover=True, enforce_5book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_4book_cutover=True, enforce_5book_cutover=True, **base_kw)
        # CR*/MF* accounts requested as demo AND live mode MUST be unconditionally refused!
        for bad_acct in ("CR123456", "MF123456"):
            bad_kw = dict(base_kw, account_id=bad_acct)
            _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **bad_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **dict(base_kw, account_mode="live", account_id="CR123456"))
        # Each wrong cap independently refused: open != 5, usd != 4, jpy != 4
        for bad_caps in ((4, 4, 4), (6, 4, 4), (5, 5, 4), (5, 3, 4), (5, 4, 5), (5, 4, 3), (5, 5, 5)):
            _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=bad_caps[0], max_usd_factor_open=bad_caps[1], max_jpy_factor_open=bad_caps[2], enforce_5book_cutover=True, **base_kw)
        # Permutation of the exact same 5 book IDs AND 3/4-book lists refused!
        books5_perm = ",".join((bid5,) + _ex5.PHASE1_4BOOK_ORDERED_BOOK_IDS)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5_perm, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books4, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books3, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **base_kw)
        _expect_raises(ExecutorError, _ex5.resolve_and_validate_sota_runtime_config, book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, rolling_vintage_dir_raw="../escape", **base_kw)
        cfg5 = _ex5.resolve_and_validate_sota_runtime_config(
            book_ids_raw=books5, max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4, enforce_5book_cutover=True, **base_kw
        )
        assert cfg5.enforce_5book_cutover is True and cfg5.book_ids == _ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS
        assert (cfg5.max_open_contracts, cfg5.max_usd_factor_open, cfg5.max_jpy_factor_open) == (5, 4, 4)

        # 4. Disjoint AUD/NZD vs USD/JPY risk breakers under 5/4/4 caps + locked drain refusals BEFORE clearing!
        q_db = f_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        conn = _create_bound_v3_test_db(q_db, acct5)
        now_dt = datetime(2026, 11, 27, 13, 0, 0, tzinfo=timezone.utc)
        now_iso = now_dt.isoformat()
        exp_iso = (now_dt + timedelta(minutes=30)).isoformat()
        for i_o, b_uj in enumerate(_ex5.PHASE1_4BOOK_ORDERED_BOOK_IDS):
            sid_o = f"sig-uj-open-{i_o}"
            cid_o = f"uj-open-{i_o}"
            conn.execute(
                """
                INSERT INTO sota_signals (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, contract_id, proposal_id, created_utc, updated_utc
                ) VALUES (?, ?, 'USDJPY', 30, 'UP', 'wall', 0, ?, 0.56, 0.63, '{}', 'bought', 'buy_confirmed', ?, 'p1', ?, ?)
                """,
                (sid_o, b_uj, now_iso, cid_o, now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, venue_terminal_status,
                    venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                    proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
                ) VALUES (?, ?, ?, 'cid', ?, 'demo', 'USDJPY', 30, 'UP', 'risefall', 0, 0,
                          100, 182, 0, 0, 1, ?, NULL, NULL, 'frxUSDJPY', 'CALL', ?, 'open',
                          'p1', ?, 'rh', ?, NULL, ?)
                """,
                (cid_o, sid_o, b_uj, acct5, int(now_dt.timestamp()), now_iso, exp_iso, now_iso, now_iso),
            )
        conn.commit()
        rcfg5 = _ex5.RiskBreakerConfig(
            max_stake_usd=5.0,
            max_daily_loss_usd=25.0,
            max_drawdown_usd=50.0,
            max_open_contracts=5,
            max_usd_factor_open=4,
            max_jpy_factor_open=4,
        )
        # 5th USDJPY blocked by USD factor cap (4); AUDNZD admitted (disjoint AUD/NZD legs!)
        assert _ex5.check_risk_and_exposure(conn, book_id="USDJPY.extra", pair="USDJPY", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=rcfg5, now_utc=now_dt) == "max_usd_factor_open_reached"
        assert _ex5.check_risk_and_exposure(conn, book_id=bid5, pair="AUDNZD", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=rcfg5, now_utc=now_dt) is None
        # Adding 1 open AUDNZD fills max_open_contracts=5 -> next trade rejected
        conn.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, reason, contract_id, proposal_id, created_utc, updated_utc
            ) VALUES ('sig-an-open-0', ?, 'AUDNZD', 15, 'UP', 'wall', 0, ?, 0.553, 0.59, '{}', 'bought', 'buy_confirmed', 'an-open-0', 'p2', ?, ?)
            """,
            (bid5, now_iso, now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, venue_terminal_status,
                venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
            ) VALUES ('an-open-0', 'sig-an-open-0', ?, 'cid', ?, 'demo', 'AUDNZD', 15, 'UP', 'risefall', 0, 0,
                      100, 182, 0, 0, 1, ?, NULL, NULL, 'frxAUDNZD', 'CALL', ?, 'open',
                      'p2', ?, 'rh', ?, NULL, ?)
            """,
            (bid5, acct5, int(now_dt.timestamp()), now_iso, exp_iso, now_iso, now_iso),
        )
        conn.commit()
        assert _ex5.check_risk_and_exposure(conn, book_id="OTHER.book", pair="EURGBP", horizon_minutes=15, side="UP", stake_usd=1.0, cfg=rcfg5, now_utc=now_dt) == "max_open_contracts_reached"

        # 5. 4-book cutoff sealing invariants (drain checks BEFORE clearing, future/backdate rejection) + HIGH-1 activation gate
        # Use Friday 2026-11-27 NY cash session epochs so NY-window validation is deterministic at any wall-clock time!
        t_cut3 = int(datetime(2026, 11, 27, 13, 0, 0, tzinfo=timezone.utc).timestamp())
        t_cut4 = int(datetime(2026, 11, 27, 14, 0, 0, tzinfo=timezone.utc).timestamp())
        cut3_iso = datetime.fromtimestamp(t_cut3, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cut4_iso = datetime.fromtimestamp(t_cut4, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        earlier_iso = datetime.fromtimestamp(t_cut3 - 60, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Future-dated (+30s) cutoff records MUST be rejected by BOTH executor and ledger validators (no +60s slack)!
        now_wall = int(datetime.now(timezone.utc).timestamp())
        fut_rec3 = {
            "schema": "sota-3book-cohort-cutoff/v1", "account_id": acct5, "reason": "fut",
            "cutoff_epoch": now_wall + 30,
            "cutoff_utc": datetime.fromtimestamp(now_wall + 30, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sealed_utc": datetime.fromtimestamp(now_wall + 30, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        fut_rec4 = dict(fut_rec3, schema="sota-4book-cohort-cutoff/v1")
        _expect_raises(ExecutorError, _ex5.validate_3book_cohort_cutoff_record, fut_rec3, expected_account_id=acct5, now_epoch=now_wall)
        _expect_raises(ExecutorError, _ex5.validate_4book_cohort_cutoff_record, fut_rec4, expected_account_id=acct5, now_epoch=now_wall)
        assert _pnl5._validate_3book_cutoff_obj(fut_rec3, expected_account_id=acct5, now_epoch=now_wall) is None
        assert _pnl5._validate_4book_cutoff_obj(fut_rec4, expected_account_id=acct5, now_epoch=now_wall) is None
        # Account mismatch & malformed cutoff rejected by both!
        bad_acct_rec4 = dict(fut_rec4, account_id="DMO00000000", cutoff_epoch=t_cut4, cutoff_utc=cut4_iso, sealed_utc=cut4_iso)
        _expect_raises(ExecutorError, _ex5.validate_4book_cohort_cutoff_record, bad_acct_rec4, expected_account_id=acct5, now_epoch=now_wall)
        assert _pnl5._validate_4book_cutoff_obj(bad_acct_rec4, expected_account_id=acct5, now_epoch=now_wall) is None
        assert _pnl5._validate_4book_cutoff_obj({"schema": "wrong"}, expected_account_id=acct5, now_epoch=now_wall) is None

        # Pre-seed valid 3-book cutoff directly while open rows still exist so we can test EVERY undrained state on seal_4book_cohort_cutoff!
        rec3_seed = {
            "schema": "sota-3book-cohort-cutoff/v1", "account_id": acct5, "reason": "seed3",
            "cutoff_epoch": t_cut3, "cutoff_utc": cut3_iso, "sealed_utc": cut3_iso,
        }
        conn.execute("INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('phase1_3book_cohort_cutoff', ?, ?)", (json.dumps(rec3_seed), cut3_iso))
        conn.commit()
        conn.close()
        # Undrained state (a): open contracts present -> seal_4book_cohort_cutoff MUST refuse!
        _expect_raises(ExecutorError, _ex5.seal_4book_cohort_cutoff, queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut4_iso, reason="has_open", receipt_path=rcpt, pw_home=f_home)
        # Undrained state (b): unknown contract present -> MUST refuse!
        conn = _sq5.connect(str(q_db))
        conn.execute("UPDATE sota_contracts SET status='unknown'")
        conn.commit()
        conn.close()
        _expect_raises(ExecutorError, _ex5.seal_4book_cohort_cutoff, queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut4_iso, reason="has_unknown", receipt_path=rcpt, pw_home=f_home)
        # Undrained states (c) & (d): buy_intent and buy_unknown signals present -> MUST refuse!
        for unres_st in ("buy_intent", "buy_unknown"):
            conn = _sq5.connect(str(q_db))
            conn.execute("DELETE FROM sota_contracts")
            conn.execute("UPDATE sota_signals SET status=? WHERE signal_id='sig-an-open-0'", (unres_st,))
            conn.commit()
            conn.close()
            _expect_raises(ExecutorError, _ex5.seal_4book_cohort_cutoff, queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut4_iso, reason=f"has_{unres_st}", receipt_path=rcpt, pw_home=f_home)

        # Now clear undrained rows and insert ONE settled contract closing at 13:30 UTC -> backdating cutoff to 13:20 MUST refuse!
        conn = _sq5.connect(str(q_db))
        conn.execute("DELETE FROM sota_contracts")
        conn.execute("DELETE FROM sota_signals")
        conn.execute("DELETE FROM sota_risk_state WHERE key='phase1_3book_cohort_cutoff'")
        t_set_end = t_cut3 + 1800  # 13:30:00Z
        set_end_iso = datetime.fromtimestamp(t_set_end, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, reason, contract_id, proposal_id, created_utc, updated_utc
            ) VALUES ('sig-settled-pre4', 'USDJPY.sota_ens5_m15_up.v1', 'USDJPY', 15, 'UP', 'wall', 0, ?, 0.56, 0.63, '{}',
                      'bought', 'buy_confirmed', 'c-settled-pre4', 'p1', ?, ?)
            """,
            (cut3_iso, cut3_iso, set_end_iso),
        )
        conn.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, venue_terminal_status,
                venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
            ) VALUES ('c-settled-pre4', 'sig-settled-pre4', 'USDJPY.sota_ens5_m15_up.v1', 'cid', ?, 'demo',
                      'USDJPY', 15, 'UP', 'risefall', 0, 0, 100, 182, 182, 82, 1, ?, ?, 'won',
                      'frxUSDJPY', 'CALL', ?, 'won', 'p1', ?, 'rh', ?, ?, ?)
            """,
            (acct5, t_cut3, t_set_end, cut3_iso, set_end_iso, cut3_iso, set_end_iso, set_end_iso),
        )
        conn.commit()
        conn.close()

        # Sealing 4-book cutoff BEFORE 3-book cutoff exists MUST fail!
        _expect_raises(
            ExecutorError,
            _ex5.seal_4book_cohort_cutoff,
            queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut4_iso,
            reason="missing_3book", receipt_path=rcpt, pw_home=f_home,
        )
        # Seal 3-book cutoff first (use consistent Friday 2026-11-27 14:05:00Z clock so sealed_utc precedes 14:31:00Z activation!)
        orig_unow5 = _ex5.utc_now
        _ex5.utc_now = lambda: datetime.fromtimestamp(t_cut4 + 300, tz=timezone.utc)  # type: ignore[assignment]
        try:
            _ex5.seal_3book_cohort_cutoff(
                queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut3_iso,
                reason="seal3_for_5book_test", receipt_path=rcpt, pw_home=f_home,
            )
            # Sealing 4-book cutoff earlier than 3-book cutoff OR earlier than settled contract (13:30) MUST fail!
            _expect_raises(
                ExecutorError,
                _ex5.seal_4book_cohort_cutoff,
                queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=earlier_iso,
                reason="precedes_3book", receipt_path=rcpt, pw_home=f_home,
            )
            backdate_iso = datetime.fromtimestamp(t_set_end - 600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _expect_raises(
                ExecutorError,
                _ex5.seal_4book_cohort_cutoff,
                queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=backdate_iso,
                reason="backdated_before_settled", receipt_path=rcpt, pw_home=f_home,
            )
        finally:
            _ex5.utc_now = orig_unow5  # type: ignore[assignment]

        # Preflight --offline-only --enforce-5book-cutover MUST fail before 4-book cutoff & activation are recorded
        orig_acct = _os5.environ.get("DERIV_ACCOUNT_ID")
        try:
            _os5.environ["DERIV_ACCOUNT_ID"] = acct5
            argv5 = [
                "--offline-only", "--phase1-policy", "--require-explicit-book-ids", "--enforce-5book-cutover",
                "--account-mode", "demo", "--book-ids", books5,
                "--max-open-contracts", "5", "--max-usd-factor-open", "4", "--max-jpy-factor-open", "4",
                "--credential-isolation-receipt", str(rcpt),
                "--fixture-home", str(f_home), "--fixture-repo-root", str(f_repo),
            ]
            buf_u5 = _io5.StringIO()
            with _ctx5.redirect_stdout(buf_u5):
                rc_u5 = _pf5.main(argv5)
            rep_u5 = json.loads(buf_u5.getvalue())
            assert rc_u5 == 1 and rep_u5["passed"] is False
            c4_chk = [c for c in rep_u5["checks"] if c["check"] == "four_book_cohort_cutoff_sealed"][0]
            a5_chk = [c for c in rep_u5["checks"] if c["check"] == "five_book_activation_recorded"][0]
            assert c4_chk["passed"] is False and a5_chk["passed"] is False

            # Seal 4-book cutoff cleanly via CLI --seal-4book-cohort-cutoff (verifying account ID redaction!)
            orig_q_fn = _ex5.canonical_sota_queue_path
            orig_pw_fn = _ex5.canonical_pw_home
            orig_unow5b = _ex5.utc_now
            orig_env_c = {k: _os5.environ.get(k) for k in ("DERIV_APP_ID", "DERIV_PAT")}
            _ex5.canonical_sota_queue_path = lambda _m, repo_root=None: q_db  # type: ignore[assignment]
            _ex5.canonical_pw_home = lambda: f_home  # type: ignore[assignment]
            _ex5.utc_now = lambda: datetime.fromtimestamp(t_cut4 + 300, tz=timezone.utc)  # type: ignore[assignment]
            _os5.environ["DERIV_APP_ID"] = "1089"
            _os5.environ["DERIV_PAT"] = "dummy-pat"
            try:
                buf_s4 = _io5.StringIO()
                with _ctx5.redirect_stdout(buf_s4):
                    rc_s4 = _ex5.main([
                        "--seal-4book-cohort-cutoff",
                        "--cutoff-utc", cut4_iso,
                        "--reason", "pre_5book_cutover_test",
                        "--account-mode", "demo",
                        "--credential-isolation-receipt", str(rcpt),
                    ])
                assert rc_s4 == 0
                s4_txt = buf_s4.getvalue()
                assert acct5 not in s4_txt
                s4_obj = json.loads(s4_txt)
                assert s4_obj["status"] == "sealed" and s4_obj["cutoff"]["cutoff_utc"] == cut4_iso
            finally:
                _ex5.canonical_sota_queue_path = orig_q_fn  # type: ignore[assignment]
                _ex5.canonical_pw_home = orig_pw_fn  # type: ignore[assignment]
                _ex5.utc_now = orig_unow5b  # type: ignore[assignment]
                for ke, ve in orig_env_c.items():
                    if ve is None:
                        _os5.environ.pop(ke, None)
                    else:
                        _os5.environ[ke] = ve

            # Idempotent re-seal & conflict refusal
            s4_idem = _ex5.seal_4book_cohort_cutoff(
                queue_db=q_db, account_id=acct5, account_mode="demo", cutoff_utc=cut4_iso, reason="same", receipt_path=rcpt, pw_home=f_home
            )
            assert s4_idem["status"] == "idempotent_existing_cutoff"
            _expect_raises(
                ExecutorError,
                _ex5.seal_4book_cohort_cutoff,
                queue_db=q_db, account_id=acct5, account_mode="demo",
                cutoff_utc=datetime.fromtimestamp(t_cut4 - 10, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                reason="conflict", receipt_path=rcpt, pw_home=f_home,
            )

            # HIGH-1: Even AFTER 4-book cutoff is sealed, offline preflight MUST STILL FAIL until AUDNZD anchor + NY smoke + activation are recorded!
            buf_noact = _io5.StringIO()
            with _ctx5.redirect_stdout(buf_noact):
                rc_noact = _pf5.main(argv5)
            rep_noact = json.loads(buf_noact.getvalue())
            assert rc_noact == 1 and rep_noact["passed"] is False
            assert [c for c in rep_noact["checks"] if c["check"] == "four_book_cohort_cutoff_sealed"][0]["passed"] is True
            assert [c for c in rep_noact["checks"] if c["check"] == "five_book_activation_recorded"][0]["passed"] is False

            def _make_smoke_rcpt(
                path_out: Path,
                *,
                captured_utc: str,
                payout: Any = 1.82,
                whole_ok: bool = True,
                acct_sha: str | None = None,
                book_ids_rcpt: list[str] | None = None,
                proposals_override: list[dict[str, Any]] | None = None,
            ) -> Path:
                b_ids_use = book_ids_rcpt if book_ids_rcpt is not None else list(_ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS)
                if proposals_override is not None:
                    props_list = proposals_override
                else:
                    props_list = []
                    for b_i in b_ids_use:
                        is_an = (b_i == bid5)
                        hm_i = 15 if "m15" in b_i else (30 if "m30" in b_i else 60)
                        props_list.append({
                            "book_id": b_i,
                            "pair": "AUDNZD" if is_an else "USDJPY",
                            "horizon_minutes": hm_i,
                            "side": "UP",
                            "ask": 1.0,
                            "payout": payout if is_an else 1.82,
                            "payout_whole_cents_ok": whole_ok if is_an else True,
                            "gate_passed_at_floor": True,
                            "smoke_passed": True,
                        })
                obj = {
                    "schema": "deriv-sota-vps-preflight/v1",
                    "captured_utc": captured_utc,
                    "account_mode": "demo",
                    "reconciliation_only": False,
                    "passed": True,
                    "checks": [
                        {
                            "check": "phase1_runtime_config",
                            "passed": True,
                            "account_id_sha256": acct_sha or _ex5.redact_account_id(acct5),
                            "book_ids": b_ids_use,
                        },
                        {
                            "check": "network_proposal_smoke",
                            "passed": True,
                            "proposals": props_list,
                        },
                    ],
                }
                path_out.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
                return path_out

            t_act_ok = int(datetime(2026, 11, 27, 14, 31, 0, tzinfo=timezone.utc).timestamp())
            ny_ok_rcpt = _make_smoke_rcpt(root / "ny_smoke_ok.json", captured_utc="2026-11-27T14:30:00Z", payout=1.82)
            # Refuses activation before AUDNZD G6 anchor is registered!
            _expect_raises(
                ExecutorError, _ex5.record_5book_activation,
                queue_db=q_db, account_id=acct5, account_mode="demo",
                smoke_receipt_path=ny_ok_rcpt, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                now_epoch=t_act_ok,
            )
            # Register prospective AUDNZD G6 anchor (>= cut4 and > registered_utc)
            anc_coh_iso = datetime.fromtimestamp(t_cut4 + 60, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _ex5.register_cohort_anchor(
                queue_db=q_db, account_id=acct5, account_mode="demo", book_id=bid5,
                cohort_start_utc=anc_coh_iso, venue_time_epoch=t_cut4, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
            )
            # Refuses bad smoke receipts: outside NY window (Tokyo 02:00Z / Saturday 15:00Z), $1.80 & $1.81 (below effective_floor 0.552456!),
            # fractional 1.818 payout, wrong account, 4-book receipt, partial 1-book proposals, symlink!
            bad_tokyo = _make_smoke_rcpt(root / "smoke_tokyo.json", captured_utc="2026-11-28T02:00:00Z", payout=1.82)
            bad_sat = _make_smoke_rcpt(root / "smoke_sat.json", captured_utc="2026-11-28T15:00:00Z", payout=1.82)
            bad_180 = _make_smoke_rcpt(root / "smoke_180.json", captured_utc="2026-11-27T14:30:00Z", payout=1.80)
            bad_181 = _make_smoke_rcpt(root / "smoke_181.json", captured_utc="2026-11-27T14:30:00Z", payout=1.81)
            bad_frac = _make_smoke_rcpt(root / "smoke_frac.json", captured_utc="2026-11-27T14:30:00Z", payout=1.818, whole_ok=True)
            bad_acct_r = _make_smoke_rcpt(root / "smoke_badacct.json", captured_utc="2026-11-27T14:30:00Z", acct_sha="0" * 64)
            bad_4b_r = _make_smoke_rcpt(root / "smoke_4b.json", captured_utc="2026-11-27T14:30:00Z", book_ids_rcpt=list(_ex5.PHASE1_4BOOK_ORDERED_BOOK_IDS))
            bad_partial = _make_smoke_rcpt(
                root / "smoke_partial.json",
                captured_utc="2026-11-27T14:30:00Z",
                proposals_override=[{
                    "book_id": bid5, "pair": "AUDNZD", "horizon_minutes": 15, "side": "UP",
                    "ask": 1.0, "payout": 1.82, "payout_whole_cents_ok": True,
                    "gate_passed_at_floor": True, "smoke_passed": True,
                }],
            )
            sym_r = root / "smoke_sym.json"
            sym_r.symlink_to(ny_ok_rcpt)
            for bad_r in (bad_tokyo, bad_sat, bad_180, bad_181, bad_frac, bad_acct_r, bad_4b_r, bad_partial, sym_r):
                _expect_raises(
                    ExecutorError, _ex5.record_5book_activation,
                    queue_db=q_db, account_id=acct5, account_mode="demo",
                    smoke_receipt_path=bad_r, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                    now_epoch=t_act_ok,
                )
            # Refuses stale Friday NY smoke receipt replayed days later at Monday activation (> 3600s old)!
            _expect_raises(
                ExecutorError, _ex5.record_5book_activation,
                queue_db=q_db, account_id=acct5, account_mode="demo",
                smoke_receipt_path=ny_ok_rcpt, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                now_epoch=t_act_ok + 3 * 86400,
            )
            # Refuses activation if an open contract OR a post-cutoff settled fill appeared between sealing and activation!
            conn_uo = _sq5.connect(str(q_db))
            conn_uo.execute("UPDATE sota_contracts SET status='open' WHERE contract_id='c-settled-pre4'")
            conn_uo.commit()
            conn_uo.close()
            _expect_raises(
                ExecutorError, _ex5.record_5book_activation,
                queue_db=q_db, account_id=acct5, account_mode="demo",
                smoke_receipt_path=ny_ok_rcpt, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                now_epoch=t_act_ok,
            )
            conn_uo = _sq5.connect(str(q_db))
            orig_pre4_end = conn_uo.execute("SELECT venue_end_epoch FROM sota_contracts WHERE contract_id='c-settled-pre4'").fetchone()[0]
            conn_uo.execute("UPDATE sota_contracts SET status='won', venue_end_epoch=? WHERE contract_id='c-settled-pre4'", (t_cut4 + 60,))
            conn_uo.commit()
            conn_uo.close()
            _expect_raises(
                ExecutorError, _ex5.record_5book_activation,
                queue_db=q_db, account_id=acct5, account_mode="demo",
                smoke_receipt_path=ny_ok_rcpt, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                now_epoch=t_act_ok,
            )
            conn_uo = _sq5.connect(str(q_db))
            conn_uo.execute("UPDATE sota_contracts SET status='won', venue_end_epoch=? WHERE contract_id='c-settled-pre4'", (orig_pre4_end,))
            conn_uo.commit()
            conn_uo.close()

            # Record valid 5-book activation cleanly via CLI --record-5book-activation (verifying account ID redaction + idempotency!)
            orig_q_fn2 = _ex5.canonical_sota_queue_path
            orig_pw_fn2 = _ex5.canonical_pw_home
            orig_repo2 = _ex5.LEXICAL_REPO_ROOT
            orig_tm_act = _ex5.time.time
            orig_env_c2 = {k: _os5.environ.get(k) for k in ("DERIV_APP_ID", "DERIV_PAT")}
            _ex5.canonical_sota_queue_path = lambda _m, repo_root=None: q_db  # type: ignore[assignment]
            _ex5.canonical_pw_home = lambda: f_home  # type: ignore[assignment]
            _ex5.LEXICAL_REPO_ROOT = f_repo  # type: ignore[misc]
            _ex5.time.time = lambda: float(t_act_ok)  # type: ignore[assignment]
            _os5.environ["DERIV_APP_ID"] = "1089"
            _os5.environ["DERIV_PAT"] = "dummy-pat"
            try:
                buf_a5 = _io5.StringIO()
                with _ctx5.redirect_stdout(buf_a5):
                    rc_a5 = _ex5.main([
                        "--record-5book-activation",
                        "--smoke-receipt", str(ny_ok_rcpt),
                        "--account-mode", "demo",
                        "--credential-isolation-receipt", str(rcpt),
                    ])
                assert rc_a5 == 0
                a5_txt = buf_a5.getvalue()
                assert acct5 not in a5_txt
                a5_obj = json.loads(a5_txt)
                assert a5_obj["status"] == "activated" and a5_obj["activation"]["ny_smoke_payout_cents"] == 182
            finally:
                _ex5.canonical_sota_queue_path = orig_q_fn2  # type: ignore[assignment]
                _ex5.canonical_pw_home = orig_pw_fn2  # type: ignore[assignment]
                _ex5.LEXICAL_REPO_ROOT = orig_repo2  # type: ignore[misc]
                _ex5.time.time = orig_tm_act  # type: ignore[assignment]
                for ke, ve in orig_env_c2.items():
                    if ve is None:
                        _os5.environ.pop(ke, None)
                    else:
                        _os5.environ[ke] = ve
            a5_idem = _ex5.record_5book_activation(
                queue_db=q_db, account_id=acct5, account_mode="demo",
                smoke_receipt_path=ny_ok_rcpt, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home,
                now_epoch=t_act_ok,
            )
            assert a5_idem["status"] == "idempotent_existing_activation"

            # Reject non-hex ny_smoke_receipt_sha256 ("z"*64) on durable readback!
            bad_hex_rec = dict(a5_idem["activation"], ny_smoke_receipt_sha256="z" * 64)
            _expect_raises(
                ExecutorError, _ex5.validate_5book_activation_record,
                bad_hex_rec,
                expected_account_id=acct5,
                expected_cut4_epoch=t_cut4,
                expected_audnzd_content_id=an_book.content_id,
                expected_audnzd_effective_floor=float(an_book.effective_floor("UP")),
            )

            # Preflight --offline-only --enforce-5book-cutover STILL PASSES days later under live wall clock and loads all 5 books!
            buf_p5 = _io5.StringIO()
            with _ctx5.redirect_stdout(buf_p5):
                rc_p5 = _pf5.main(argv5)
            rep_p5 = json.loads(buf_p5.getvalue())
            assert rc_p5 == 0 and rep_p5["passed"] is True, f"5-book preflight failed: {rep_p5}"
            assert [c for c in rep_p5["checks"] if c["check"] == "five_book_activation_recorded"][0]["passed"] is True
            b_chk = [c for c in rep_p5["checks"] if c["check"] == "certified_sota_books"][0]
            assert b_chk["loaded_book_ids"] == list(_ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS)

            # Restart recovery invariant: a legitimate post-activation (> 14:31 UTC!) open 5-book AUDNZD contract STILL passes assert_5book_cutover_activated & offline preflight!
            conn_rec = _sq5.connect(str(q_db))
            t_post5 = t_act_ok + 300
            t_post5_iso = datetime.fromtimestamp(t_post5, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            t_post5_exp = datetime.fromtimestamp(t_post5 + 900, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            pay_post5 = json.dumps({
                "book_id": bid5, "pair": "AUDNZD", "horizon_minutes": 15, "side": "UP",
                "contract_family": "risefall", "signal_close_utc": t_post5_iso,
                "book_content_id": an_book.content_id, "portfolio_mode": "5book",
            }, sort_keys=True)
            conn_rec.execute(
                """
                INSERT INTO sota_signals (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, contract_id, proposal_id, created_utc, updated_utc
                ) VALUES ('sig-open-post5', ?, 'AUDNZD', 15, 'UP', 'wall', 0, ?, ?, 0.61, ?, 'bought', 'buy_confirmed', 'c-open-post5', 'p5', ?, ?)
                """,
                (bid5, t_post5_iso, float(an_book.effective_floor("UP")), pay_post5, t_post5_iso, t_post5_iso),
            )
            conn_rec.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, venue_terminal_status,
                    venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                    proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
                ) VALUES ('c-open-post5', 'sig-open-post5', ?, ?, ?, 'demo', 'AUDNZD', 15, 'UP', 'risefall', 0, 0,
                          100, 182, 0, 0, 1, ?, NULL, NULL, 'frxAUDNZD', 'CALL', ?, 'open',
                          'p5', ?, 'rh', ?, NULL, ?)
                """,
                (bid5, an_book.content_id, acct5, t_post5, t_post5_iso, t_post5_exp, t_post5_iso, t_post5_iso),
            )
            conn_rec.commit()
            _ex5.assert_5book_cutover_activated(
                conn_rec,
                expected_account_id=acct5,
                expected_audnzd_content_id=an_book.content_id,
                expected_audnzd_effective_floor=float(an_book.effective_floor("UP")),
            )
            conn_rec.close()
            buf_rec = _io5.StringIO()
            with _ctx5.redirect_stdout(buf_rec):
                rc_rec = _pf5.main(argv5)
            assert rc_rec == 0 and json.loads(buf_rec.getvalue())["passed"] is True
        finally:
            if orig_acct is None:
                _os5.environ.pop("DERIV_ACCOUNT_ID", None)
            else:
                _os5.environ["DERIV_ACCOUNT_ID"] = orig_acct

    # 6. End-to-end 5-book MVT ledger: per-pair-horizon payout floors (1.76 USDJPY_15m vs 1.78 AUDNZD_15m),
    #    4-book cutoff isolation, heterogeneous-H1 SPRT, and DEMO_5BOOK_FULL_G6_REVIEW_PENDING_OWNER!
    with tempfile.TemporaryDirectory() as td_m:
        root_m = Path(td_m)
        f_home_m = root_m / "home"
        f_home_m.mkdir()
        f_repo_m = root_m / "repo"
        _sh5.copytree(repo_real / "books", f_repo_m / "books")
        (f_repo_m / "deriv_data" / "runtime").mkdir(parents=True)
        v_root_m = f_repo_m / "deriv_data" / "runtime" / "rolling_vintages"
        log_m = f_repo_m / "logs" / "sota_runtime"
        log_m.mkdir(parents=True)
        (log_m / "sota_executor_demo.jsonl").write_text(json.dumps({"event": "book_scored"}) + "\n", encoding="utf-8")

        acct_m = "DMO77665544"
        rcpt_m = f_home_m / "rcpt.json"
        rcpt_m.write_text(
            json.dumps({
                "schema": "sota-credential-isolation-receipt/v1",
                "account_id": acct_m,
                "account_mode": "demo",
                "legacy_credentials_revoked": True,
                "attested_by": "test",
                "attested_utc": "2026-09-01T00:00:00Z",
            }),
            encoding="utf-8",
        )
        q_db_m = f_repo_m / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        pol_m = _srr5.load_rolling_policy(bid4, repo_root=f_repo_m, allow_demo_canary=True)
        static_map = {
            b: load_sota_book(b, repo_root=f_repo_m, allow_demo_canary=True)
            for b in _ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS
            if b != bid4
        }

        t_reg = int(datetime(2026, 9, 10, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_coh = int(datetime(2026, 9, 15, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_cut3_m = int(datetime(2026, 9, 20, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_cut4_m = int(datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        t_v1_m = int(datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        coh_iso = datetime.fromtimestamp(t_coh, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        reg_iso = datetime.fromtimestamp(t_reg, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cut3_m_iso = datetime.fromtimestamp(t_cut3_m, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cut4_m_iso = datetime.fromtimestamp(t_cut4_m, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        v1_iso = datetime.fromtimestamp(t_v1_m, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        eval_m_iso = "2026-10-14T23:59:59Z"

        book_v_dir_m = v_root_m / bid4
        tr_v1_m = _stage_test_rolling_vintage(
            book_v_dir_m, pol_m, sched_ep=t_v1_m, pub_ep=t_v1_m + 60, seed=31, trusted_root=f_repo_m
        )

        conn_m = _create_bound_v3_test_db(q_db_m, acct_m)
        _srr5.verify_and_update_rolling_watermark(
            conn_m,
            book_id=bid4,
            policy_content_id=pol_m.content_id,
            transitions=[tr_v1_m],
            now_epoch=t_v1_m + 120,
            persist=True,
        )
        conn_m.commit()
        conn_m.close()
        for bid_a in _ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS:
            _ex5.register_cohort_anchor(
                queue_db=q_db_m,
                account_id=acct_m,
                account_mode="demo",
                book_id=bid_a,
                cohort_start_utc=coh_iso,
                venue_time_epoch=t_reg,
                receipt_path=rcpt_m,
                repo_root=f_repo_m,
                pw_home=f_home_m,
            )
        conn_m = _ex5.connect_sota_queue_v3(q_db_m, expected_account_id=acct_m, expected_account_mode="demo")

        def _ins_m_trade(
            c_db: _sq5.Connection,
            b_id: str,
            tag: str,
            t_start: int,
            *,
            won: bool,
            payout_cents: int,
            portfolio_mode: str,
            tr_use: dict[str, Any] | None = None,
            status_override: str | None = None,
            sell_cents_override: int | None = None,
            sig_close_offset_s: int = 0,
        ) -> int:
            if b_id == bid4:
                assert tr_use is not None
                pair_t, hm_t, cid_t = "USDJPY", 60, str(tr_use["vintage_content_id"])
            else:
                sb_t = static_map[b_id]
                pair_t, hm_t, cid_t = sb_t.pair, sb_t.horizon_minutes, sb_t.content_id
            h_s = hm_t * 60
            t_end = t_start + h_s
            sig_iso = datetime.fromtimestamp(t_start + sig_close_offset_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            end_iso = datetime.fromtimestamp(t_end + 2, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            pay_sig: dict[str, Any] = {
                "book_id": b_id,
                "pair": pair_t,
                "horizon_minutes": hm_t,
                "side": "UP",
                "contract_family": "risefall",
                "signal_close_utc": sig_iso,
                "book_content_id": cid_t,
                "portfolio_mode": portfolio_mode,
            }
            if tr_use is not None:
                pay_sig.update({
                    "book_mode": _srr5.ROLLING_BOOK_MODE,
                    "policy_content_id": pol_m.content_id,
                    "vintage_id": tr_use["vintage_id"],
                    "transition_seq": tr_use["seq"],
                    "transition_sha256": tr_use["transition_sha256"],
                    "vintage_valid_from_epoch": tr_use["valid_from_epoch"],
                    "vintage_valid_until_epoch": tr_use["valid_until_epoch"],
                })
            sid_s = f"sig5-{b_id}-{tag}"
            cid_s = f"c5-{b_id}-{tag}"
            st_s = status_override if status_override is not None else ("won" if won else "lost")
            sell_c = sell_cents_override if sell_cents_override is not None else (payout_cents if st_s == "won" else 0)
            prof_c = sell_c - 100
            c_db.execute(
                """
                INSERT INTO sota_signals (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, contract_id, proposal_id, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, 'UP', 'wall', 0, ?, 0.56, 0.61, ?, 'bought', 'buy_confirmed', ?, 'p1', ?, ?)
                """,
                (sid_s, b_id, pair_t, hm_t, sig_iso, json.dumps(pay_sig, sort_keys=True), cid_s, sig_iso, end_iso),
            )
            c_db.execute(
                """
                INSERT INTO sota_contracts (
                    contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                    pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                    buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                    venue_start_epoch, venue_end_epoch, venue_terminal_status,
                    venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                    proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, 'demo', ?, ?, 'UP', 'risefall', 0, 0,
                          100, ?, ?, ?, 1, ?, ?, ?, ?, 'CALL', ?, ?, 'p1', ?, 'rh', ?, ?, ?)
                """,
                (
                    cid_s, sid_s, b_id, cid_t, acct_m, pair_t, hm_t,
                    payout_cents, sell_c, prof_c,
                    t_start, t_end, st_s, f"frx{pair_t}", sig_iso, st_s, end_iso, sig_iso, end_iso, end_iso,
                ),
            )
            return t_end + 120

        # Pre-cut4 (4book) fills on USDJPY 15m (all settled BEFORE t_cut4_m so sealing t_cut4_m is non-backdated!)
        cur_t4 = t_cut3_m + 3600
        for i_pre4 in range(5):
            cur_t4 = _ins_m_trade(conn_m, "USDJPY.sota_ens5_m15_up.v1", f"pre4-{i_pre4}", cur_t4, won=True, payout_cents=177, portfolio_mode="4book")
        # Independent mode-vs-time check BEFORE cutoff: a fill at t_cut4_m - 1000 tagged '5book' MUST be excluded from BOTH 4book (wrong tag) and 5book (v_start < cut4)!
        _ins_m_trade(conn_m, "USDJPY.sota_ens5_m30_up.v1", "pre4-wrongtag", t_cut4_m - 3600, won=True, payout_cents=182, portfolio_mode="5book")
        conn_m.commit()
        conn_m.close()

        # 6a. Unsealed 4-book cutoff MUST HALT_INVESTIGATE on 5-book MVT!
        mvt5_uns = _pnl5.evaluate_portfolio_mvt(
            q_db_m,
            book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo_m,
            canonical_db_path=q_db_m,
            canonical_log_dir=log_m,
            rolling_vintage_root=v_root_m,
            canonical_rolling_vintage_root_path=v_root_m,
            enforce_canonical_db=True,
            eval_now_utc=eval_m_iso,
            log_dir=log_m,
        )
        assert mvt5_uns["verdict"] == "HALT_INVESTIGATE" and "missing_or_invalid_4book_cohort_cutoff" in mvt5_uns["reasons"]

        # Seal 3-book AND 4-book cutoffs cleanly while all settled trades precede t_cut4_m!
        _ex5.seal_3book_cohort_cutoff(queue_db=q_db_m, account_id=acct_m, account_mode="demo", cutoff_utc=cut3_m_iso, reason="c3", receipt_path=rcpt_m, pw_home=f_home_m)
        _ex5.seal_4book_cohort_cutoff(queue_db=q_db_m, account_id=acct_m, account_mode="demo", cutoff_utc=cut4_m_iso, reason="c4", receipt_path=rcpt_m, pw_home=f_home_m)

        # 6a-empty: Empty 5-book stream (0 post-cut4 fills) evaluates cleanly with sprt_positive_ev.status == 'CONTINUE'
        mvt5_empty = _pnl5.evaluate_portfolio_mvt(
            q_db_m, book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
            canonical_db_path=q_db_m, canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
            canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
        )
        assert mvt5_empty["verdict"] == "HOLD_COLLECTING", f"unexpected empty 5-book MVT verdict: {mvt5_empty}"
        assert mvt5_empty["pillar3_portfolio_sequential_wr"]["sprt_positive_ev"]["status"] == "CONTINUE"

        # 6b. HIGH-7: AUDNZD per-book G6 MUST reject 1.79 (< 1.80) AND venue_start < signal_close AND missing/empty _strategy.json!
        conn_m = _sq5.connect(str(q_db_m))
        # Independent mode-vs-time check AT cutoff: v_start == t_cut4_m with portfolio_mode='4book' MUST be excluded from 5book (wrong mode) and excluded from capped 4book (v_end > cut4)!
        _ins_m_trade(conn_m, "USDJPY.sota_stack05_m30_up.v1", "atcut-4tag", t_cut4_m, won=True, payout_cents=182, portfolio_mode="4book")
        # Independent mode-vs-time check AT cutoff: v_start == t_cut4_m + 1 with portfolio_mode='5book' IS admitted to 5book!
        cur_t5 = t_cut4_m + 3600
        for i_5 in range(55):
            for b_id in _ex5.PHASE1_5BOOK_ORDERED_BOOK_IDS:
                won_i = (i_5 % 5 != 0)  # 80% WR (clears SPRT & G6 easily)
                pay_c = 177 if b_id == "USDJPY.sota_ens5_m15_up.v1" else (179 if b_id == bid5 else 182)
                sig_off = 10 if (b_id == bid5 and i_5 == 0) else 0  # signal 10s AFTER venue_start on 1st AUDNZD fill!
                cur_t5 = _ins_m_trade(
                    conn_m,
                    b_id,
                    f"p5-{i_5}",
                    cur_t5,
                    won=won_i,
                    payout_cents=pay_c,
                    portfolio_mode="5book",
                    tr_use=(tr_v1_m if b_id == bid4 else None),
                    sig_close_offset_s=sig_off,
                )
        conn_m.commit()
        conn_m.close()

        # Per-book G6 on AUDNZD with 1.79 payouts and signal_close > venue_start MUST FAIL with payout_below_min_floor!
        g6_an_bad = _pnl5.summarize_settled_queue(
            q_db_m, book_id=bid5, cohort_start_utc=coh_iso, expected_account_id=acct_m,
            expected_stake_usd=1.0, min_settled_for_promotion=50, repo_root=f_repo_m,
            canonical_db_path=q_db_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso,
        )
        assert g6_an_bad["promotion_eligible"] is False
        assert "payout_below_min_floor" in g6_an_bad["by_book"][bid5]["_structural_and_anomaly_codes"]
        assert any("payout_below_min_floor" in str(r) for r in g6_an_bad["reasons"])
        # 5-book MVT also HALTS on those AUDNZD integrity anomalies!
        mvt5_bad_an = _pnl5.evaluate_portfolio_mvt(
            q_db_m, book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
            canonical_db_path=q_db_m, canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
            canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
        )
        assert mvt5_bad_an["verdict"] == "HALT_INVESTIGATE" and "contract_integrity_anomalies" in mvt5_bad_an["reasons"]

        # Upgrade all AUDNZD fills to 181c EXCEPT keep fill 0 having signal_close 10s AFTER venue_start -> MUST STILL FAIL with venue_start_precedes_signal_close!
        conn_u = _sq5.connect(str(q_db_m))
        rows_an = conn_u.execute("SELECT contract_id, status FROM sota_contracts WHERE book_id = ?", (bid5,)).fetchall()
        for cid_r, st_r in rows_an:
            won_r = st_r == "won"
            conn_u.execute(
                "UPDATE sota_contracts SET payout_cents=181, sell_price_cents=?, profit_cents=? WHERE contract_id=?",
                (181 if won_r else 0, 81 if won_r else -100, cid_r),
            )
        conn_u.commit()
        conn_u.close()
        g6_an_ord = _pnl5.summarize_settled_queue(
            q_db_m, book_id=bid5, cohort_start_utc=coh_iso, expected_account_id=acct_m,
            expected_stake_usd=1.0, min_settled_for_promotion=50, repo_root=f_repo_m,
            canonical_db_path=q_db_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso,
        )
        assert g6_an_ord["promotion_eligible"] is False
        assert "venue_start_precedes_signal_close" in g6_an_ord["by_book"][bid5]["_structural_and_anomaly_codes"]

        # Fix fill 0 signal_close_utc, then test mixed valid (54 at 1.81) + 1 under-floor (1.79) -> STILL FAILS!
        conn_u = _sq5.connect(str(q_db_m))
        r0_vs = conn_u.execute("SELECT venue_start_epoch FROM sota_contracts WHERE contract_id = ?", (f"c5-{bid5}-p5-0",)).fetchone()[0]
        r0_iso = datetime.fromtimestamp(int(r0_vs), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p0_json = json.loads(conn_u.execute("SELECT payload_json FROM sota_signals WHERE signal_id = ?", (f"sig5-{bid5}-p5-0",)).fetchone()[0])
        p0_json["signal_close_utc"] = r0_iso
        conn_u.execute("UPDATE sota_signals SET signal_close_utc=?, payload_json=? WHERE signal_id=?", (r0_iso, json.dumps(p0_json, sort_keys=True), f"sig5-{bid5}-p5-0"))
        conn_u.execute("UPDATE sota_contracts SET signal_close_utc=?, payout_cents=179, sell_price_cents=0, profit_cents=-100 WHERE contract_id=?", (r0_iso, f"c5-{bid5}-p5-0"))
        conn_u.commit()
        conn_u.close()
        g6_an_mix = _pnl5.summarize_settled_queue(
            q_db_m, book_id=bid5, cohort_start_utc=coh_iso, expected_account_id=acct_m,
            expected_stake_usd=1.0, min_settled_for_promotion=50, repo_root=f_repo_m,
            canonical_db_path=q_db_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso,
        )
        assert g6_an_mix["promotion_eligible"] is False
        assert "payout_below_min_floor" in g6_an_mix["by_book"][bid5]["_structural_and_anomaly_codes"]

        # Restore fill 0 to 181c and test BOTH missing AND present-empty '{}' AUDNZD _strategy.json fail closed (never fall back to 1.76!)
        conn_u = _sq5.connect(str(q_db_m))
        conn_u.execute("UPDATE sota_contracts SET payout_cents=181 WHERE contract_id=?", (f"c5-{bid5}-p5-0",))
        conn_u.commit()
        conn_u.close()
        strat_an_p = f_repo_m / "books" / bid5 / f"{bid5}_strategy.json"
        strat_bak = strat_an_p.read_text(encoding="utf-8")
        try:
            strat_an_p.unlink()
            reg_missing = _pnl5._load_registered_books(f_repo_m)
            assert bid5 not in reg_missing
            mvt5_nostrat = _pnl5.evaluate_portfolio_mvt(
                q_db_m, book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
                canonical_db_path=q_db_m, canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
                canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
            )
            assert mvt5_nostrat["verdict"] == "HALT_INVESTIGATE"
            # Present empty '{}' _strategy.json MUST fail closed in MVT, prospective G6, AND legacy v2 summarize_settled_queue (even with require_registered_book=False!)
            strat_an_p.write_text("{}\n", encoding="utf-8")
            reg_empty = _pnl5._load_registered_books(f_repo_m)
            assert bid5 not in reg_empty
            mvt5_emptystrat = _pnl5.evaluate_portfolio_mvt(
                q_db_m, book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
                canonical_db_path=q_db_m, canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
                canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
            )
            assert mvt5_emptystrat["verdict"] == "HALT_INVESTIGATE"
            g6_empty_noreg = _pnl5.summarize_settled_queue(
                q_db_m, book_id=bid5, expected_content_id=static_map[bid5].content_id,
                cohort_start_utc=coh_iso, expected_account_id=acct_m, expected_stake_usd=1.0,
                min_settled_for_promotion=50, repo_root=f_repo_m, require_registered_book=False,
                canonical_db_path=q_db_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso,
            )
            assert g6_empty_noreg["promotion_eligible"] is False and "unregistered_book_id" in g6_empty_noreg["reasons"]
            v2_empty_noreg = _pnl5.summarize_settled_queue(
                q_db_m, book_id=bid5, expected_content_id=static_map[bid5].content_id,
                min_settled_for_promotion=50, repo_root=f_repo_m, require_registered_book=False,
            )
            assert v2_empty_noreg["promotion_eligible"] is False and "unregistered_book_id" in v2_empty_noreg["by_book"][bid5]["reasons"]

            # Tampering ONLY min_payout_ratio in _strategy.json (1.80 -> 1.79) breaks manifest artifact SHA-256 -> MUST fail closed!
            man_an_p = f_repo_m / "books" / bid5 / f"{bid5}.manifest.json"
            man_bak = man_an_p.read_text(encoding="utf-8")
            import hashlib as _hl5
            try:
                tampered_strat = json.loads(strat_bak)
                tampered_strat["min_payout_ratio"] = 1.79
                tamp_strat_bytes = (json.dumps(tampered_strat, indent=2, sort_keys=True) + "\n").encode("utf-8")
                strat_an_p.write_bytes(tamp_strat_bytes)
                assert bid5 not in _pnl5._load_registered_books(f_repo_m)
                g6_tamper_reg = _pnl5.summarize_settled_queue(
                    q_db_m, book_id=bid5, cohort_start_utc=coh_iso, expected_account_id=acct_m,
                    expected_stake_usd=1.0, min_settled_for_promotion=50, repo_root=f_repo_m,
                    require_registered_book=True, canonical_db_path=q_db_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso,
                )
                assert g6_tamper_reg["promotion_eligible"] is False and "unregistered_book_id" in g6_tamper_reg["reasons"]
                # Coordinated strategy + manifest artifact sha256/bytes tamper keeping old content_id MUST STILL FAIL (content_id recomputation!)
                man_coord = json.loads(man_bak)
                for a_c in man_coord["artifacts"]:
                    if a_c["file"] == f"{bid5}_strategy.json":
                        a_c["bytes"] = len(tamp_strat_bytes)
                        a_c["sha256"] = _hl5.sha256(tamp_strat_bytes).hexdigest()
                man_an_p.write_text(json.dumps(man_coord, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                assert bid5 not in _pnl5._load_registered_books(f_repo_m)
                # Omitting 'bytes' from valid manifest artifact entry MUST ALSO fail closed!
                strat_an_p.write_text(strat_bak, encoding="utf-8")
                man_nobytes = json.loads(man_bak)
                for a_c in man_nobytes["artifacts"]:
                    if a_c["file"] == f"{bid5}_strategy.json":
                        a_c.pop("bytes", None)
                man_an_p.write_text(json.dumps(man_nobytes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                assert bid5 not in _pnl5._load_registered_books(f_repo_m)
            finally:
                man_an_p.write_text(man_bak, encoding="utf-8")
        finally:
            strat_an_p.write_text(strat_bak, encoding="utf-8")

        # 6c. HIGH-6: Incomplete OR near-0.50 (< 1e-6 gap) POLICY_SPRT_H1_WR_BY_BOOK fails closed UP FRONT (even on nonexistent DB!);
        #     retained trade with quote null p0_t >= policy H1 p1_t returns structured HALT_INVESTIGATE (NOT uncaught ValueError!).
        orig_h1_map = dict(_pnl5.POLICY_SPRT_H1_WR_BY_BOOK)
        try:
            _pnl5.POLICY_SPRT_H1_WR_BY_BOOK.pop(bid5, None)
            _expect_raises(
                ValueError, _pnl5.evaluate_portfolio_mvt,
                root_m / "does_not_exist.sqlite", book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
                canonical_db_path=root_m / "does_not_exist.sqlite", canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
                canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
            )
            # Near-0.50 H1 (0.5000001, gap < 1e-6 vs sprt_broken null 0.50) MUST fail upfront before touching SQLite!
            _pnl5.POLICY_SPRT_H1_WR_BY_BOOK[bid5] = 0.5000001
            _expect_raises(
                ValueError, _pnl5.evaluate_portfolio_mvt,
                root_m / "does_not_exist.sqlite", book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
                canonical_db_path=root_m / "does_not_exist.sqlite", canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
                canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
            )
            # p1_t = 0.55 <= p0_t = 1/1.81 (0.5525) -> structured HALT_INVESTIGATE with invalid_sprt_quote_null_vs_h1!
            _pnl5.POLICY_SPRT_H1_WR_BY_BOOK[bid5] = 0.55
            mvt5_bad_h1 = _pnl5.evaluate_portfolio_mvt(
                q_db_m, book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS, repo_root=f_repo_m,
                canonical_db_path=q_db_m, canonical_log_dir=log_m, rolling_vintage_root=v_root_m,
                canonical_rolling_vintage_root_path=v_root_m, enforce_canonical_db=True, eval_now_utc=eval_m_iso, log_dir=log_m,
            )
            assert mvt5_bad_h1["verdict"] == "HALT_INVESTIGATE"
            assert "invalid_sprt_quote_null_vs_h1" in mvt5_bad_h1["reasons"]
            assert mvt5_bad_h1["pillar1_execution_and_parity"]["passed"] is False
        finally:
            _pnl5.POLICY_SPRT_H1_WR_BY_BOOK.clear()
            _pnl5.POLICY_SPRT_H1_WR_BY_BOOK.update(orig_h1_map)

        # 6d. Prospective de-overlap BEFORE dropping early-'sold' rows!
        # Insert an early-'sold' USDJPY 30m trade at cur_t5 that overlaps a later 'won' AUDNZD 15m trade at cur_t5 + 300:
        # Prospective de-overlap MUST retain the 'sold' slot for blocking so the overlapping 'won' trade is STILL excluded!
        conn_ov = _sq5.connect(str(q_db_m))
        t_ov_start = cur_t5 + 600
        _ins_m_trade(
            conn_ov, "USDJPY.sota_ens5_m30_up.v1", "ov-sold", t_ov_start,
            won=False, payout_cents=182, portfolio_mode="5book", status_override="sold", sell_cents_override=100,
        )
        _ins_m_trade(
            conn_ov, bid5, "ov-blocked-win", t_ov_start + 300,
            won=True, payout_cents=181, portfolio_mode="5book",
        )
        conn_ov.commit()
        conn_ov.close()

        mvt5_ok = _pnl5.evaluate_portfolio_mvt(
            q_db_m,
            book_ids=_pnl5.DEFAULT_PHASE1_5BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo_m,
            canonical_db_path=q_db_m,
            canonical_log_dir=log_m,
            rolling_vintage_root=v_root_m,
            canonical_rolling_vintage_root_path=v_root_m,
            enforce_canonical_db=True,
            eval_now_utc=eval_m_iso,
            log_dir=log_m,
        )
        assert mvt5_ok["verdict"] == "DEMO_5BOOK_FULL_G6_REVIEW_PENDING_OWNER", f"unexpected 5-book MVT verdict: {mvt5_ok}"
        assert mvt5_ok["live_trading_authorized"] is False
        assert mvt5_ok["pillar3_portfolio_sequential_wr"]["rolling_book_live_real_money_eligible"] is False
        assert mvt5_ok["pillar3_portfolio_sequential_wr"]["all_books_demo_g6_eligible"] is True
        sprt_ev_5 = mvt5_ok["pillar3_portfolio_sequential_wr"]["sprt_positive_ev"]
        assert sprt_ev_5.get("heterogeneous_h1_martingale") is True
        assert sprt_ev_5.get("quote_specific_null_p0") is True
        assert sprt_ev_5.get("exact_ville_anytime_bound") is True
        assert mvt5_ok["pillar1_execution_and_parity"]["n_total_accounting_settled"] == 277  # 5*55 + ov-sold + ov-blocked-win (wrong-tag & pre-cut4 excluded!)
        assert mvt5_ok["pillar1_execution_and_parity"]["n_early_sold_excluded_from_bernoulli"] == 1
        assert mvt5_ok["pillar1_execution_and_parity"]["n_cross_book_overlaps_excluded_from_inference"] == 1  # ov-blocked-win blocked by ov-sold!
        assert mvt5_ok["pillar3_portfolio_sequential_wr"]["n_independent"] == 275  # ov-blocked-win MUST NOT enter binary stream!
        assert mvt5_ok["by_book"]["USDJPY.sota_ens5_m15_up.v1"]["n"] == 60  # Per-book G6 preserves 5 pre-cut4 + 55 post-cut4!
        assert mvt5_ok["by_book"][bid5]["g6_promotion_eligible"] is True and mvt5_ok["by_book"][bid5]["n"] == 56
        assert mvt5_ok["four_book_cohort_cutoff_utc"] == cut4_m_iso
        assert mvt5_ok["five_book_cohort_start_utc"] == cut4_m_iso
        bh_ok = mvt5_ok["pillar2_live_payout_parity"]["by_horizon"]
        assert bh_ok["USDJPY_15m"]["passed"] is True and bh_ok["USDJPY_15m"]["min_payout_ratio_floor"] == 1.76
        assert bh_ok["AUDNZD_15m"]["passed"] is True and bh_ok["AUDNZD_15m"]["min_payout_ratio_floor"] == 1.80

        # 6e. Verify 4-book MVT is capped at phase1_4book_cohort_cutoff (sees ONLY the 5 pre-cut4 4book trades; excludes wrong-tag pre-cut4 & all post-cut4!)
        mvt4_cap = _pnl5.evaluate_portfolio_mvt(
            q_db_m,
            book_ids=_pnl5.DEFAULT_PHASE1_4BOOK_PORTFOLIO_BOOKS,
            repo_root=f_repo_m,
            canonical_db_path=q_db_m,
            canonical_log_dir=log_m,
            rolling_vintage_root=v_root_m,
            canonical_rolling_vintage_root_path=v_root_m,
            enforce_canonical_db=True,
            eval_now_utc=eval_m_iso,
            log_dir=log_m,
        )
        assert mvt4_cap["eval_now_utc"] == cut4_m_iso
        assert mvt4_cap["pillar1_execution_and_parity"]["n_total_accounting_settled"] == 5
        assert set(mvt4_cap["pillar2_live_payout_parity"]["by_horizon"].keys()) == {"15m", "30m", "60m"}


def test_audnzd_5book_adversarial_hardening() -> None:
    """Adversarial tests for HIGH-2 (whole-cent smoke/buy/POC repair), HIGH-3/5 (certifier tamper & per-group G4), and MEDIUM-3 (AUDNZD isolation & 5d repair clamp)."""
    import hashlib as _hl_a
    import os as _os_a
    import shutil as _sh_a
    import sqlite3 as _sq_a
    import time as _tm_a
    import pyarrow as _pa_a
    import pyarrow.parquet as _pq_a
    import certify_sota_audnzd_m15 as _cert_a
    import deriv_sota_executor as _ex_a
    import sota_rolling_runtime as _srr_a
    import vps_preflight as _pf_a

    repo_real = Path(__file__).resolve().parents[1]
    bid5 = "AUDNZD.sota_ens30_m15_up.v1"
    bid4 = "USDJPY.sota_roll14d_m60_up.v1"
    an_book = load_sota_book(bid5, repo_root=repo_real, allow_demo_canary=True)

    # 1. HIGH-2: Mock BOTH options_otp (underlying_symbol) and v3_authorize (symbol) smoke transports!
    #    Verify exact request fields, 0 buy/sell frames, 1.79/1.80/1.818 rejected, 1.82 accepted!
    async def _test_smoke_both_transports() -> None:
        for t_kind, sym_field in (("options_otp", "underlying_symbol"), ("v3_authorize", "symbol")):
            for raw_pay, want_ok, want_reason in (
                (1.79, False, "payout_below_exact_rational_floor"),
                (1.80, False, None),  # clears rational 1.80, fails effective_floor/ev_margin
                (1.818, False, "proposal_payout_not_exact_whole_cents"),
                (1.82, True, None),
            ):
                sent_frames: list[dict[str, Any]] = []

                class _AudSmokeWS:
                    def __init__(self, pay_val: float, tk: str) -> None:
                        self.pay_val = pay_val
                        self.tk = tk
                        self.inbox: asyncio.Queue[str] = asyncio.Queue()

                    async def send(self, text: str) -> None:
                        req = json.loads(text)
                        sent_frames.append(req)
                        rid = req["req_id"]
                        if "authorize" in req:
                            await self.inbox.put(json.dumps({"req_id": rid, "authorize": {"loginid": "VRTC123456", "currency": "USD", "is_virtual": 1}}))
                        elif "balance" in req:
                            await self.inbox.put(json.dumps({"req_id": rid, "balance": {"loginid": "VRTC123456", "currency": "USD"}}))
                        elif "time" in req:
                            await self.inbox.put(json.dumps({"req_id": rid, "time": 1795790000}))
                        elif "proposal" in req:
                            await self.inbox.put(json.dumps({
                                "req_id": rid,
                                "proposal": {"id": "p-an-1", "ask_price": 1.0, "payout": self.pay_val, "currency": "USD"},
                            }))

                    async def recv(self) -> str:
                        return await self.inbox.get()

                    async def close(self) -> None:
                        return None

                ws_s = _AudSmokeWS(raw_pay, t_kind)
                ws_url_s = "wss://ws.derivws.com/websockets/v3?app_id=1089" if t_kind == "v3_authorize" else "wss://api.derivws.com/trading/v1/options/ws/demo"
                async with _ex_a.SotaDerivAsyncClient(
                    ws_url_s, allow_buy=False, expected_account_id="VRTC123456", ws_opener=lambda _u, w=ws_s: w
                ) as cli_s:
                    res_s = await _pf_a.run_network_proposal_smoke(
                        "demo", [an_book], 1.0, client_override=cli_s, transport_kind_override=t_kind, pace_s=0.0
                    )
                assert len(res_s) == 1
                prop_reqs = [f for f in sent_frames if "proposal" in f]
                assert len(prop_reqs) == 1
                pr = prop_reqs[0]
                assert pr[sym_field] == "frxAUDNZD" and pr["contract_type"] == "CALL"
                assert pr["duration"] == 15 and pr["duration_unit"] == "m" and pr["currency"] == "USD" and pr["basis"] == "stake"
                assert not any(("buy" in f or "sell" in f) for f in sent_frames)
                assert res_s[0]["smoke_passed"] is want_ok, f"{t_kind} pay={raw_pay}: {res_s[0]}"
                if raw_pay == 1.818:
                    assert res_s[0]["payout_whole_cents_ok"] is False
                    assert res_s[0]["gate_reason"] == "proposal_payout_not_exact_whole_cents"
                elif raw_pay == 1.82:
                    assert res_s[0]["payout_whole_cents_ok"] is True and res_s[0]["gate_passed_at_floor"] is True
                elif want_reason is not None:
                    assert res_s[0]["gate_reason"] == want_reason

    asyncio.run(_test_smoke_both_transports())

    # 2. HIGH-2: Executor v3 pre-buy gate rejects fractional 1.818 (0 buy frames sent), accepts 1.82,
    #    and terminal POC reconciliation repairs missing payout_cents from whole-cent 1.82 (but refuses fractional 1.818)!
    async def _test_exec_whole_cent_and_poc_repair() -> None:
        with tempfile.TemporaryDirectory() as td_e:
            p_e = Path(td_e)
            q_e = p_e / "q.sqlite"
            acct_e = "VRTC554433"
            conn_e = _create_bound_v3_test_db(q_e, acct_e)
            now_e = datetime(2026, 11, 30, 14, 0, 0, tzinfo=timezone.utc)
            sig_close_e = now_e.strftime("%Y-%m-%dT%H:%M:%SZ")
            pay_base = {
                "book_id": bid5,
                "book_content_id": an_book.content_id,
                "pair": "AUDNZD",
                "horizon_minutes": 15,
                "side": "UP",
                "contract_family": "risefall",
                "lane": "wall",
                "offset_id": 0,
                "signal_close_utc": sig_close_e,
                "effective_floor": an_book.effective_floor("UP"),
                "calibrated_win_prob": 0.62,
                "min_payout_ratio": 1.80,
                "portfolio_mode": "5book",
            }

            class _BuyTestClient:
                def __init__(
                    self,
                    proposal_payout: float,
                    poc_payout: float | str = 1.82,
                    *,
                    buy_payout: Any = "SAME",
                    omit_buy_payout: bool = False,
                    contract_id_val: int = 770011,
                ) -> None:
                    self.proposal_payout = proposal_payout
                    self.poc_payout = poc_payout
                    self.buy_payout = buy_payout
                    self.omit_buy_payout = omit_buy_payout
                    self.contract_id_val = contract_id_val
                    self.buys_sent = 0

                async def request(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
                    if "proposal" in payload:
                        return {"proposal": {"id": f"prop-{self.contract_id_val}", "ask_price": 1.0, "payout": self.proposal_payout, "currency": "USD"}}
                    if "buy" in payload:
                        self.buys_sent += 1
                        buy_obj: dict[str, Any] = {
                            "contract_id": self.contract_id_val,
                            "buy_price": 1.0,
                            "start_time": int(now_e.timestamp()),
                            "expiry_time": int(now_e.timestamp()) + 900,
                        }
                        if not self.omit_buy_payout:
                            buy_obj["payout"] = self.proposal_payout if self.buy_payout == "SAME" else self.buy_payout
                        return {"buy": buy_obj}
                    if "proposal_open_contract" in payload:
                        return {
                            "proposal_open_contract": {
                                "contract_id": payload["contract_id"],
                                "is_sold": 1,
                                "status": "won",
                                "buy_price": 1.0,
                                "payout": self.poc_payout,
                                "sell_price": 1.82,
                                "profit": 0.82,
                                "date_start": int(now_e.timestamp()),
                                "date_expiry": int(now_e.timestamp()) + 900,
                                "underlying": "frxAUDNZD",
                                "contract_type": "CALL",
                            }
                        }
                    if "balance" in payload:
                        return {"balance": {"loginid": acct_e, "currency": "USD"}}
                    if "time" in payload:
                        return {"time": int(now_e.timestamp())}
                    return {}

            env_e = _ex_a.DerivEnv(app_id="1089", pat="test-pat", account_id=acct_e)
            # (a) Fractional 1.818 proposal MUST be rejected pre-buy (0 buys sent, latch clear!)
            cli_frac = _BuyTestClient(1.818)
            ex_frac = _ex_a.SotaTradeExecutor(
                account_mode="demo", stake_usd=1.0, db_path=q_e, log_dir=p_e / "logs1",
                risk_cfg=_ex_a.RiskBreakerConfig(max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4),
                env=env_e, portfolio_cohort_mode="5book",
            )
            ex_frac.client = cli_frac
            p_frac = dict(pay_base, signal_close_utc="2026-11-30T14:00:00Z")
            _, sid_frac = _ex_a.enqueue_sota_signal(conn_e, p_frac)
            r_frac = await ex_frac.process_one_signal(conn_e, sid_frac, p_frac, now_utc=now_e)
            assert r_frac["reason"] == "proposal_payout_not_exact_whole_cents" and cli_frac.buys_sent == 0
            assert _ex_a.is_safety_latch_set(conn_e) is None

            # (b) Whole-cent 1.82 proposal with omitted buy payout -> payout_cents IS NULL (no latch yet);
            #     fractional terminal POC (1.818) leaves payout_cents NULL AND trips phase1_safety_latch (venue_terminal_payout_unparseable);
            #     clearing latch + whole-cent terminal POC (1.82) repairs payout_cents=182 cleanly!
            cli_ok = _BuyTestClient(1.82, poc_payout=1.818, omit_buy_payout=True, contract_id_val=770011)
            ex_ok = _ex_a.SotaTradeExecutor(
                account_mode="demo", stake_usd=1.0, db_path=q_e, log_dir=p_e / "logs2",
                risk_cfg=_ex_a.RiskBreakerConfig(max_open_contracts=5, max_usd_factor_open=4, max_jpy_factor_open=4),
                env=env_e, portfolio_cohort_mode="5book",
            )
            ex_ok.client = cli_ok
            p_ok = dict(pay_base, signal_close_utc="2026-11-30T14:01:00Z")
            _, sid_ok = _ex_a.enqueue_sota_signal(conn_e, p_ok)
            r_ok = await ex_ok.process_one_signal(conn_e, sid_ok, p_ok, now_utc=now_e + timedelta(minutes=1))
            assert r_ok["status"] == "bought" and cli_ok.buys_sent == 1
            assert conn_e.execute("SELECT payout_cents FROM sota_contracts WHERE contract_id='770011'").fetchone()[0] is None
            assert _ex_a.is_safety_latch_set(conn_e) is None

            await ex_ok.reconcile_open_contracts(conn_e, now_utc=now_e + timedelta(minutes=20))
            assert conn_e.execute("SELECT payout_cents FROM sota_contracts WHERE contract_id='770011'").fetchone()[0] is None
            latch_poc_frac = _ex_a.is_safety_latch_set(conn_e)
            assert latch_poc_frac is not None and "venue_terminal_payout_unparseable" in str(latch_poc_frac.get("reason", ""))

            conn_e.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")
            conn_e.execute("UPDATE sota_contracts SET payout_cents=NULL, status='open', closed_utc=NULL WHERE contract_id='770011'")
            conn_e.commit()
            cli_ok.poc_payout = 1.82
            await ex_ok.reconcile_open_contracts(conn_e, now_utc=now_e + timedelta(minutes=21))
            row_rep = conn_e.execute("SELECT status, payout_cents, sell_price_cents, profit_cents FROM sota_contracts WHERE contract_id='770011'").fetchone()
            assert tuple(row_rep) == ("won", 182, 182, 82)
            assert _ex_a.is_safety_latch_set(conn_e) is None

            # (c) Conflicting whole-cent terminal POC payout (existing 180 vs authoritative POC 182) overwrites payout_cents=182 AND trips latch!
            conn_e.execute("UPDATE sota_contracts SET payout_cents=180, status='open', closed_utc=NULL WHERE contract_id='770011'")
            conn_e.commit()
            cli_ok.poc_payout = 1.82
            await ex_ok.reconcile_open_contracts(conn_e, now_utc=now_e + timedelta(minutes=22))
            assert conn_e.execute("SELECT payout_cents FROM sota_contracts WHERE contract_id='770011'").fetchone()[0] == 182
            latch_poc_diff = _ex_a.is_safety_latch_set(conn_e)
            assert latch_poc_diff is not None and "venue_terminal_payout_differs" in str(latch_poc_diff.get("reason", ""))
            conn_e.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")
            conn_e.commit()

            # (d) Fractional buy payout (1.818) on valid $1.82 proposal -> stores payout_cents=NULL AND trips venue_buy_payout_unparseable!
            cli_bf = _BuyTestClient(1.82, poc_payout=1.82, buy_payout=1.818, contract_id_val=770012)
            ex_ok.client = cli_bf
            p_bf = dict(pay_base, signal_close_utc="2026-11-30T14:25:00Z")
            _, sid_bf = _ex_a.enqueue_sota_signal(conn_e, p_bf)
            r_bf = await ex_ok.process_one_signal(conn_e, sid_bf, p_bf, now_utc=now_e + timedelta(minutes=25))
            assert r_bf["status"] == "bought"
            assert conn_e.execute("SELECT payout_cents FROM sota_contracts WHERE contract_id='770012'").fetchone()[0] is None
            latch_bf = _ex_a.is_safety_latch_set(conn_e)
            assert latch_bf is not None and "venue_buy_payout_unparseable" in str(latch_bf.get("reason", ""))
            conn_e.execute("DELETE FROM sota_risk_state WHERE key='phase1_safety_latch'")
            conn_e.commit()
            await ex_ok.reconcile_open_contracts(conn_e, now_utc=now_e + timedelta(minutes=42))
            assert tuple(conn_e.execute("SELECT status, payout_cents FROM sota_contracts WHERE contract_id='770012'").fetchone()) == ("won", 182)
            assert _ex_a.is_safety_latch_set(conn_e) is None

            # (e) Conflicting whole-cent buy payout (1.80 vs $1.82 proposal) -> stores 180 AND trips venue_buy_payout_differs!
            cli_bd = _BuyTestClient(1.82, poc_payout=1.80, buy_payout=1.80, contract_id_val=770013)
            ex_ok.client = cli_bd
            p_bd = dict(pay_base, signal_close_utc="2026-11-30T14:45:00Z")
            _, sid_bd = _ex_a.enqueue_sota_signal(conn_e, p_bd)
            r_bd = await ex_ok.process_one_signal(conn_e, sid_bd, p_bd, now_utc=now_e + timedelta(minutes=45))
            assert r_bd["status"] == "bought"
            assert conn_e.execute("SELECT payout_cents FROM sota_contracts WHERE contract_id='770013'").fetchone()[0] == 180
            latch_bd = _ex_a.is_safety_latch_set(conn_e)
            assert latch_bd is not None and "venue_buy_payout_differs" in str(latch_bd.get("reason", ""))
            conn_e.close()

    asyncio.run(_test_exec_whole_cent_and_poc_repair())

    # 3. HIGH-3 & HIGH-5: Certifier tamper resistance & per-group donor purge isolation!
    # (a) HIGH-5: Two non-adjacent held-out groups 80 days apart MUST NEVER merge their donor intervals,
    #     and a circular wrap inside a single group MUST split at the exact negative step!
    day_s = 86400
    d_t = np.array([200 * day_s, 201 * day_s, 1 * day_s, 2 * day_s, 80 * day_s, 81 * day_s, 82 * day_s], dtype=np.int64)
    d_ext = d_t + 900
    groups_t = [np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64)]
    runs = _cert_a._donor_runs_by_group(np.arange(7, dtype=np.int64), groups_t, d_t, d_ext)
    assert runs == [
        (200 * day_s, 201 * day_s + 900),
        (1 * day_s, 2 * day_s + 900),
        (80 * day_s, 82 * day_s + 900),
    ], f"unexpected donor runs: {runs}"
    # Verify a training row at day 40 (between day 2 and day 80!) is NOT purged!
    assert not any((lo - 7200) <= 40 * day_s <= (hi + 7200) for lo, hi in runs)

    # (b) HIGH-3 & HIGH-4: _verify_and_recompute_dossier_gates rejects tampered summaries, empty paths, 900s touching cooldown,
    #     bad strict_certificate, NaN, and wrong SHA-256!
    prereg_a, prereg_sha_a = _cert_a._build_preregistration()
    fake_paths = [
        {
            "test_groups": [i % 6, (i + 1) % 6],
            "n": 200,
            "wr": 0.60,
            "path_years": 0.25,
            "path_moved_up_rate": 0.51,
            "g2_excess_hour_vol": 0.08,
            "delay_wr": {"4": 0.59, "29": 0.58},
            "trade_ts": [1700000000 + j * 960 for j in range(200)],
            "trade_wins": [1 if j < 120 else 0 for j in range(200)],
        }
        for i in range(15)
    ]
    canon_paths_a = [
        {"test_groups": p["test_groups"], "moved_up_rate": 0.51, "bycov": {"0.04": {"UP": [200, 0.60]}}}
        for p in fake_paths
    ]
    base_doss: dict[str, Any] = {
        "schema": _cert_a.SCHEMA,
        "book_id": _cert_a.BOOK_ID,
        "verdict": "PASS",
        "all_5_gates_passed": True,
        "operating_cov": "0.04",
        "covs": ["0.04"],
        "paths": canon_paths_a,
        "validity": {
            "VALID": True,
            "in_session_up_rate_in_band": True,
            "paths_up_rate_in_tripwire": True,
            "moved_up_rate": 0.51,
            "tie_rate": 0.015,
        },
        "verdict_goal": {"UP": {"CERTIFIED": True}},
        "moved_up_rate": 0.51,
        "tie_rate": 0.015,
        "preregistration": prereg_a,
        "preregistration_sha256": prereg_sha_a,
        "frozen_2025_to_2026_oos": {"n": 150, "wr": 0.60, "ev": 0.08},
        "G1_cpcv": {
            "passed": True,
            "p10_wr": 0.60,
            "mean_wr": 0.60,
            "forward_folds": [{"n": 150, "wr": 0.60}, {"n": 150, "wr": 0.58}],
            "forward_mean_ev": round(0.59 * 1.80 - 1.0, 6),
            "paths": fake_paths,
        },
        "seed_stability_disjoint_30_59": {
            "passed": True,
            "paths": [{"n": 200, "wr": 0.60, "d4_wr": 0.59} for _ in range(15)],
        },
        "G3_entry_delay": {
            "freshness_union": {"fresh_quote_le2s": {"n": 100, "wr": 0.58}, "fresh_midchg_le2s": {"n": 100, "wr": 0.58}},
        },
        "G4_sign_null": {
            "passed": True,
            "shifts": [
                {"week_shift": s, "paths_counted": 15, "paths_clear_0541": 0, "p10_wr": 0.49, "n_fit_min": 60500, "n_fit_max": 61000}
                for s in _cert_a.NULL_WEEK_SHIFTS
            ],
        },
    }
    # Valid synthetic dossier passes full recomputation!
    recomp_ok = _cert_a._verify_and_recompute_dossier_gates(base_doss, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    assert recomp_ok["strict_cert_status"] == "certified" and abs(recomp_ok["p10_wr"] - 0.60) < 1e-9
    # Tamper 1: empty G1 paths with forged p10_wr=0.99 MUST fail!
    t1 = json.loads(json.dumps(base_doss))
    t1["G1_cpcv"]["paths"] = []
    t1["G1_cpcv"]["p10_wr"] = 0.99
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t1, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 2: G5-only failure! Raw WR=0.55 (110/200) clears G1 (>=0.541), strict_certificate, G2, G3, G4, but FAILS G5 at R=1.80!
    t2 = json.loads(json.dumps(base_doss))
    for p_rec, cp_rec in zip(t2["G1_cpcv"]["paths"], t2["paths"]):
        p_rec["trade_wins"] = [1 if j < 110 else 0 for j in range(200)]
        p_rec["wr"] = 0.55
        cp_rec["bycov"]["0.04"]["UP"] = [200, 0.55]
    t2["G1_cpcv"]["p10_wr"] = 0.55
    t2["G1_cpcv"]["mean_wr"] = 0.55
    try:
        _cert_a._verify_and_recompute_dossier_gates(t2, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
        raise AssertionError("expected G5 failure at WR=0.55 / R=1.80")
    except SotaBookError as g5_exc:
        assert "G5 payout predicate failed" in str(g5_exc), f"unexpected error: {g5_exc}"
    # Tamper 3: unreadable strict_certificate (missing canonical paths) MUST fail!
    t3 = json.loads(json.dumps(base_doss))
    t3["paths"] = []
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t3, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 4: non-finite float NaN AND string "NaN" MUST BOTH fail!
    t4 = json.loads(json.dumps(base_doss))
    t4["G1_cpcv"]["p10_wr"] = float("nan")
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t4, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    t4s = json.loads(json.dumps(base_doss))
    t4s["G1_cpcv"]["forward_mean_ev"] = "NaN"
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t4s, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 5: touching 900s cooldown gap (< 960s) in trade_ts MUST fail!
    t5 = json.loads(json.dumps(base_doss))
    t5["G1_cpcv"]["paths"][0]["trade_ts"][1] = t5["G1_cpcv"]["paths"][0]["trade_ts"][0] + 900
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t5, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 6: duplicate G4 week_shift + negative p10_wr MUST fail!
    t6_g4 = json.loads(json.dumps(base_doss))
    t6_g4["G4_sign_null"]["shifts"] = [
        {"week_shift": 3, "paths_counted": 15, "paths_clear_0541": 0, "p10_wr": -1.0, "n_fit_min": 60500, "n_fit_max": 61000}
        for _ in _cert_a.NULL_WEEK_SHIFTS
    ]
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t6_g4, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 7: forged G3 freshness support (n=0, wr=3.0) MUST fail!
    t7_g3 = json.loads(json.dumps(base_doss))
    t7_g3["G3_entry_delay"]["freshness_union"]["fresh_quote_le2s"] = {"n": 0, "wr": 3.0}
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t7_g3, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 8: top-level canonical paths disagrees with raw G1_cpcv.paths MUST fail!
    t8_cp = json.loads(json.dumps(base_doss))
    t8_cp["paths"][0]["bycov"]["0.04"]["UP"] = [200, 0.65]
    _expect_raises(SotaBookError, _cert_a._verify_and_recompute_dossier_gates, t8_cp, preregistration=prereg_a, expected_prereg_sha=prereg_sha_a)
    # Tamper 9: wrong OR missing expected_dossier_sha256 in freeze_from_verified_dossier MUST fail before touching ticks!
    with tempfile.TemporaryDirectory() as td_c:
        dp = Path(td_c) / "doss.json"
        dp.write_text(json.dumps(base_doss), encoding="utf-8")
        for bad_sha in ("0" * 64, ""):
            _expect_raises(
                SotaBookError, _cert_a.freeze_from_verified_dossier,
                dp, audnzd_ticks_path=Path(td_c) / "nonexistent.parquet", expected_dossier_sha256=bad_sha,
            )

    # 4. MEDIUM-3: Real async run_integrated_vps_loop in 5-book mode testing:
    #    (a) 30-day stale persisted AUDNZD_ticks.parquet clamps history repair forward_floor strictly to 5-day max_scan_floor!
    #    (b) AUDNZD-only MarketIsClosed isolates AUDNZD (logs optional_pair_market_closed & optional_pair_scoring_skipped)
    #        while keeping all 7 MAJORS (4 USDJPY books) live with ZERO market_closed_standby_entered!
    with tempfile.TemporaryDirectory() as td_m3:
        root3 = Path(td_m3)
        f_home3 = root3 / "home"
        f_home3.mkdir()
        f_repo3 = root3 / "repo"
        _sh_a.copytree(repo_real / "books", f_repo3 / "books")
        (f_repo3 / "deriv_data" / "runtime").mkdir(parents=True)
        v_root3 = f_repo3 / "deriv_data" / "runtime" / "rolling_vintages"
        log3 = f_repo3 / "logs" / "sota_runtime"
        log3.mkdir(parents=True)
        tick3 = f_repo3 / "deriv_data" / "sota_ticks_1s"
        tick3.mkdir(parents=True)
        acct3 = "DMO33445566"
        rcpt3 = f_home3 / "rcpt.json"
        rcpt3.write_text(json.dumps({
            "schema": "sota-credential-isolation-receipt/v1",
            "account_id": acct3, "account_mode": "demo", "legacy_credentials_revoked": True,
            "attested_by": "test", "attested_utc": "2026-11-20T00:00:00Z",
        }), encoding="utf-8")

        # Stage rolling vintage + 3book/4book cutoffs + AUDNZD anchor + 5book activation (using Fri 2026-11-27 NY timestamps!)
        t_now3 = int(datetime(2026, 11, 27, 15, 0, 5, tzinfo=timezone.utc).timestamp())
        t_c3 = int(datetime(2026, 11, 27, 13, 0, 0, tzinfo=timezone.utc).timestamp())
        t_c4 = int(datetime(2026, 11, 27, 14, 0, 0, tzinfo=timezone.utc).timestamp())
        pol3 = _srr_a.load_rolling_policy(bid4, repo_root=f_repo3, allow_demo_canary=True)
        tr3 = _stage_test_rolling_vintage(v_root3 / bid4, pol3, sched_ep=t_c3, pub_ep=t_c3 + 30, seed=7, trusted_root=f_repo3)
        q_db3 = f_repo3 / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        c3 = _create_bound_v3_test_db(q_db3, acct3)
        _srr_a.verify_and_update_rolling_watermark(c3, book_id=bid4, policy_content_id=pol3.content_id, transitions=[tr3], now_epoch=t_c3 + 60, persist=True)
        c3.commit()
        c3.close()
        orig_unow3 = _ex_a.utc_now
        orig_tm_seed = _tm_a.time
        try:
            _ex_a.utc_now = lambda: datetime.fromtimestamp(t_now3 - 60, tz=timezone.utc)  # type: ignore[assignment]
            _tm_a.time = lambda: float(t_now3 - 60)  # type: ignore[assignment]
            _ex_a.seal_3book_cohort_cutoff(queue_db=q_db3, account_id=acct3, account_mode="demo", cutoff_utc="2026-11-27T13:00:00Z", reason="c3", receipt_path=rcpt3, pw_home=f_home3)
            _ex_a.seal_4book_cohort_cutoff(queue_db=q_db3, account_id=acct3, account_mode="demo", cutoff_utc="2026-11-27T14:00:00Z", reason="c4", receipt_path=rcpt3, pw_home=f_home3)
            _ex_a.register_cohort_anchor(queue_db=q_db3, account_id=acct3, account_mode="demo", book_id=bid5, cohort_start_utc="2026-11-27T14:05:00Z", venue_time_epoch=t_c4, receipt_path=rcpt3, repo_root=f_repo3, pw_home=f_home3)
            sm3_path = root3 / "sm3.json"
            sm3_props = [
                {
                    "book_id": b_i,
                    "pair": "AUDNZD" if b_i == bid5 else "USDJPY",
                    "horizon_minutes": 15 if "m15" in b_i else (30 if "m30" in b_i else 60),
                    "side": "UP",
                    "ask": 1.0,
                    "payout": 1.82,
                    "payout_whole_cents_ok": True,
                    "gate_passed_at_floor": True,
                    "smoke_passed": True,
                }
                for b_i in _ex_a.PHASE1_5BOOK_ORDERED_BOOK_IDS
            ]
            sm3_path.write_text(json.dumps({
                "schema": "deriv-sota-vps-preflight/v1", "captured_utc": "2026-11-27T14:30:00Z",
                "account_mode": "demo", "reconciliation_only": False, "passed": True,
                "checks": [
                    {"check": "phase1_runtime_config", "passed": True, "account_id_sha256": _ex_a.redact_account_id(acct3), "book_ids": list(_ex_a.PHASE1_5BOOK_ORDERED_BOOK_IDS)},
                    {"check": "network_proposal_smoke", "passed": True, "proposals": sm3_props},
                ],
            }), encoding="utf-8")
            _ex_a.record_5book_activation(queue_db=q_db3, account_id=acct3, account_mode="demo", smoke_receipt_path=sm3_path, receipt_path=rcpt3, repo_root=f_repo3, pw_home=f_home3, now_epoch=t_now3 - 30)
        finally:
            _ex_a.utc_now = orig_unow3  # type: ignore[assignment]
            _tm_a.time = orig_tm_seed  # type: ignore[assignment]

        # Seed fresh ticks for all 7 MAJORS (up to t_now3 - 30) and a 30-DAY STALE shard for AUDNZD!
        fresh_ep = np.arange(t_now3 - 1700 * 60, t_now3 - 30, 60, dtype=np.int64)
        for idx_m, p_m in enumerate(_ex_a.MAJORS):
            _pq_a.write_table(_pa_a.table({"epoch": fresh_ep, "price": np.full(len(fresh_ep), 1.1 + 0.01 * idx_m, dtype=np.float64)}), tick3 / f"{p_m}_ticks.parquet")
        stale_ep = np.arange(t_now3 - 30 * 86400, t_now3 - 30 * 86400 + 600, 60, dtype=np.int64)
        _pq_a.write_table(_pa_a.table({"epoch": stale_ep, "price": np.full(len(stale_ep), 1.09, dtype=np.float64)}), tick3 / "AUDNZD_ticks.parquet")

        hist_starts: list[tuple[str, int]] = []
        pub_opens = [0]
        sub_counts: dict[str, int] = {}

        class _M3PubWS:
            def __init__(
                self,
                close_audnzd: bool,
                midstream_close_audnzd: bool = False,
                flood_eurusd_on_reopen: bool = False,
                clock_ref: list[float] | None = None,
            ) -> None:
                self.close_audnzd = close_audnzd
                self.midstream_close_audnzd = midstream_close_audnzd
                self.flood_eurusd_on_reopen = flood_eurusd_on_reopen
                self.clock_ref = clock_ref
                self.eurusd_ticks_pushed = 0
                self.inbox: asyncio.Queue[str] = asyncio.Queue()
                self.sub_syms: set[str] = set()
                self.midstream_sent = False
                self.open_wall_ep: int = int(clock_ref[0]) if clock_ref is not None else t_now3
                self.last_live_ep: dict[str, int] = {}

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    sym = req["ticks"]
                    sub_counts[sym] = sub_counts.get(sym, 0) + 1
                    if self.close_audnzd and sym == "frxAUDNZD":
                        await self.inbox.put(json.dumps({
                            "req_id": rid,
                            "error": {"code": "MarketIsClosed", "message": "This market is presently closed."},
                        }))
                        return
                    self.sub_syms.add(sym)
                    sub_id = f"sub-{sym}-{sub_counts[sym]}"
                    tick_ep_m3 = int(self.clock_ref[0]) if (self.clock_ref is not None and sym == "frxAUDNZD" and sub_counts[sym] >= 2) else self.open_wall_ep
                    self.last_live_ep[sym] = tick_ep_m3
                    await self.inbox.put(json.dumps({
                        "req_id": rid, "subscription": {"id": sub_id},
                        "tick": {"epoch": tick_ep_m3, "quote": 150.0 if sym == "frxUSDJPY" else 1.10, "symbol": sym},
                    }))
                elif "forget" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "forget": 1}))
                elif "ticks_history" in req:
                    sym = req["ticks_history"]
                    st_q = int(req["start"])
                    en_q = int(req["end"])
                    hist_starts.append((sym, st_q))
                    last_ep_sym = self.last_live_ep.get(sym)
                    hist_en_q = min(en_q, last_ep_sym) if last_ep_sym is not None else en_q
                    if sym == "frxAUDNZD":
                        ts_ret = list(range(max(st_q, hist_en_q - 999), hist_en_q + 1, 60)) if hist_en_q >= st_q else []
                        # During background AUDNZD reopen (2nd sub), flood 900 EURUSD live ticks per page (>4096 across 6 pages!)
                        # to prove background repair NEVER blocks draining MAJORS or overflows EURUSD's 4096-tick queue!
                        if self.flood_eurusd_on_reopen and sub_counts.get("frxAUDNZD", 0) >= 2:
                            eur_sub_id = "sub-frxEURUSD-1"
                            for fi in range(900):
                                self.eurusd_ticks_pushed += 1
                                await self.inbox.put(json.dumps({
                                    "subscription": {"id": eur_sub_id},
                                    "tick": {"epoch": t_now3 + (self.eurusd_ticks_pushed % 50), "quote": 1.10 + 1e-5 * (fi % 10), "symbol": "frxEURUSD"},
                                }))
                    else:
                        ts_ret = [hist_en_q] if hist_en_q >= st_q else []
                    await self.inbox.put(json.dumps({
                        "req_id": rid, "history": {"times": ts_ret, "prices": [1.10] * len(ts_ret)},
                    }))

            async def recv(self) -> str:
                return await self.inbox.get()

            async def close(self) -> None:
                return None

        class _M3AuthWS:
            def __init__(self) -> None:
                self.inbox: asyncio.Queue[str] = asyncio.Queue()

            async def send(self, text: str) -> None:
                req = json.loads(text)
                rid = req["req_id"]
                if "balance" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "balance": {"loginid": acct3, "currency": "USD"}}))
                elif "time" in req:
                    await self.inbox.put(json.dumps({"req_id": rid, "time": t_now3}))
                elif "proposal_open_contract" in req:
                    await self.inbox.put(json.dumps({
                        "req_id": rid,
                        "proposal_open_contract": {
                            "contract_id": req["contract_id"],
                            "is_sold": 1,
                            "status": "won",
                            "buy_price": 1.0,
                            "payout": 1.82,
                            "sell_price": 1.82,
                            "profit": 0.82,
                            "date_start": t_now3 - 10,
                            "date_expiry": t_now3 + 890,
                            "underlying": "frxAUDNZD",
                            "contract_type": "CALL",
                        },
                    }))
                else:
                    await self.inbox.put(json.dumps({"req_id": rid, "ping": "pong"}))

            async def recv(self) -> str:
                return await self.inbox.get()

            async def close(self) -> None:
                return None

        def _reseed_majors_m3() -> None:
            for idx_m2, p_m2 in enumerate(_ex_a.MAJORS):
                _pq_a.write_table(
                    _pa_a.table({"epoch": fresh_ep, "price": np.full(len(fresh_ep), 1.1 + 0.01 * idx_m2, dtype=np.float64)}),
                    tick3 / f"{p_m2}_ticks.parquet",
                )

        def _run_m3_case(
            close_audnzd: bool,
            *,
            midstream_close_audnzd: bool = False,
            flood_eurusd_on_reopen: bool = False,
            hist_spacing_s: float = 0.0,
            dur_s: float = 0.4,
        ) -> tuple[list[dict[str, Any]], int]:
            _reseed_majors_m3()
            hist_starts.clear()
            pub_opens[0] = 0
            sub_counts.clear()
            active_pub_ws: list[_M3PubWS] = []
            log_sub3 = log3 / "sota_executor_demo"
            if log_sub3.exists():
                _sh_a.rmtree(log_sub3)
            orig_cls3 = _ex_a.SotaDerivAsyncClient

            clock3 = [float(t_now3)]

            class _InjM3(orig_cls3):
                def __init__(self, url: str = _ex_a.PUBLIC_WS_URL, **kw: Any) -> None:
                    assert kw.get("app_ping_interval_s") == _ex_a.APP_PING_INTERVAL_S, (
                        f"expected app_ping_interval_s={_ex_a.APP_PING_INTERVAL_S}, got {kw.get('app_ping_interval_s')!r}"
                    )
                    is_pub = (url == _ex_a.PUBLIC_WS_URL)
                    if is_pub:
                        def _open_pub(_u: str) -> _M3PubWS:
                            pub_opens[0] += 1
                            ws_p = _M3PubWS(
                                close_audnzd,
                                midstream_close_audnzd=midstream_close_audnzd,
                                flood_eurusd_on_reopen=flood_eurusd_on_reopen,
                                clock_ref=clock3,
                            )
                            active_pub_ws.append(ws_p)
                            return ws_p
                        kw["ws_opener"] = _open_pub
                    else:
                        kw["ws_opener"] = lambda _u: _M3AuthWS()
                    super().__init__(url=url, **kw)

            args3 = _ex_a.build_parser().parse_args([
                "--run", "--phase1-policy", "--require-explicit-book-ids", "--enforce-5book-cutover",
                "--account-mode", "demo", "--book-ids", ",".join(_ex_a.PHASE1_5BOOK_ORDERED_BOOK_IDS),
                "--rolling-vintage-dir", str(v_root3),
                "--max-open-contracts", "5", "--max-usd-factor-open", "4", "--max-jpy-factor-open", "4",
                "--tick-feed-mode", "integrated", "--public-tick-slots", "1", "--tick-store-dir", str(tick3),
                "--stake", "1.0", "--queue-db", str(q_db3), "--log-dir", str(log3),
                "--credential-isolation-receipt", str(rcpt3), "--duration-seconds", str(dur_s),
            ])

            def _tick_clock3() -> float:
                clock3[0] += 15.0
                if (
                    midstream_close_audnzd
                    and active_pub_ws
                    and not active_pub_ws[0].midstream_sent
                    and len(active_pub_ws[0].sub_syms) == 8
                ):
                    active_pub_ws[0].midstream_sent = True
                    ws_tgt = active_pub_ws[0]
                    def _inject_midstream() -> None:
                        if flood_eurusd_on_reopen:
                            clock3[0] += 6000.0  # Simulate 100m outage so reopen fetches >=6 paced pages!
                        ws_tgt.inbox.put_nowait(json.dumps({
                            "subscription": {"id": "sub-frxAUDNZD-1"},
                            "error": {"code": "MarketIsClosed", "message": "This market is presently closed."},
                        }))

                    asyncio.get_running_loop().call_later(0.75 if hist_spacing_s > 0 else 0.15, _inject_midstream)
                return clock3[0]

            orig_t3 = _tm_a.time
            orig_a3 = {
                "SotaDerivAsyncClient": _ex_a.SotaDerivAsyncClient,
                "request_authenticated_ws_url": _ex_a.request_authenticated_ws_url,
                "assert_non_us_deriv_host": _ex_a.assert_non_us_deriv_host,
                "canonical_pw_home": _ex_a.canonical_pw_home,
                "canonical_sota_queue_path": _ex_a.canonical_sota_queue_path,
                "canonical_rolling_vintage_root": _ex_a.canonical_rolling_vintage_root,
                "LEXICAL_REPO_ROOT": _ex_a.LEXICAL_REPO_ROOT,
                "HISTORY_REQUEST_SPACING_S": _ex_a.HISTORY_REQUEST_SPACING_S,
                "LOOP_SLEEP_S": _ex_a.LOOP_SLEEP_S,
                "MARKET_CLOSED_FALLBACK_PROBE_S": _ex_a.MARKET_CLOSED_FALLBACK_PROBE_S,
            }
            orig_e3 = {k: _os_a.environ.get(k) for k in ("DERIV_ACCOUNT_ID", "DERIV_APP_ID", "DERIV_PAT")}
            try:
                _os_a.environ["DERIV_ACCOUNT_ID"] = acct3
                _os_a.environ["DERIV_APP_ID"] = "1089"
                _os_a.environ["DERIV_PAT"] = "dummy-pat"
                _tm_a.time = _tick_clock3  # type: ignore[assignment]
                _ex_a.SotaDerivAsyncClient = _InjM3  # type: ignore[misc]
                _ex_a.request_authenticated_ws_url = lambda _e, _m, timeout=10.0: ("wss://api.derivws.com/trading/v1/options/ws/demo?otp=t", "options_otp")  # type: ignore[assignment]
                _ex_a.assert_non_us_deriv_host = lambda *a, **kw: None  # type: ignore[assignment]
                _ex_a.canonical_pw_home = lambda: f_home3  # type: ignore[assignment]
                _ex_a.canonical_sota_queue_path = lambda _m, repo_root=None: q_db3  # type: ignore[assignment]
                _ex_a.canonical_rolling_vintage_root = lambda repo_root=None: v_root3  # type: ignore[assignment]
                _ex_a.LEXICAL_REPO_ROOT = f_repo3  # type: ignore[misc]
                _ex_a.HISTORY_REQUEST_SPACING_S = hist_spacing_s  # type: ignore[misc]
                _ex_a.LOOP_SLEEP_S = 0.02  # type: ignore[misc]
                _ex_a.MARKET_CLOSED_FALLBACK_PROBE_S = 10.0  # type: ignore[misc]
                rc3 = asyncio.run(_ex_a.run_integrated_vps_loop(args3))
                assert rc3 == 0
            finally:
                _tm_a.time = orig_t3  # type: ignore[assignment]
                for k3, v3 in orig_a3.items():
                    setattr(_ex_a, k3, v3)
                for k3, v3 in orig_e3.items():
                    if v3 is None:
                        _os_a.environ.pop(k3, None)
                    else:
                        _os_a.environ[k3] = v3
            evs_out: list[dict[str, Any]] = []
            for jf in sorted((log3 / "sota_executor_demo").glob("*.jsonl")):
                evs_out.extend(json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip())
            pushed_eur = sum(w.eurusd_ticks_pushed for w in active_pub_ws)
            return evs_out, pushed_eur

        # Case (a): AUDNZD-only MarketIsClosed -> MAJORS keep running, ZERO market_closed_standby, optional_pair_market_closed logged!
        ev_closed, _ = _run_m3_case(close_audnzd=True)
        ev_names_c = [e.get("event") for e in ev_closed]
        assert "optional_pair_market_closed" in ev_names_c, f"missing optional_pair_market_closed: {ev_names_c}"
        assert "market_closed_standby" not in ev_names_c, f"MAJORS falsely entered standby on AUDNZD-only closure: {ev_names_c}"
        assert "optional_pair_scoring_skipped" in ev_names_c, f"expected AUDNZD scoring skip: {ev_names_c}"

        # Case (b): Stale 30-day AUDNZD shard with open feed -> EVERY frxAUDNZD ticks_history start MUST be >= t_now3 - 5*86400 (5-day clamp)!
        _run_m3_case(close_audnzd=False)
        an_starts = [st for sym, st in hist_starts if sym == "frxAUDNZD"]
        assert an_starts, "expected frxAUDNZD repair ticks_history requests"
        assert min(an_starts) >= (t_now3 - 5 * 86400), f"stale shard scanned past 5d clamp: min_start={min(an_starts)} vs floor={t_now3 - 5*86400}"

        # Case (c): Real integrated startup reconciliation of a post-activation (> activated_utc) open 5-book AUDNZD contract +
        #           mid-stream AUDNZD MarketIsClosed + slow paced background reopen while flooding >4,500 EURUSD live ticks!
        #           Proves ZERO EURUSD overflow, ZERO pub_client restart (pub_opens==1), and clean in-place AUDNZD reopen!
        c3_open = _sq_a.connect(str(q_db3))
        t_open_p5 = t_now3 - 10  # strictly AFTER activation at t_now3 - 30!
        t_open_iso = datetime.fromtimestamp(t_open_p5, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t_open_exp = datetime.fromtimestamp(t_open_p5 + 900, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pay_open_p5 = json.dumps({
            "book_id": bid5, "pair": "AUDNZD", "horizon_minutes": 15, "side": "UP",
            "contract_family": "risefall", "signal_close_utc": t_open_iso,
            "book_content_id": an_book.content_id, "portfolio_mode": "5book",
        }, sort_keys=True)
        c3_open.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, reason, contract_id, proposal_id, created_utc, updated_utc
            ) VALUES ('sig-m3-open-p5', ?, 'AUDNZD', 15, 'UP', 'wall', 0, ?, ?, 0.62, ?, 'bought', 'buy_confirmed', 'c5-open-restart', 'p5', ?, ?)
            """,
            (bid5, t_open_iso, float(an_book.effective_floor("UP")), pay_open_p5, t_open_iso, t_open_iso),
        )
        c3_open.execute(
            """
            INSERT INTO sota_contracts (
                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                pair, horizon_minutes, side, contract_family, is_migrated_legacy, cost_unknown,
                buy_price_cents, payout_cents, sell_price_cents, profit_cents, stake_authoritative,
                venue_start_epoch, venue_end_epoch, venue_terminal_status,
                venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                proposal_id, expected_expiry_utc, raw_hash, opened_utc, closed_utc, updated_utc
            ) VALUES ('c5-open-restart', 'sig-m3-open-p5', ?, ?, ?, 'demo', 'AUDNZD', 15, 'UP', 'risefall', 0, 0,
                      100, 182, 0, 0, 1, ?, NULL, NULL, 'frxAUDNZD', 'CALL', ?, 'open',
                      'p5', ?, 'rh', ?, NULL, ?)
            """,
            (bid5, an_book.content_id, acct3, t_open_p5, t_open_iso, t_open_exp, t_open_iso, t_open_iso),
        )
        c3_open.commit()
        c3_open.close()

        # Seed AUDNZD ending 6,000s behind t_now3 so background reopen executes >= 6 paced history pages!
        gap_ep = np.arange(t_now3 - 1700 * 60 - 6000, t_now3 - 6000, 60, dtype=np.int64)
        _pq_a.write_table(_pa_a.table({"epoch": gap_ep, "price": np.full(len(gap_ep), 1.09, dtype=np.float64)}), tick3 / "AUDNZD_ticks.parquet")
        ev_mid, eur_pushed = _run_m3_case(
            close_audnzd=False, midstream_close_audnzd=True, flood_eurusd_on_reopen=True, hist_spacing_s=0.04, dur_s=2.2
        )
        ev_names_m = [e.get("event") for e in ev_mid]
        assert eur_pushed >= 4500, f"expected >=4500 EURUSD live ticks flooded during AUDNZD background reopen, got {eur_pushed}"
        assert any(e.get("event") == "optional_pair_market_closed" and e.get("source") == "public_tick_closed" for e in ev_mid), f"missing midstream optional_pair_market_closed: {ev_mid}"
        assert any(e.get("event") == "optional_pair_reopened" and e.get("pair") == "AUDNZD" for e in ev_mid), f"missing in-place optional_pair_reopened: {ev_mid}"
        assert "market_closed_standby" not in ev_names_m, f"MAJORS falsely entered standby on mid-stream AUDNZD close: {ev_names_m}"
        assert pub_opens[0] == 1, f"expected ZERO pub_client restarts during in-place AUDNZD reopen, got pub_opens={pub_opens[0]}"
        for p_maj in _ex_a.MAJORS:
            sym_maj = _ex_a.SOTA_DERIV_SYMBOLS[p_maj]
            assert sub_counts.get(sym_maj) == 1, f"MAJOR {sym_maj} was resubscribed unexpectedly: {sub_counts}"
        assert sub_counts.get("frxAUDNZD") == 2, f"expected frxAUDNZD initial + 1 in-place reopen, got {sub_counts}"
        # Verify real integrated executor startup reconciled the post-activation open 5-book AUDNZD contract cleanly!
        c3_chk = _sq_a.connect(str(q_db3))
        rec_row = c3_chk.execute(
            "SELECT status, payout_cents, sell_price_cents, profit_cents FROM sota_contracts WHERE contract_id='c5-open-restart'"
        ).fetchone()
        c3_chk.close()
        assert tuple(rec_row) == ("won", 182, 182, 82), f"post-activation open 5-book contract not reconciled: {rec_row}"


def test_app_ping_keepalive_and_bounded_outbound_log() -> None:
    """Verify 30s JSON {"ping": 1} keepalive, opportunistic send gating, auth bootstrap gating, watchdog fidelity, and bounded outbound_log."""
    import asyncio
    import gc as _gc_k
    import json as _json_k
    import time as _tm_k
    import websockets.exceptions as _wse_k
    import deriv_sota_executor as _ex_k

    # 1. Invalid app_ping_interval_s rejected fail-closed
    for bad_iv in (0, 0.0, -5.0, float("nan"), float("inf"), True, False):
        try:
            _ex_k.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/public",
                allow_buy=False,
                app_ping_interval_s=bad_iv,  # type: ignore[arg-type]
            )
            raise AssertionError(f"expected ValueError for app_ping_interval_s={bad_iv!r}")
        except ValueError:
            pass

    async def _wait_until(pred: Callable[[], bool], *, timeout_s: float = 2.0, step_s: float = 0.01) -> None:
        deadline = _tm_k.monotonic() + timeout_s
        while not pred():
            if _tm_k.monotonic() >= deadline:
                raise AssertionError("condition not met before timeout")
            await asyncio.sleep(step_s)

    class _FakeTransport:
        def __init__(self, buf_size: int = 0) -> None:
            self.buf_size = buf_size

        def get_write_buffer_size(self) -> int:
            return self.buf_size

    class _KeepaliveFakeWS:
        def __init__(
            self,
            *,
            idle_drop_s: float | None = None,
            reply_ping: bool = True,
            minimal_pong: bool = False,
            bare_ping_error: bool = False,
            fail_first_n_pings: int = 0,
            bad_pong_once: bool = False,
            account_id: str = "DMO12345678",
            hold_time_ev: asyncio.Event | None = None,
            hold_auth_ev: asyncio.Event | None = None,
            auth_loginid_override: str | None = None,
            stall_ping_send_ev: asyncio.Event | None = None,
            ping_send_entered_ev: asyncio.Event | None = None,
            ping_cancel_cleanup_delay_s: float = 0.0,
            hold_balance_ev: asyncio.Event | None = None,
            hold_close_ev: asyncio.Event | None = None,
            eof_after_time: bool = False,
            write_buf_size: int = 0,
        ) -> None:
            self.idle_drop_s = idle_drop_s
            self.reply_ping = reply_ping
            self.minimal_pong = minimal_pong
            self.bare_ping_error = bare_ping_error
            self.fail_first_n_pings = fail_first_n_pings
            self.bad_pong_once = bad_pong_once
            self.account_id = account_id
            self.hold_time_ev = hold_time_ev
            self.hold_auth_ev = hold_auth_ev
            self.auth_loginid_override = auth_loginid_override
            self.stall_ping_send_ev = stall_ping_send_ev
            self.ping_send_entered_ev = ping_send_entered_ev
            self.ping_cancel_cleanup_delay_s = ping_cancel_cleanup_delay_s
            self.hold_balance_ev = hold_balance_ev
            self.hold_close_ev = hold_close_ev
            self.eof_after_time = eof_after_time
            self.close_calls = 0
            self.close_kwargs_log: list[dict[str, Any]] = []
            self.transport = _FakeTransport(write_buf_size)
            self.q: asyncio.Queue[str] = asyncio.Queue()
            self.closed = False
            self.last_rx = _tm_k.monotonic()
            self.pings_rx = 0
            self.sent_msgs: list[dict[str, Any]] = []
            self._sub_n = 0

        async def send(self, raw: str) -> None:
            if self.closed:
                raise _wse_k.ConnectionClosedError(None, None)
            msg = _json_k.loads(raw)
            if "ping" in msg and self.stall_ping_send_ev is not None:
                if self.ping_send_entered_ev is not None:
                    self.ping_send_entered_ev.set()
                try:
                    await self.stall_ping_send_ev.wait()
                except asyncio.CancelledError:
                    if self.ping_cancel_cleanup_delay_s > 0.0:
                        end_c = _tm_k.monotonic() + self.ping_cancel_cleanup_delay_s
                        while _tm_k.monotonic() < end_c:
                            try:
                                await asyncio.sleep(max(0.005, end_c - _tm_k.monotonic()))
                            except asyncio.CancelledError:
                                continue
                    raise
                if self.closed:
                    raise _wse_k.ConnectionClosedError(None, None)
            self.last_rx = _tm_k.monotonic()
            self.sent_msgs.append(msg)
            rid = msg.get("req_id")
            if "ping" in msg:
                self.pings_rx += 1
                if not self.reply_ping:
                    return
                if self.bare_ping_error:
                    await self.q.put(_json_k.dumps({"req_id": rid, "error": {"code": "RateLimit", "message": "bare"}}))
                    return
                if self.pings_rx <= self.fail_first_n_pings:
                    await self.q.put(
                        _json_k.dumps(
                            {
                                "msg_type": "ping",
                                "echo_req": msg,
                                "req_id": rid,
                                "error": {"code": "RequestTimeout", "message": "transient ping error"},
                            }
                        )
                    )
                    return
                if self.bad_pong_once and self.pings_rx == self.fail_first_n_pings + 1:
                    await self.q.put(_json_k.dumps({"msg_type": "ping", "ping": "unexpected", "req_id": rid}))
                    return
                if self.minimal_pong:
                    await self.q.put(_json_k.dumps({"ping": "pong", "req_id": rid}))
                else:
                    await self.q.put(
                        _json_k.dumps({"msg_type": "ping", "ping": "pong", "echo_req": msg, "req_id": rid})
                    )
            elif "ticks" in msg:
                self._sub_n += 1
                await self.q.put(
                    _json_k.dumps(
                        {
                            "msg_type": "tick",
                            "req_id": rid,
                            "subscription": {"id": f"sub-{self._sub_n}"},
                            "tick": {"symbol": msg["ticks"], "epoch": int(_tm_k.time()), "quote": 159.5},
                        }
                    )
                )
            elif "authorize" in msg:
                lid = self.auth_loginid_override or self.account_id
                if self.hold_auth_ev is not None:
                    async def _delayed_auth(r_id: Any = rid, l_id: str = lid) -> None:
                        await self.hold_auth_ev.wait()
                        if not self.closed:
                            await self.q.put(
                                _json_k.dumps(
                                    {
                                        "msg_type": "authorize",
                                        "req_id": r_id,
                                        "authorize": {"loginid": l_id, "currency": "USD", "is_virtual": 1},
                                    }
                                )
                            )
                    asyncio.create_task(_delayed_auth())
                else:
                    await self.q.put(
                        _json_k.dumps(
                            {
                                "msg_type": "authorize",
                                "req_id": rid,
                                "authorize": {"loginid": lid, "currency": "USD", "is_virtual": 1},
                            }
                        )
                    )
            elif "balance" in msg:
                if self.hold_balance_ev is not None:
                    async def _delayed_bal(r_id: Any = rid) -> None:
                        await self.hold_balance_ev.wait()
                        if not self.closed:
                            await self.q.put(
                                _json_k.dumps(
                                    {
                                        "msg_type": "balance",
                                        "req_id": r_id,
                                        "balance": {
                                            "loginid": self.account_id,
                                            "currency": "USD",
                                            "is_virtual": 1,
                                            "balance": 1000.0,
                                        },
                                    }
                                )
                            )
                    asyncio.create_task(_delayed_bal())
                else:
                    await self.q.put(
                        _json_k.dumps(
                            {
                                "msg_type": "balance",
                                "req_id": rid,
                                "balance": {"loginid": self.account_id, "currency": "USD", "is_virtual": 1, "balance": 1000.0},
                            }
                        )
                    )
            elif "time" in msg:
                if self.hold_time_ev is not None:
                    ev_ref = self.hold_time_ev
                    async def _delayed_time(r_id: Any = rid, ev_t: asyncio.Event = ev_ref) -> None:
                        await ev_t.wait()
                        if not self.closed:
                            await self.q.put(_json_k.dumps({"msg_type": "time", "req_id": r_id, "time": int(_tm_k.time())}))
                            if self.eof_after_time:
                                self.closed = True
                    asyncio.create_task(_delayed_time())
                else:
                    await self.q.put(_json_k.dumps({"msg_type": "time", "req_id": rid, "time": int(_tm_k.time())}))
                    if self.eof_after_time:
                        self.closed = True
            elif "ticks_history" in msg:
                await self.q.put(_json_k.dumps({"msg_type": "history", "req_id": rid, "history": {"times": [], "prices": []}}))
            elif "proposal" in msg:
                await self.q.put(
                    _json_k.dumps(
                        {
                            "msg_type": "proposal",
                            "req_id": rid,
                            "proposal": {"id": "prop-1", "ask_price": 1.0, "payout": 1.82},
                        }
                    )
                )
            elif "buy" in msg:
                await self.q.put(
                    _json_k.dumps(
                        {
                            "msg_type": "buy",
                            "req_id": rid,
                            "buy": {"contract_id": 999001, "buy_price": 1.0, "payout": 1.82},
                        }
                    )
                )

        async def recv(self) -> str:
            while not self.closed:
                if self.idle_drop_s is not None:
                    rem = self.idle_drop_s - (_tm_k.monotonic() - self.last_rx)
                    if rem <= 0.0:
                        self.closed = True
                        raise _wse_k.ConnectionClosedError(None, None)
                    wait_t = min(0.03, rem)
                else:
                    wait_t = 0.03
                try:
                    return await asyncio.wait_for(self.q.get(), timeout=wait_t)
                except asyncio.TimeoutError:
                    continue
            raise _wse_k.ConnectionClosedError(None, None)

        async def close(self, *a: Any, **kw: Any) -> None:
            self.close_calls += 1
            self.close_kwargs_log.append(dict(kw))
            if self.hold_close_ev is not None:
                await self.hold_close_ev.wait()
            self.closed = True
            if self.stall_ping_send_ev is not None:
                self.stall_ping_send_ev.set()
            if self.hold_time_ev is not None:
                self.hold_time_ev.set()
            if self.hold_auth_ev is not None:
                self.hold_auth_ev.set()
            if self.hold_balance_ev is not None:
                self.hold_balance_ev.set()

    async def _run_all() -> None:
        # 2. Control (no app ping) drops on 0.22s idle timeout; Treatment (0.06s app ping) survives cleanly!
        ctrl_opens = 0

        def _open_ctrl(_u: str) -> _KeepaliveFakeWS:
            nonlocal ctrl_opens
            ctrl_opens += 1
            return _KeepaliveFakeWS(idle_drop_s=0.22)

        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_open_ctrl,
            reconnect_base_s=0.02,
            app_ping_interval_s=None,
        ) as c_ctrl:
            await c_ctrl.subscribe({"ticks": "frxUSDJPY"})
            await _wait_until(lambda: c_ctrl.stats["reconnects"] >= 1 and c_ctrl.generation > 1 and ctrl_opens >= 2, timeout_s=1.5)

        trt_opens = 0

        def _open_trt(_u: str) -> _KeepaliveFakeWS:
            nonlocal trt_opens
            trt_opens += 1
            return _KeepaliveFakeWS(idle_drop_s=0.22)

        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_open_trt,
            reconnect_base_s=0.02,
            app_ping_interval_s=0.06,
        ) as c_trt:
            await c_trt.subscribe({"ticks": "frxUSDJPY"})
            t_start = _tm_k.monotonic()
            await _wait_until(lambda: c_trt.stats["app_pings_sent"] >= 2 and (_tm_k.monotonic() - t_start) >= 0.30, timeout_s=2.0)
            assert c_trt.stats["reconnects"] == 0 and c_trt.generation == 1 and trt_opens == 1, (
                f"treatment must survive idle timeout: stats={c_trt.stats} gen={c_trt.generation} opens={trt_opens}"
            )
            assert not c_trt._background_failed.is_set()
        assert c_trt._app_ping_task is None and not c_trt._background_failed.is_set()

        # 3. Stalled ping write is preempted immediately by foreground trade dispatch (passes identical 150ms budget!),
        #    AND standalone 250ms write cap fires strictly before outer 1.0s timeout!
        stall_ev = asyncio.Event()
        entered_ev = asyncio.Event()
        ws_stall = _KeepaliveFakeWS(
            idle_drop_s=None,
            account_id="DMO12345678",
            stall_ping_send_ev=stall_ev,
            ping_send_entered_ev=entered_ev,
        )
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=True,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_stall,
            app_ping_interval_s=None,
        ) as c_stall:
            await c_stall.establish_identity(
                account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
            )
            # Control: 150ms dispatch budget with no stalled ping
            p_ctrl = await c_stall.request_proposal({"proposal": 1, "amount": 1.0}, timeout=0.15, send_timeout_fn=lambda: 0.15)
            b_ctrl = await c_stall.request_trade_mutation({"buy": "prop-1", "price": 1.0}, timeout=0.15, send_timeout_fn=lambda: 0.15)
            assert p_ctrl["proposal"]["id"] == "prop-1" and b_ctrl["buy"]["contract_id"] == 999001

            # Treatment: start an opportunistic ping with 1.0s outer timeout / 0.25s write cap that stalls in ws.send();
            # foreground proposal + buy under the EXACT SAME 150ms budget preempts it in <100ms!
            opt_ping_task = asyncio.create_task(
                c_stall.request_public_read(
                    {"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25
                )
            )
            await asyncio.wait_for(entered_ev.wait(), timeout=1.0)
            t_fg = _tm_k.monotonic()
            prop_r = await c_stall.request_proposal({"proposal": 1, "amount": 1.0}, timeout=0.15, send_timeout_fn=lambda: 0.15)
            buy_r = await c_stall.request_trade_mutation({"buy": "prop-1", "price": 1.0}, timeout=0.15, send_timeout_fn=lambda: 0.15)
            fg_elapsed = _tm_k.monotonic() - t_fg
            assert prop_r["proposal"]["id"] == "prop-1" and buy_r["buy"]["contract_id"] == 999001
            assert fg_elapsed < 0.12, f"stalled ping delayed foreground dispatch past 120ms: {fg_elapsed:.3f}s"
            try:
                await opt_ping_task
                raise AssertionError("expected preempted opportunistic ping error")
            except _ex_k.DerivAPIError as exc_p:
                assert str(exc_p) == "opportunistic_send_preempted_by_foreground", f"unexpected error: {exc_p}"

            # Standalone 0.25s write timeout cap fires before 1.0s outer timeout when no foreground caller preempts
            entered_ev.clear()
            t_cap = _tm_k.monotonic()
            try:
                await c_stall.request_public_read(
                    {"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25
                )
                raise AssertionError("expected 0.25s write timeout cap")
            except _ex_k.DerivAPIError as exc_t:
                cap_elapsed = _tm_k.monotonic() - t_cap
                assert "ws_send_timeout_uncertain:0.250s" in str(exc_t), f"unexpected timeout err: {exc_t}"
                assert 0.18 <= cap_elapsed < 0.55, f"write cap did not govern timeout: {cap_elapsed:.3f}s"

            # Backpressured transport write buffer skips opportunistic ping cleanly without blocking
            ws_stall.stall_ping_send_ev = None
            ws_stall.transport.buf_size = 128
            try:
                await c_stall.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True)
                raise AssertionError("expected busy skip on non-empty write buffer")
            except _ex_k.DerivAPIError as exc_b:
                assert str(exc_b) == "opportunistic_send_skipped_busy"

        # 3a2. Production _app_ping_loop write cap (0.25s < ping_timeout 0.35s) AND bounded 50ms cancel-cleanup + caller CancelledError propagation!
        loop_cap_evs: list[tuple[str, dict[str, Any]]] = []
        loop_stall_ev = asyncio.Event()
        loop_entered_ev = asyncio.Event()
        ws_loop_cap = _KeepaliveFakeWS(
            idle_drop_s=None,
            stall_ping_send_ev=loop_stall_ev,
            ping_send_entered_ev=loop_entered_ev,
            ping_cancel_cleanup_delay_s=0.35,
        )
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_loop_cap,
            reconnect_max_attempts=0,
            app_ping_interval_s=0.70,
            on_event=lambda ev, fields: loop_cap_evs.append((ev, fields)),
        ) as c_lcap:
            # Force immediate first keepalive attempt through real _app_ping_loop!
            c_lcap._last_outbound_json_at = _tm_k.monotonic() - 1.0
            await asyncio.wait_for(loop_entered_ev.wait(), timeout=1.0)
            t_lcap = _tm_k.monotonic()
            await _wait_until(
                lambda: any(ev == "app_ping_failed" and "0.250s" in str(f.get("error", "")) for ev, f in loop_cap_evs),
                timeout_s=1.0,
            )
            lcap_dt = _tm_k.monotonic() - t_lcap
            assert lcap_dt < 0.42, f"_app_ping_loop held lock through uncooperative cancel cleanup: {lcap_dt:.3f}s"
            assert not c_lcap._send_lock.locked(), "_send_lock still held after bounded cleanup!"
            await _wait_until(lambda: ws_loop_cap.closed, timeout_s=0.5)

        # Caller CancelledError during delayed ping cancel cleanup must propagate CancelledError (not DerivAPIError)!
        cc_stall = asyncio.Event()
        cc_entered = asyncio.Event()
        ws_cc = _KeepaliveFakeWS(
            idle_drop_s=None,
            stall_ping_send_ev=cc_stall,
            ping_send_entered_ev=cc_entered,
            ping_cancel_cleanup_delay_s=0.35,
        )
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_cc,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        ) as c_cc:
            t_cc = asyncio.create_task(
                c_cc.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.05)
            )
            await asyncio.wait_for(cc_entered.wait(), timeout=1.0)
            await asyncio.sleep(0.06)  # now inside _cleanup_opt_send waiting on 0.35s delayed cleanup
            t_cc.cancel()
            try:
                await t_cc
                raise AssertionError("expected CancelledError propagated to cancelled caller")
            except asyncio.CancelledError:
                pass
            assert not c_cc._send_lock.locked()
            assert c_cc._retired_ws is ws_cc, "detached ping writer on caller cancel left socket eligible for writes!"
            await _wait_until(lambda: ws_cc.closed, timeout_s=0.5)

        # Slow-to-cancel ping (350ms uninterruptible cancel delay) + queued public_read while close() is held open:
        # Tests BOTH (a) _retired_ws write guard directly (public_read doesn't check identity!), and
        # (b) cancelling ping caller 35ms into cleanup NEVER restarts the 50ms timer or schedules duplicate close()!
        d_stall = asyncio.Event()
        d_entered = asyncio.Event()
        d_hold_close = asyncio.Event()
        ws_dpre = _KeepaliveFakeWS(
            idle_drop_s=None,
            stall_ping_send_ev=d_stall,
            ping_send_entered_ev=d_entered,
            ping_cancel_cleanup_delay_s=0.35,
            hold_close_ev=d_hold_close,
        )
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_dpre,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        ) as c_dpre:
            try:
                t_dping = asyncio.create_task(
                    c_dpre.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25)
                )
                await asyncio.wait_for(d_entered.wait(), timeout=1.0)
                t_fg_d = _tm_k.monotonic()
                t_pub_fg = asyncio.create_task(
                    c_dpre.request_public_read({"ticks_history": "frxUSDJPY", "style": "ticks", "end": "latest", "count": 1}, timeout=0.075)
                )
                # Cancel ping caller 25ms into bounded 50ms cleanup -> must NOT restart 50ms timer or double-close!
                await asyncio.sleep(0.025)
                t_dping.cancel()
                try:
                    await t_pub_fg
                    raise AssertionError("expected retired wedged socket to refuse queued public_read")
                except _ex_k.DerivAPIError as exc_d:
                    fg_d_dt = _tm_k.monotonic() - t_fg_d
                    assert "websocket closed before send" in str(exc_d), f"unexpected retired-socket error: {exc_d}"
                    assert fg_d_dt < 0.07, f"cancelled cleanup restarted wait: {fg_d_dt:.3f}s"
                assert not any("ticks_history" in m for m in ws_dpre.sent_msgs), "queued public_read wrote to retired socket!"
                try:
                    await t_dping
                except (asyncio.CancelledError, _ex_k.DerivAPIError):
                    pass
                await asyncio.sleep(0.02)
                assert ws_dpre.close_calls == 1, f"expected single close() schedule on retired socket, got {ws_dpre.close_calls}"
            finally:
                d_hold_close.set()
            await _wait_until(lambda: ws_dpre.closed, timeout_s=0.5)
        assert ws_dpre.close_calls == 1, f"shutdown double-closed retired socket: close_calls={ws_dpre.close_calls}"

        # 3b. Repeat v3_authorize invalidates stale identity immediately; pending/mismatched re-auth blocks ping & mutation!
        ws_v3 = _KeepaliveFakeWS(idle_drop_s=None, account_id="VRTC123456")
        async with _ex_k.SotaDerivAsyncClient(
            "wss://ws.derivws.com/websockets/v3?app_id=1089",
            allow_buy=True,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_v3,
            app_ping_interval_s=None,
        ) as c_v3:
            await c_v3.establish_identity(
                account_id="VRTC123456", account_mode="demo", transport_kind="v3_authorize", pat="tok1", timeout=2.0
            )
            assert c_v3.is_identity_verified()
            # Start second v3_authorize with held reply and mismatched account -> stale identity MUST be cleared immediately!
            hold_reauth = asyncio.Event()
            ws_v3.hold_auth_ev = hold_reauth
            ws_v3.auth_loginid_override = "VRTC999999"
            reauth_t = asyncio.create_task(
                c_v3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="v3_authorize", pat="tok2", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in ws_v3.sent_msgs if "authorize" in m) == 2, timeout_s=1.0)
            assert not c_v3.is_identity_verified(), "repeat v3_authorize kept stale verified identity while pending!"
            for bad_call in (
                c_v3.request_public_read({"ping": 1}, timeout=1.0),
                c_v3.request_trade_mutation({"buy": "prop-1", "price": 1.0}, timeout=1.0),
            ):
                try:
                    await bad_call
                    raise AssertionError("expected stale identity refused during pending re-auth")
                except _ex_k.ExecutorError:
                    pass
            hold_reauth.set()
            try:
                await reauth_t
                raise AssertionError("expected mismatched account failure on repeat v3_authorize")
            except _ex_k.ExecutorError:
                pass
            assert not c_v3.is_identity_verified(), "mismatched repeat v3_authorize left stale identity verified!"

            # Concurrent overlapping v3_authorize: older attempt MUST be superseded and NEVER reopen gate while newer is pending/mismatched!
            hold_c1 = asyncio.Event()
            ws_v3.hold_auth_ev = hold_c1
            ws_v3.auth_loginid_override = "VRTC123456"
            t_old = asyncio.create_task(
                c_v3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="v3_authorize", pat="tok3", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in ws_v3.sent_msgs if "authorize" in m) == 3, timeout_s=1.0)
            ws_v3.auth_loginid_override = "VRTC999999"
            t_new = asyncio.create_task(
                c_v3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="v3_authorize", pat="tok4", timeout=2.0
                )
            )
            await asyncio.sleep(0.03)
            # Second authorize MUST stay off the wire until first establish_identity finishes under _identity_lock!
            assert sum(1 for m in ws_v3.sent_msgs if "authorize" in m) == 3, (
                f"second authorize leaked onto wire before first completed: {ws_v3.sent_msgs}"
            )
            hold_c1.set()
            for t_conc in (t_old, t_new):
                try:
                    await t_conc
                    raise AssertionError("expected concurrent superseded/mismatched establish_identity failure")
                except _ex_k.ExecutorError:
                    pass
            assert not c_v3.is_identity_verified(), "concurrent v3_authorize race left buy gate open!"

        # 3c. Concurrent identical same-generation options_otp bootstrap shares the single-use balance request cleanly!
        hold_bal = asyncio.Event()
        ws_otp_share = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678", hold_balance_ev=hold_bal)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_otp_share,
            app_ping_interval_s=None,
        ) as c_otp_s:
            t_o1 = asyncio.create_task(
                c_otp_s.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in ws_otp_share.sent_msgs if "balance" in m) == 1, timeout_s=1.0)
            t_o2 = asyncio.create_task(
                c_otp_s.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.02)
            hold_bal.set()
            ep1, ep2 = await asyncio.gather(t_o1, t_o2)
            assert ep1 > 0 and ep2 > 0 and c_otp_s.is_identity_verified()
            assert sum(1 for m in ws_otp_share.sent_msgs if "balance" in m) == 1, (
                f"expected single shared balance call on same generation: {ws_otp_share.sent_msgs}"
            )

        # 3d. Shared OTP waiter B does NOT bump epoch or supersede newer v3 C, and rejects if invalidated during its clock wait!
        hold_b3 = asyncio.Event()
        ws_o3 = _KeepaliveFakeWS(idle_drop_s=None, account_id="VRTC123456", hold_balance_ev=hold_b3)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://ws.derivws.com/websockets/v3?app_id=1089",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_o3,
            app_ping_interval_s=None,
        ) as c_o3:
            t_a = asyncio.create_task(
                c_o3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in ws_o3.sent_msgs if "balance" in m) == 1, timeout_s=1.0)
            t_b = asyncio.create_task(
                c_o3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.01)
            t_c = asyncio.create_task(
                c_o3.establish_identity(
                    account_id="VRTC123456", account_mode="demo", transport_kind="v3_authorize", pat="tok", timeout=2.0
                )
            )
            await asyncio.sleep(0.02)
            hold_b3.set()
            res_a, res_b, res_c = await asyncio.gather(t_a, t_b, t_c, return_exceptions=True)
            assert isinstance(res_a, _ex_k.ExecutorError), f"expected A superseded, got {res_a!r}"
            assert isinstance(res_b, _ex_k.ExecutorError), f"expected shared waiter B superseded, got {res_b!r}"
            assert isinstance(res_c, int) and res_c > 0 and c_o3.is_identity_verified(), (
                f"shared waiter B must not supersede newer v3 C: res_c={res_c!r}"
            )

        # Shared OTP waiter B invalidated mid-venue-clock must raise ExecutorError instead of returning a clock value
        hold_b4 = asyncio.Event()
        hold_t4_a = asyncio.Event()
        hold_t4_b = asyncio.Event()
        ws_o4 = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678", hold_balance_ev=hold_b4, hold_time_ev=hold_t4_a)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_o4,
            app_ping_interval_s=None,
        ) as c_o4:
            t_a4 = asyncio.create_task(
                c_o4.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in ws_o4.sent_msgs if "balance" in m) == 1, timeout_s=1.0)
            t_b4 = asyncio.create_task(
                c_o4.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.01)
            hold_b4.set()
            await _wait_until(lambda: sum(1 for m in ws_o4.sent_msgs if "time" in m) == 1, timeout_s=1.0)
            # Arm hold_t4_b BEFORE releasing A's time reply so B's time request is deterministically held!
            ws_o4.hold_time_ev = hold_t4_b
            hold_t4_a.set()
            ep_a4 = await t_a4
            assert ep_a4 > 0
            await _wait_until(lambda: sum(1 for m in ws_o4.sent_msgs if "time" in m) == 2, timeout_s=1.0)
            assert not t_b4.done()
            t_bad4 = asyncio.create_task(
                c_o4.establish_identity(
                    account_id="DMO99999999", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.02)
            hold_t4_b.set()
            r_b4, r_bad4 = await asyncio.gather(t_b4, t_bad4, return_exceptions=True)
            assert isinstance(r_b4, _ex_k.ExecutorError), f"superseded waiter B returned {r_b4!r} while unverified!"
            assert isinstance(r_bad4, _ex_k.ExecutorError)
            assert not c_o4.is_identity_verified()

        # 3e. Stale gen-1 OTP bootstrap MUST NOT consume gen-2's single-use balance allowance!
        gen_sockets: list[_KeepaliveFakeWS] = []
        hold_g1_close = asyncio.Event()

        def _open_gen_rot(_u: str) -> _KeepaliveFakeWS:
            if not gen_sockets:
                ws_g = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678", hold_close_ev=hold_g1_close)
            else:
                ws_g = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678")
            gen_sockets.append(ws_g)
            return ws_g

        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=_open_gen_rot,
            reconnect_base_s=0.01,
            app_ping_interval_s=None,
        ) as c_rot:
            # Mark gen-1 disconnected before starting stale gen-1 establish_identity, then reconnect onto gen-2!
            c_rot._connected.clear()
            t_stale_otp = asyncio.create_task(
                c_rot.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.02)
            # Trigger EOF on gen-1 -> reader reconnects onto gen-2!
            hold_g1_close.set()
            await gen_sockets[0].close()
            await _wait_until(lambda: c_rot.generation == 2 and c_rot.is_connected(), timeout_s=1.0)
            try:
                await t_stale_otp
                raise AssertionError("stale gen-1 OTP attempt must fail on generation mismatch")
            except _ex_k.ExecutorError as exc_rot:
                assert "stale transport generation" in str(exc_rot) or "rotated" in str(exc_rot), str(exc_rot)
            # Gen-2 balance allowance must STILL be untouched so fresh gen-2 bootstrap succeeds cleanly!
            ep_g2 = await c_rot.establish_identity(
                account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
            )
            assert ep_g2 > 0 and c_rot.is_identity_verified() and c_rot.generation == 2

        # 3e2. Queued OTP waiter rotating generations while waiting on _identity_lock MUST NOT consume gen-2's balance!
        q_socks: list[_KeepaliveFakeWS] = []
        q_hold_bal = asyncio.Event()

        def _open_q_rot(_u: str) -> _KeepaliveFakeWS:
            if not q_socks:
                ws_q = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678", hold_balance_ev=q_hold_bal)
            else:
                ws_q = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678")
            q_socks.append(ws_q)
            return ws_q

        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=_open_q_rot,
            reconnect_base_s=0.01,
            app_ping_interval_s=None,
        ) as c_qrot:
            t_q1 = asyncio.create_task(
                c_qrot.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await _wait_until(lambda: sum(1 for m in q_socks[0].sent_msgs if "balance" in m) == 1, timeout_s=1.0)
            # Queue a different-account OTP attempt on gen-1 behind _identity_lock, then EOF gen-1 -> reconnect onto gen-2!
            t_q2 = asyncio.create_task(
                c_qrot.establish_identity(
                    account_id="DMO99999999", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await asyncio.sleep(0.02)
            q_hold_bal.set()
            await q_socks[0].close()
            await _wait_until(lambda: c_qrot.generation == 2 and c_qrot.is_connected(), timeout_s=1.0)
            r_q1, r_q2 = await asyncio.gather(t_q1, t_q2, return_exceptions=True)
            assert isinstance(r_q1, _ex_k.ExecutorError) and isinstance(r_q2, _ex_k.ExecutorError)
            assert sum(1 for m in q_socks[1].sent_msgs if "balance" in m) == 0, (
                f"queued gen-1 OTP waiter leaked balance onto gen-2: {q_socks[1].sent_msgs}"
            )
            ep_q2 = await c_qrot.establish_identity(
                account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
            )
            assert ep_q2 > 0 and c_qrot.is_identity_verified() and c_qrot.generation == 2

        # 3f. Same-generation EOF immediately after time reply (reconnect_max_attempts=0) must fail establish_identity!
        ws_eof_t = _KeepaliveFakeWS(idle_drop_s=None, account_id="DMO12345678", eof_after_time=True)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_eof_t,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        ) as c_eof_t:
            try:
                await c_eof_t.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
                raise AssertionError("establish_identity must fail when EOF hits right after time reply")
            except _ex_k.ExecutorError:
                pass
            assert not c_eof_t.is_identity_verified()

        # 4. Authenticated ping gated strictly behind COMPLETED establish_identity (including venue clock + cancellation)!
        hold_time = asyncio.Event()
        ws_auth = _KeepaliveFakeWS(idle_drop_s=0.35, account_id="DMO12345678", hold_time_ev=hold_time)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_auth,
            reconnect_base_s=0.02,
            app_ping_interval_s=0.04,
        ) as c_auth:
            # Direct ping before bootstrap MUST fail closed at send gate
            try:
                await c_auth.request_public_read({"ping": 1}, timeout=1.0)
                raise AssertionError("expected authenticated ping refused before establish_identity")
            except _ex_k.ExecutorError:
                pass
            # Start establish_identity; balance completes but venue time is held pending -> ZERO pings allowed!
            est_task = asyncio.create_task(
                c_auth.establish_identity(
                    account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
                )
            )
            await _wait_until(lambda: any("time" in m for m in ws_auth.sent_msgs), timeout_s=1.0)
            await asyncio.sleep(0.12)
            assert ws_auth.pings_rx == 0 and not c_auth.is_identity_verified(), (
                f"ping slipped out before venue time completed: msgs={ws_auth.sent_msgs}"
            )
            # Cancel establish_identity mid-venue-clock -> MUST clear verification completely!
            est_task.cancel()
            try:
                await est_task
                raise AssertionError("expected CancelledError")
            except asyncio.CancelledError:
                pass
            assert not c_auth.is_identity_verified(), "cancelled establish_identity left client verified!"
            try:
                await c_auth.request_public_read({"ping": 1}, timeout=1.0)
                raise AssertionError("expected ping refused after cancelled establish_identity")
            except _ex_k.ExecutorError:
                pass

        # Complete establish_identity on fresh auth client -> pings fire & keep generation==1 past idle_drop_s!
        ws_auth2 = _KeepaliveFakeWS(idle_drop_s=0.22, account_id="DMO12345678")
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/demo?otp=tok",
            allow_buy=False,
            expected_account_id="DMO12345678",
            ws_opener=lambda _u: ws_auth2,
            reconnect_base_s=0.02,
            app_ping_interval_s=0.06,
        ) as c_auth2:
            await c_auth2.establish_identity(
                account_id="DMO12345678", account_mode="demo", transport_kind="options_otp", timeout=2.0
            )
            assert c_auth2.is_identity_verified()
            t_a2 = _tm_k.monotonic()
            await _wait_until(lambda: c_auth2.stats["app_pings_sent"] >= 2 and (_tm_k.monotonic() - t_a2) >= 0.30, timeout_s=2.0)
            assert c_auth2.generation == 1 and c_auth2.stats["reconnects"] == 0, (
                f"verified auth client dropped despite keepalive: stats={c_auth2.stats} gen={c_auth2.generation}"
            )

        # 5. Watchdog MUST trip on silent ticks across marked pong, minimal pong, AND bare req_id errors (no msg_type/echo_req)!
        for mode_name, kw_ws in (
            ("marked_pong", {"minimal_pong": False, "bare_ping_error": False}),
            ("minimal_pong", {"minimal_pong": True, "bare_ping_error": False}),
            ("bare_req_id_error", {"minimal_pong": False, "bare_ping_error": True}),
        ):
            async with _ex_k.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/public",
                allow_buy=False,
                ws_opener=lambda _u, k=kw_ws: _KeepaliveFakeWS(idle_drop_s=None, **k),
                reconnect_base_s=0.02,
                silence_timeout_s=0.20,
                app_ping_interval_s=0.05,
            ) as c_sil:
                await c_sil.subscribe({"ticks": "frxUSDJPY"})
                await _wait_until(lambda: c_sil.stats.get("watchdog_trips", 0) >= 1, timeout_s=2.0)
                if kw_ws["bare_ping_error"]:
                    assert c_sil.stats["app_ping_errors"] >= 1, f"expected bare ping error in {mode_name}: {c_sil.stats}"
                else:
                    assert c_sil.stats["app_pings_sent"] >= 1, f"expected pongs in {mode_name}: {c_sil.stats}"

        # 6. Late marked & eviction-proof high-range bare ping errors carrying subscription.id MUST NOT latch stream error,
        #    pollute _pre_sub, or refresh _last_frame_at even after >70 subsequent pings!
        ws_late = _KeepaliveFakeWS(idle_drop_s=None, reply_ping=False)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_late,
            app_ping_interval_s=None,
        ) as c_late:
            sub_l = await c_late.subscribe({"ticks": "frxUSDJPY"})
            assert sub_l.sub_id is not None
            try:
                await c_late.request_public_read({"ping": 1}, timeout=0.05)
                raise AssertionError("expected ping timeout")
            except _ex_k.DerivAPIError:
                pass
            first_ping_rid = ws_late.sent_msgs[-1]["req_id"]
            assert first_ping_rid >= _ex_k._PING_REQ_ID_BASE
            # Issue 70 more normal pings (would have evicted first_ping_rid from a 64-entry deque!)
            ws_late.reply_ping = True
            for _ in range(70):
                p_ok = await c_late.request_public_read({"ping": 1}, timeout=1.0)
                assert p_ok.get("ping") == "pong"
            frozen_ts = c_late._last_frame_at - 10.0
            c_late._last_frame_at = frozen_ts
            # Inject late marked ping error + oldest bare ping error carrying registered/unknown subscription.id
            c_late._dispatch({"msg_type": "ping", "subscription": {"id": sub_l.sub_id}, "error": {"code": "LateErr"}})
            c_late._dispatch({"msg_type": "ping", "subscription": {"id": "sub-unknown-99"}, "error": {"code": "LateErr"}})
            c_late._dispatch({"req_id": first_ping_rid, "subscription": {"id": sub_l.sub_id}, "error": {"code": "BareOldLate"}})
            assert not c_late._background_failed.is_set(), f"late ping error latched background failure: {c_late._background_error}"
            assert sub_l.error is None, f"late ping error poisoned sub.error: {sub_l.error}"
            assert "sub-unknown-99" not in c_late._pre_sub, f"late ping error polluted _pre_sub: {c_late._pre_sub}"
            assert c_late._last_frame_at == frozen_ts, "late ping error advanced _last_frame_at!"

        # 7. Disconnect during suspended ping write produces ZERO 'Future exception was never retrieved' warnings!
        loop_errs: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        orig_exc_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _l, ctx: loop_errs.append(dict(ctx)))
        try:
            disc_stall = asyncio.Event()
            disc_entered = asyncio.Event()
            ws_disc = _KeepaliveFakeWS(
                idle_drop_s=None, stall_ping_send_ev=disc_stall, ping_send_entered_ev=disc_entered
            )
            async with _ex_k.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/public",
                allow_buy=False,
                ws_opener=lambda _u: ws_disc,
                reconnect_base_s=0.02,
                app_ping_interval_s=None,
            ) as c_disc:
                ping_t = asyncio.create_task(c_disc.request_public_read({"ping": 1}, timeout=1.0))
                await asyncio.wait_for(disc_entered.wait(), timeout=1.0)
                # Force socket close & fail_pending while ws.send() is suspended
                c_disc._fail_pending(_ex_k.DerivAPIError("forced disconnect during send"))
                await ws_disc.close()
                try:
                    await ping_t
                    raise AssertionError("expected send disconnect error")
                except _ex_k.DerivAPIError:
                    pass
            _gc_k.collect()
            await asyncio.sleep(0.02)
            assert not any("never retrieved" in str(e.get("message", "")) for e in loop_errs), (
                f"unretrieved future exception detected: {loop_errs}"
            )
        finally:
            loop.set_exception_handler(orig_exc_handler)

        # 8. Overlapping initial connect() calls serialize cleanly with zero leaked sockets/readers!
        open_started = asyncio.Event()
        open_release = asyncio.Event()
        opened_sockets: list[_KeepaliveFakeWS] = []

        async def _slow_opener(_u: str) -> _KeepaliveFakeWS:
            open_started.set()
            await open_release.wait()
            ws_o = _KeepaliveFakeWS(idle_drop_s=None)
            opened_sockets.append(ws_o)
            return ws_o

        c_ov = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_slow_opener,
            app_ping_interval_s=0.08,
        )
        t_c1 = asyncio.create_task(c_ov.connect())
        await asyncio.wait_for(open_started.wait(), timeout=1.0)
        t_c2 = asyncio.create_task(c_ov.connect())
        await asyncio.sleep(0.02)
        open_release.set()
        await asyncio.gather(t_c1, t_c2)
        assert len(opened_sockets) == 1, f"overlapping connect opened duplicate sockets: {len(opened_sockets)}"
        reader_ref = c_ov._reader_task
        await c_ov.close()
        assert opened_sockets[0].closed and reader_ref is not None and reader_ref.done()

        # 8b. close() winning during blocked initial connect() tears down socket and raises DerivAPIError("client closed")!
        open_started2 = asyncio.Event()
        open_release2 = asyncio.Event()
        opened_sockets2: list[_KeepaliveFakeWS] = []

        async def _slow_opener2(_u: str) -> _KeepaliveFakeWS:
            open_started2.set()
            await open_release2.wait()
            ws_o2 = _KeepaliveFakeWS(idle_drop_s=None)
            opened_sockets2.append(ws_o2)
            return ws_o2

        c_ov2 = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_slow_opener2,
            app_ping_interval_s=0.08,
        )
        t_open2 = asyncio.create_task(c_ov2.connect())
        await asyncio.wait_for(open_started2.wait(), timeout=1.0)
        await c_ov2.close()
        open_release2.set()
        try:
            await t_open2
            raise AssertionError("connect() must raise DerivAPIError when close() won during open")
        except _ex_k.DerivAPIError as exc_cl:
            assert "client closed" in str(exc_cl)
        assert len(opened_sockets2) == 1 and opened_sockets2[0].closed and c_ov2._ws is None and c_ov2._app_ping_task is None

        # 8c. Failed opener after close() wins also raises DerivAPIError("client closed") (never raw OSError)!
        open_started3 = asyncio.Event()
        open_release3 = asyncio.Event()

        async def _failing_opener3(_u: str) -> _KeepaliveFakeWS:
            open_started3.set()
            await open_release3.wait()
            raise OSError("handshake failed after shutdown")

        c_ov3 = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_failing_opener3,
            app_ping_interval_s=0.08,
        )
        t_open3 = asyncio.create_task(c_ov3.connect())
        await asyncio.wait_for(open_started3.wait(), timeout=1.0)
        await c_ov3.close()
        open_release3.set()
        try:
            await t_open3
            raise AssertionError("connect() must raise DerivAPIError('client closed') when opener fails post-close")
        except _ex_k.DerivAPIError as exc_cl3:
            assert "client closed" in str(exc_cl3)

        # 9. Transient ping errors recover cleanly + bounded outbound_log + mixed capability rejection
        err_events: list[tuple[str, dict[str, Any]]] = []
        ws_err = _KeepaliveFakeWS(idle_drop_s=None, fail_first_n_pings=1, bad_pong_once=True)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_err,
            app_ping_interval_s=0.05,
            on_event=lambda ev, fields: err_events.append((ev, fields)),
        ) as c_err:
            await _wait_until(
                lambda: c_err.stats["app_ping_errors"] >= 2 and c_err.stats["app_pings_sent"] >= 1,
                timeout_s=2.0,
            )
            assert c_err._dead is None and not c_err._background_failed.is_set()
            assert any(ev == "app_ping_failed" for ev, _ in err_events)

        ws_cap = _KeepaliveFakeWS(idle_drop_s=None)
        async with _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_cap,
            app_ping_interval_s=None,
        ) as c_cap:
            try:
                await c_cap.request_public_read({"ping": 1, "buy": "evil"})
                raise AssertionError("expected mixed ping+buy payload rejection")
            except _ex_k.ExecutorError:
                pass
            for _ in range(_ex_k.OUTBOUND_LOG_MAXLEN + 44):
                r = await c_cap.request_public_read({"ping": 1})
                assert r.get("ping") == "pong"
            assert len(c_cap.outbound_log) == _ex_k.OUTBOUND_LOG_MAXLEN, (
                f"outbound_log must stay bounded at {_ex_k.OUTBOUND_LOG_MAXLEN}, got {len(c_cap.outbound_log)}"
            )

        # 10a. Cancelling an async-with owner with keepalive enabled MUST still complete full socket & reader teardown!
        ws_ctx_c = _KeepaliveFakeWS(idle_drop_s=None)
        c_ctx_c = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_ctx_c,
            app_ping_interval_s=30.0,
        )
        ctx_entered = asyncio.Event()

        async def _use_ctx_c() -> None:
            async with c_ctx_c:
                ctx_entered.set()
                await asyncio.Event().wait()

        t_owner_c = asyncio.create_task(_use_ctx_c())
        await asyncio.wait_for(ctx_entered.wait(), timeout=1.0)
        rd_ctx_c = c_ctx_c._reader_task
        assert rd_ctx_c is not None
        t_owner_c.cancel()
        await asyncio.gather(t_owner_c, return_exceptions=True)
        assert t_owner_c.cancelled(), "expected owner task cancelled"
        assert ws_ctx_c.close_calls == 1, f"expected 1 close call on cancelled async-with exit, got {ws_ctx_c.close_calls}"
        assert rd_ctx_c.done(), "reader task leaked after cancelled async-with exit"
        assert not c_ctx_c._connected.is_set(), "connected flag stayed set after cancelled async-with exit"

        # 10a2. Cancellation delivered DURING __aexit__ while ws.close() is held open MUST finish teardown before propagating!
        for cancel_in_body in (False, True):
            aexit_hold_close = asyncio.Event()
            aexit_entered = asyncio.Event()
            ws_aexit = _KeepaliveFakeWS(idle_drop_s=None, hold_close_ev=aexit_hold_close)
            c_aexit = _ex_k.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/public",
                allow_buy=False,
                ws_opener=lambda _u: ws_aexit,
                app_ping_interval_s=30.0,
            )

            async def _use_aexit(cancel_body: bool = cancel_in_body) -> None:
                async with c_aexit:
                    aexit_entered.set()
                    if cancel_body:
                        await asyncio.Event().wait()

            t_aexit = asyncio.create_task(_use_aexit())
            try:
                await asyncio.wait_for(aexit_entered.wait(), timeout=1.0)
                if cancel_in_body:
                    t_aexit.cancel()
                await _wait_until(lambda: ws_aexit.close_calls == 1, timeout_s=1.0)
                assert not t_aexit.done() and not ws_aexit.closed
                # Deliver cancellation DURING __aexit__ while ws.close() is blocked!
                t_aexit.cancel()
                await asyncio.sleep(0.02)
                assert not t_aexit.done(), "__aexit__ abandoned in-flight socket teardown on cancellation!"
            finally:
                aexit_hold_close.set()
            await asyncio.gather(t_aexit, return_exceptions=True)
            assert t_aexit.cancelled(), f"expected owner cancelled (cancel_in_body={cancel_in_body})"
            assert ws_aexit.closed and ws_aexit.close_calls == 1, (
                f"expected single completed socket close, closed={ws_aexit.closed} calls={ws_aexit.close_calls}"
            )

        # 10b. Cancelling direct close() while joining a slow reader propagates CancelledError while shielded teardown completes!
        class _SlowCancelReaderWS(_KeepaliveFakeWS):
            async def recv(self) -> str:
                try:
                    return await super().recv()
                except asyncio.CancelledError:
                    await asyncio.shield(asyncio.sleep(0.05))
                    raise

        ws_slow_rd = _SlowCancelReaderWS(idle_drop_s=None)
        c_slow_rd = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_slow_rd,
            app_ping_interval_s=30.0,
        )
        await c_slow_rd.connect()
        rd_slow = c_slow_rd._reader_task
        assert rd_slow is not None
        t_cl_slow = asyncio.create_task(c_slow_rd.close())
        await asyncio.sleep(0.01)
        t_cl_slow.cancel()
        try:
            await t_cl_slow
            raise AssertionError("direct close() swallowed caller CancelledError while joining slow reader!")
        except asyncio.CancelledError:
            pass
        await _wait_until(lambda: rd_slow.done() and ws_slow_rd.close_calls == 1 and ws_slow_rd.closed, timeout_s=1.0)
        await c_slow_rd.close()
        assert ws_slow_rd.close_calls == 1

        # 10c. Direct opportunistic ping racing with close() holding ws.close() open MUST NEVER double-close the socket!
        rc_stall = asyncio.Event()
        rc_entered = asyncio.Event()
        rc_hold_close = asyncio.Event()
        ws_rc = _KeepaliveFakeWS(
            idle_drop_s=None,
            stall_ping_send_ev=rc_stall,
            ping_send_entered_ev=rc_entered,
            ping_cancel_cleanup_delay_s=0.25,
            hold_close_ev=rc_hold_close,
        )
        c_rc = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_rc,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        )
        await c_rc.connect()
        try:
            t_rc_ping = asyncio.create_task(
                c_rc.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25)
            )
            await asyncio.wait_for(rc_entered.wait(), timeout=1.0)
            t_rc_close = asyncio.create_task(c_rc.close())
            # Wait >60ms while ws.close() is held open so ping's 50ms cleanup calls _retire_wedged_ws concurrently!
            await asyncio.sleep(0.08)
            assert ws_rc.close_calls == 1, f"shutdown + retirement race double-closed socket: close_calls={ws_rc.close_calls}"
        finally:
            rc_hold_close.set()
        await asyncio.wait_for(t_rc_close, timeout=1.0)
        try:
            await t_rc_ping
            raise AssertionError("expected uncancelled direct ping to raise DerivAPIError('client closed')")
        except _ex_k.DerivAPIError as exc_rc_p:
            assert "client closed" in str(exc_rc_p), f"unexpected direct ping close error: {exc_rc_p}"
        assert ws_rc.close_calls == 1, f"expected single ws.close() across shutdown+retirement race, got {ws_rc.close_calls}"

        # 10c2. Fast ws.close() during 50ms ping cancel grace period MUST NOT spin _close_once() while failed pending awaits pop!
        sp_stall = asyncio.Event()
        sp_entered = asyncio.Event()
        ws_sp = _KeepaliveFakeWS(
            idle_drop_s=None,
            stall_ping_send_ev=sp_stall,
            ping_send_entered_ev=sp_entered,
            ping_cancel_cleanup_delay_s=0.12,
        )
        c_sp = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_sp,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        )
        close_once_calls = 0
        orig_close_once = c_sp._close_once

        async def _counted_close_once() -> None:
            nonlocal close_once_calls
            close_once_calls += 1
            await orig_close_once()

        c_sp._close_once = _counted_close_once  # type: ignore[method-assign]
        await c_sp.connect()
        t_sp_ping = asyncio.create_task(
            c_sp.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25)
        )
        await asyncio.wait_for(sp_entered.wait(), timeout=1.0)
        await asyncio.wait_for(c_sp.close(), timeout=1.0)
        try:
            await t_sp_ping
            raise AssertionError("expected DerivAPIError('client closed') on direct ping after fast close")
        except _ex_k.DerivAPIError as exc_sp:
            assert "client closed" in str(exc_sp), f"unexpected fast-close ping error: {exc_sp}"
        await c_sp.close()
        assert close_once_calls <= 2, f"close() spun _close_once() {close_once_calls} times during pending cleanup!"
        assert ws_sp.close_calls == 1

        # 10c3. Fast ws.close() MUST join an active opportunistic writer task before close() reports teardown complete!
        wr_stall = asyncio.Event()
        wr_entered = asyncio.Event()
        wr_release = asyncio.Event()
        wr_finished = asyncio.Event()

        class _HeldCancelPingWS(_KeepaliveFakeWS):
            async def send(self, raw: str) -> None:
                msg_w = _json_k.loads(raw)
                if "ping" in msg_w:
                    wr_entered.set()
                    try:
                        await wr_stall.wait()
                    except asyncio.CancelledError:
                        while not wr_release.is_set():
                            try:
                                await wr_release.wait()
                            except asyncio.CancelledError:
                                continue
                        wr_finished.set()
                        raise
                await super().send(raw)

        ws_wr = _HeldCancelPingWS(idle_drop_s=None)
        c_wr = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_wr,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        )
        await c_wr.connect()
        t_wr_ping = asyncio.create_task(
            c_wr.request_public_read({"ping": 1}, timeout=1.0, opportunistic=True, send_timeout_fn=lambda: 0.25)
        )
        await asyncio.wait_for(wr_entered.wait(), timeout=1.0)
        t_wr_close = asyncio.create_task(c_wr.close())
        try:
            await asyncio.sleep(0.08)
            assert ws_wr.closed and ws_wr.close_calls == 1
            assert not t_wr_close.done(), "close() returned before active opportunistic writer finished!"
        finally:
            wr_release.set()
        await asyncio.wait_for(t_wr_close, timeout=1.0)
        assert wr_finished.is_set()
        try:
            await t_wr_ping
            raise AssertionError("expected DerivAPIError('client closed') on direct ping")
        except _ex_k.DerivAPIError as exc_wr:
            assert "client closed" in str(exc_wr)
        assert ws_wr.close_calls == 1

        # 10c4. Repeated stalled opportunistic writers across reconnects MUST cap active writers & reapers at _MAX_ACTIVE_OPT_SEND_TASKS!
        cap_release = asyncio.Event()
        cap_socks: list[_KeepaliveFakeWS] = []

        class _CapStallWS(_KeepaliveFakeWS):
            async def send(self, raw: str) -> None:
                msg_c = _json_k.loads(raw)
                if "ping" in msg_c:
                    try:
                        await cap_release.wait()
                    except asyncio.CancelledError:
                        while not cap_release.is_set():
                            try:
                                await cap_release.wait()
                            except asyncio.CancelledError:
                                continue
                        raise
                await super().send(raw)

        def _open_cap_stall(_u: str) -> _CapStallWS:
            ws_n = _CapStallWS(idle_drop_s=None)
            cap_socks.append(ws_n)
            return ws_n

        c_wcap = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_open_cap_stall,
            reconnect_base_s=0.005,
            app_ping_interval_s=None,
        )
        await c_wcap.connect()
        try:
            max_cap = _ex_k._MAX_ACTIVE_OPT_SEND_TASKS
            for idx_w in range(max_cap):
                gen_i = c_wcap.generation
                try:
                    await c_wcap.request_public_read(
                        {"ping": 1}, timeout=0.5, opportunistic=True, send_timeout_fn=lambda: 0.02
                    )
                    raise AssertionError("expected stalled writer timeout")
                except _ex_k.DerivAPIError:
                    pass
                await _wait_until(lambda g=gen_i: c_wcap.generation > g and c_wcap.is_connected(), timeout_s=1.0)
            assert len(c_wcap._active_opt_send_tasks) == max_cap
            assert len(c_wcap._retired_reap_tasks) == max_cap
            # Next opportunistic ping MUST immediately skip without creating another writer or retiring the socket!
            gen_after = c_wcap.generation
            try:
                await c_wcap.request_public_read({"ping": 1}, timeout=0.5, opportunistic=True, send_timeout_fn=lambda: 0.02)
                raise AssertionError("expected opportunistic_send_skipped_busy at live writer cap")
            except _ex_k.DerivAPIError as exc_cap:
                assert "opportunistic_send_skipped_busy" in str(exc_cap), str(exc_cap)
            assert c_wcap.generation == gen_after
            assert len(c_wcap._active_opt_send_tasks) == max_cap
            assert len(c_wcap._retired_reap_tasks) == max_cap
        finally:
            cap_release.set()
            await asyncio.wait_for(c_wcap.close(), timeout=1.0)
        assert c_wcap._active_opt_send_tasks == [] and c_wcap._retired_reap_tasks == []

        # 10c5. Pending retired reapers / close tasks MUST also enforce _MAX_ACTIVE_OPT_SEND_TASKS even when live writers == 0!
        reap_hold_close = asyncio.Event()
        reap_socks: list[_KeepaliveFakeWS] = []

        class _ReapCapWS(_KeepaliveFakeWS):
            async def send(self, raw: str) -> None:
                msg_r = _json_k.loads(raw)
                if "ping" in msg_r:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        # Sleep 70ms (> 50ms cleanup budget so _retire_wedged_ws fires), then exit so live writer count returns to 0!
                        end_r = _tm_k.monotonic() + 0.07
                        while _tm_k.monotonic() < end_r:
                            try:
                                await asyncio.sleep(max(0.005, end_r - _tm_k.monotonic()))
                            except asyncio.CancelledError:
                                continue
                        raise
                await super().send(raw)

            async def recv(self) -> str:
                # Drop reader immediately once close() is invoked (while close() itself stays held on reap_hold_close)!
                while not self.closed and self.close_calls == 0:
                    try:
                        return await asyncio.wait_for(self.q.get(), timeout=0.01)
                    except asyncio.TimeoutError:
                        continue
                raise _wse_k.ConnectionClosedError(None, None)

        def _open_reap_cap(_u: str) -> _ReapCapWS:
            ws_r = _ReapCapWS(idle_drop_s=None, hold_close_ev=reap_hold_close)
            reap_socks.append(ws_r)
            return ws_r

        c_rcap = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=_open_reap_cap,
            reconnect_base_s=0.005,
            app_ping_interval_s=None,
        )
        await c_rcap.connect()
        try:
            max_cap_r = _ex_k._MAX_ACTIVE_OPT_SEND_TASKS
            for _ in range(max_cap_r):
                gen_r = c_rcap.generation
                try:
                    await c_rcap.request_public_read(
                        {"ping": 1}, timeout=0.5, opportunistic=True, send_timeout_fn=lambda: 0.015
                    )
                    raise AssertionError("expected stalled ping timeout")
                except _ex_k.DerivAPIError:
                    pass
                await _wait_until(lambda g=gen_r: c_rcap.generation > g and c_rcap.is_connected(), timeout_s=1.0)
            # Wait for all writers to exit while their socket close / reap tasks stay held open!
            await _wait_until(lambda: all(t.done() for t in c_rcap._active_opt_send_tasks), timeout_s=1.0)
            assert sum(1 for t in c_rcap._retired_reap_tasks if not t.done()) == max_cap_r
            gen_r_after = c_rcap.generation
            try:
                await c_rcap.request_public_read({"ping": 1}, timeout=0.5, opportunistic=True, send_timeout_fn=lambda: 0.02)
                raise AssertionError("expected opportunistic_send_skipped_busy at live reaper/close cap")
            except _ex_k.DerivAPIError as exc_rcap:
                assert "opportunistic_send_skipped_busy" in str(exc_rcap), str(exc_rcap)
            assert c_rcap.generation == gen_r_after
            assert sum(1 for t in c_rcap._retired_reap_tasks if not t.done()) == max_cap_r
        finally:
            reap_hold_close.set()
            await asyncio.wait_for(c_rcap.close(), timeout=1.0)
        assert c_rcap._retired_reap_tasks == []

        # 10d. Opportunistic ping invalidated by concurrent v3 reauth before writer task runs MUST NOT write to wire!
        inv_hold_bal = asyncio.Event()
        inv_hold_t1 = asyncio.Event()
        inv_hold_t2 = asyncio.Event()
        ping_verified_states: list[bool] = []

        class _ObservePingAuthWS(_KeepaliveFakeWS):
            def __init__(self, **kw: Any) -> None:
                super().__init__(**kw)
                self.client_ref: Any = None

            async def send(self, text: str) -> None:
                msg_o = _json_k.loads(text)
                if "ping" in msg_o and self.client_ref is not None:
                    ping_verified_states.append(bool(self.client_ref.is_identity_verified()))
                await super().send(text)

        ws_inv = _ObservePingAuthWS(
            idle_drop_s=None,
            account_id="VRTC123456",
            hold_balance_ev=inv_hold_bal,
            hold_time_ev=inv_hold_t1,
        )
        async with _ex_k.SotaDerivAsyncClient(
            "wss://ws.derivws.com/websockets/v3?app_id=1089",
            allow_buy=False,
            expected_account_id="VRTC123456",
            ws_opener=lambda _u: ws_inv,
            app_ping_interval_s=None,
        ) as c_inv:
            ws_inv.client_ref = c_inv
            t_inv_h = asyncio.create_task(
                c_inv.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp", timeout=2.0)
            )
            await _wait_until(lambda: sum(1 for m in ws_inv.sent_msgs if "balance" in m) == 1, timeout_s=1.0)
            t_inv_s = asyncio.create_task(
                c_inv.establish_identity(account_id="VRTC123456", account_mode="demo", transport_kind="options_otp", timeout=2.0)
            )
            await asyncio.sleep(0.01)
            inv_hold_bal.set()
            await _wait_until(lambda: sum(1 for m in ws_inv.sent_msgs if "time" in m) == 1, timeout_s=1.0)
            ws_inv.hold_time_ev = inv_hold_t2
            inv_hold_t1.set()
            await t_inv_h
            await _wait_until(lambda: sum(1 for m in ws_inv.sent_msgs if "time" in m) == 2, timeout_s=1.0)
            assert c_inv.is_identity_verified() and c_inv._identity_lock.locked()
            # Schedule v3_authorize reauth AND mutate caller's payload dict AFTER initial check and BEFORE _do_opt_send runs!
            t_inv_reauth_box: list[asyncio.Task[Any]] = []
            mutable_ping_payload: dict[str, Any] = {"ping": 1}
            orig_val_inv = c_inv._validate_send_capability
            ping_val_calls = 0

            def _spy_val_inv(send_class: str, payload: dict[str, Any], *, expected_generation: int | None = None) -> None:
                nonlocal ping_val_calls
                orig_val_inv(send_class, payload, expected_generation=expected_generation)
                if send_class == "public_read" and "ping" in payload:
                    ping_val_calls += 1
                    if ping_val_calls == 1:
                        # Mutate caller dict to ticks AND start reauth before _do_opt_send executes!
                        mutable_ping_payload.clear()
                        mutable_ping_payload["ticks"] = "frxUSDJPY"
                        t_inv_reauth_box.append(
                            asyncio.create_task(
                                c_inv.establish_identity(
                                    account_id="VRTC123456",
                                    account_mode="demo",
                                    transport_kind="v3_authorize",
                                    pat="tok_inv",
                                    timeout=2.0,
                                )
                            )
                        )

            c_inv._validate_send_capability = _spy_val_inv  # type: ignore[method-assign]
            t_inv_ping = asyncio.create_task(
                c_inv.request_public_read(mutable_ping_payload, timeout=1.0, opportunistic=True)
            )
            await _wait_until(lambda: len(t_inv_reauth_box) == 1, timeout_s=1.0)
            await asyncio.sleep(0.02)
            inv_hold_t2.set()
            r_inv_p, r_inv_s, r_inv_r = await asyncio.gather(
                t_inv_ping, t_inv_s, t_inv_reauth_box[0], return_exceptions=True
            )
            assert ping_val_calls == 1, f"expected initial check to pass and writer-task recheck to fail, got {ping_val_calls}"
            assert ping_verified_states == [], (
                f"opportunistic ping wrote while unverified! states={ping_verified_states}"
            )
            assert isinstance(r_inv_p, _ex_k.ExecutorError), (
                f"expected opportunistic ping rejected by writer-task recheck, got {r_inv_p!r}"
            )
            assert isinstance(r_inv_s, _ex_k.ExecutorError)
            assert isinstance(r_inv_r, int) and r_inv_r > 0 and c_inv.is_identity_verified()

        # 10e. Silence watchdog closing socket mid-handshake racing with client.close() MUST NOT double-close & preserves code=1011!
        wd_hold_close = asyncio.Event()
        ws_wd = _KeepaliveFakeWS(idle_drop_s=None, hold_close_ev=wd_hold_close)
        c_wd = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_wd,
            silence_timeout_s=0.06,
            reconnect_max_attempts=0,
            app_ping_interval_s=None,
        )
        await c_wd.connect()
        try:
            await c_wd.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            await _wait_until(lambda: ws_wd.close_calls == 1, timeout_s=1.0)
            assert ws_wd.close_kwargs_log == [{"code": 1011, "reason": "silence watchdog"}], (
                f"unexpected watchdog close kwargs: {ws_wd.close_kwargs_log}"
            )
            t_wd_close = asyncio.create_task(c_wd.close())
            await asyncio.sleep(0.03)
            assert ws_wd.close_calls == 1, f"watchdog + close() race double-closed socket: {ws_wd.close_calls}"
        finally:
            wd_hold_close.set()
        await asyncio.wait_for(t_wd_close, timeout=1.0)
        assert ws_wd.close_calls == 1 and ws_wd.closed

    asyncio.run(_run_all())

    # 10a3. Runner shutdown cancelling both an orphaned __aexit__ owner AND _close_task MUST NOT spin!
    async def _run_shutdown_no_spin() -> None:
        cl_started = asyncio.Event()
        never_ev = asyncio.Event()
        ws_shut = _KeepaliveFakeWS(idle_drop_s=None, hold_close_ev=never_ev)

        async def _orphaned_owner() -> None:
            async with _ex_k.SotaDerivAsyncClient(
                "wss://api.derivws.com/trading/v1/options/ws/public",
                allow_buy=False,
                ws_opener=lambda _u: ws_shut,
                app_ping_interval_s=30.0,
            ):
                pass

        asyncio.create_task(_orphaned_owner())
        await _wait_until(lambda: ws_shut.close_calls == 1, timeout_s=1.0)
        cl_started.set()
        assert cl_started.is_set()

    t_shut0 = _tm_k.monotonic()
    asyncio.run(_run_shutdown_no_spin())
    assert (_tm_k.monotonic() - t_shut0) < 2.0, "runner shutdown hung in __aexit__ after _close_task cancellation!"

    # 10a4. Runner shutdown cancelling _close_task while joining a reader in cancellation cleanup MUST NOT lose cancel or hang!
    async def _run_early_reader_shutdown() -> tuple[Any, Any, Any]:
        rd_started = asyncio.Event()
        rd_in_cleanup = asyncio.Event()

        class _EarlyShutWS(_KeepaliveFakeWS):
            async def recv(self) -> str:
                rd_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    rd_in_cleanup.set()
                    await asyncio.Event().wait()
                return ""

            async def close(self, *a: Any, **kw: Any) -> None:
                self.close_calls += 1
                await asyncio.Event().wait()

        ws_es = _EarlyShutWS(idle_drop_s=None)
        c_es = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_es,
            app_ping_interval_s=30.0,
        )

        async def _es_owner() -> None:
            async with c_es:
                await rd_started.wait()

        t_es = asyncio.create_task(_es_owner())
        await asyncio.wait_for(rd_in_cleanup.wait(), timeout=1.0)
        assert not t_es.done() and c_es._close_task is not None and not c_es._close_task.done() and ws_es.close_calls == 0
        return c_es, t_es, ws_es

    t_es0 = _tm_k.monotonic()
    c_es_done, t_es_done, ws_es_done = asyncio.run(_run_early_reader_shutdown())
    assert (_tm_k.monotonic() - t_es0) < 2.0, "runner shutdown hung while joining reader cancellation cleanup!"
    assert c_es_done._close_task is not None and c_es_done._close_task.cancelled()
    assert t_es_done.cancelled() and ws_es_done.close_calls == 0

    # 10a5. Real pinned websockets PausedTransport during runner shutdown MUST bound close drain & abort transport!
    from websockets.asyncio.client import ClientConnection as _WsClientConn
    from websockets.client import ClientProtocol as _WsClientProto
    from websockets.protocol import State as _WsState
    from websockets.uri import parse_uri as _ws_parse_uri

    async def _run_paused_ws_shutdown() -> tuple[list[bool], asyncio.Task[Any], Any]:
        p_url = "wss://api.derivws.com/trading/v1/options/ws/public"
        p_aborted: list[bool] = []
        p_owner_box: list[asyncio.Task[Any]] = []

        class _PausedTransport(asyncio.Transport):
            def is_closing(self) -> bool:
                return False

            def pause_reading(self) -> None:
                pass

            def resume_reading(self) -> None:
                pass

            def set_write_buffer_limits(self, high: int | None = None, low: int | None = None) -> None:
                pass

            def write_eof(self) -> None:
                pass

            def can_write_eof(self) -> bool:
                return True

            def close(self) -> None:
                pass

            def write(self, data: bytes | bytearray | memoryview) -> None:
                if p_owner_box:
                    asyncio.get_running_loop().call_later(0.05, p_owner_box[0].cancel)

            def abort(self) -> None:
                p_aborted.append(True)

        ws_p = _WsClientConn(_WsClientProto(_ws_parse_uri(p_url), state=_WsState.OPEN), ping_interval=None, close_timeout=0.02)
        ws_p.connection_made(_PausedTransport())
        ws_p.pause_writing()
        c_p = _ex_k.SotaDerivAsyncClient(p_url, allow_buy=False, ws_opener=lambda _u: ws_p)
        p_ready = asyncio.Event()

        async def _p_owner() -> None:
            async with c_p:
                p_ready.set()
                await asyncio.Event().wait()

        t_p_own = asyncio.create_task(_p_owner())
        p_owner_box.append(t_p_own)
        await asyncio.wait_for(p_ready.wait(), timeout=1.0)
        return p_aborted, t_p_own, ws_p

    t_p0 = _tm_k.monotonic()
    p_aborted_res, t_p_own_res, ws_p_res = asyncio.run(_run_paused_ws_shutdown())
    assert (_tm_k.monotonic() - t_p0) < 1.0, "paused transport runner shutdown exceeded bound!"
    assert p_aborted_res == [True] and t_p_own_res.cancelled() and len(ws_p_res.drain_waiters) == 0

    # 10a6. Runner shutdown while close() joins app_ping writer cleanup MUST NOT spawn post-snapshot retire/reap tasks!
    async def _run_ping_shutdown_no_orphans() -> Any:
        pg_entered = asyncio.Event()
        pg_in_cleanup = asyncio.Event()

        class _PingShutWS(_KeepaliveFakeWS):
            async def send(self, raw: str) -> None:
                msg_ps = _json_k.loads(raw)
                if "ping" in msg_ps:
                    pg_entered.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        pg_in_cleanup.set()
                        await asyncio.Event().wait()
                await super().send(raw)

        ws_ps = _PingShutWS(idle_drop_s=None)
        c_ps = _ex_k.SotaDerivAsyncClient(
            "wss://api.derivws.com/trading/v1/options/ws/public",
            allow_buy=False,
            ws_opener=lambda _u: ws_ps,
            app_ping_interval_s=0.02,
        )
        await c_ps.connect()
        await asyncio.wait_for(pg_entered.wait(), timeout=1.0)
        asyncio.create_task(c_ps.close())
        await asyncio.wait_for(pg_in_cleanup.wait(), timeout=1.0)
        return c_ps

    c_ps_done = asyncio.run(_run_ping_shutdown_no_orphans())
    assert c_ps_done._ws_close_tasks == [], f"orphan ws_close_tasks spawned during closing: {c_ps_done._ws_close_tasks}"
    assert c_ps_done._retired_reap_tasks == [], f"orphan retired_reap_tasks spawned during closing: {c_ps_done._retired_reap_tasks}"
    assert _ex_k.APP_PING_INTERVAL_S == 30.0, f"unexpected APP_PING_INTERVAL_S={_ex_k.APP_PING_INTERVAL_S}"


def test_dual_redundant_public_tick_slots() -> None:
    """Verify dual staggered redundant public tick readers: zero-gap rollover, single-drop survival, tick rescue, dual-loss repair, and MarketIsClosed coherence."""
    import asyncio
    import json as _json_d
    import os as _os_d
    import shutil as _shutil_d
    import sqlite3 as _sq_d
    import time as _tm_d
    import websockets.exceptions as _wse_d
    import pyarrow as _pa_d
    import pyarrow.parquet as _pq_d
    import deriv_sota_executor as _ex_d
    import sota_rolling_runtime as _srr_d

    # 0. Production default MUST be 2 staggered redundant slots so systemd units pick it up automatically.
    parsed_def = _ex_d.build_parser().parse_args([])
    assert parsed_def.public_tick_slots == 2 and _ex_d.PUBLIC_TICK_REDUNDANT_SLOTS == 2
    assert _ex_d.PUBLIC_SLOT_MAX_LIFETIME_S == 2700.0
    assert _ex_d.PUBLIC_SLOT_INITIAL_STAGGER_S == 1350.0

    def _build_5book_dual_fixture(root: Path, base_ep: int) -> tuple[Any, Path, Path, Path, Path, Path, Path, str]:
        f_home = root / "home"
        f_home.mkdir()
        f_repo = root / "repo"
        src_root = Path(__file__).resolve().parent.parent
        _shutil_d.copytree(src_root / "books", f_repo / "books")
        (f_repo / "deriv_data" / "runtime").mkdir(parents=True)
        v_root = f_repo / "deriv_data" / "runtime" / "rolling_vintages"
        log_d = f_repo / "logs" / "sota_runtime"
        log_d.mkdir(parents=True)
        tick_d = f_repo / "deriv_data" / "sota_ticks_1s"
        tick_d.mkdir(parents=True)
        acct = "DMO77889900"
        rcpt = f_home / "cred_receipt.json"
        rcpt.write_text(
            _json_d.dumps(
                {
                    "schema": "sota-credential-isolation-receipt/v1",
                    "account_id": acct,
                    "account_mode": "demo",
                    "legacy_credentials_revoked": True,
                    "attested_by": "test",
                    "attested_utc": "2026-11-20T00:00:00Z",
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        bid4 = "USDJPY.sota_roll14d_m60_up.v1"
        bid5 = _ex_d.AUDNZD_5BOOK_ID
        t_c3 = base_ep - 7200
        t_c4 = base_ep - 3600
        pol = _srr_d.load_rolling_policy(bid4, repo_root=f_repo, allow_demo_canary=True)
        tr = _stage_test_rolling_vintage(v_root / bid4, pol, sched_ep=t_c3, pub_ep=t_c3 + 30, seed=11, trusted_root=f_repo)
        q_db = f_repo / "deriv_data" / "runtime" / "sota_trade_queue_demo.sqlite"
        c_q = _create_bound_v3_test_db(q_db, acct)
        _srr_d.verify_and_update_rolling_watermark(c_q, book_id=bid4, policy_content_id=pol.content_id, transitions=[tr], now_epoch=t_c3 + 60, persist=True)
        c_q.commit()
        c_q.close()
        orig_unow = _ex_d.utc_now
        orig_tm_s = _tm_d.time
        try:
            _ex_d.utc_now = lambda: datetime.fromtimestamp(base_ep - 60, tz=timezone.utc)  # type: ignore[assignment]
            _tm_d.time = lambda: float(base_ep - 60)  # type: ignore[assignment]
            c3_iso = datetime.fromtimestamp(t_c3, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            c4_iso = datetime.fromtimestamp(t_c4, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            anc_iso = datetime.fromtimestamp(t_c4 + 300, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            smk_iso = datetime.fromtimestamp(base_ep - 1800, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _ex_d.seal_3book_cohort_cutoff(queue_db=q_db, account_id=acct, account_mode="demo", cutoff_utc=c3_iso, reason="dual_c3", receipt_path=rcpt, pw_home=f_home)
            _ex_d.seal_4book_cohort_cutoff(queue_db=q_db, account_id=acct, account_mode="demo", cutoff_utc=c4_iso, reason="dual_c4", receipt_path=rcpt, pw_home=f_home)
            _ex_d.register_cohort_anchor(queue_db=q_db, account_id=acct, account_mode="demo", book_id=bid5, cohort_start_utc=anc_iso, venue_time_epoch=t_c4, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home)
            sm_path = root / "sm_dual.json"
            sm_props = [
                {
                    "book_id": b_i,
                    "pair": "AUDNZD" if b_i == bid5 else "USDJPY",
                    "horizon_minutes": 15 if "m15" in b_i else (30 if "m30" in b_i else 60),
                    "side": "UP",
                    "ask": 1.0,
                    "payout": 1.82,
                    "payout_whole_cents_ok": True,
                    "gate_passed_at_floor": True,
                    "smoke_passed": True,
                }
                for b_i in _ex_d.PHASE1_5BOOK_ORDERED_BOOK_IDS
            ]
            sm_path.write_text(
                _json_d.dumps(
                    {
                        "schema": "deriv-sota-vps-preflight/v1",
                        "captured_utc": smk_iso,
                        "account_mode": "demo",
                        "reconciliation_only": False,
                        "passed": True,
                        "checks": [
                            {
                                "check": "phase1_runtime_config",
                                "passed": True,
                                "account_id_sha256": _ex_d.redact_account_id(acct),
                                "book_ids": list(_ex_d.PHASE1_5BOOK_ORDERED_BOOK_IDS),
                            },
                            {"check": "network_proposal_smoke", "passed": True, "proposals": sm_props},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            _ex_d.record_5book_activation(queue_db=q_db, account_id=acct, account_mode="demo", smoke_receipt_path=sm_path, receipt_path=rcpt, repo_root=f_repo, pw_home=f_home, now_epoch=base_ep - 30)
        finally:
            _ex_d.utc_now = orig_unow  # type: ignore[assignment]
            _tm_d.time = orig_tm_s  # type: ignore[assignment]
        seed_ep = np.arange(base_ep - 1650 * 60, base_ep - 5, 60, dtype=np.int64)
        for p in sorted(set(list(_ex_d.MAJORS) + ["AUDNZD"])):
            px0 = 155.0 if p == "USDJPY" else 1.10
            _pq_d.write_table(
                _pa_d.table({"epoch": seed_ep, "price": np.full(len(seed_ep), px0, dtype=np.float64)}),
                tick_d / f"{p}_ticks.parquet",
            )
        args = _ex_d.build_parser().parse_args([
            "--run", "--phase1-policy", "--require-explicit-book-ids", "--enforce-5book-cutover",
            "--account-mode", "demo", "--book-ids", ",".join(_ex_d.PHASE1_5BOOK_ORDERED_BOOK_IDS),
            "--rolling-vintage-dir", str(v_root),
            "--max-open-contracts", "5", "--max-usd-factor-open", "4", "--max-jpy-factor-open", "4",
            "--tick-feed-mode", "integrated", "--tick-store-dir", str(tick_d),
            "--stake", "1.0", "--queue-db", str(q_db), "--log-dir", str(log_d),
            "--credential-isolation-receipt", str(rcpt), "--duration-seconds", "1.0",
        ])
        assert args.public_tick_slots == 2
        return args, f_home, f_repo, q_db, log_d, tick_d, v_root, acct

    class _DualAuthWS:
        def __init__(self, acct: str, wall_ref: list[float]) -> None:
            self.acct = acct
            self.wall_ref = wall_ref
            self.inbox: asyncio.Queue[str] = asyncio.Queue()
            self.closed = False

        async def send(self, text: str) -> None:
            req = _json_d.loads(text)
            rid = req["req_id"]
            if "balance" in req:
                await self.inbox.put(_json_d.dumps({"req_id": rid, "balance": {"loginid": self.acct, "currency": "USD", "is_virtual": 1, "balance": 1000.0}}))
            elif "time" in req:
                await self.inbox.put(_json_d.dumps({"req_id": rid, "time": int(self.wall_ref[0])}))
            elif "ping" in req:
                await self.inbox.put(_json_d.dumps({"msg_type": "ping", "ping": "pong", "req_id": rid}))
            elif "portfolio" in req:
                await self.inbox.put(_json_d.dumps({"req_id": rid, "portfolio": {"contracts": []}}))
            elif "proposal" in req:
                await self.inbox.put(_json_d.dumps({"req_id": rid, "proposal": {"id": "p-dual", "ask_price": 1.0, "payout": 1.82}}))
            elif "buy" in req:
                await self.inbox.put(_json_d.dumps({"req_id": rid, "buy": {"contract_id": 555001, "buy_price": 1.0, "payout": 1.82}}))

        async def recv(self) -> str:
            if self.closed:
                raise _wse_d.ConnectionClosedError(None, None)
            item = await self.inbox.get()
            if isinstance(item, Exception):
                raise item
            return item

        async def close(self, *a: Any, **kw: Any) -> None:
            self.closed = True
            self.inbox.put_nowait(_wse_d.ConnectionClosedError(None, None))  # type: ignore[arg-type]

    class _DualPubWS:
        def __init__(
            self,
            conn_id: int,
            wall_ref: list[float],
            hist_log: list[tuple[int, str, int, int]],
            *,
            fail_connect: bool = False,
            close_core_on_sub: bool = False,
            close_audnzd_on_sub: bool = False,
            omit_first_live_tick: bool = False,
            malformed_initial_tick: bool = False,
            hold_sub_sym: str | None = None,
            hold_sub_ev: asyncio.Event | None = None,
            sub_held_ev: asyncio.Event | None = None,
            hold_hist_ev: asyncio.Event | None = None,
            hist_entered_ev: asyncio.Event | None = None,
            rate_limit_audnzd_once: bool = False,
            malformed_audnzd_hist: bool = False,
            bool_unequal_audnzd_hist: bool = False,
            malformed_sub_shape: bool = False,
            omit_initial_tick_field: bool = False,
            omit_audnzd_reprobe_tick: bool = False,
            stale_audnzd_reprobe_offset_s: int = 0,
            close_audnzd_on_hist: bool = False,
            fail_audnzd_reprobe_code: str | None = None,
            initial_quote_override: dict[str, tuple[int, float]] | None = None,
            history_cap_epoch: int | None = None,
            pre_ack_ticks: dict[str, list[tuple[int, float]]] | None = None,
            omit_hist_epochs: set[int] | None = None,
            empty_hist_syms: set[str] | None = None,
            reprobe_pre_ack_ticks: dict[str, list[tuple[int, float]]] | None = None,
            reprobe_ack_override: dict[str, tuple[int, float]] | None = None,
        ) -> None:
            self.conn_id = conn_id
            self.wall_ref = wall_ref
            self.hist_log = hist_log
            self.fail_connect = fail_connect
            self.close_core_on_sub = close_core_on_sub
            self.close_audnzd_on_sub = close_audnzd_on_sub
            self.omit_first_live_tick = omit_first_live_tick
            self.malformed_initial_tick = malformed_initial_tick
            self.hold_sub_sym = hold_sub_sym
            self.hold_sub_ev = hold_sub_ev
            self.sub_held_ev = sub_held_ev
            self.hold_hist_ev = hold_hist_ev
            self.hist_entered_ev = hist_entered_ev
            self.rate_limit_audnzd_once = rate_limit_audnzd_once
            self.malformed_audnzd_hist = malformed_audnzd_hist
            self.bool_unequal_audnzd_hist = bool_unequal_audnzd_hist
            self.malformed_sub_shape = malformed_sub_shape
            self.omit_initial_tick_field = omit_initial_tick_field
            self.omit_audnzd_reprobe_tick = omit_audnzd_reprobe_tick
            self.stale_audnzd_reprobe_offset_s = stale_audnzd_reprobe_offset_s
            self.close_audnzd_on_hist = close_audnzd_on_hist
            self.fail_audnzd_reprobe_code = fail_audnzd_reprobe_code
            self.initial_quote_override = initial_quote_override or {}
            self.history_cap_epoch = history_cap_epoch
            self.pre_ack_ticks = pre_ack_ticks or {}
            self.omit_hist_epochs = omit_hist_epochs or set()
            self.empty_hist_syms = empty_hist_syms or set()
            self.reprobe_pre_ack_ticks = reprobe_pre_ack_ticks or {}
            self.reprobe_ack_override = reprobe_ack_override or {}
            self._audnzd_rl_fired = False
            self._audnzd_sub_count = 0
            self.inbox: asyncio.Queue[Any] = asyncio.Queue()
            self.sub_ids: dict[str, str] = {}
            self.forgets: list[str] = []
            self.closed = False
            self.close_calls = 0

        async def push_tick(self, sym: str, epoch: Any, quote: Any, *, advance_wall: bool = True) -> None:
            if advance_wall and isinstance(epoch, int) and not isinstance(epoch, bool) and epoch < (1 << 40):
                self.wall_ref[0] = max(self.wall_ref[0], float(epoch))
            sid = self.sub_ids.get(sym)
            if sid and not self.closed:
                await self.inbox.put(_json_d.dumps({"subscription": {"id": sid}, "tick": {"epoch": epoch, "quote": quote, "symbol": sym}}))

        async def push_error(self, sym: str, code: str, message: str) -> None:
            sid = self.sub_ids.get(sym)
            if sid and not self.closed:
                await self.inbox.put(_json_d.dumps({"subscription": {"id": sid}, "error": {"code": code, "message": message}}))

        def force_drop(self) -> None:
            self.closed = True
            self.inbox.put_nowait(_wse_d.ConnectionClosedError(None, None))

        def queue_drop(self) -> None:
            """Deliver already-queued frames first, then drop the socket immediately on the next recv()."""
            self.inbox.put_nowait(_wse_d.ConnectionClosedError(None, None))

        async def send(self, text: str) -> None:
            if self.closed:
                raise _wse_d.ConnectionClosedError(None, None)
            req = _json_d.loads(text)
            rid = req["req_id"]
            if "ping" in req:
                await self.inbox.put(_json_d.dumps({"msg_type": "ping", "ping": "pong", "req_id": rid}))
                return
            if "forget" in req:
                self.forgets.append(str(req["forget"]))
                await self.inbox.put(_json_d.dumps({"msg_type": "forget", "forget": 1, "req_id": rid}))
                return
            if "ticks" in req:
                sym = str(req["ticks"])
                if self.hold_sub_sym == sym and self.hold_sub_ev is not None:
                    if self.sub_held_ev is not None:
                        self.sub_held_ev.set()
                    await self.hold_sub_ev.wait()
                    if self.closed:
                        raise _wse_d.ConnectionClosedError(None, None)
                if self.close_core_on_sub and sym == "frxUSDJPY":
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "error": {"code": "MarketIsClosed", "message": "This market is presently closed."}}))
                    return
                if self.close_audnzd_on_sub and sym == "frxAUDNZD":
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "error": {"code": "MarketIsClosed", "message": "This market is presently closed."}}))
                    return
                if self.rate_limit_audnzd_once and sym == "frxAUDNZD" and not self._audnzd_rl_fired and sym in self.sub_ids:
                    self._audnzd_rl_fired = True
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "error": {"code": "RateLimit", "message": "rate limit"}}))
                    return
                if self.fail_audnzd_reprobe_code and sym == "frxAUDNZD" and self._audnzd_sub_count >= 1:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "error": {"code": self.fail_audnzd_reprobe_code, "message": "reprobe fatal error"}}))
                    return
                if sym == "frxAUDNZD":
                    self._audnzd_sub_count += 1
                if self.malformed_sub_shape and sym == "frxUSDJPY":
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "subscription": ["malformed"]}))
                    return
                sid = (
                    f"dsub-{self.conn_id}-{sym}-{self._audnzd_sub_count}"
                    if (sym == "frxAUDNZD" and self._audnzd_sub_count >= 2 and sym in self.reprobe_pre_ack_ticks)
                    else f"dsub-{self.conn_id}-{sym}"
                )
                self.sub_ids[sym] = sid
                if (self.omit_initial_tick_field and sym == "frxUSDJPY") or (
                    self.omit_audnzd_reprobe_tick and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2
                ):
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "subscription": {"id": sid}}))
                    return
                if sym in self.reprobe_ack_override and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2:
                    ep_now, px_now = self.reprobe_ack_override[sym]
                elif sym in self.initial_quote_override:
                    ep_now, px_now = self.initial_quote_override[sym]
                else:
                    ep_now = int(self.wall_ref[0])
                    if self.stale_audnzd_reprobe_offset_s and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2:
                        ep_now = ep_now - int(self.stale_audnzd_reprobe_offset_s)
                    px_now = None if (self.malformed_initial_tick and sym == "frxUSDJPY") else (155.0 if sym == "frxUSDJPY" else 1.10)
                if sym in self.reprobe_pre_ack_ticks and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2:
                    for pre_ep, pre_px in self.reprobe_pre_ack_ticks[sym]:
                        await self.inbox.put(_json_d.dumps({"subscription": {"id": sid}, "tick": {"epoch": pre_ep, "quote": pre_px, "symbol": sym}}))
                elif sym in self.pre_ack_ticks:
                    for pre_ep, pre_px in self.pre_ack_ticks[sym]:
                        await self.inbox.put(_json_d.dumps({"subscription": {"id": sid}, "tick": {"epoch": pre_ep, "quote": pre_px, "symbol": sym}}))
                if self.omit_first_live_tick:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "subscription": {"id": sid}, "tick": {"epoch": ep_now + 1, "quote": px_now, "symbol": sym}}))
                else:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "subscription": {"id": sid}, "tick": {"epoch": ep_now, "quote": px_now, "symbol": sym}}))
                return
            if "ticks_history" in req:
                if self.hold_hist_ev is not None:
                    if self.hist_entered_ev is not None:
                        self.hist_entered_ev.set()
                    await self.hold_hist_ev.wait()
                    if self.closed:
                        raise _wse_d.ConnectionClosedError(None, None)
                sym = str(req["ticks_history"])
                st = int(req["start"])
                en = int(req["end"])
                self.hist_log.append((self.conn_id, sym, st, en))
                if sym in self.empty_hist_syms:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "history": {"times": [], "prices": []}}))
                    return
                if self.close_audnzd_on_hist and sym == "frxAUDNZD":
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "error": {"code": "MarketIsClosed", "message": "This market is presently closed."}}))
                    return
                if self.malformed_audnzd_hist and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "history": {"times": [None], "prices": [1.10]}}))
                    return
                if self.bool_unequal_audnzd_hist and sym == "frxAUDNZD" and self._audnzd_sub_count >= 2:
                    await self.inbox.put(_json_d.dumps({"req_id": rid, "history": {"times": [st, st + 1], "prices": [True]}}))
                    return
                en_eff = min(en, int(self.history_cap_epoch)) if self.history_cap_epoch is not None else en
                ts_out = [t for t in range(st, en_eff + 1, 15) if t not in self.omit_hist_epochs] if en_eff >= st else []
                px_val = 155.0 if sym == "frxUSDJPY" else 1.10
                await self.inbox.put(_json_d.dumps({"req_id": rid, "history": {"times": ts_out, "prices": [px_val] * len(ts_out)}}))

        async def recv(self) -> str:
            if self.closed:
                raise _wse_d.ConnectionClosedError(None, None)
            item = await self.inbox.get()
            if isinstance(item, Exception):
                self.closed = True
                raise item
            return str(item)

        async def close(self, *a: Any, **kw: Any) -> None:
            self.close_calls += 1
            self.closed = True
            self.inbox.put_nowait(_wse_d.ConnectionClosedError(None, None))

    def _run_dual_scenario(
        base_ep: int,
        ws_factory: Any,
        driver: Any,
        *,
        max_life_s: float = 0.28,
        stagger_s: float = 0.14,
        shadow_backoff_s: float = 0.04,
        duration_s: float = 2.0,
        reconcile_hook: Any = None,
        expect_error: bool = False,
        expect_error_substr: str | None = None,
        public_tick_slots: int = 2,
        pub_clients_out: list[Any] | None = None,
        wall_start_offset_s: float = 0.0,
        clear_seed_pairs: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[_DualPubWS], list[tuple[int, str, int, int]], dict[int, float]]:
        with tempfile.TemporaryDirectory() as td:
            args, f_home, f_repo, q_db, log_d, tick_d, v_root, acct = _build_5book_dual_fixture(Path(td), base_ep)
            for csp in (clear_seed_pairs or ()):
                (tick_d / f"{csp}_ticks.parquet").unlink(missing_ok=True)
            args.duration_seconds = duration_s
            args.public_tick_slots = public_tick_slots
            wall_ref = [float(base_ep) + float(wall_start_offset_s)]
            pub_ws_all: list[_DualPubWS] = []
            hist_log: list[tuple[int, str, int, int]] = []
            orig_cls = _ex_d.SotaDerivAsyncClient
            orig_reconcile = _ex_d.SotaTradeExecutor.reconcile_open_contracts

            class _DualInjClient(orig_cls):  # type: ignore[valid-type, misc]
                def __init__(self, url: str = _ex_d.PUBLIC_WS_URL, **kw: Any) -> None:
                    is_pub_c = (url == _ex_d.PUBLIC_WS_URL)
                    if is_pub_c:
                        opened_once = [False]

                        def _open_p(_u: str) -> Any:
                            if opened_once[0]:
                                raise _ex_d.DerivAPIError("old slot dropped; awaiting replacement")
                            opened_once[0] = True
                            cid = len(pub_ws_all) + 1
                            ws_p = ws_factory(cid, wall_ref, hist_log)
                            pub_ws_all.append(ws_p)
                            if ws_p.fail_connect:
                                ws_p.closed = True
                                raise _ex_d.DerivAPIError("simulated shadow connect error")
                            return ws_p

                        kw["ws_opener"] = _open_p
                        kw["reconnect_base_s"] = 0.05
                    else:
                        kw["ws_opener"] = lambda _u: _DualAuthWS(acct, wall_ref)
                    super().__init__(url=url, **kw)
                    if is_pub_c and pub_clients_out is not None:
                        pub_clients_out.append(self)

            orig_t = _tm_d.time
            orig_attrs = {
                "SotaDerivAsyncClient": _ex_d.SotaDerivAsyncClient,
                "request_authenticated_ws_url": _ex_d.request_authenticated_ws_url,
                "assert_non_us_deriv_host": _ex_d.assert_non_us_deriv_host,
                "canonical_pw_home": _ex_d.canonical_pw_home,
                "canonical_sota_queue_path": _ex_d.canonical_sota_queue_path,
                "canonical_rolling_vintage_root": _ex_d.canonical_rolling_vintage_root,
                "LEXICAL_REPO_ROOT": _ex_d.LEXICAL_REPO_ROOT,
                "HISTORY_REQUEST_SPACING_S": _ex_d.HISTORY_REQUEST_SPACING_S,
                "LOOP_SLEEP_S": _ex_d.LOOP_SLEEP_S,
                "PUBLIC_SLOT_MAX_LIFETIME_S": _ex_d.PUBLIC_SLOT_MAX_LIFETIME_S,
                "PUBLIC_SLOT_INITIAL_STAGGER_S": _ex_d.PUBLIC_SLOT_INITIAL_STAGGER_S,
                "PUBLIC_SHADOW_REDIAL_BACKOFF_S": _ex_d.PUBLIC_SHADOW_REDIAL_BACKOFF_S,
                "MARKET_CLOSED_FALLBACK_PROBE_S": _ex_d.MARKET_CLOSED_FALLBACK_PROBE_S,
                "MARKET_CLOSED_REOPEN_RETRY_S": _ex_d.MARKET_CLOSED_REOPEN_RETRY_S,
            }
            orig_env = {k: _os_d.environ.get(k) for k in ("DERIV_ACCOUNT_ID", "DERIV_APP_ID", "DERIV_PAT")}
            saved_usdjpy_map: dict[int, float] = {}
            caught_exc: BaseException | None = None
            try:
                _os_d.environ["DERIV_ACCOUNT_ID"] = acct
                _os_d.environ["DERIV_APP_ID"] = "1089"
                _os_d.environ["DERIV_PAT"] = "dummy-pat"
                _tm_d.time = lambda: float(wall_ref[0])  # type: ignore[assignment]
                _ex_d.SotaDerivAsyncClient = _DualInjClient  # type: ignore[misc]
                if reconcile_hook is not None:
                    async def _wrapped_rec(self_e: Any, conn_e: Any) -> Any:
                        await reconcile_hook(wall_ref, pub_ws_all)
                        return await orig_reconcile(self_e, conn_e)
                    _ex_d.SotaTradeExecutor.reconcile_open_contracts = _wrapped_rec  # type: ignore[method-assign]
                _ex_d.request_authenticated_ws_url = lambda _e, _m, timeout=10.0: ("wss://api.derivws.com/trading/v1/options/ws/demo?otp=t", "options_otp")  # type: ignore[assignment]
                _ex_d.assert_non_us_deriv_host = lambda *a, **kw: None  # type: ignore[assignment]
                _ex_d.canonical_pw_home = lambda: f_home  # type: ignore[assignment]
                _ex_d.canonical_sota_queue_path = lambda _m, repo_root=None: q_db  # type: ignore[assignment]
                _ex_d.canonical_rolling_vintage_root = lambda repo_root=None: v_root  # type: ignore[assignment]
                _ex_d.LEXICAL_REPO_ROOT = f_repo  # type: ignore[misc]
                _ex_d.HISTORY_REQUEST_SPACING_S = 0.0  # type: ignore[misc]
                _ex_d.LOOP_SLEEP_S = 0.015  # type: ignore[misc]
                _ex_d.PUBLIC_SLOT_MAX_LIFETIME_S = max_life_s  # type: ignore[misc]
                _ex_d.PUBLIC_SLOT_INITIAL_STAGGER_S = stagger_s  # type: ignore[misc]
                _ex_d.PUBLIC_SHADOW_REDIAL_BACKOFF_S = shadow_backoff_s  # type: ignore[misc]
                _ex_d.MARKET_CLOSED_FALLBACK_PROBE_S = 0.05  # type: ignore[misc]
                _ex_d.MARKET_CLOSED_REOPEN_RETRY_S = 0.05  # type: ignore[misc]

                async def _go() -> None:
                    nonlocal caught_exc
                    loop_t = asyncio.create_task(_ex_d.run_integrated_vps_loop(args))
                    try:
                        await driver(loop_t, wall_ref, pub_ws_all, hist_log, log_d)
                    finally:
                        if not loop_t.done():
                            loop_t.cancel()
                        try:
                            await loop_t
                        except asyncio.CancelledError:
                            pass
                        except BaseException as exc_l:
                            if expect_error:
                                caught_exc = exc_l
                            else:
                                raise

                asyncio.run(_go())
            finally:
                _ex_d.SotaTradeExecutor.reconcile_open_contracts = orig_reconcile  # type: ignore[method-assign]
                _tm_d.time = orig_t  # type: ignore[assignment]
                for k, v in orig_attrs.items():
                    setattr(_ex_d, k, v)
                for k, v in orig_env.items():
                    if v is None:
                        _os_d.environ.pop(k, None)
                    else:
                        _os_d.environ[k] = v
                if (tick_d / "USDJPY_ticks.parquet").exists():
                    tbl_u = _pq_d.read_table(tick_d / "USDJPY_ticks.parquet")
                    saved_usdjpy_map = dict(zip(tbl_u["epoch"].to_pylist(), tbl_u["price"].to_pylist()))
            if expect_error:
                if caught_exc is None:
                    raise AssertionError("expected ExecutorError from dual-slot scenario, but loop succeeded cleanly")
                if not isinstance(caught_exc, _ex_d.ExecutorError):
                    raise AssertionError(f"expected ExecutorError, got {type(caught_exc).__name__}: {caught_exc!r}")
                if expect_error_substr is not None and expect_error_substr not in str(caught_exc):
                    raise AssertionError(f"expected {expect_error_substr!r} in ExecutorError, got: {caught_exc!r}")
            evs: list[dict[str, Any]] = []
            for jf in sorted((log_d / "sota_executor_demo").glob("*.jsonl")):
                for ln in jf.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        evs.append(_json_d.loads(ln))
            return evs, pub_ws_all, hist_log, saved_usdjpy_map

    base_mon = int(datetime(2026, 11, 30, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    n_all_pairs = len(set(list(_ex_d.MAJORS) + ["AUDNZD"]))

    # Scenario A: Proactive staggered rollover across 5 consecutive minutes -> 100% minutes scored, ZERO post-startup ticks_history!
    async def _driver_a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hist_log: list[Any], ld: Path) -> None:
        # Wait for both Slot 0 and Slot 1 to attach
        for _ in range(100):
            if loop_t.done():
                loop_t.result()
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        assert len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs
        # Step through 5 consecutive minutes while proactive staggered rollovers fire every ~0.13s!
        for m_idx in range(1, 6):
            ep_m = base_mon + m_idx * 60
            # Push ticks to all currently live sockets at ep_m - 20 and ep_m - 2
            for w in list(ws_all):
                if not w.closed:
                    for sym in list(w.sub_ids):
                        px = 155.0 if sym == "frxUSDJPY" else 1.10
                        await w.push_tick(sym, ep_m - 20, px)
                        await w.push_tick(sym, ep_m - 2, px)
            wall[0] = float(ep_m) + 2.0
            for _ in range(80):
                if sum(p.read_text(encoding="utf-8").count('"book_scored"') for p in (ld / "sota_executor_demo").glob("*.jsonl")) >= m_idx * 5:
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.10)
        assert not loop_t.done()

    evs_a, ws_a, hist_a, _ep_a = _run_dual_scenario(
        base_mon,
        lambda cid, wall, hlog: _DualPubWS(cid, wall, hlog),
        _driver_a,
        max_life_s=0.26,
        stagger_s=0.13,
        duration_s=5.0,
    )
    rollovers_a = [e for e in evs_a if e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "proactive_staggered_rollover"]
    ready_a = [e for e in evs_a if e.get("event") == "public_tick_slot_ready"]
    scored_by_min_a: dict[str, set[str]] = {}
    for e_sc in evs_a:
        if e_sc.get("event") == "book_scored":
            scored_by_min_a.setdefault(str(e_sc.get("decision_utc")), set()).add(str(e_sc.get("book_id")))
    assert len(rollovers_a) >= 2, f"expected >=2 proactive staggered rollovers, got {rollovers_a}"
    assert len(ready_a) >= 3, f"expected initial shadow + >=2 replacements ready, got {ready_a}"
    assert len(scored_by_min_a) == 5, f"expected 100% (5/5) minutes scored across rollovers, got {sorted(scored_by_min_a)}"
    assert all(len(bset) == 5 for bset in scored_by_min_a.values()), f"expected all 5 books scored each minute: {scored_by_min_a}"
    assert all(cid == 1 for cid, _, _, _ in hist_a), f"proactive rollover or shadow dial triggered ticks_history! {hist_a}"
    assert all(w.closed and w.close_calls >= 1 for w in ws_a), "leaked open public WS after shutdown!"

    # Scenario B: Unexpected single-slot drop + transient shadow dial failure + rollover holdoff while single + out-of-order tick rescue!
    fail_once_box = [False]
    rescue_target_ep = base_mon + 33  # Slot 0 will omit this epoch and send +34; Slot 1 will deliver +33!

    def _ws_factory_b(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 3 and not fail_once_box[0]:
            fail_once_box[0] = True
            return _DualPubWS(cid, wall, hlog, fail_connect=True)
        return _DualPubWS(cid, wall, hlog)

    async def _driver_b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if loop_t.done():
                loop_t.result()
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        # Out-of-order rescue: Slot 0 delivers +34 FIRST (skipping +33), then Slot 1 delivers +33!
        await ws_all[0].push_tick("frxUSDJPY", rescue_target_ep + 1, 155.12)
        await asyncio.sleep(0.03)
        await ws_all[1].push_tick("frxUSDJPY", rescue_target_ep, 155.11)
        await asyncio.sleep(0.03)
        # Drop Slot 0 unexpectedly right BEFORE minute 1 scoring boundary; shadow redial #3 fails once, #4 succeeds!
        ws_all[0].force_drop()
        ep_m1 = base_mon + 60
        for sym in list(ws_all[1].sub_ids):
            await ws_all[1].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        await asyncio.sleep(0.28)  # Exceeds max_life_s=0.18 while #3 fails -> Slot 1 MUST hold off rollover while alone!
        # Wait for #4 shadow replacement to attach cleanly!
        for _ in range(100):
            if len(ws_all) >= 4 and len(ws_all[3].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done()

    evs_b, ws_b, hist_b, usdjpy_eps_b = _run_dual_scenario(
        base_mon,
        _ws_factory_b,
        _driver_b,
        max_life_s=0.18,
        stagger_s=0.09,
        shadow_backoff_s=0.08,
        duration_s=3.0,
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("remaining_slots") == 1 for e in evs_b), f"missing single-slot drop: {evs_b}"
    assert any(e.get("event") == "public_tick_shadow_dial_failed" for e in evs_b), f"missing shadow dial backoff event: {evs_b}"
    scored_mins_b = sorted({e.get("decision_utc") for e in evs_b if e.get("event") == "book_scored"})
    assert len(scored_mins_b) >= 1, f"expected minute 1 scored uninterrupted despite Slot 0 drop: {evs_b}"
    assert all(cid == 1 for cid, _, _, _ in hist_b), f"single-slot drop should NOT trigger ticks_history repair! {hist_b}"
    assert rescue_target_ep in usdjpy_eps_b, f"out-of-order tick {rescue_target_ep} from Slot 1 was NOT rescued into tick_buf!"
    assert all(w.closed for w in ws_b if not w.fail_connect)

    # Scenario C: Dual-slot simultaneous loss -> hold gap repair open across a minute boundary (assert ZERO scoring during repair!) -> recovery!
    hold_repair_ev_box: list[asyncio.Event] = []
    repair_entered_ev_box: list[asyncio.Event] = []

    def _ws_factory_c(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 3:
            h_ev = asyncio.Event()
            e_ev = asyncio.Event()
            hold_repair_ev_box.append(h_ev)
            repair_entered_ev_box.append(e_ev)
            return _DualPubWS(cid, wall, hlog, hold_hist_ev=h_ev, hist_entered_ev=e_ev)
        return _DualPubWS(cid, wall, hlog)

    async def _driver_c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hist_log: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if loop_t.done():
                loop_t.result()
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        # Advance wall clock 45s to create a real gap, then drop BOTH Slot 0 and Slot 1 simultaneously!
        wall[0] = float(base_mon + 45)
        ws_all[0].force_drop()
        ws_all[1].force_drop()
        for _ in range(100):
            if repair_entered_ev_box and repair_entered_ev_box[0].is_set():
                break
            await asyncio.sleep(0.015)
        assert repair_entered_ev_box and repair_entered_ev_box[0].is_set()
        # Advance across 14:02:00 WHILE gap repair is held open -> MUST NOT score 14:02:00!
        wall[0] = float(base_mon + 120) + 2.0
        await asyncio.sleep(0.08)
        hold_repair_ev_box[0].set()
        for _ in range(100):
            if len(ws_all) >= 4 and len(ws_all[2].sub_ids) == n_all_pairs and len(ws_all[3].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 4
        # Now advance to 14:03:00 and verify scoring resumes cleanly on recovered dual slots!
        ep_m3 = base_mon + 180
        for w in ws_all[2:4]:
            for sym in list(w.sub_ids):
                await w.push_tick(sym, ep_m3 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m3) + 2.0
        await asyncio.sleep(0.12)
        assert not loop_t.done()

    evs_c, ws_c, hist_c, _ep_c = _run_dual_scenario(
        base_mon,
        _ws_factory_c,
        _driver_c,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.0,
    )
    assert any(cid == 3 for cid, _, _, _ in hist_c), f"dual-slot loss MUST run single-generation ticks_history gap repair on conn 3! {hist_c}"
    assert not any(e.get("event") == "book_scored" and "14:02:00" in str(e.get("decision_utc")) for e in evs_c), f"FAIL-OPEN: scored 14:02:00 while dual gap repair was in progress! {evs_c}"
    assert any(e.get("event") == "book_scored" and "14:03:00" in str(e.get("decision_utc")) for e in evs_c), f"expected scoring resumed after dual recovery: {evs_c}"
    assert all(w.closed for w in ws_c)

    # Scenario D: Coherent optional-pair AUDNZD close+reopen across 2 slots (pair_coverage_sync) AND coherent core MarketIsClosed standby!
    async def _driver_d(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if loop_t.done():
                loop_t.result()
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        # D1: AUDNZD MarketIsClosed on Slot 0 -> detached across BOTH slots without standby -> reopens on Slot 0 -> Slot 1 syncs!
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0  # Triggers optional_closed_next_probe (> 0.05s fallback probe)
        for _ in range(100):
            if len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids, "Slot 1 did not sync reopened AUDNZD!"
        # D2: Core pair USDJPY MarketIsClosed on Slot 1 (ws_all[2]) -> BOTH slots tear down & enter standby!
        await ws_all[2].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.08)
        assert not loop_t.done()

    evs_d, ws_d, _hd, _ep_d = _run_dual_scenario(
        base_mon,
        lambda cid, wall, hlog: _DualPubWS(cid, wall, hlog),
        _driver_d,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.0,
    )
    assert any(e.get("event") == "optional_pair_market_closed" for e in evs_d), f"missing AUDNZD close event: {evs_d}"
    assert any(e.get("event") == "optional_pair_reopened" and e.get("pair") == "AUDNZD" for e in evs_d), f"missing AUDNZD reopen event: {evs_d}"
    assert any(e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "pair_coverage_sync" for e in evs_d), f"missing pair_coverage_sync rollover: {evs_d}"
    assert any(e.get("event") == "market_closed_standby" for e in evs_d), f"missing coherent core MarketIsClosed standby: {evs_d}"
    # Non-blocking #1: detaching AUDNZD from healthy peer Slot 1 sent generation-bound forget!
    assert any("frxAUDNZD" in fid for fid in ws_d[1].forgets), f"expected peer Slot 1 forget for detached AUDNZD, got {ws_d[1].forgets}"
    assert all(w.closed for w in ws_d)

    # Regression R1 (Blocking #1): Shadow core MarketIsClosed finishing during reconcile_open_contracts MUST block scoring!
    r1_sh_hold_box: list[asyncio.Event] = []
    r1_sh_held_box: list[asyncio.Event] = []

    def _ws_factory_r1(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 2:
            hev = asyncio.Event()
            sev = asyncio.Event()
            r1_sh_hold_box.append(hev)
            r1_sh_held_box.append(sev)
            return _DualPubWS(cid, wall, hlog, close_core_on_sub=True, hold_sub_sym="frxUSDJPY", hold_sub_ev=hev, sub_held_ev=sev)
        return _DualPubWS(cid, wall, hlog)

    r1_rec_fired = [False]

    async def _r1_reconcile_hook(wall: list[float], _ws: list[_DualPubWS]) -> None:
        if not r1_rec_fired[0] and wall[0] >= base_mon + 60 and r1_sh_hold_box:
            r1_rec_fired[0] = True
            r1_sh_hold_box[0].set()
            await asyncio.sleep(0.05)  # Let shadow_task complete with MarketIsClosed while reconcile awaits!

    async def _driver_r1(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if r1_sh_held_box and r1_sh_held_box[0].is_set():
                break
            await asyncio.sleep(0.015)
        assert r1_sh_held_box and r1_sh_held_box[0].is_set()
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            await ws_all[0].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        await asyncio.sleep(0.18)
        assert not loop_t.done()

    evs_r1, ws_r1, _hr1, _mr1 = _run_dual_scenario(
        base_mon, _ws_factory_r1, _driver_r1, max_life_s=10.0, stagger_s=5.0, duration_s=2.0, reconcile_hook=_r1_reconcile_hook
    )
    assert any(e.get("event") == "market_closed_standby" and e.get("source") == "shadow_subscribe_closed" for e in evs_r1), f"missing shadow core closure standby: {evs_r1}"
    assert not any(e.get("event") == "book_scored" for e in evs_r1), f"FAIL-OPEN: scored after shadow reported core closure during reconcile! {evs_r1}"
    assert all(w.closed for w in ws_r1)

    # Regression R2 (Blocking #2): Order-independent mixed faults (fatal non-closure on Slot 0 + disconnect on Slot 1 AND swapped) BOTH fail closed!
    for fatal_idx in (0, 1):
        async def _driver_r2(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path, f_idx: int = fatal_idx) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            assert len(ws_all) == 2
            await ws_all[f_idx].push_error("frxUSDJPY", "InvalidSymbol", "bad symbol")
            ws_all[1 - f_idx].force_drop()
            for _ in range(80):
                if loop_t.done():
                    break
                await asyncio.sleep(0.015)
            assert loop_t.done(), f"mixed fatal+disconnect did not fail closed for fatal_idx={f_idx}"

        _run_dual_scenario(
            base_mon,
            lambda c, w, h: _DualPubWS(c, w, h),
            _driver_r2,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=2.0,
            expect_error=True,
            expect_error_substr="InvalidSymbol",
        )

    # Regression R3 (Blocking #3): Core closure on Slot 0 + fatal non-closure error on Slot 1 with queued bad tick MUST NOT persist bad tick!
    bad_tick_ep = base_mon + 47

    async def _driver_r3(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        await ws_all[1].push_tick("frxUSDJPY", bad_tick_ep, 199.99)
        await ws_all[1].push_error("frxUSDJPY", "InvalidSymbol", "corrupt stream")
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.08)
        assert not loop_t.done()

    evs_r3, ws_r3, _hr3, umap_r3 = _run_dual_scenario(base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r3, max_life_s=10.0, stagger_s=5.0, duration_s=2.0)
    assert any(e.get("event") == "market_closed_standby" for e in evs_r3)
    assert bad_tick_ep not in umap_r3, f"unhealthy Slot 1 tick {bad_tick_ep} leaked into persisted standby snapshot!"
    assert all(w.closed for w in ws_r3)

    # Regression R4 (Blocking #4): Stale shadow AUDNZD closure finishing AFTER anchor reopens AUDNZD MUST NOT re-close AUDNZD!
    r4_hold_box: list[asyncio.Event] = []
    r4_held_box: list[asyncio.Event] = []

    def _ws_factory_r4(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 2:
            hev = asyncio.Event()
            sev = asyncio.Event()
            r4_hold_box.append(hev)
            r4_held_box.append(sev)
            # Records AUDNZD MarketIsClosed FIRST, then stalls on frxUSDJPY until anchor finishes reopening AUDNZD!
            return _DualPubWS(cid, wall, hlog, close_audnzd_on_sub=True, hold_sub_sym="frxUSDJPY", hold_sub_ev=hev, sub_held_ev=sev)
        return _DualPubWS(cid, wall, hlog)

    async def _driver_r4(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if r4_held_box and r4_held_box[0].is_set():
                break
            await asyncio.sleep(0.015)
        assert r4_held_box and r4_held_box[0].is_set()
        # Close then reopen AUDNZD on anchor Slot 0 BEFORE releasing stalled shadow #2!
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0
        for _ in range(80):
            # Wait for anchor reprobe to finish (ticks_history for frxAUDNZD on conn 1)
            await asyncio.sleep(0.02)
            if len([h for h in _hl if h[0] == 1 and h[1] == "frxAUDNZD"]) >= 2:
                break
        await asyncio.sleep(0.06)
        r4_hold_box[0].set()
        # Wait for replacement shadow #3 to attach WITH frxAUDNZD active!
        for _ in range(100):
            if len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids, "stale shadow re-closed reopened AUDNZD!"
        assert not loop_t.done()

    evs_r4, ws_r4, _hr4, _mr4 = _run_dual_scenario(base_mon, _ws_factory_r4, _driver_r4, max_life_s=10.0, stagger_s=5.0, duration_s=3.0)
    assert not any(e.get("event") == "optional_pair_market_closed" and e.get("source") == "shadow_subscribe_closed" for e in evs_r4), f"stale shadow re-closed AUDNZD: {evs_r4}"
    assert all(w.closed for w in ws_r4)

    # Regression R5 (Blocking #5): Request-scoped RateLimit on anchor AUDNZD reprobe defers cleanly without crashing either healthy core slot!
    async def _driver_r5(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0  # First reprobe hits RateLimit -> deferred without dropping Slot 0 or Slot 1!
        await asyncio.sleep(0.08)
        assert not loop_t.done() and not ws_all[0].closed and not ws_all[1].closed
        wall[0] += 10.0  # Second reprobe succeeds!
        for _ in range(100):
            if len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and "frxAUDNZD" in ws_all[2].sub_ids

    evs_r5, ws_r5, _hr5, _mr5 = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h, rate_limit_audnzd_once=(c == 1)),
        _driver_r5,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.0,
    )
    assert any(e.get("event") == "optional_pair_reprobe_deferred" and e.get("pair") == "AUDNZD" for e in evs_r5), f"missing optional_pair_reprobe_deferred: {evs_r5}"
    assert any(e.get("event") == "optional_pair_reopened" and e.get("pair") == "AUDNZD" for e in evs_r5)
    assert not any(e.get("event") == "public_tick_slot_dropped" for e in evs_r5), f"RateLimit on AUDNZD reprobe dropped a healthy core slot: {evs_r5}"
    assert all(w.closed for w in ws_r5)

    # Regression R6 (Blocking #6): Malformed shadow initial tick (quote: null) closes shadow socket cleanly without stopping primary scoring!
    async def _driver_r6(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and ws_all[1].closed and ws_all[1].close_calls >= 1, "malformed shadow socket leaked!"
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            await ws_all[0].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        await asyncio.sleep(0.12)
        assert not loop_t.done()

    evs_r6, ws_r6, _hr6, _mr6 = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h, malformed_initial_tick=(c == 2)),
        _driver_r6,
        max_life_s=10.0,
        stagger_s=5.0,
        shadow_backoff_s=0.04,
        duration_s=2.5,
    )
    assert any(e.get("event") == "public_tick_shadow_dial_failed" for e in evs_r6)
    assert any(e.get("event") == "book_scored" for e in evs_r6), f"malformed shadow tick stopped primary scoring: {evs_r6}"
    assert all(w.closed for w in ws_r6)

    # Regression R7 (Blocking #7): Delayed duplicate quote from Slot 1 MUST NOT rewind Slot 0's newer same-second closing quote!
    same_sec_ep = base_mon + 58

    async def _driver_r7(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        # Slot 0 delivers 156.0 then 157.0 for second same_sec_ep; Slot 1 later delivers delayed 156.0 for the same second!
        await ws_all[0].push_tick("frxUSDJPY", same_sec_ep, 156.0)
        await ws_all[0].push_tick("frxUSDJPY", same_sec_ep, 157.0)
        await asyncio.sleep(0.05)
        await ws_all[1].push_tick("frxUSDJPY", same_sec_ep, 156.0)
        await asyncio.sleep(0.05)
        for sym in list(ws_all[0].sub_ids):
            if sym != "frxUSDJPY":
                await ws_all[0].push_tick(sym, same_sec_ep, 1.10)
        wall[0] = float(base_mon + 60) + 2.0
        await asyncio.sleep(0.12)
        assert not loop_t.done()

    evs_r7, ws_r7, _hr7, umap_r7 = _run_dual_scenario(base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r7, max_life_s=10.0, stagger_s=5.0, duration_s=2.0)
    assert umap_r7.get(same_sec_ep) == 157.0, f"delayed peer duplicate rewound closing quote at {same_sec_ep}: got {umap_r7.get(same_sec_ep)}"
    scored_r7 = [e for e in evs_r7 if e.get("event") == "book_scored" and e.get("pair") == "USDJPY"]
    assert scored_r7 and all(w.closed for w in ws_r7)

    # Regression R8 (Non-blocking #1): Late frames for retired optional sub_id are discarded cleanly without populating _pre_sub!
    async def _run_r8_retired_sub_discard() -> None:
        class _R8WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "subscription": {"id": "sub-ret-1"}, "tick": {"epoch": base_mon, "quote": 1.1}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r8 = _R8WS()
        async with _ex_d.SotaDerivAsyncClient(_ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r8) as c_r8:
            sub_r8 = await c_r8.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r8.clear_optional_market_closed_subscription(sub_r8)
            for idx_late in range(30):
                c_r8._dispatch({"subscription": {"id": "sub-ret-1"}, "tick": {"epoch": base_mon + idx_late, "quote": 1.1}})
            assert "sub-ret-1" not in c_r8._pre_sub, f"late frames for retired sub leaked into _pre_sub: {c_r8._pre_sub}"

    asyncio.run(_run_r8_retired_sub_discard())

    # Regression R9 (Pass-2 Blocking #1): Anchor malformed tick while shadow finishes ready MUST NOT adopt unrepaired shadow as sole reader!
    r9_hold_box: list[asyncio.Event] = []
    r9_held_box: list[asyncio.Event] = []

    def _ws_factory_r9(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 2:
            hev = asyncio.Event()
            sev = asyncio.Event()
            r9_hold_box.append(hev)
            r9_held_box.append(sev)
            return _DualPubWS(cid, wall, hlog, hold_sub_sym="frxUSDJPY", hold_sub_ev=hev, sub_held_ev=sev)
        return _DualPubWS(cid, wall, hlog)

    async def _driver_r9(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if r9_held_box and r9_held_box[0].is_set():
                break
            await asyncio.sleep(0.015)
        assert r9_held_box and r9_held_box[0].is_set()
        wall[0] = float(base_mon + 50)
        # Queue valid tick + malformed tick on anchor AND release shadow simultaneously -> anchor drain MUST fail BEFORE shadow adoption!
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 25, 155.1)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 26, None)
        r9_hold_box[0].set()
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.015)
        assert loop_t.done(), "unrepaired shadow was adopted as sole reader after anchor malformed tick!"

    evs_r9, ws_r9, _hr9, _mr9 = _run_dual_scenario(
        base_mon,
        _ws_factory_r9,
        _driver_r9,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
        expect_error=True,
        expect_error_substr="malformed public tick",
    )
    assert not any(e.get("event") == "public_tick_slot_ready" for e in evs_r9), f"unrepaired shadow adopted on anchor drain failure: {evs_r9}"
    assert all(w.closed for w in ws_r9)

    # Regression R10 (Pass-2 Blocking #2): Optional-only AUDNZD closure on a rotating/dropping socket MUST NOT trigger global standby!
    async def _driver_r10(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        ws_all[0].queue_drop()
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        ep_m1 = base_mon + 60
        for sym in list(ws_all[1].sub_ids):
            if sym != "frxAUDNZD":
                await ws_all[1].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(100):
            if sum(p.read_text(encoding="utf-8").count('"book_scored"') for p in (ld / "sota_executor_demo").glob("*.jsonl")) >= 4:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        assert not loop_t.done()

    evs_r10, ws_r10, _hr10, _mr10 = _run_dual_scenario(base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r10, max_life_s=10.0, stagger_s=5.0, duration_s=2.0)
    assert not any(e.get("event") == "market_closed_standby" for e in evs_r10), f"optional-only closure on rotating slot triggered global standby: {evs_r10}"
    assert any(e.get("event") == "optional_pair_market_closed" for e in evs_r10), f"missing optional_pair_market_closed: {[(e.get('event'), e.get('reason'), e.get('slot_id')) for e in evs_r10]}"
    assert any(e.get("event") == "book_scored" and e.get("pair") == "USDJPY" for e in evs_r10)
    assert all(w.closed for w in ws_r10)

    # Regression R11 (Pass-2 Blocking #3): Mid-second shadow join delivers newer quote AND standby tail persistence NEVER rewinds committed quote!
    r11_mid_ep = base_mon + 30
    r11_st_ep = base_mon + 45
    r11_hold_box: list[asyncio.Event] = []
    r11_held_box: list[asyncio.Event] = []

    def _ws_factory_r11(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 2:
            hev = asyncio.Event()
            sev = asyncio.Event()
            r11_hold_box.append(hev)
            r11_held_box.append(sev)
            return _DualPubWS(
                cid,
                wall,
                hlog,
                hold_sub_sym="frxUSDJPY",
                hold_sub_ev=hev,
                sub_held_ev=sev,
                initial_quote_override={"frxUSDJPY": (r11_mid_ep, 158.0)},
            )
        return _DualPubWS(cid, wall, hlog)

    async def _driver_r11(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if r11_held_box and r11_held_box[0].is_set():
                break
            await asyncio.sleep(0.015)
        # Anchor commits 156.0, 157.0 at r11_mid_ep FIRST, THEN mid-second shadow joins with newer 158.0!
        await ws_all[0].push_tick("frxUSDJPY", r11_mid_ep, 156.0)
        await ws_all[0].push_tick("frxUSDJPY", r11_mid_ep, 157.0)
        await asyncio.sleep(0.05)
        # Trigger fresh shadow dial after anchor already committed 157.0 so subscribed_mono > commit_ms[-1]!
        ws_all[1].force_drop()
        r11_hold_box[0].set()
        for _ in range(100):
            if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3
        await ws_all[2].push_tick("frxUSDJPY", r11_mid_ep, 158.0)
        await asyncio.sleep(0.05)
        # Standby tail persistence guard: Slot 0 commits 159.0 at r11_st_ep; Slot 1 queues delayed 156.0 right as Slot 0 reports core closure!
        await ws_all[0].push_tick("frxUSDJPY", r11_st_ep, 159.0)
        await asyncio.sleep(0.05)
        await ws_all[2].push_tick("frxUSDJPY", r11_st_ep, 156.0)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.08)
        assert not loop_t.done()

    evs_r11, ws_r11, _hr11, umap_r11 = _run_dual_scenario(
        base_mon, _ws_factory_r11, _driver_r11, max_life_s=10.0, stagger_s=5.0, shadow_backoff_s=0.04, duration_s=2.5
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r11)
    assert umap_r11.get(r11_mid_ep) == 158.0, f"mid-second shadow newer quote lost: got {umap_r11.get(r11_mid_ep)}"
    assert umap_r11.get(r11_st_ep) == 159.0, f"standby tail persistence rewound committed quote: got {umap_r11.get(r11_st_ep)}"
    assert all(w.closed for w in ws_r11)

    # Regression R12 (Pass-2 Blocking #4): Rejected shadow reporting AUDNZD closed + malformed USDJPY tick MUST NOT detach AUDNZD from live Slot 0!
    async def _driver_r12(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and ws_all[1].closed
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            await ws_all[0].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(100):
            if any("AUDNZD" in p.read_text(encoding="utf-8") and "book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done()

    evs_r12, ws_r12, _hr12, _mr12 = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h, close_audnzd_on_sub=(c == 2), malformed_initial_tick=(c == 2)),
        _driver_r12,
        max_life_s=10.0,
        stagger_s=5.0,
        shadow_backoff_s=0.04,
        duration_s=2.5,
    )
    assert any(e.get("event") == "public_tick_shadow_dial_failed" for e in evs_r12)
    assert not any(e.get("event") == "optional_pair_market_closed" for e in evs_r12), f"rejected shadow detached healthy AUDNZD: {evs_r12}"
    assert any(e.get("event") == "book_scored" and e.get("pair") == "AUDNZD" for e in evs_r12), f"AUDNZD skipped after rejected shadow: {evs_r12}"
    assert all(w.closed for w in ws_r12)

    # Regression R13 (Pass-2 Blocking #5): Malformed AUDNZD reprobe history retires ONLY faulted slot when peer is healthy;
    # AND slot_error on sole reader during reconcile_open_contracts fails closed BEFORE scoring!
    async def _driver_r13a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0  # Slot 0 reprobe receives malformed history {"times": [None]} -> Slot 0 dropped, Slot 1 survives!
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done() and ws_all[0].closed and not ws_all[1].closed

    evs_r13a, ws_r13a, _hr13a, _mr13a = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h, malformed_audnzd_hist=(c == 1)),
        _driver_r13a,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 0 for e in evs_r13a), f"malformed reprobe history did not drop Slot 0: {evs_r13a}"
    assert all(w.closed for w in ws_r13a)

    r13b_hold_box: list[asyncio.Event] = []
    r13b_rec_fired = [False]

    async def _r13b_reconcile_hook(wall: list[float], _ws: list[_DualPubWS]) -> None:
        if not r13b_rec_fired[0] and wall[0] >= base_mon + 60 and r13b_hold_box:
            r13b_rec_fired[0] = True
            r13b_hold_box[0].set()
            await asyncio.sleep(0.06)  # Let sole-slot reprobe finish with slot_error during reconcile!

    async def _driver_r13b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        # Hold AUDNZD reprobe until reconcile hook fires!
        hev = asyncio.Event()
        r13b_hold_box.append(hev)
        ws_all[0].hold_sub_sym = "frxAUDNZD"
        ws_all[0].hold_sub_ev = hev
        ws_all[0].fail_audnzd_reprobe_code = "InvalidSymbol"
        wall[0] = float(base_mon + 20)
        await asyncio.sleep(0.06)
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            if sym != "frxAUDNZD":
                await ws_all[0].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.015)
        assert loop_t.done(), "sole-slot reprobe slot_error during reconcile did not fail closed!"

    evs_r13b, ws_r13b, _hr13b, _mr13b = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h),
        _driver_r13b,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
        reconcile_hook=_r13b_reconcile_hook,
        expect_error=True,
        expect_error_substr="InvalidSymbol",
        public_tick_slots=1,
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r13b), f"FAIL-OPEN: scored after sole-slot reprobe slot_error during reconcile! {evs_r13b}"
    assert all(w.closed for w in ws_r13b)

    # Regression R14 (Pass-2 Blocking #6): Locally timed-out subscribe receiving late ack retires sub_id, sends forget, and keeps _pre_sub empty!
    async def _run_r14_timed_out_subscribe_cleanup() -> None:
        class _R14WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.last_sub_rid: int | None = None
                self.forgets: list[str] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    self.last_sub_rid = int(req["req_id"])
                    # Intentionally delay reply beyond request_timeout!
                elif "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "msg_type": "forget", "forget": 1}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r14 = _R14WS()
        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r14, request_timeout=0.05
        ) as c_r14:
            timed_out = False
            try:
                await c_r14.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            except _ex_d.DerivAPIError as exc_to:
                timed_out = "timeout" in str(exc_to).lower()
            assert timed_out and ws_r14.last_sub_rid is not None
            # Deliver late subscribe ack + 10 stream ticks for the orphaned venue sub!
            await ws_r14.q.put(
                _json_d.dumps(
                    {
                        "req_id": ws_r14.last_sub_rid,
                        "msg_type": "tick",
                        "subscription": {"id": "sub-late-timeout"},
                        "tick": {"epoch": base_mon, "quote": 1.1},
                    }
                )
            )
            for idx_t in range(1, 11):
                await ws_r14.q.put(
                    _json_d.dumps(
                        {
                            "msg_type": "tick",
                            "subscription": {"id": "sub-late-timeout"},
                            "tick": {"epoch": base_mon + idx_t, "quote": 1.1},
                        }
                    )
                )
            for _ in range(50):
                if "sub-late-timeout" in ws_r14.forgets:
                    break
                await asyncio.sleep(0.01)
            assert "sub-late-timeout" in ws_r14.forgets, f"expected forget for late timed-out subscribe, got {ws_r14.forgets}"
            assert "sub-late-timeout" not in c_r14._pre_sub, f"late timed-out subscribe leaked into _pre_sub: {c_r14._pre_sub}"

    asyncio.run(_run_r14_timed_out_subscribe_cleanup())

    # Regression R15 (Pass-2 Blocking #7): Out-of-range epoch (2**63) on one slot is isolated as slot-local drain failure while healthy peer scores cleanly!
    async def _driver_r15(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        assert len(ws_all) == 2
        await ws_all[1].push_tick("frxUSDJPY", 1 << 63, 155.0)
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            await ws_all[0].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(100):
            if sum(p.read_text(encoding="utf-8").count('"book_scored"') for p in (ld / "sota_executor_demo").glob("*.jsonl")) >= 5:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        assert not loop_t.done()

    evs_r15, ws_r15, _hr15, _mr15 = _run_dual_scenario(base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r15, max_life_s=10.0, stagger_s=5.0, duration_s=2.5)
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 1 for e in evs_r15), f"out-of-range epoch did not drop Slot 1: {evs_r15}"
    assert any(e.get("event") == "book_scored" for e in evs_r15), f"healthy Slot 0 failed to score after Slot 1 out-of-range epoch: {evs_r15}"
    assert all(w.closed for w in ws_r15)

    # Regression R16 (Pass-3 Finding #1 + Pass-4 Finding #1 + Non-blocking #1):
    # Symmetric same-second handoff when EITHER older Slot 0 OR newer Slot 1 commits 156.0 first and then drops -> surviving peer's 157.0 MUST win!
    r16_ep = base_mon + 35
    for owner_drop_idx in (0, 1):
        async def _driver_r16(
            loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path, odi: int = owner_drop_idx
        ) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            assert len(ws_all) == 2
            surv_idx = 1 - odi
            # Commit 156.0 on owner FIRST and wait so tick_buf actually owns r16_ep before owner drops!
            await ws_all[odi].push_tick("frxUSDJPY", r16_ep, 156.0)
            await asyncio.sleep(0.05)
            ws_all[odi].force_drop()
            for _ in range(100):
                if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            # Surviving peer delivers ordered wire sequence [156.0 (overlap), 157.0 (new tail)] -> 157.0 MUST win!
            await ws_all[surv_idx].push_tick("frxUSDJPY", r16_ep, 156.0)
            await ws_all[surv_idx].push_tick("frxUSDJPY", r16_ep, 157.0)
            await asyncio.sleep(0.05)
            await ws_all[surv_idx].push_tick("frxUSDJPY", r16_ep + 1, 157.5)
            await asyncio.sleep(0.05)
            await ws_all[surv_idx].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
            await asyncio.sleep(0.08)
            assert not loop_t.done()

        evs_r16, ws_r16, _hr16, umap_r16 = _run_dual_scenario(
            base_mon, lambda c, w, h: _DualPubWS(c, w, h, fail_connect=(c >= 3)), _driver_r16, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
        )
        assert any(e.get("event") == "market_closed_standby" for e in evs_r16)
        assert umap_r16.get(r16_ep) == 157.0, f"owner_drop_idx={owner_drop_idx}: surviving peer final quote lost: got {umap_r16.get(r16_ep)}"
        assert all(w.closed for w in ws_r16)

    # Regression R17 (Pass-3 Finding #2): AUDNZD reopens on Slot 0, then Slot 0 drops before Slot 1 gains AUDNZD -> MUST trigger AUDNZD gap-repair reprobe!
    r17_reopen_hold = [asyncio.Event()]

    def _ws_factory_r17(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        return _DualPubWS(cid, wall, hlog)

    async def _driver_r17_clean(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hlog: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Close AUDNZD on both live slots (so Slot 1 loses AUDNZD cleanly), then trigger Slot 0 reprobe AND hold its history until reconcile!
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        hev_hist = asyncio.Event()
        ent_hist = asyncio.Event()
        r17_reopen_hold[0] = hev_hist
        ws_all[0].hold_hist_ev = hev_hist
        ws_all[0].hist_entered_ev = ent_hist
        wall[0] = float(base_mon + 15)
        for _ in range(100):
            if ent_hist.is_set():
                break
            await asyncio.sleep(0.015)
        assert ent_hist.is_set()
        # Advance to minute 1 so reconcile_open_contracts runs; hook releases AUDNZD history (completing reopen on Slot 0) and drops Slot 0 BEFORE step 6!
        ep_m1 = base_mon + 60
        for sym in list(ws_all[1].sub_ids):
            await ws_all[1].push_tick(sym, ep_m1 - 2, 155.0 if sym == "frxUSDJPY" else 1.10)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(120):
            if any(cid == 2 and sym == "frxAUDNZD" for cid, sym, _, _ in hlog):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done()

    r17_hook_ran = [False]

    async def _r17_hook_clean(wall: list[float], ws_all: list[_DualPubWS]) -> None:
        if not r17_hook_ran[0] and wall[0] >= base_mon + 60:
            r17_hook_ran[0] = True
            r17_reopen_hold[0].set()
            await asyncio.sleep(0.05)  # Let Slot 0's AUDNZD reprobe return "reopened" cleanly!
            # Now make Slot 0 fail drain right AFTER reopen inside post_reconcile (so Slot 0 reopens AUDNZD, then fails drain and retires -> leaving core-only Slot 1!)
            await ws_all[0].push_tick("frxUSDJPY", base_mon + 55, None)
            await asyncio.sleep(0.03)

    evs_r17, ws_r17, hist_r17, _mr17 = _run_dual_scenario(
        base_mon, _ws_factory_r17, _driver_r17_clean, max_life_s=10.0, stagger_s=5.0, duration_s=3.0, reconcile_hook=_r17_hook_clean
    )
    assert any(e.get("event") == "optional_pair_gap_repair_required" and e.get("pair") == "AUDNZD" for e in evs_r17), f"missing AUDNZD gap_repair_required: {evs_r17}"
    assert any(cid == 2 and sym == "frxAUDNZD" for cid, sym, _, _ in hist_r17), f"Slot 1 did not run AUDNZD ticks_history gap repair: {hist_r17}"
    assert all(w.closed for w in ws_r17)

    # Regression R18 (Pass-3 Finding #3): Malformed shadow subscription shape (list) AND shadow ack without tick field MUST NOT crash or qualify shadow!
    for bad_mode in ("list_sub", "no_tick"):
        async def _driver_r18(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
            for _ in range(120):
                if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.02)
            assert len(ws_all) >= 3 and ws_all[1].closed, f"bad shadow #2 not closed for mode={bad_mode}"
            assert not loop_t.done()

        evs_r18, ws_r18, _hr18, _mr18 = _run_dual_scenario(
            base_mon,
            lambda c, w, h, bm=bad_mode: _DualPubWS(
                c, w, h, malformed_sub_shape=(c == 2 and bm == "list_sub"), omit_initial_tick_field=(c == 2 and bm == "no_tick")
            ),
            _driver_r18,
            max_life_s=10.0,
            stagger_s=5.0,
            shadow_backoff_s=0.04,
            duration_s=2.5,
        )
        assert any(e.get("event") == "public_tick_shadow_dial_failed" for e in evs_r18), f"missing shadow dial_failed for {bad_mode}: {evs_r18}"
        assert all(w.closed for w in ws_r18)

    # Regression R19 (Pass-3 Finding #4): Subscribe ack arriving AFTER task.cancel() marks fut cancelled BEFORE finally runs MUST send forget & keep _pre_sub empty!
    async def _run_r19_cancel_before_finally() -> None:
        class _R19WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_rid_ev = asyncio.Event()
                self.last_sub_rid: int | None = None
                self.forgets: list[str] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    self.last_sub_rid = int(req["req_id"])
                    self.sub_rid_ev.set()
                elif "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "msg_type": "forget", "forget": 1}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r19 = _R19WS()
        async with _ex_d.SotaDerivAsyncClient(_ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r19) as c_r19:
            sub_t = asyncio.create_task(c_r19.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}))
            await ws_r19.sub_rid_ev.wait()
            await asyncio.sleep(0.01)  # Let subscribe enter wait_for(fut)
            assert ws_r19.last_sub_rid is not None
            fut_ref = c_r19._pending[ws_r19.last_sub_rid]
            sub_t.cancel()
            # Cancel fut directly AND synchronously dispatch late ack BEFORE sub_t's finally has run!
            fut_ref.cancel()
            c_r19._dispatch(
                {
                    "req_id": ws_r19.last_sub_rid,
                    "msg_type": "tick",
                    "subscription": {"id": "venue-sub-r19"},
                    "tick": {"epoch": base_mon, "quote": 1.1},
                }
            )
            try:
                await sub_t
            except asyncio.CancelledError:
                pass
            for _ in range(50):
                if "venue-sub-r19" in ws_r19.forgets:
                    break
                await asyncio.sleep(0.01)
            assert "venue-sub-r19" in ws_r19.forgets, f"expected forget for cancel-race sub, got {ws_r19.forgets}"
            assert "venue-sub-r19" not in c_r19._pre_sub, f"cancel-race sub leaked into _pre_sub: {c_r19._pre_sub}"

    asyncio.run(_run_r19_cancel_before_finally())

    # Regression R20 (Pass-3 Finding #5): Malformed ticks_history with unequal arrays + bool price (times=[E,E+1], prices=[True]) rejected before coercion!
    async def _driver_r20(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0
        for _ in range(100):
            if ws_all[0].closed and any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done() and ws_all[0].closed and not ws_all[1].closed

    evs_r20, ws_r20, _hr20, _mr20 = _run_dual_scenario(
        base_mon, lambda c, w, h: _DualPubWS(c, w, h, bool_unequal_audnzd_hist=(c == 1), close_audnzd_on_hist=(c == 2)), _driver_r20, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 0 for e in evs_r20), f"unequal/bool history did not drop Slot 0: {evs_r20}"
    assert not any(e.get("event") == "optional_pair_reopened" for e in evs_r20), f"corrupt history falsely reopened AUDNZD: {evs_r20}"
    assert all(w.closed for w in ws_r20)

    # Regression R21 (Pass-3 Finding #6 + Pass-4 Finding #6): Future-dated tick (+120s ahead of wall) on Slot 1 is isolated without poisoning watermark or blocking Slot 0!
    async def _driver_r21(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[1].push_tick("frxUSDJPY", base_mon + 120, 155.0, advance_wall=False)
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        ep_m1 = base_mon + 60
        for sym in list(ws_all[0].sub_ids):
            await ws_all[0].push_tick(sym, ep_m1 - 2, 155.25 if sym == "frxUSDJPY" else 1.10)
        await asyncio.sleep(0.05)
        wall[0] = float(ep_m1) + 2.0
        for _ in range(100):
            if sum(p.read_text(encoding="utf-8").count('"book_scored"') for p in (ld / "sota_executor_demo").glob("*.jsonl")) >= 5:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        assert not loop_t.done()

    evs_r21, ws_r21, _hr21, umap_r21 = _run_dual_scenario(
        base_mon, lambda c, w, h: _DualPubWS(c, w, h, fail_connect=(c >= 3)), _driver_r21, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 1 for e in evs_r21), f"future-dated tick did not drop Slot 1: {evs_r21}"
    assert (base_mon + 120) not in umap_r21, "future-dated tick poisoned tick_buf!"
    assert umap_r21.get(base_mon + 58) == 155.25, f"healthy Slot 0 tick discarded after Slot 1 future tick: {umap_r21.get(base_mon + 58)}"
    assert any(e.get("event") == "book_scored" for e in evs_r21)
    assert all(w.closed for w in ws_r21)

    # Regression R22 (Pass-3 Finding #7): Single-slot standby preserves closing-tail correction for already-buffered E even after E+1 was buffered!
    r22_e = base_mon + 40
    r22_clis: list[Any] = []

    async def _wait_owner_drained_usdjpy(ws_o: _DualPubWS, clis_o: list[Any]) -> None:
        for _ in range(200):
            if ws_o.inbox.empty() and clis_o:
                sid_u = ws_o.sub_ids.get("frxUSDJPY")
                sub_u = clis_o[0]._subs.get(sid_u) if sid_u else None
                if sub_u is not None and sub_u.queue.empty():
                    await asyncio.sleep(0.02)
                    return
            await asyncio.sleep(0.01)

    async def _driver_r22(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        wm_22 = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "watermark.json"
        for _ in range(120):
            if wm_22.exists() and len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r22_e, 156.0)
        await ws_all[0].push_tick("frxUSDJPY", r22_e + 1, 156.5)
        await _wait_owner_drained_usdjpy(ws_all[0], r22_clis)
        # Queue closing-tail correction for E right alongside core MarketIsClosed!
        await ws_all[0].push_tick("frxUSDJPY", r22_e, 157.0)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        assert not loop_t.done()

    evs_r22, ws_r22, _hr22, umap_r22 = _run_dual_scenario(
        base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r22, max_life_s=10.0, stagger_s=5.0, duration_s=2.5, public_tick_slots=1, pub_clients_out=r22_clis
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r22)
    assert umap_r22.get(r22_e) == 157.0, f"single-slot standby dropped closing-tail correction: got {umap_r22.get(r22_e)}"
    assert all(w.closed for w in ws_r22)

    # Regression R22b (Pass-22 Blocking #1): Single-slot standby closing-tail correction MUST still enforce the 4,096-quote cap!
    r22b_e = base_mon + 41
    r22b_clis: list[Any] = []

    async def _driver_r22b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        wm_22b = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "watermark.json"
        for _ in range(120):
            if wm_22b.exists() and len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        for q_i in range(2050):
            await ws_all[0].push_tick("frxUSDJPY", r22b_e, 150.0 + float(q_i) * 0.001)
        await _wait_owner_drained_usdjpy(ws_all[0], r22b_clis)
        for q_i in range(2050, 4096):
            await ws_all[0].push_tick("frxUSDJPY", r22b_e, 150.0 + float(q_i) * 0.001)
        await ws_all[0].push_tick("frxUSDJPY", r22b_e + 1, 156.5)
        await _wait_owner_drained_usdjpy(ws_all[0], r22b_clis)
        # Quote #4,097 at r22b_e alongside MarketIsClosed MUST fail closed with excessive_same_second_ticks (NOT overwrite disk)!
        await ws_all[0].push_tick("frxUSDJPY", r22b_e, 199.0)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    _evs_r22b, ws_r22b, _hr22b, umap_r22b = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(c, w, h, fail_connect=(c >= 2)),
        _driver_r22b,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.0,
        expect_error=True,
        expect_error_substr="excessive_same_second_ticks",
        public_tick_slots=1,
        pub_clients_out=r22b_clis,
    )
    assert umap_r22b.get(r22b_e) != 199.0, f"R22b single-slot standby persisted quote #4,097: {umap_r22b.get(r22b_e)}"
    assert all(w.closed for w in ws_r22b if not w.fail_connect)

    # Regression R22c (Pass-23 Blocking #1): Single-slot standby closing-tail correction to a history-only buffered close E
    # (already in tick_buf with no live quote state) MUST retain 157.0 on disk AND still enforce the 4,096 cap!
    r22c_hist_e = base_mon + 16
    r22c_live_e = base_mon + 13
    r22c_clis: list[Any] = []

    async def _driver_r22c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        wm_22c = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "watermark.json"
        for _ in range(120):
            if wm_22c.exists() and len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        # Advance live reader strictly past history-only close r22c_hist_e (155.0) without creating live quote state at r22c_hist_e!
        await ws_all[0].push_tick("frxUSDJPY", r22c_hist_e + 1, 156.5)
        await _wait_owner_drained_usdjpy(ws_all[0], r22c_clis)
        # Now deliver closing-tail correction (r22c_hist_e, 157.0) alongside MarketIsClosed!
        await ws_all[0].push_tick("frxUSDJPY", r22c_hist_e, 157.0)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)

    evs_r22c, ws_r22c, _hr22c, umap_r22c = _run_dual_scenario(
        base_mon,
        lambda c, w, h: _DualPubWS(
            c,
            w,
            h,
            fail_connect=(c >= 2),
            history_cap_epoch=r22c_hist_e,
            initial_quote_override=({"frxUSDJPY": (r22c_live_e, 154.0)} if c == 1 else None),
        ),
        _driver_r22c,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.5,
        public_tick_slots=1,
        wall_start_offset_s=16.0,
        pub_clients_out=r22c_clis,
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r22c)
    assert umap_r22c.get(r22c_hist_e) == 157.0, f"R22c history-only single-slot standby dropped correction: got {umap_r22c.get(r22c_hist_e)}"
    assert all(w.closed for w in ws_r22c if not w.fail_connect)

    # Regression R23 (Pass-4 Finding #2): Rescuing E-2 via merge_sorted_ticks inside same drain as (E, 156.0), (E, 157.0) MUST record both in seen_qs so delayed 156.0 after owner drop cannot rewind!
    r23_e = base_mon + 44

    async def _driver_r23(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r23_e - 1, 155.5)
        await asyncio.sleep(0.04)
        # Single drain on Slot 0 rescues r23_e - 2 (replacing deque!) AND immediately ingests 156.0 then 157.0 at r23_e!
        await ws_all[0].push_tick("frxUSDJPY", r23_e - 2, 155.2)
        await ws_all[0].push_tick("frxUSDJPY", r23_e, 156.0)
        await ws_all[0].push_tick("frxUSDJPY", r23_e, 157.0)
        await asyncio.sleep(0.05)
        ws_all[0].force_drop()
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        # Surviving Slot 1 delivers delayed 156.0 for r23_e -> MUST match seen_qs[0] and NEVER rewind 157.0!
        await ws_all[1].push_tick("frxUSDJPY", r23_e, 156.0)
        await asyncio.sleep(0.05)
        await ws_all[1].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.08)
        assert not loop_t.done()

    evs_r23, ws_r23, _hr23, umap_r23 = _run_dual_scenario(
        base_mon, lambda c, w, h: _DualPubWS(c, w, h, fail_connect=(c >= 3)), _driver_r23, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r23)
    assert umap_r23.get(r23_e) == 157.0, f"post-rescue delayed duplicate rewound quote at {r23_e}: got {umap_r23.get(r23_e)}"
    assert all(w.closed for w in ws_r23 if not w.fail_connect)

    # Regression R24 (Pass-4 Finding #3): Losing BOTH readers simultaneously MUST NOT promote a stashed quote from the disconnected peer!
    r24_e = base_mon + 38

    async def _driver_r24(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r24_e, 156.0)
        await asyncio.sleep(0.05)
        # Slot 1 stashes older unseen 155.0 while Slot 0 is live, then BOTH slots disconnect simultaneously!
        await ws_all[1].push_tick("frxUSDJPY", r24_e, 155.0)
        await asyncio.sleep(0.05)
        wall[0] = float(r24_e + 5)
        ws_all[0].force_drop()
        ws_all[1].force_drop()
        # Wait for gap repair conn #3 to complete and persist snapshot!
        for _ in range(100):
            if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.06)
        assert not loop_t.done()

    evs_r24, ws_r24, _hr24, umap_r24 = _run_dual_scenario(base_mon, lambda c, w, h: _DualPubWS(c, w, h), _driver_r24, max_life_s=10.0, stagger_s=5.0, duration_s=2.5)
    assert umap_r24.get(r24_e) == 156.0, f"dual disconnect promoted stashed peer quote 155.0 over 156.0: got {umap_r24.get(r24_e)}"
    assert all(w.closed for w in ws_r24)

    # Regression R25 (Pass-4 Finding #4): subscribe() rejects integer subscription IDs AND _dispatch() isolates unhashable list IDs without crashing reader!
    async def _run_r25_sub_id_types() -> None:
        class _R25WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "subscription": {"id": 42}, "tick": {"epoch": base_mon, "quote": 1.1}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r25 = _R25WS()
        async with _ex_d.SotaDerivAsyncClient(_ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r25) as c_r25:
            int_rejected = False
            try:
                await c_r25.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            except _ex_d.DerivAPIError:
                int_rejected = True
            assert int_rejected, "subscribe() must reject non-str integer subscription id!"
            # Unsolicited frames with unhashable list IDs or req_ids must not crash _read_loop!
            await ws_r25.q.put(_json_d.dumps({"subscription": {"id": ["malformed"]}, "tick": {"epoch": base_mon, "quote": 1.1}}))
            await ws_r25.q.put(_json_d.dumps({"req_id": ["malformed"], "msg_type": "tick"}))
            await asyncio.sleep(0.04)
            assert c_r25._reader_task is not None and not c_r25._reader_task.done(), "_read_loop crashed on unhashable id frame!"

    asyncio.run(_run_r25_sub_id_types())

    # Regression R26 (Pass-4 Finding #5):
    # (a) Ack-only AUDNZD reprobe (no initial tick) MUST fail as slot_error without reopening;
    # (b) Stale shadow launched before AUDNZD close+reopen (rev=0 vs rev=2) MUST be rejected on adoption!
    async def _driver_r26a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0
        for _ in range(100):
            if ws_all[0].closed and any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done() and ws_all[0].closed and not ws_all[1].closed

    evs_r26a, ws_r26a, _hr26a, _mr26a = _run_dual_scenario(
        base_mon, lambda c, w, h: _DualPubWS(c, w, h, omit_audnzd_reprobe_tick=(c == 1), close_audnzd_on_hist=(c == 2)), _driver_r26a, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 0 for e in evs_r26a), f"ack-only reprobe did not drop Slot 0: {evs_r26a}"
    assert not any(e.get("event") == "optional_pair_reopened" for e in evs_r26a), f"ack-only reprobe falsely reopened AUDNZD: {evs_r26a}"
    assert all(w.closed for w in ws_r26a)

    r26b_hold: list[asyncio.Event] = []
    r26b_held: list[asyncio.Event] = []

    def _ws_factory_r26b(cid: int, wall: list[float], hlog: list[Any]) -> _DualPubWS:
        if cid == 2:
            hev = asyncio.Event()
            sev = asyncio.Event()
            r26b_hold.append(hev)
            r26b_held.append(sev)
            # Subscribes to frxAUDNZD FIRST (rev=0 pre-closure), then stalls on frxUSDJPY until AUDNZD closes & reopens (rev=2)!
            return _DualPubWS(cid, wall, hlog, hold_sub_sym="frxUSDJPY", hold_sub_ev=hev, sub_held_ev=sev)
        return _DualPubWS(cid, wall, hlog)

    async def _driver_r26b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if r26b_held and r26b_held[0].is_set():
                break
            await asyncio.sleep(0.015)
        assert r26b_held and r26b_held[0].is_set()
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0
        for _ in range(100):
            if any("optional_pair_reopened" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        # Release stale pre-closure shadow #2 -> MUST be closed/rejected and replaced by fresh shadow #3!
        r26b_hold[0].set()
        for _ in range(120):
            if len(ws_all) >= 3 and len(ws_all[2].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 3 and ws_all[1].closed, "stale pre-closure shadow #2 was adopted instead of rejected!"
        assert not loop_t.done()

    evs_r26b, ws_r26b, _hr26b, _mr26b = _run_dual_scenario(
        base_mon, _ws_factory_r26b, _driver_r26b, max_life_s=10.0, stagger_s=5.0, shadow_backoff_s=0.04, duration_s=3.0
    )
    assert all(w.closed for w in ws_r26b)

    # Regression R27 (Pass-4 Finding #7): Persistently rejected forget (RateLimit) retries 3x and recycles transport so orphan cannot persist!
    async def _run_r27_unforgettable_recycles_ws() -> None:
        class _R27WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forget_attempts = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "forget" in req:
                    self.forget_attempts += 1
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "error": {"code": "RateLimit", "message": "rate limit"}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r27 = _R27WS()
        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r27, reconnect_max_attempts=0
        ) as c_r27:
            c_r27.schedule_retired_forget(c_r27.generation, "sub-orphan-rl")
            for _ in range(80):
                if ws_r27.closed:
                    break
                await asyncio.sleep(0.02)
            assert ws_r27.forget_attempts == 3, f"expected 3 forget attempts before recycling WS, got {ws_r27.forget_attempts}"
            assert ws_r27.closed, "socket remained open with unforgettable orphan venue subscription!"

    asyncio.run(_run_r27_unforgettable_recycles_ws())

    # Regression R16b (Pass-5 Non-blocking #1): Peer quote stashed WHILE owner is STILL LIVE promotes cleanly on owner drop in BOTH slot orders!
    for owner_idx_16b in (0, 1):
        peer_idx_16b = 1 - owner_idx_16b
        r16b_ep = base_mon + 36
        async def _driver_r16b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path, oi: int = owner_idx_16b, pi: int = peer_idx_16b, ep_t: int = r16b_ep) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            await ws_all[oi].push_tick("frxUSDJPY", ep_t, 156.0)
            await asyncio.sleep(0.06)
            # Deliver ordered wire sequence [156.0 (overlap), 157.0 (new quote)] on peer -> positive overlap advances close to 157.0!
            await ws_all[pi].push_tick("frxUSDJPY", ep_t, 156.0)
            await ws_all[pi].push_tick("frxUSDJPY", ep_t, 157.0)
            await asyncio.sleep(0.06)
            ws_all[oi].force_drop()
            for _ in range(80):
                if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            await ws_all[pi].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
            for _ in range(80):
                if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)

        evs_r16b, ws_r16b, _hr16b, umap_r16b = _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
            _driver_r16b,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=3.0,
        )
        assert any(e.get("event") == "market_closed_standby" for e in evs_r16b)
        assert umap_r16b.get(r16b_ep) == 157.0, f"owner_idx={owner_idx_16b}: stashed peer tail failed to promote on owner drop: {umap_r16b.get(r16b_ep)}"
        assert all(w.closed for w in ws_r16b)

    # Regression R28 (Pass-5 Blocking #1 + Non-blocking #2): Late rescue preserves LAST quote of a second within a drain AND across drains (batched)!
    r28_e = base_mon + 30
    async def _driver_r28(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Slot 0 advances watermark directly to E+1 (missing E)
        await ws_all[0].push_tick("frxUSDJPY", r28_e + 1, 160.0)
        await asyncio.sleep(0.06)
        # Slot 1 delivers E=155.0, E=156.0 in drain 1, then E=157.0 and E+1=160.0 in drain 2 -> E MUST store 157.0!
        await ws_all[1].push_tick("frxUSDJPY", r28_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r28_e, 156.0)
        await asyncio.sleep(0.06)
        # Second drain from same rescuing reader (still at E, before E+1) updates E -> 157.0, while delayed peer E=154.0 is ignored!
        await ws_all[1].push_tick("frxUSDJPY", r28_e, 157.0)
        await ws_all[1].push_tick("frxUSDJPY", r28_e + 1, 160.0)
        await asyncio.sleep(0.06)
        await ws_all[0].push_tick("frxUSDJPY", r28_e, 154.0)
        await asyncio.sleep(0.06)
        await ws_all[1].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r28, ws_r28, _hr28, umap_r28 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r28, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r28)
    assert umap_r28.get(r28_e) == 157.0, f"late rescue lost last quote of rescued second: got {umap_r28.get(r28_e)}"
    assert all(w.closed for w in ws_r28)

    # Regression R29 (Pass-5 Blocking #2): Owner disconnects in same cycle peer reports core closure -> verified peer's closing quote preserved!
    r29_e = base_mon + 32
    async def _driver_r29(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r29_e, 155.0)
        await asyncio.sleep(0.06)
        # Same-cycle: owner drops AND verified peer delivers ordered [155.0 (overlap), 156.0] + MarketIsClosed!
        ws_all[0].force_drop()
        await ws_all[1].push_tick("frxUSDJPY", r29_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r29_e, 156.0)
        await ws_all[1].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r29, ws_r29, _hr29, umap_r29 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r29, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r29)
    assert umap_r29.get(r29_e) == 156.0, f"standby discarded verified survivor closing quote: got {umap_r29.get(r29_e)}"
    assert all(w.closed for w in ws_r29)

    # Regression R30 (Pass-5 Blocking #3): Stale ticks rejected on shadow adoption, AUDNZD reopen, AND block rollover of fresh reader!
    # (a) Shadow delivering stale tick (cur_max - 99) MUST be rejected!
    async def _driver_r30a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and ws_all[1].closed:
                break
            await asyncio.sleep(0.02)
        assert len(ws_all) >= 2 and ws_all[1].closed, "stale shadow was adopted instead of rejected!"
        assert not loop_t.done()

    evs_r30a, ws_r30a, _hr30a, _mr30a = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c, w, hl, initial_quote_override=({"frxUSDJPY": (base_mon - 99, 155.0)} if c == 2 else None)
        ),
        _driver_r30a,
        max_life_s=10.0,
        stagger_s=5.0,
        shadow_backoff_s=0.05,
        duration_s=2.0,
    )
    assert any(
        e.get("event") == "public_tick_shadow_dial_failed" and "shadow_stale_initial_tick" in str(e.get("error", ""))
        for e in evs_r30a
    ), f"expected shadow_stale_initial_tick rejection: {evs_r30a}"
    assert all(w.closed for w in ws_r30a)

    # (b) Optional-pair AUDNZD reprobe returning stale tick (-99s) MUST return slot_error (NOT optional_pair_reopened)!
    async def _driver_r30b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        await asyncio.sleep(0.05)
        wall[0] += 10.0
        for _ in range(100):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done()

    evs_r30b, ws_r30b, _hr30b, _mr30b = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, stale_audnzd_reprobe_offset_s=99),
        _driver_r30b,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and "optional_reprobe_stale_tick" in str(e.get("reason", "")) for e in evs_r30b), f"stale AUDNZD reprobe was not rejected: {evs_r30b}"
    assert not any(e.get("event") == "optional_pair_reopened" and e.get("pair") == "AUDNZD" for e in evs_r30b), f"stale AUDNZD reprobe falsely reopened: {evs_r30b}"
    assert all(w.closed for w in ws_r30b)

    # (c) Stale USDJPY lane on peer Slot 1 (while EURUSD ticks keep it alive) MUST block proactive rollover from retiring fresh Slot 0!
    async def _driver_r30c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Advance USDJPY ONLY on Slot 0 while keeping Slot 1 alive via EURUSD (Slot 1 lags on USDJPY!)
        for k_s in range(1, 5):
            await ws_all[0].push_tick("frxUSDJPY", base_mon + k_s, 155.1 + 0.01 * k_s)
            await ws_all[1].push_tick("frxEURUSD", base_mon + k_s, 1.10)
            await asyncio.sleep(0.08)
        assert not ws_all[0].closed, "proactive rollover retired fresh Slot 0 while peer Slot 1 was stale on USDJPY!"

    evs_r30c, ws_r30c, _hr30c, _mr30c = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r30c, max_life_s=0.18, stagger_s=0.09, duration_s=1.5
    )
    assert not any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("slot_id") == 0 and e.get("reason") == "proactive_staggered_rollover"
        for e in evs_r30c
    ), f"proactive rollover retired fresh Slot 0 despite lagging peer Slot 1: {evs_r30c}"
    assert all(w.closed for w in ws_r30c)

    # Regression R31 (Pass-5 Blocking #4): _WireDecimal sub ID rejected by subscribe() AND reconnect pump rejects int/float IDs & [] frames!
    async def _run_r31_wire_id_and_reconnect_guards() -> None:
        # (a) JSON numeric ID 42.5 (_WireDecimal) rejected by subscribe()
        class _R31FloatIdWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    await self.q.put(f'{{"req_id": {req["req_id"]}, "subscription": {{"id": 42.5}}, "tick": {{"epoch": 1700000000, "quote": 155.0}}}}')

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r31a = _R31FloatIdWS()
        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r31a, reconnect_max_attempts=0
        ) as c_r31a:
            got_err = False
            try:
                await c_r31a.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            except _ex_d.DerivAPIError:
                got_err = True
            assert got_err, "_WireDecimal subscription id 42.5 was NOT rejected!"

        # (b) Reconnect pump rejects integer sub_id 42 and survives [] array frame without crashing!
        open_idx = [0]

        class _R31ReconnWS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.q: asyncio.Queue[Any] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    if self.idx == 1:
                        await self.q.put(_json_d.dumps({"req_id": req["req_id"], "subscription": {"id": "valid-s1"}, "tick": {"epoch": 1700000000, "quote": 155.0}}))
                    else:
                        # Inject malformed JSON array [] BEFORE invalid integer sub_id 42!
                        await self.q.put("[]")
                        await self.q.put(_json_d.dumps({"req_id": req["req_id"], "subscription": {"id": 42}, "tick": {"epoch": 1700000001, "quote": 155.1}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                item = await self.q.get()
                if isinstance(item, Exception):
                    self.closed = True
                    raise item
                return str(item)

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait(_wse_d.ConnectionClosedError(None, None))

        ws_list_31: list[_R31ReconnWS] = []

        def _open_31(_u: str) -> _R31ReconnWS:
            open_idx[0] += 1
            w = _R31ReconnWS(open_idx[0])
            ws_list_31.append(w)
            return w

        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=_open_31, reconnect_max_attempts=2, reconnect_base_s=0.01
        ) as c_r31b:
            sub_31 = await c_r31b.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            ws_list_31[0].q.put_nowait(_wse_d.ConnectionClosedError(None, None))
            for _ in range(80):
                if c_r31b.generation >= 2 and sub_31.error is not None:
                    break
                await asyncio.sleep(0.015)
            assert c_r31b.generation >= 2 and sub_31.error is not None and "invalid subscription id" in sub_31.error, f"reconnect pump accepted int sub_id 42: err={sub_31.error!r}"
            assert not c_r31b._subs, f"invalid int sub_id 42 registered in _subs: {c_r31b._subs}"
            assert c_r31b.is_connected(), "reconnect pump crashed on [] frame!"

    asyncio.run(_run_r31_wire_id_and_reconnect_guards())

    # Regression R32 (Pass-5 Blocking #5): subscribe() waiting on _send_lock during generation rotation MUST NOT send on replacement socket!
    async def _run_r32_send_lock_rotation_zero_bytes() -> None:
        ws_sent_by_gen: dict[int, list[dict[str, Any]]] = {1: [], 2: []}
        gen_idx = [0]

        class _R32WS:
            def __init__(self, g: int) -> None:
                self.g = g
                self.q: asyncio.Queue[Any] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                ws_sent_by_gen[self.g].append(req)
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "subscription": {"id": f"s-g{self.g}"}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                item = await self.q.get()
                if isinstance(item, Exception):
                    self.closed = True
                    raise item
                return str(item)

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait(_wse_d.ConnectionClosedError(None, None))

        ws_32: list[_R32WS] = []

        def _open_32(_u: str) -> _R32WS:
            gen_idx[0] += 1
            w = _R32WS(gen_idx[0])
            ws_32.append(w)
            return w

        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=_open_32, reconnect_max_attempts=2, reconnect_base_s=0.01
        ) as c_r32:
            await c_r32._send_lock.acquire()
            sub_t = asyncio.create_task(c_r32.subscribe({"ticks": "frxUSDJPY", "subscribe": 1}))
            await asyncio.sleep(0.02)
            # Rotate connection to generation 2 while subscribe() is blocked waiting on _send_lock!
            ws_32[0].q.put_nowait(_wse_d.ConnectionClosedError(None, None))
            for _ in range(80):
                if c_r32.generation >= 2:
                    break
                await asyncio.sleep(0.015)
            c_r32._send_lock.release()
            got_err = False
            try:
                await sub_t
            except _ex_d.DerivAPIError:
                got_err = True
            assert got_err, "subscribe() did not fail on stale generation!"
            assert not ws_sent_by_gen[2], f"subscribe() sent orphan frame on replacement generation 2: {ws_sent_by_gen[2]}"

    asyncio.run(_run_r32_send_lock_rotation_zero_bytes())

    # Regression R33 (Pass-5 Blocking #6): Malformed forget error code=[] MUST NOT abort retries with TypeError; retries 3x and recycles WS!
    async def _run_r33_malformed_forget_code_retries() -> None:
        class _R33WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forget_attempts = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "forget" in req:
                    self.forget_attempts += 1
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "error": {"code": [], "message": "malformed code"}}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r33 = _R33WS()
        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r33, reconnect_max_attempts=0
        ) as c_r33:
            c_r33.schedule_retired_forget(c_r33.generation, "sub-malformed-err")
            for _ in range(80):
                if ws_r33.closed:
                    break
                await asyncio.sleep(0.02)
            assert ws_r33.forget_attempts == 3, f"malformed error.code=[] aborted retries early: {ws_r33.forget_attempts}"
            assert ws_r33.closed, "WS remained open after malformed forget error!"

    asyncio.run(_run_r33_malformed_forget_code_retries())

    # Regression R34 (Pass-5 Blocking #7): Warmup AUDNZD history MarketIsClosed detaches healthy sub AND sends generation-bound forget!
    async def _driver_r34(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if ws_all and any("frxAUDNZD" in fid for fid in ws_all[0].forgets):
                break
            await asyncio.sleep(0.02)
        assert ws_all and any("frxAUDNZD" in fid for fid in ws_all[0].forgets), f"warmup did not forget detached healthy AUDNZD sub: {ws_all[0].forgets if ws_all else []}"
        assert not loop_t.done()

    evs_r34, ws_r34, _hr34, _mr34 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, close_audnzd_on_hist=True),
        _driver_r34,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
    )
    assert any(e.get("event") == "optional_pair_market_closed" for e in evs_r34)
    assert all(w.closed for w in ws_r34)

    # Regression R35 (Pass-5 Blocking #8): Queued tick +6s ahead at receipt time is STILL rejected even if wall clock advances +2s before drain!
    async def _run_r35_receipt_wall_skew() -> None:
        r35_wall = [float(base_mon + 10)]
        orig_tm_35 = _tm_d.time
        _tm_d.time = lambda: r35_wall[0]  # type: ignore[assignment]
        try:
            class _R35WS:
                def __init__(self) -> None:
                    self.q: asyncio.Queue[str] = asyncio.Queue()
                    self.closed = False

                async def send(self, text: str) -> None:
                    req = _json_d.loads(text)
                    if "ticks" in req:
                        await self.q.put(_json_d.dumps({
                            "req_id": req["req_id"],
                            "subscription": {"id": "sub-r35"},
                            "tick": {"epoch": int(r35_wall[0]), "quote": 155.0},
                        }))

                async def recv(self) -> str:
                    if self.closed:
                        raise _wse_d.ConnectionClosedError(None, None)
                    return await self.q.get()

                async def close(self, *a: Any, **kw: Any) -> None:
                    self.closed = True
                    self.q.put_nowait("")

            ws_r35 = _R35WS()
            async with _ex_d.SotaDerivAsyncClient(
                _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r35, reconnect_max_attempts=0
            ) as c_r35:
                sub_35 = await c_r35.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
                # Drain initial tick
                sub_35.queue.get_nowait()
                getattr(sub_35, "_recv_monos").popleft()
                getattr(sub_35, "_recv_walls").popleft()
                # Push tick +6s ahead at receipt wall time (10 + 6 = 16 > 10 + 5)!
                await ws_r35.q.put(_json_d.dumps({
                    "subscription": {"id": "sub-r35"},
                    "tick": {"epoch": int(r35_wall[0]) + 6, "quote": 159.0},
                }))
                for _ in range(40):
                    if not sub_35.queue.empty():
                        break
                    await asyncio.sleep(0.01)
                assert not sub_35.queue.empty()
                # Advance wall clock by +2s BEFORE drain so drain-time delta is only +4s (<=5s), while receipt delta was +6s!
                r35_wall[0] += 2.0
                rw_rec = getattr(sub_35, "_recv_walls").popleft()
                fr_rec = sub_35.queue.get_nowait()
                assert int(fr_rec["tick"]["epoch"]) > int(rw_rec) + int(_ex_d.MAX_FUTURE_TICK_SKEW_S), (
                    f"receipt wall timestamp did not capture pre-delay skew: ep={fr_rec['tick']['epoch']}, rw={rw_rec}"
                )
        finally:
            _tm_d.time = orig_tm_35  # type: ignore[assignment]

    asyncio.run(_run_r35_receipt_wall_skew())

    # Regression R35b: End-to-end run_integrated_vps_loop rejects queued +6s future tick even after wall advances +2s before drain!
    async def _driver_r35b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        bad_ep = int(wall[0]) + 6
        await ws_all[1].push_tick("frxUSDJPY", bad_ep, 159.0, advance_wall=False)
        await asyncio.sleep(0.005)
        # Advance wall +2s immediately so drain sees delta=+4s, while receipt-time delta was +6s (>5s)!
        wall[0] += 2.0
        for _ in range(80):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert not loop_t.done()

    evs_r35b, ws_r35b, _hr35b, _mr35b = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r35b, max_life_s=10.0, stagger_s=5.0, duration_s=2.0
    )
    assert any(
        e.get("event") == "public_tick_slot_dropped" and "drain_error:invalid public tick values" in str(e.get("reason", ""))
        for e in evs_r35b
    ), f"queued +6s tick bypassed receipt-time validation after +2s wall advance: {evs_r35b}"
    assert all(w.closed for w in ws_r35b)

    # Regression R36 (Pass-6 Blocking #1): Delayed closing quote (E, 156.0) after Slot 0 already delivered (E, 155.0) & (E+1, 158.0) MUST win!
    r36_e = base_mon + 33
    async def _driver_r36(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r36_e, 155.0)
        await ws_all[0].push_tick("frxUSDJPY", r36_e + 1, 158.0)
        await asyncio.sleep(0.06)
        # Slot 1 delivers (E, 155.0), (E, 156.0), (E+1, 158.0) in wire order -> MUST advance E from 155.0 to 156.0!
        await ws_all[1].push_tick("frxUSDJPY", r36_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r36_e, 156.0)
        await ws_all[1].push_tick("frxUSDJPY", r36_e + 1, 158.0)
        await asyncio.sleep(0.06)
        # Delayed older quote (E, 154.0) from Slot 0 (never matching 156.0) MUST NOT rewind 156.0!
        await ws_all[0].push_tick("frxUSDJPY", r36_e, 154.0)
        await asyncio.sleep(0.06)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r36, ws_r36, _hr36, umap_r36 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r36, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r36)
    assert umap_r36.get(r36_e) == 156.0, f"delayed closing quote at E was dropped or rewound: got {umap_r36.get(r36_e)}"
    assert all(w.closed for w in ws_r36)

    # Regression R37 (Pass-6 Blocking #2 + Pass-7 Blocking #5): Coverage sync MUST NOT retire Slot 0 (past grace on USDJPY)
    # while Slot 1 is newly behind on EURUSD (still WITHIN grace — distinguishes strict survivor check from grace-period bug!).
    orig_grace_r37 = _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S
    _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = 0.28  # type: ignore[misc]
    try:
        async def _driver_r37(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            # t=0.00s: Slot 1 advances USDJPY -> Slot 0 begins lagging on USDJPY (grace=0.28s).
            await ws_all[1].push_tick("frxUSDJPY", base_mon + 2, 155.2)
            await asyncio.sleep(0.20)
            # t=0.20s: Slot 0 advances EURUSD -> Slot 1 begins lagging on EURUSD (within grace!).
            await ws_all[0].push_tick("frxEURUSD", base_mon + 2, 1.12)
            await asyncio.sleep(0.14)
            # t=0.34s: Slot 0 is PAST grace on USDJPY (0.34s > 0.28s), while Slot 1 is WITHIN grace on EURUSD (0.14s < 0.28s)!
            # Buggy grace-qualified survivor WOULD retire Slot 0 here; strict survivor check MUST keep Slot 0 alive!
            assert not ws_all[0].closed and not ws_all[1].closed, "coverage sync retired sole current reader for EURUSD while survivor lagged within grace!"
            # Once Slot 1 catches up on EURUSD, Slot 1 is strictly fresh on ALL pairs -> NOW retires stale Slot 0 safely!
            await ws_all[1].push_tick("frxEURUSD", base_mon + 2, 1.12)
            for _ in range(80):
                if ws_all[0].closed:
                    break
                await asyncio.sleep(0.02)
            assert ws_all[0].closed, "coverage sync did not retire stale Slot 0 after Slot 1 became strictly fresh on all pairs!"

        evs_r37, ws_r37, _hr37, _mr37 = _run_dual_scenario(
            base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r37, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
        )
        assert any(
            e.get("event") == "public_tick_slot_rolled_over" and e.get("slot_id") == 0 and e.get("reason") == "pair_coverage_sync"
            for e in evs_r37
        ), f"missing safe post-catchup pair_coverage_sync: {evs_r37}"
        assert all(w.closed for w in ws_r37)
    finally:
        _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = orig_grace_r37  # type: ignore[misc]

    # Regression R38 (Pass-6 Blocking #3 + Pass-7 Blocking #6): TRUE same-generation disconnect (generation==1, connected==False, _dead==None)
    # + core_closed on owner MUST NOT block connected peer's closing quote!
    r38_e = base_mon + 34
    pub_clients_r38: list[Any] = []
    async def _driver_r38(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        assert len(pub_clients_r38) >= 2
        cli0_38 = pub_clients_r38[0]
        await ws_all[0].push_tick("frxUSDJPY", r38_e, 155.0)
        await asyncio.sleep(0.06)
        # Same-generation transport retirement (exact _retire_wedged_ws state: generation stays 1, is_connected()==False, _dead is None!)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await ws_all[1].push_tick("frxUSDJPY", r38_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r38_e, 156.0)
        await ws_all[1].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        cli0_38._retired_ws = cli0_38._ws
        cli0_38._connected.clear()
        assert cli0_38.generation == 1 and not cli0_38.is_connected() and cli0_38._dead is None
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        assert cli0_38.generation == 1, f"R38 rotated generation instead of testing same-generation disconnect: gen={cli0_38.generation}"

    evs_r38, ws_r38, _hr38, umap_r38 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r38,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.0,
        pub_clients_out=pub_clients_r38,
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r38)
    assert umap_r38.get(r38_e) == 156.0, f"same-generation disconnected owner blocked connected peer closing quote: got {umap_r38.get(r38_e)}"
    assert all(w.closed for w in ws_r38)

    # Regression R39 (Pass-6 Blocking #4): Subscribe reply AND pre-registration buffered tick preserve receipt-time wall timestamps across wall advance before registration!
    async def _run_r39_presub_and_ack_receipt_ts() -> None:
        r39_wall = [float(base_mon + 10)]
        orig_tm_39 = _tm_d.time
        _tm_d.time = lambda: r39_wall[0]  # type: ignore[assignment]
        try:
            class _R39WS:
                def __init__(self) -> None:
                    self.q: asyncio.Queue[str] = asyncio.Queue()
                    self.closed = False

                async def send(self, text: str) -> None:
                    req = _json_d.loads(text)
                    if "ticks" in req:
                        # Deliver pre-sub tick AND subscribe ACK BOTH +6s ahead at wall=base_mon+10!
                        await self.q.put(_json_d.dumps({
                            "subscription": {"id": "sub-r39"},
                            "tick": {"epoch": int(r39_wall[0]) + 6, "quote": 159.1},
                        }))
                        await self.q.put(_json_d.dumps({
                            "req_id": req["req_id"],
                            "subscription": {"id": "sub-r39"},
                            "tick": {"epoch": int(r39_wall[0]) + 6, "quote": 159.0},
                        }))

                async def recv(self) -> str:
                    if self.closed:
                        raise _wse_d.ConnectionClosedError(None, None)
                    return await self.q.get()

                async def close(self, *a: Any, **kw: Any) -> None:
                    self.closed = True
                    self.q.put_nowait("")

            ws_r39 = _R39WS()
            async with _ex_d.SotaDerivAsyncClient(
                _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r39, reconnect_max_attempts=0
            ) as c_r39:
                orig_reg = c_r39._register_sub_and_replay_presub

                def _delayed_reg(sub_a: Any, sid_a: str, init_fr: dict[str, Any]) -> None:
                    # Advance wall +2s BEFORE registration calls _offer() -> receipt time MUST still be base_mon+10!
                    r39_wall[0] += 2.0
                    orig_reg(sub_a, sid_a, init_fr)

                c_r39._register_sub_and_replay_presub = _delayed_reg  # type: ignore[method-assign]
                sub_39 = await c_r39.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
                walls_39 = list(getattr(sub_39, "_recv_walls"))
                assert len(walls_39) == 2, f"expected initial + pre_sub frame walls, got {walls_39}"
                for w_i in walls_39:
                    assert int(w_i) == base_mon + 10, f"registration overwrote receipt wall time: got {w_i} vs {base_mon + 10}"
                    assert (base_mon + 16) > int(w_i) + int(_ex_d.MAX_FUTURE_TICK_SKEW_S)
                assert not c_r39._frame_recv_ts, f"leaked _frame_recv_ts entries: {c_r39._frame_recv_ts}"
        finally:
            _tm_d.time = orig_tm_39  # type: ignore[assignment]

    asyncio.run(_run_r39_presub_and_ack_receipt_ts())

    # Regression R40 (Pass-6 Blocking #5): Stream-level AUDNZD MarketIsClosed sends forget on BOTH the errored slot AND peer across two cycles!
    async def _driver_r40(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Cycle 1: stream-level MarketIsClosed on Slot 0 -> BOTH Slot 0 AND Slot 1 MUST send forget for frxAUDNZD!
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("frxAUDNZD" in f for f in ws_all[0].forgets) and any("frxAUDNZD" in f for f in ws_all[1].forgets):
                break
            await asyncio.sleep(0.02)
        assert any("frxAUDNZD" in f for f in ws_all[0].forgets), f"stream-errored Slot 0 skipped forget: {ws_all[0].forgets}"
        assert any("frxAUDNZD" in f for f in ws_all[1].forgets), f"peer Slot 1 skipped forget: {ws_all[1].forgets}"
        # Reopen AUDNZD on Slot 0, then trigger Cycle 2 stream-level closure -> second forget sent on Slot 0!
        wall[0] += 10.0
        for _ in range(100):
            if any("optional_pair_reopened" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        prev_fg_0 = sum(1 for f in ws_all[0].forgets if "frxAUDNZD" in f)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if sum(1 for f in ws_all[0].forgets if "frxAUDNZD" in f) >= prev_fg_0 + 1:
                break
            await asyncio.sleep(0.02)
        assert sum(1 for f in ws_all[0].forgets if "frxAUDNZD" in f) >= prev_fg_0 + 1, f"cycle-2 stream closure skipped forget: {ws_all[0].forgets}"

    evs_r40, ws_r40, _hr40, _mr40 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r40, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert all(w.closed for w in ws_r40)

    # Regression R41 (Pass-6 Blocking #6): Whitespace-padded sub ID " s " is rejected at subscribe() AND dropped at _dispatch() without polluting _pre_sub!
    async def _run_r41_padded_sub_id_rejected() -> None:
        class _R41WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({
                        "req_id": req["req_id"],
                        "subscription": {"id": " s "},
                        "tick": {"epoch": 1700000000, "quote": 155.0},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r41 = _R41WS()
        async with _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r41, reconnect_max_attempts=0
        ) as c_r41:
            got_err = False
            try:
                await c_r41.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            except _ex_d.DerivAPIError:
                got_err = True
            assert got_err, "whitespace-padded subscription ID ' s ' was accepted/normalized!"
            assert not c_r41._subs
            await ws_r41.q.put(_json_d.dumps({"subscription": {"id": " s "}, "tick": {"epoch": 1700000001, "quote": 155.1}}))
            await asyncio.sleep(0.03)
            assert " s " not in c_r41._pre_sub and "s" not in c_r41._pre_sub, f"padded sub ID polluted _pre_sub: {c_r41._pre_sub}"

    asyncio.run(_run_r41_padded_sub_id_rejected())

    # Regression R42 (Pass-7 Blocking #1A & #1B):
    # (a) Newly joined shadow's delayed initial ACK snapshot MUST NOT rewind warmup-seeded quote on live owner!
    async def _driver_r42a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r42a, ws_r42a, _hr42a, umap_r42a = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c, w, hl, initial_quote_override=({"frxUSDJPY": (base_mon, 156.0)} if c == 1 else {"frxUSDJPY": (base_mon, 154.0)})
        ),
        _driver_r42a,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r42a)
    assert umap_r42a.get(base_mon) == 156.0, f"delayed shadow initial ACK rewound warmup-seeded quote: got {umap_r42a.get(base_mon)}"
    assert all(w.closed for w in ws_r42a)

    # (b) 258 quotes in one second (>256 old cap) MUST NOT allow delayed peer quote #257 to overwrite owner quote #258!
    r42b_e = base_mon + 39
    async def _driver_r42b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # First bring BOTH Slot 0 & Slot 1 to quote 256 so peer cursor genuinely reaches 256 before Slot 0 advances to 257 & 258!
        for q_i in range(1, 257):
            await ws_all[0].push_tick("frxUSDJPY", r42b_e, 100.0 + float(q_i))
        await asyncio.sleep(0.08)
        for q_i in range(1, 257):
            await ws_all[1].push_tick("frxUSDJPY", r42b_e, 100.0 + float(q_i))
        await asyncio.sleep(0.08)
        await ws_all[0].push_tick("frxUSDJPY", r42b_e, 357.0)
        await ws_all[0].push_tick("frxUSDJPY", r42b_e, 358.0)
        await asyncio.sleep(0.08)
        # Peer is now at cursor 256 while owner is at 258 (358.0); delayed 357.0 MUST NOT overwrite 358.0!
        await ws_all[1].push_tick("frxUSDJPY", r42b_e, 357.0)
        await asyncio.sleep(0.06)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r42b, ws_r42b, _hr42b, umap_r42b = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r42b, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r42b)
    assert umap_r42b.get(r42b_e) == 358.0, f"256-quote cap allowed delayed quote 357.0 to overwrite 358.0: got {umap_r42b.get(r42b_e)}"
    assert all(w.closed for w in ws_r42b)

    # Regression R43 (Pass-7 Blocking #2): Standby two-phase validation retires invalid owner before draining valid peer,
    # AND single-slot closing-tail validation error MUST fail closed (never suppressed)!
    r43a_e = base_mon + 37
    async def _driver_r43a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r43a_e, 155.0)
        await asyncio.sleep(0.06)
        # Connected owner queues a malformed tick + core closure while valid peer delivers ordered [155.0 (overlap), 157.0]!
        await ws_all[0].push_tick("frxUSDJPY", r43a_e, None)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        await ws_all[1].push_tick("frxUSDJPY", r43a_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r43a_e, 157.0)
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r43a, ws_r43a, _hr43a, umap_r43a = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r43a, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r43a)
    assert umap_r43a.get(r43a_e) == 157.0, f"invalid owner blocked valid peer closing quote in standby: got {umap_r43a.get(r43a_e)}"
    assert all(w.closed for w in ws_r43a)

    # (b) Single-slot closing-tail malformed tick MUST fail closed with ExecutorError!
    async def _driver_r43b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        await asyncio.sleep(0.05)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 5, None)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)
        assert loop_t.done(), "single-slot closing-tail malformed tick was silently swallowed during standby!"

    _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl),
        _driver_r43b,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
        expect_error=True,
        expect_error_substr="malformed public tick",
    )

    # Regression R44 (Pass-7 Blocking #3): Dropping current reader leaves lagging survivor ineligible to score -> triggers full core history repair!
    orig_grace_r44 = _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S
    _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = 0.08  # type: ignore[misc]
    try:
        async def _driver_r44(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            # Slot 0 advances USDJPY to base_mon+40 while Slot 1 stays stuck at base_mon, then Slot 0 drops!
            await ws_all[0].push_tick("frxUSDJPY", base_mon + 40, 155.4)
            await asyncio.sleep(0.05)
            ws_all[0].force_drop()
            # Advance strictly INSIDE the >=1.2s scoring gate while Slot 1 is still lagging -> MUST NOT score stale minute, MUST trigger core gap repair!
            wall[0] = float(base_mon + 62)
            for _ in range(100):
                if any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    if any(cid >= 3 for cid, _, _, _ in hl):
                        break
                await asyncio.sleep(0.02)
            assert any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")), "lagging sole survivor did not trigger core gap repair!"
            assert any(cid >= 3 for cid, _, _, _ in hl), f"expected full history repair on conn>=3, got hist_log={hl}"

        evs_r44, ws_r44, hr_r44, _mr44 = _run_dual_scenario(
            base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r44, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
        )
        assert any(e.get("event") == "public_tick_core_gap_repair_required" and e.get("pair") == "USDJPY" for e in evs_r44)
        # Verify ZERO book_scored occurred BEFORE core gap repair!
        ev_names_44 = [e.get("event") for e in evs_r44]
        repair_idx_44 = ev_names_44.index("public_tick_core_gap_repair_required")
        assert "book_scored" not in ev_names_44[:repair_idx_44], f"lagging sole survivor scored before core gap repair: {ev_names_44[:repair_idx_44]}"
        assert all(w.closed for w in ws_r44)
    finally:
        _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = orig_grace_r44  # type: ignore[misc]

    # Regression R45 (Pass-7 Blocking #4) & R46 (Pass-7 Non-blocking #1):
    # Zero _frame_recv_ts/_pre_sub leaks across unsolicited unknown IDs, send failure after ACK, and close(); deduplicated forget scheduling!
    async def _run_r45_r46_ts_cleanup_and_forget_dedup() -> None:
        class _R45WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []
                self.raise_after_ack = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({"req_id": req["req_id"], "forget": 1}))
                    return
                if "ticks" in req and self.raise_after_ack:
                    await self.q.put(_json_d.dumps({
                        "req_id": req["req_id"],
                        "subscription": {"id": "sub-send-err"},
                        "tick": {"epoch": 1700000000, "quote": 155.0},
                    }))
                    await asyncio.sleep(0.02)
                    raise OSError("simulated post-ACK send failure")

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r45 = _R45WS()
        c_r45 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r45, reconnect_max_attempts=0
        )
        await c_r45.connect()
        try:
            # (a) Unsolicited unknown sub_id when no subscribe is in flight MUST NOT pollute _pre_sub or _frame_recv_ts!
            await ws_r45.q.put(_json_d.dumps({"subscription": {"id": "unknown-unsolicited"}, "tick": {"epoch": 1700000000, "quote": 155.0}}))
            await asyncio.sleep(0.03)
            assert not c_r45._pre_sub and not c_r45._frame_recv_ts, f"unsolicited unknown ID leaked: pre={c_r45._pre_sub} ts={c_r45._frame_recv_ts}"

            # (b) ACK arrives before send() raises -> forget scheduled AND _frame_recv_ts stays empty!
            ws_r45.raise_after_ack = True
            try:
                await c_r45.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            except _ex_d.DerivAPIError:
                pass
            await asyncio.sleep(0.04)
            assert "sub-send-err" in ws_r45.forgets
            assert not c_r45._frame_recv_ts and not c_r45._pre_sub, f"post-ACK send failure leaked ts: {c_r45._frame_recv_ts}"

            # (c) R46: Duplicate schedule_retired_forget() calls on same (gen, sub_id) send strictly ONE forget!
            c_r45.schedule_retired_forget(c_r45.generation, "sub-dedup-1")
            c_r45.schedule_retired_forget(c_r45.generation, "sub-dedup-1")
            await asyncio.sleep(0.04)
            assert ws_r45.forgets.count("sub-dedup-1") == 1, f"duplicate forgets sent: {ws_r45.forgets}"
        finally:
            await c_r45.close()
        assert not c_r45._frame_recv_ts and not c_r45._pre_sub, f"close() retained entries: ts={c_r45._frame_recv_ts} pre={c_r45._pre_sub}"

    asyncio.run(_run_r45_r46_ts_cleanup_and_forget_dedup())

    # Regression R47 (Pass-8 Blocking #1):
    # (a) 258 same-second quotes [1.0, 2.0, ..., 1.0]: delayed peer 1.0 then 2.0 MUST NOT match tail 1.0 and overwrite close!
    r47a_e = base_mon + 41
    async def _driver_r47a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r47a_e, 151.0)
        await ws_all[0].push_tick("frxUSDJPY", r47a_e, 152.0)
        for q_i in range(2, 257):
            await ws_all[0].push_tick("frxUSDJPY", r47a_e, 160.0 + float(q_i) * 0.01)
        await ws_all[0].push_tick("frxUSDJPY", r47a_e, 151.0)
        await asyncio.sleep(0.08)
        # Delayed peer sends prefix 151.0 then 152.0 -> MUST match index 0 & 1, NEVER index 257 (rewinding close to 152.0)!
        await ws_all[1].push_tick("frxUSDJPY", r47a_e, 151.0)
        await ws_all[1].push_tick("frxUSDJPY", r47a_e, 152.0)
        await asyncio.sleep(0.06)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r47a, ws_r47a, _hr47a, umap_r47a = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r47a, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r47a)
    assert umap_r47a.get(r47a_e) == 151.0, f"R47a delayed prefix rewound close to 152.0: got {umap_r47a.get(r47a_e)}"
    assert all(w.closed for w in ws_r47a)

    # (b) Exact MAX_SAME_SECOND_QUOTES (4096) quotes at one second stay 100% intact (NO eviction!),
    # so a delayed peer matches from index 0 and NEVER rewinds close; tick #4097 fails closed!
    r47b_e = base_mon + 42
    async def _driver_r47b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r47b_e, 151.0)
        await ws_all[0].push_tick("frxUSDJPY", r47b_e, 152.0)
        for q_i in range(2, 2050):
            await ws_all[0].push_tick("frxUSDJPY", r47b_e, 160.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.08)
        for q_i in range(2050, 4095):
            await ws_all[0].push_tick("frxUSDJPY", r47b_e, 160.0 + float(q_i) * 0.001)
        await ws_all[0].push_tick("frxUSDJPY", r47b_e, 151.0)
        await asyncio.sleep(0.10)
        # All 4,096 quotes remain intact (NO prefix eviction!): delayed peer [151.0, 152.0] matches indices 0..1 and NEVER rewinds close!
        await ws_all[1].push_tick("frxUSDJPY", r47b_e, 151.0)
        await ws_all[1].push_tick("frxUSDJPY", r47b_e, 152.0)
        await asyncio.sleep(0.08)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r47b, ws_r47b, _hr47b, umap_r47b = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r47b, max_life_s=10.0, stagger_s=5.0, duration_s=4.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r47b)
    assert umap_r47b.get(r47b_e) == 151.0, f"R47b 4096-quote peer rewound close: got {umap_r47b.get(r47b_e)}"
    assert all(w.closed for w in ws_r47b)

    # Regression R48 (Pass-8 Blocking #2): Past-grace survivor with already-queued catch-up tick survives BOTH
    # (a) peer disconnect AND (b) peer drain error without triggering core gap repair!
    orig_grace_r48 = _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S
    _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = 0.08  # type: ignore[misc]
    try:
        r48_e = base_mon + 43
        for mode_r48 in ("disconnect", "drain_err"):
            async def _driver_r48(
                loop_t: asyncio.Task[Any],
                wall: list[float],
                ws_all: list[_DualPubWS],
                _hl: list[Any],
                ld: Path,
                _mode: str = mode_r48,
            ) -> None:
                for _ in range(100):
                    if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                        if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                            break
                    await asyncio.sleep(0.015)
                # Split lead so pair_coverage_sync keeps both slots alive while Slot 1's USDJPY lag exceeds 0.08s grace!
                await ws_all[0].push_tick("frxUSDJPY", r48_e, 155.4)
                await ws_all[1].push_tick("frxEURUSD", r48_e, 1.1234)
                await asyncio.sleep(0.14)
                # Simultaneously queue Slot 1's catch-up USDJPY tick AND fault/drop Slot 0!
                await ws_all[1].push_tick("frxUSDJPY", r48_e, 155.4)
                if _mode == "disconnect":
                    ws_all[0].force_drop()
                else:
                    await ws_all[0].push_tick("frxUSDJPY", r48_e, None)
                await asyncio.sleep(0.15)
                # Confirm Slot 1 survived by continuing to ingest a newer tick on Slot 1 and entering standby cleanly!
                await ws_all[1].push_tick("frxUSDJPY", r48_e + 1, 155.9)
                await asyncio.sleep(0.06)
                await ws_all[1].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
                for _ in range(80):
                    if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                    await asyncio.sleep(0.02)

            evs_r48, ws_r48, hl_r48, umap_r48 = _run_dual_scenario(
                base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r48, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
            )
            assert any(e.get("event") == "public_tick_slot_dropped" and e.get("slot_id") == 0 for e in evs_r48), f"R48 ({mode_r48}) missing slot 0 drop"
            assert not any(e.get("event") == "public_tick_core_gap_repair_required" for e in evs_r48), f"R48 ({mode_r48}) falsely fired core gap repair before ingesting catch-up tick!"
            assert all(cid < 3 for cid, _, _, _ in hl_r48), f"R48 ({mode_r48}) triggered unnecessary history repair: {hl_r48}"
            assert umap_r48.get(r48_e + 1) == 155.9, f"R48 ({mode_r48}) survivor tick lost: got {umap_r48.get(r48_e + 1)}"
            assert all(w.closed for w in ws_r48)
    finally:
        _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = orig_grace_r48  # type: ignore[misc]

    # Regression R49 (Pass-8 Blocking #3):
    # (a) Split-pair delivery skew across 2 healthy readers (Slot 0 leads USDJPY, Slot 1 leads EURUSD) MUST still score minute!
    async def _driver_r49a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.5)
        await ws_all[1].push_tick("frxEURUSD", base_mon + 59, 1.125)
        await asyncio.sleep(0.06)
        wall[0] = float(base_mon + 62)
        for _ in range(100):
            if any("book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r49a, ws_r49a, _hl49a, _um49a = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r49a, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "book_scored" for e in evs_r49a), f"R49a split-pair skew skipped minute scoring: {[e.get('event') for e in evs_r49a]}"
    assert all(w.closed for w in ws_r49a)

    # (b) Sole survivor lagging at close+0.1s MUST NOT burn minute before catching up at close+1.3s!
    async def _driver_r49b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.6)
        await asyncio.sleep(0.05)
        ws_all[0].force_drop()
        # Cross minute close by 0.1s while Slot 1 is still behind on USDJPY -> MUST defer instead of burning minute!
        wall[0] = float(base_mon + 60.1)
        await asyncio.sleep(0.10)
        # Now Slot 1 catches up at close+1.3s -> minute MUST score!
        await ws_all[1].push_tick("frxUSDJPY", base_mon + 59, 155.6, advance_wall=False)
        wall[0] = float(base_mon + 61.3)
        for _ in range(100):
            if any("book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r49b, ws_r49b, _hl49b, _um49b = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r49b, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "book_scored" for e in evs_r49b), f"R49b lagging-at-close+0.1s burned minute before catch-up at close+1.3s: {[e.get('event') for e in evs_r49b]}"
    assert all(w.closed for w in ws_r49b)

    # Regression R50 (Pass-8 Blocking #4): Pending forget retry after RateLimit MUST abort when same sub_id reopens on same generation!
    async def _run_r50_forget_retry_reused_sub_id() -> None:
        class _R50WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-reused-same-gen"},
                        "tick": {"epoch": 1700000000, "quote": 155.0},
                    }))
                    return
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "error": {"code": "RateLimit", "message": "Rate limit exceeded"},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r50 = _R50WS()
        c_r50 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r50, reconnect_max_attempts=0
        )
        await c_r50.connect()
        try:
            sub1 = await c_r50.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            assert sub1.sub_id == "sub-reused-same-gen"
            c_r50.clear_optional_market_closed_subscription(sub1)
            c_r50.schedule_retired_forget(c_r50.generation, "sub-reused-same-gen")
            await asyncio.sleep(0.015)
            assert len(ws_r50.forgets) == 1
            # Re-subscribe the EXACT SAME sub_id on the SAME generation BEFORE 0.05s/0.15s retries fire!
            sub2 = await c_r50.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            assert sub2.sub_id == "sub-reused-same-gen"
            await asyncio.sleep(0.28)
            assert len(ws_r50.forgets) == 1, f"pending forget retry fired against reopened sub_id: {ws_r50.forgets}"
            assert not ws_r50.closed and c_r50.is_connected(), "pending forget retry closed reopened sub's websocket!"
            assert c_r50._subs.get("sub-reused-same-gen") is sub2
        finally:
            await c_r50.close()

    asyncio.run(_run_r50_forget_retry_reused_sub_id())

    # Regression R51 (Pass-8 Blocking #5): Disconnected core_closed Slot 0 + fatal_err Slot 1 MUST raise ExecutorError (NOT standby)!
    async def _driver_r51(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        ws_all[0].queue_drop()
        await ws_all[1].push_error("frxUSDJPY", "InvalidSymbol", "Symbol is invalid.")
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)
        assert loop_t.done(), "disconnected core_closed + peer fatal_err did not fail closed!"

    _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r51,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
        expect_error=True,
        expect_error_substr="InvalidSymbol",
    )

    # Regression R52 (Pass-8 Blocking #6 & #7):
    # (a) ACK-only warmup with zero live ticks MUST fail closed with warmup_missing_initial_live_tick!
    async def _driver_r52a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)
        assert loop_t.done(), "ACK-only warmup with zero live ticks did not fail closed!"

    _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, omit_initial_tick_field=True),
        _driver_r52a,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
        expect_error=True,
        expect_error_substr="warmup_missing_initial_live_tick",
    )

    # (b) >256 pre-registration frames before subscribe() completes MUST carry overflow into sub.overflow!
    async def _run_r52b_presub_overflow_propagated() -> None:
        class _R52bWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    # Push 258 pre-registration stream frames BEFORE ACK resolves (base _pre_sub caps at 256 -> overflow == 2)!
                    for k_p in range(258):
                        await self.q.put(_json_d.dumps({
                            "subscription": {"id": "sub-pre-ov-1"},
                            "tick": {"epoch": 1700000000 + k_p, "quote": 155.0 + 0.001 * k_p},
                        }))
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-pre-ov-1"},
                        "tick": {"epoch": 1700000300, "quote": 156.0},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r52b = _R52bWS()
        c_r52b = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r52b, reconnect_max_attempts=0
        )
        await c_r52b.connect()
        try:
            sub_ov = await c_r52b.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            assert sub_ov.overflow == 2, f"pre-registration truncation failed to propagate into sub.overflow: got {sub_ov.overflow}"
            assert not c_r52b._pre_sub_overflow, f"_pre_sub_overflow leaked after registration: {c_r52b._pre_sub_overflow}"
        finally:
            await c_r52b.close()

    asyncio.run(_run_r52b_presub_overflow_propagated())

    # Regression R47c (Pass-9 Blocking #1A): Older peer delivering unmatched delayed 155.0 when newer owner seeded 156.0
    # MUST NOT rewind close 156.0 -> 155.0 even when owner drops!
    r47c_e = base_mon + 44
    async def _driver_r47c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Newer Slot 1 commits 156.0 first; older Slot 0 delivers unmatched pre-overlap 155.0; Slot 1 drops!
        await ws_all[1].push_tick("frxUSDJPY", r47c_e, 156.0)
        await asyncio.sleep(0.05)
        await ws_all[0].push_tick("frxUSDJPY", r47c_e, 155.0)
        await asyncio.sleep(0.05)
        ws_all[1].force_drop()
        for _ in range(80):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r47c, ws_r47c, _hr47c, umap_r47c = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r47c, max_life_s=10.0, stagger_s=5.0, duration_s=3.0
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r47c)
    assert umap_r47c.get(r47c_e) == 156.0, f"R47c unmatched older peer rewound close 156.0 -> {umap_r47c.get(r47c_e)}"
    assert all(w.closed for w in ws_r47c)

    # Regression R50b (Pass-9 Blocking #2): Replacement subscribe() held inside ws.send() across forget retry delay
    # MUST NOT let queued forget retry send a second forget after ACK reuses the same ID!
    async def _run_r50b_forget_retry_blocked_by_inflight_subscribe() -> None:
        hold_sub_send = asyncio.Event()
        sub_send_entered = asyncio.Event()

        class _R50bWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []
                self.sub_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 2:
                        sub_send_entered.set()
                        await hold_sub_send.wait()
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r50b-reuse"},
                        "tick": {"epoch": 1700000000 + self.sub_calls, "quote": 155.0},
                    }))
                    return
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "error": {"code": "RateLimit", "message": "Rate limit exceeded"},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r50b = _R50bWS()
        c_r50b = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r50b, reconnect_max_attempts=0
        )
        await c_r50b.connect()
        try:
            sub1 = await c_r50b.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r50b.clear_optional_market_closed_subscription(sub1)
            c_r50b.schedule_retired_forget(c_r50b.generation, "sub-r50b-reuse")
            await asyncio.sleep(0.015)
            assert len(ws_r50b.forgets) == 1
            # Launch replacement subscribe that blocks inside ws.send() across the 0.05s retry delay!
            sub2_task = asyncio.create_task(c_r50b.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}))
            await asyncio.wait_for(sub_send_entered.wait(), timeout=1.0)
            await asyncio.sleep(0.09)
            hold_sub_send.set()
            sub2 = await asyncio.wait_for(sub2_task, timeout=1.0)
            await asyncio.sleep(0.25)
            assert len(ws_r50b.forgets) == 1, f"queued forget retry fired against in-flight replacement sub: {ws_r50b.forgets}"
            assert not ws_r50b.closed and c_r50b.is_connected()
            assert c_r50b._subs.get("sub-r50b-reuse") is sub2
        finally:
            await c_r50b.close()

    asyncio.run(_run_r50b_forget_retry_blocked_by_inflight_subscribe())

    # Regression R52c (Pass-9 Blocking #3): Reused retired ID delivering ACK + immediate stream frames BEFORE subscribe() resumes
    # MUST retain post-ACK ticks AND account for bounded queue overflow (never dropped by _retired_sub_ids)!
    async def _run_r52c_reused_id_sync_ack_binding() -> None:
        class _R52cWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r52c-reuse"},
                        "tick": {"epoch": 1700000100, "quote": 155.0},
                    }))
                    if self.sub_calls == 2:
                        # Immediately enqueue post-ACK stream frames before subscribe() resumes (queue_maxsize=2 -> 102 overflows)!
                        await self.q.put(_json_d.dumps({
                            "subscription": {"id": "sub-r52c-reuse"},
                            "tick": {"epoch": 1700000101, "quote": 155.1},
                        }))
                        await self.q.put(_json_d.dumps({
                            "subscription": {"id": "sub-r52c-reuse"},
                            "tick": {"epoch": 1700000102, "quote": 155.2},
                        }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r52c = _R52cWS()
        c_r52c = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r52c, reconnect_max_attempts=0
        )
        await c_r52c.connect()
        try:
            sub1 = await c_r52c.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r52c.clear_optional_market_closed_subscription(sub1)
            assert "sub-r52c-reuse" in c_r52c._retired_sub_ids
            sub2 = await c_r52c.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}, queue_maxsize=2)
            await asyncio.sleep(0.04)
            eps_c = []
            while not sub2.queue.empty():
                fr_c = sub2.queue.get_nowait()
                eps_c.append(int(fr_c["tick"]["epoch"]))
            assert 1700000100 in eps_c and 1700000101 in eps_c, f"reused retired ID dropped post-ACK stream tick: eps={eps_c}"
            assert sub2.overflow == 1, f"reused retired ID bypassed overflow accounting: overflow={sub2.overflow}"
        finally:
            await c_r52c.close()

    asyncio.run(_run_r52c_reused_id_sync_ack_binding())

    # Regression R53 (Pass-9 Blocking #4):
    # (a) Silently frozen cross-pair EURUSD (>120s stale) MUST block USDJPY scoring even while USDJPY ticks keep arriving!
    async def _driver_r53a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Advance 3 minutes while ticking EVERY pair EXCEPT frxEURUSD (EURUSD stays frozen at base_mon, 180s stale)!
        wall[0] = float(base_mon + 182)
        for sym_s in list(ws_all[0].sub_ids):
            if sym_s == "frxEURUSD":
                continue
            px_s = 155.4 if sym_s == "frxUSDJPY" else 1.11
            await ws_all[0].push_tick(sym_s, base_mon + 179, px_s, advance_wall=False)
            await ws_all[1].push_tick(sym_s, base_mon + 179, px_s, advance_wall=False)
        for _ in range(80):
            if any("feature_or_book_skip" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r53a, ws_r53a, _hl53a, _um53a = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r53a, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r53a), f"USDJPY scored despite frozen EURUSD cross-pair: {evs_r53a}"
    assert any(
        e.get("event") == "feature_or_book_skip" and "EURUSD" in str(e.get("reason", "")) and "stale" in str(e.get("reason", ""))
        for e in evs_r53a
    ), f"missing EURUSD cross-pair staleness skip: {evs_r53a}"
    assert all(w.closed for w in ws_r53a)

    # (b) Warmup where persisted & history maxima BOTH agree at <= live tick, strictly testing the 120s wall-age boundary!
    # 121s old MUST fail closed with warmup_stale_initial_live_tick; 119s old MUST succeed!
    async def _driver_r53b_fail(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)
        assert loop_t.done(), "121s stale-age warmup (with persisted & history <= live) did not fail closed!"

    r53b_stale_live = base_mon - 121
    _run_dual_scenario(
        base_mon - 125,
        lambda c, w, hl: _DualPubWS(
            c, w, hl,
            initial_quote_override={"frxUSDJPY": (r53b_stale_live, 155.0)},
            history_cap_epoch=r53b_stale_live,
        ),
        _driver_r53b_fail,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
        expect_error=True,
        expect_error_substr="warmup_stale_initial_live_tick",
        wall_start_offset_s=125.0,
    )

    async def _driver_r53b_ok(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(80):
            if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        await asyncio.sleep(0.08)
        assert not loop_t.done(), "119s warmup within <=120s wall-age bound was falsely rejected!"

    r53b_ok_live = base_mon - 119
    _run_dual_scenario(
        base_mon - 125,
        lambda c, w, hl: _DualPubWS(
            c, w, hl,
            initial_quote_override={sym_k: (r53b_ok_live, 155.0 if sym_k == "frxUSDJPY" else 1.10) for sym_k in _ex_d.SOTA_DERIV_SYMBOLS.values()},
            history_cap_epoch=r53b_ok_live,
        ),
        _driver_r53b_ok,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=1.2,
        wall_start_offset_s=125.0,
    )

    # Regression R54 (Pass-9 Blocking #5): Leading Slot 0 drops DURING reconcile_open_contracts() at close+1.3s while Slot 1 lags;
    # Slot 1 catches up at close+2.0s -> minute MUST STILL SCORE (never burned before final qualification)!
    r54_reconcile_dropped = [False]
    r54_scoring_reconcile_calls = [0]

    async def _r54_reconcile_hook(wall_r: list[float], ws_r: list[_DualPubWS]) -> None:
        if wall_r[0] >= float(base_mon + 61.0):
            r54_scoring_reconcile_calls[0] += 1
            if not r54_reconcile_dropped[0] and len(ws_r) >= 2:
                r54_reconcile_dropped[0] = True
                ws_r[0].force_drop()
                await asyncio.sleep(0.03)

    def _ws_factory_r54(cid: int, w: list[float], hl: list[Any]) -> _DualPubWS:
        return _DualPubWS(cid, w, hl, fail_connect=(cid >= 3))

    async def _driver_r54(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        # Slot 0 leads USDJPY at base_mon+59; enter reconcile at close+1.3s where reconcile_hook drops Slot 0!
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.7)
        await asyncio.sleep(0.05)
        wall[0] = float(base_mon + 61.3)
        for _ in range(80):
            if r54_reconcile_dropped[0]:
                break
            await asyncio.sleep(0.015)
        assert r54_reconcile_dropped[0], "R54 reconcile hook never fired!"
        await asyncio.sleep(0.08)
        # Slot 1 catches up at close+2.0s (< 4.5s) -> minute MUST still score!
        await ws_all[1].push_tick("frxUSDJPY", base_mon + 59, 155.7, advance_wall=False)
        wall[0] = float(base_mon + 62.0)
        for _ in range(100):
            if any("book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r54, ws_r54, _hl54, _um54 = _run_dual_scenario(
        base_mon, _ws_factory_r54, _driver_r54, max_life_s=10.0, stagger_s=5.0, duration_s=2.5, reconcile_hook=_r54_reconcile_hook
    )
    assert any(e.get("event") == "book_scored" for e in evs_r54), f"R54 reconcile burned recoverable minute: {[e.get('event') for e in evs_r54]}"
    assert r54_scoring_reconcile_calls[0] == 1, f"R54 called scoring reconcile {r54_scoring_reconcile_calls[0]} times for 1 minute!"
    assert all(w.closed for w in ws_r54)

    # Regression R55 (Pass-9 Blocking #6):
    # (a) Sustained split lead past hard max-lifetime ceiling MUST recycle cleanly instead of deadlocking indefinitely!
    async def _driver_r55a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        for step_i in range(1, 25):
            if any("hard_max_lifetime_exceeded" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await ws_all[0].push_tick("frxUSDJPY", base_mon + step_i, 155.0 + 0.01 * step_i)
            await ws_all[1].push_tick("frxEURUSD", base_mon + step_i, 1.10 + 0.001 * step_i)
            await asyncio.sleep(0.04)

    evs_r55a, ws_r55a, _hl55a, _um55a = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r55a, max_life_s=0.18, stagger_s=0.09, duration_s=2.5
    )
    assert any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "hard_max_lifetime_exceeded"
        for e in evs_r55a
    ), f"R55a sustained split lead deadlocked past hard max lifetime: {evs_r55a}"
    assert all(w.closed for w in ws_r55a)

    # (b) Sole survivor with persistently failing shadow replacement past 2.5x max_life_s MUST hit hard_max_lifetime_exceeded and reset!
    async def _driver_r55b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        ws_all[0].force_drop()
        wall[0] = float(base_mon + 10)
        for _ in range(100):
            if any("hard_max_lifetime_exceeded" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                if any(cid >= 3 for cid, _, _, _ in hl):
                    break
            await asyncio.sleep(0.025)

    evs_r55b, ws_r55b, hl_r55b, _um55b = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c in (3, 4))),
        _driver_r55b,
        max_life_s=0.18,
        stagger_s=0.09,
        shadow_backoff_s=0.25,
        duration_s=2.5,
    )
    assert any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "hard_max_lifetime_exceeded"
        for e in evs_r55b
    ), f"R55b failed-replacement sole survivor never recycled at hard max lifetime: {evs_r55b}"
    assert any(cid >= 3 for cid, _, _, _ in hl_r55b), f"R55b hard recycle did not trigger full history repair: {hl_r55b}"
    assert all(w.closed for w in ws_r55b if not w.fail_connect)

    # Regression R56 (Pass-9 Non-blocking): History-ahead warmup inside accepted skew (live=base_mon-17, hist_max=base_mon-14)
    # MUST keep Slot 0's pair_last_epoch strictly at live=base_mon-17 (blocking scoring until its own live tick arrives)!
    async def _driver_r56(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                break
            await asyncio.sleep(0.015)
        await asyncio.sleep(0.08)
        # Advance into scoring window (close+2.0s) WITHOUT sending a new live USDJPY tick -> MUST NOT score because pair_last_epoch(base_mon-17) < hist(base_mon-14)!
        wall[0] = float(base_mon + 62.0)
        await asyncio.sleep(0.10)
        scored_before = any("book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl"))
        assert not scored_before, "R56 history-ahead warmup falsely seeded pair_last_epoch from history and scored before live tick!"
        # Now deliver Slot 0's own live USDJPY tick >= base_mon-14 within <4.5s -> minute MUST now score!
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.8, advance_wall=False)
        wall[0] = float(base_mon + 62.5)
        for _ in range(100):
            if any("book_scored" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r56, ws_r56, _hl56, _um56 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, initial_quote_override={"frxUSDJPY": (base_mon - 17, 155.0)}),
        _driver_r56,
        public_tick_slots=1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
    )
    assert any(e.get("event") == "book_scored" for e in evs_r56), f"R56 did not score after live catch-up tick: {evs_r56}"
    assert all(w.closed for w in ws_r56)

    # Regression R57 (Pass-10 Blocking #1):
    # (a) Shadow joining with unmatched initial ACK quote MUST stay unverified (cannot score alone if owner drops)!
    orig_grace_r57 = _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S
    _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = 0.08  # type: ignore[misc]
    try:
        async def _driver_r57a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            ws_all[0].force_drop()
            for _ in range(80):
                if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            wall[0] = float(base_mon + 62)
            for _ in range(100):
                if any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    if any(cid >= 3 for cid, _, _, _ in hl):
                        break
                await asyncio.sleep(0.02)
            assert any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")), "unmatched-ACK shadow falsely qualified for scoring!"

        evs_r57a, ws_r57a, _hl57a, _um57a = _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _DualPubWS(
                c, w, hl,
                initial_quote_override=(
                    {"frxUSDJPY": (base_mon, 156.0)}
                    if c == 1
                    else ({"frxUSDJPY": (base_mon, 154.0)} if c == 2 else None)
                ),
            ),
            _driver_r57a,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=2.5,
        )
        ev_n57a = [e.get("event") for e in evs_r57a]
        rep_i57a = ev_n57a.index("public_tick_core_gap_repair_required")
        assert "book_scored" not in ev_n57a[:rep_i57a], f"unmatched-ACK shadow scored before repair: {ev_n57a[:rep_i57a]}"
        assert all(w.closed for w in ws_r57a)

        # (b) Existing peer matching quote 1/2 at second E while owner appends quote 2/2 MUST be ineligible when owner drops!
        r57b_e = base_mon + 46
        async def _driver_r57b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            await ws_all[0].push_tick("frxUSDJPY", r57b_e, 155.0)
            await asyncio.sleep(0.04)
            await ws_all[1].push_tick("frxUSDJPY", r57b_e, 155.0)  # Peer matches 1/1 -> pair_last_epoch == r57b_e
            await asyncio.sleep(0.04)
            await ws_all[0].push_tick("frxUSDJPY", r57b_e, 156.0)  # Owner appends 2/2 -> peer is now 1/2 behind!
            await asyncio.sleep(0.04)
            ws_all[0].force_drop()
            for _ in range(80):
                if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            wall[0] = float(base_mon + 62)
            for _ in range(100):
                if any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    if any(cid >= 3 for cid, _, _, _ in hl):
                        break
                await asyncio.sleep(0.02)
            assert any("public_tick_core_gap_repair_required" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")), "1/2-cursor peer falsely stayed fresh after owner drop!"

        evs_r57b, ws_r57b, _hl57b, _um57b = _run_dual_scenario(
            base_mon, lambda c, w, hl: _DualPubWS(c, w, hl), _driver_r57b, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
        )
        ev_n57b = [e.get("event") for e in evs_r57b]
        rep_i57b = ev_n57b.index("public_tick_core_gap_repair_required")
        assert "book_scored" not in ev_n57b[:rep_i57b], f"1/2-cursor peer scored before repair: {ev_n57b[:rep_i57b]}"
        assert all(w.closed for w in ws_r57b)
    finally:
        _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = orig_grace_r57  # type: ignore[misc]

    # Regression R58 (Pass-10 Blocking #2): Same reader delivering (E, 155.0), (E+1, 157.0), (E, 154.0)
    # OR peer delivering (E, 155.0), unmatched (E+1, 158.0), delayed (E, 154.0) MUST NOT rewind E!
    r58_e = base_mon + 47
    async def _driver_r58(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", r58_e, 155.0)
        await ws_all[0].push_tick("frxUSDJPY", r58_e + 1, 157.0)
        await ws_all[0].push_tick("frxUSDJPY", r58_e, 154.0)
        await asyncio.sleep(0.04)
        # Peer matches E=155.0, receives unmatched E+1=158.0 (pair_max_seen_epoch advances to E+1), then delayed E=154.0 -> MUST NOT rewind E!
        await ws_all[1].push_tick("frxUSDJPY", r58_e, 155.0)
        await ws_all[1].push_tick("frxUSDJPY", r58_e + 1, 158.0)
        await ws_all[1].push_tick("frxUSDJPY", r58_e, 154.0)
        await asyncio.sleep(0.06)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r58, ws_r58, _hl58, um_r58 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r58, max_life_s=10.0, stagger_s=5.0, duration_s=2.5
    )
    assert any(e.get("event") == "market_closed_standby" for e in evs_r58)
    assert um_r58.get(r58_e) == 155.0, f"R58 delayed replay by same reader rewound {r58_e}: got {um_r58.get(r58_e)}"
    assert all(w.closed for w in ws_r58)

    # Regression R59 (Pass-10 Blocking #4): Reused retired ID receiving 258 pre-ACK ticks BEFORE ACK MUST fail closed with bounded overflow == 258!
    async def _run_r59_reused_id_pre_ack_quarantine() -> None:
        class _R59WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 2:
                        for k_q in range(258):
                            await self.q.put(_json_d.dumps({
                                "subscription": {"id": "sub-r59-reuse"},
                                "tick": {"epoch": 1700000000 + k_q, "quote": 155.0},
                            }))
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r59-reuse"},
                        "tick": {"epoch": 1700000300, "quote": 156.0},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r59 = _R59WS()
        c_r59 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r59, reconnect_max_attempts=0
        )
        await c_r59.connect()
        try:
            sub1 = await c_r59.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r59.clear_optional_market_closed_subscription(sub1)
            sub2 = await c_r59.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            assert sub2.overflow == 258, f"R59 lost pre-ACK overflow for reused retired ID: got {sub2.overflow}"
            assert sub2.error is not None and "ambiguous_reused_sub_id_pre_ack_frames" in sub2.error, f"R59 failed open: {sub2.error}"
            assert not c_r59._retired_pending_frames and not c_r59._retired_pending_overflow
        finally:
            await c_r59.close()

    asyncio.run(_run_r59_reused_id_pre_ack_quarantine())

    # Regression R60 (Pass-10 Blocking #5): ACK arrives while send() is suspended, disconnect triggers reconnect on Gen 2,
    # then original send() fails -> caller gets DerivAPIError AND Gen 2 MUST NOT subscribe/resurrect the failed sub!
    async def _run_r60_no_reconnect_resurrection_on_failed_send() -> None:
        release_send_err = asyncio.Event()
        ws2_opened = asyncio.Event()
        ws_list_60: list[Any] = []

        class _R60WS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.q: asyncio.Queue[Any] = asyncio.Queue()
                self.closed = False
                self.sub_reqs: list[dict[str, Any]] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_reqs.append(req)
                    if self.idx == 1:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r60-gen1"},
                            "tick": {"epoch": 1700000100, "quote": 155.0},
                        }))
                        await asyncio.sleep(0.02)
                        # Drop Gen 1 so _read_loop reconnects to Gen 2 while send() is still suspended!
                        await self.q.put(_wse_d.ConnectionClosedError(None, None))
                        await asyncio.wait_for(ws2_opened.wait(), timeout=1.5)
                        await asyncio.sleep(0.03)
                        await release_send_err.wait()
                        raise OSError("gen1 send failed after reconnect")
                    else:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r60-gen2-orphan"},
                            "tick": {"epoch": 1700000200, "quote": 155.1},
                        }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                item = await self.q.get()
                if isinstance(item, Exception):
                    self.closed = True
                    raise item
                return str(item)

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait(_wse_d.ConnectionClosedError(None, None))

        def _open_60(_u: str) -> _R60WS:
            w = _R60WS(len(ws_list_60) + 1)
            ws_list_60.append(w)
            if w.idx == 2:
                ws2_opened.set()
            return w

        c_r60 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=_open_60, reconnect_max_attempts=2, reconnect_base_s=0.02
        )
        await c_r60.connect()
        try:
            release_send_err.set()
            got_err_60 = False
            try:
                await c_r60.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            except _ex_d.DerivAPIError:
                got_err_60 = True
            assert got_err_60, "R60 subscribe unexpectedly succeeded!"
            await asyncio.sleep(0.05)
            assert len(ws_list_60) >= 2, "R60 did not reconnect to Gen 2!"
            assert not ws_list_60[1].sub_reqs, f"R60 Gen 2 resurrected failed subscription: {ws_list_60[1].sub_reqs}"
            assert not c_r60._registry and not c_r60._subs, f"R60 leaked registry/subs: reg={c_r60._registry} subs={c_r60._subs}"
        finally:
            await c_r60.close()

    asyncio.run(_run_r60_no_reconnect_resurrection_on_failed_send())

    # Regression R61 (Pass-10 Blocking #6):
    # (a) Contended replacement subscribe registering a DIFFERENT ID MUST NOT cause forget retry to abandon old ID cleanup!
    # (b) In-flight forget waiting on reply MUST serialize replacement subscribe until forget completes!
    async def _run_r61_forget_lifecycle_serialization() -> None:
        hold_sub_61a = asyncio.Event()
        sub_61a_entered = asyncio.Event()
        hold_forget_61b = asyncio.Event()
        forget_61b_entered = asyncio.Event()
        events_61: list[str] = []

        class _R61WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []
                self.sub_calls = 0
                self.forget_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 1:
                        sid_out = "sub-r61-old"
                    elif self.sub_calls == 2:
                        sub_61a_entered.set()
                        await hold_sub_61a.wait()
                        sid_out = "sub-r61-different"
                    else:
                        events_61.append("sub3_sent")
                        sid_out = "sub-r61-different"
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": sid_out},
                        "tick": {"epoch": 1700000000 + self.sub_calls, "quote": 155.0},
                    }))
                    return
                if "forget" in req:
                    self.forget_calls += 1
                    f_id = str(req["forget"])
                    self.forgets.append(f_id)
                    if f_id == "sub-r61-old" and self.forget_calls == 1:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "error": {"code": "RateLimit", "message": "Rate limit exceeded"},
                        }))
                        return
                    if f_id == "sub-r61-different":
                        forget_61b_entered.set()
                        await hold_forget_61b.wait()
                        events_61.append("forget_replied")
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r61 = _R61WS()
        c_r61 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r61, reconnect_max_attempts=0
        )
        await c_r61.connect()
        try:
            # (a) Contended subscribe registering DIFFERENT ID must NOT abandon old ID forget cleanup!
            s1 = await c_r61.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r61.clear_optional_market_closed_subscription(s1)
            c_r61.schedule_retired_forget(c_r61.generation, "sub-r61-old")
            await asyncio.sleep(0.015)
            assert ws_r61.forgets == ["sub-r61-old"]
            t_sub2 = asyncio.create_task(c_r61.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}))
            await asyncio.wait_for(sub_61a_entered.wait(), timeout=1.0)
            await asyncio.sleep(0.25)  # Hold past all forget retry delays!
            hold_sub_61a.set()
            s2 = await asyncio.wait_for(t_sub2, timeout=1.0)
            await asyncio.sleep(0.15)
            assert ws_r61.forgets.count("sub-r61-old") >= 2, f"R61a abandoned old ID forget under contention: {ws_r61.forgets}"

            # (b) In-flight forget waiting on wire reply MUST finish BEFORE replacement subscribe sends!
            c_r61.clear_optional_market_closed_subscription(s2)
            c_r61.schedule_retired_forget(c_r61.generation, "sub-r61-different")
            await asyncio.wait_for(forget_61b_entered.wait(), timeout=1.0)
            t_sub3 = asyncio.create_task(c_r61.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}))
            await asyncio.sleep(0.05)
            assert "sub3_sent" not in events_61, f"R61b replacement subscribe sent while forget was still in flight: {events_61}"
            hold_forget_61b.set()
            await asyncio.wait_for(t_sub3, timeout=1.0)
            assert events_61 == ["forget_replied", "sub3_sent"], f"R61b wrong lifecycle ordering: {events_61}"
        finally:
            await c_r61.close()

    asyncio.run(_run_r61_forget_lifecycle_serialization())

    # Regression R62 (Pass-10 Blocking #7): Active optional reprobe on sole survivor MUST NOT exempt it from hard_max_lifetime_exceeded!
    r62_hold_rp = asyncio.Event()
    r62_hold_rp.set()  # Allow Slot 1's initial shadow dial to subscribe frxAUDNZD; cleared once Slot 1 is live!
    r62_rp_entered = asyncio.Event()

    async def _driver_r62(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        r62_hold_rp.clear()
        r62_rp_entered.clear()
        ws_all[0].force_drop()
        wall[0] = float(base_mon + 10)
        # Close AUDNZD on surviving Slot 1, wait for closure to register, THEN advance wall past 300s probe interval!
        await ws_all[1].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("optional_pair_market_closed" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        wall[0] = float(base_mon + 400)
        await asyncio.wait_for(r62_rp_entered.wait(), timeout=1.5)
        for _ in range(120):
            if any("hard_max_lifetime_exceeded" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.025)
        r62_hold_rp.set()

    evs_r62, ws_r62, _hl62, _um62 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c, w, hl,
            fail_connect=(c in (3, 4)),
            hold_sub_sym=("frxAUDNZD" if c == 2 else None),
            hold_sub_ev=(r62_hold_rp if c == 2 else None),
            sub_held_ev=(r62_rp_entered if c == 2 else None),
        ),
        _driver_r62,
        max_life_s=0.25,
        stagger_s=0.125,
        shadow_backoff_s=0.12,
        duration_s=2.5,
    )
    assert r62_rp_entered.is_set(), "R62 optional reprobe subscribe never entered before retirement!"
    assert ws_r62[1].closed, "R62 surviving slot with active optional reprobe was not closed!"
    assert any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "hard_max_lifetime_exceeded"
        for e in evs_r62
    ), f"R62 active optional reprobe exempted sole survivor from hard_max_lifetime_exceeded: {evs_r62}"
    assert all(w.closed for w in ws_r62 if not w.fail_connect)

    # Regression R63 (Pass-10 Blocking #8): Survivor unready at close+4.49s that catches up at close+4.65s MUST NOT score (final catch-up deadline)!
    async def _driver_r63(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.6)
        await asyncio.sleep(0.04)
        ws_all[0].force_drop()
        # Unready at close+4.49s -> enters catch-up deferral (deferred_catchup_minute == base_mon+60)!
        wall[0] = float(base_mon + 64.49)
        await asyncio.sleep(0.08)
        # Becomes ready at close+4.65s (> 4.5s catch-up deadline!) -> MUST NOT score!
        await ws_all[1].push_tick("frxUSDJPY", base_mon + 59, 155.6, advance_wall=False)
        wall[0] = float(base_mon + 64.65)
        await asyncio.sleep(0.15)

    evs_r63, ws_r63, _hl63, _um63 = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r63, max_life_s=10.0, stagger_s=5.0, duration_s=2.0
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r63), f"R63 bypassed 4.5s catch-up deadline at close+4.65s: {evs_r63}"
    assert all(w.closed for w in ws_r63)

    # Regression R64 (Pass-11 Blocking #1): Fresh-ID pre-ACK replay order & ambiguous late ACK MUST NEVER rewind a verified close!
    r64_e = base_mon + 59
    for r64_case, pre_px_64, ack_px_64 in (("ordered", 155.0, 156.0), ("reversed_ack", 156.0, 155.0)):
        r64_hold_sh = asyncio.Event()

        async def _driver_r64(
            loop_t: asyncio.Task[Any],
            wall: list[float],
            ws_all: list[_DualPubWS],
            _hl: list[Any],
            ld: Path,
            hold_ev: asyncio.Event = r64_hold_sh,
        ) -> None:
            for _ in range(100):
                if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                    break
                await asyncio.sleep(0.015)
            await asyncio.sleep(0.05)
            # Owner commits E:155.0 then E:156.0 BEFORE releasing shadow's frxUSDJPY subscribe!
            await ws_all[0].push_tick("frxUSDJPY", r64_e, 155.0)
            await ws_all[0].push_tick("frxUSDJPY", r64_e, 156.0)
            await asyncio.sleep(0.05)
            hold_ev.set()
            for _ in range(100):
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            await asyncio.sleep(0.05)
            # Persist via clean standby so we can inspect final tick_buf close at r64_e!
            await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
            for _ in range(80):
                if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)

        evs_r64, ws_r64, _hl64, um_r64 = _run_dual_scenario(
            base_mon,
            lambda c, w, hl, pp=pre_px_64, ap=ack_px_64, he=r64_hold_sh: _DualPubWS(
                c,
                w,
                hl,
                fail_connect=(c >= 3),
                hold_sub_sym=("frxUSDJPY" if c == 2 else None),
                hold_sub_ev=(he if c == 2 else None),
                pre_ack_ticks=({"frxUSDJPY": [(r64_e, pp)]} if c == 2 else None),
                initial_quote_override=({"frxUSDJPY": (r64_e, ap)} if c == 2 else None),
            ),
            _driver_r64,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=2.5,
        )
        assert any(e.get("event") == "public_tick_slot_ready" for e in evs_r64), f"R64({r64_case}) shadow never adopted!"
        assert um_r64.get(r64_e) == 156.0, f"R64({r64_case}) pre-ACK/ACK replay rewound close 156.0 -> {um_r64.get(r64_e)}"
        assert all(w.closed for w in ws_r64)

    # Regression R65 (Pass-11 Blocking #2): Late abandoned ACK calling schedule_retired_forget() while Subscribe B is pending
    # MUST preserve quarantined pre-ACK frames and overflow accounting for Subscribe B!
    async def _run_r65_late_abandoned_ack_preserves_quarantine() -> None:
        class _R65WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0
                self.abandoned_rid: int | None = None

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "forget" in req:
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))
                    return
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 1:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65-reuse"},
                            "tick": {"epoch": 1700000001, "quote": 155.0},
                        }))
                    elif self.sub_calls == 2:
                        # Subscribe A: withhold ACK so it times out and becomes abandoned!
                        self.abandoned_rid = rid
                    elif self.sub_calls == 3:
                        # Subscribe B: deliver 3 quarantined pre-ACK frames, THEN late abandoned ACK for A, THEN B's ACK!
                        for k_f in range(3):
                            await self.q.put(_json_d.dumps({
                                "subscription": {"id": "sub-r65-reuse"},
                                "tick": {"epoch": 1700000010 + k_f, "quote": 155.1},
                            }))
                        assert self.abandoned_rid is not None
                        await self.q.put(_json_d.dumps({
                            "req_id": self.abandoned_rid,
                            "subscription": {"id": "sub-r65-reuse"},
                            "tick": {"epoch": 1700000005, "quote": 155.0},
                        }))
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65-reuse"},
                            "tick": {"epoch": 1700000020, "quote": 155.2},
                        }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r65 = _R65WS()
        c_r65 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r65, reconnect_max_attempts=0
        )
        await c_r65.connect()
        try:
            s1 = await c_r65.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r65.clear_optional_market_closed_subscription(s1)
            sub_a_timed_out = False
            try:
                await asyncio.wait_for(c_r65.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}), timeout=0.08)
            except (asyncio.TimeoutError, _ex_d.DerivAPIError):
                sub_a_timed_out = True
            assert sub_a_timed_out, "R65 Subscribe A did not time out as expected!"
            await asyncio.sleep(0.01)
            sub_b = await c_r65.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            assert sub_b.overflow >= 4, f"R65 late abandoned ACK erased quarantine/overflow accounting: got {sub_b.overflow}"
            assert sub_b.error is not None and "ambiguous_reused_sub_id_pre_ack_frames" in sub_b.error, f"R65 failed open: {sub_b.error}"
        finally:
            await c_r65.close()

    asyncio.run(_run_r65_late_abandoned_ack_preserves_quarantine())

    # Regression R67 (Pass-11 Blocking #4):
    # (a) unsubscribe(old_sub) after ID reuse MUST NOT pop or forget the replacement sub!
    # (b) unsubscribe(cur_sub) timeout MUST close/retire the uncertain WS generation before releasing the lifecycle lock!
    async def _run_r67_unsubscribe_reuse_and_timeout_safety() -> None:
        class _R67WS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []
                self.sub_calls = 0
                self.stall_forgets = False

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r67-reuse"},
                        "tick": {"epoch": 1700000000 + self.sub_calls, "quote": 155.0},
                    }))
                    return
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    if not self.stall_forgets:
                        await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r67 = _R67WS()
        c_r67 = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r67, reconnect_max_attempts=0
        )
        await c_r67.connect()
        try:
            s1 = await c_r67.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r67.clear_optional_market_closed_subscription(s1)
            s2 = await c_r67.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            # (a) Stale unsubscribe(s1) after ID reuse must be a complete no-op!
            await c_r67.unsubscribe(s1)
            assert c_r67._subs.get("sub-r67-reuse") is s2, "R67a stale unsubscribe(old_sub) removed replacement sub!"
            assert not ws_r67.forgets, f"R67a stale unsubscribe(old_sub) sent wire forget: {ws_r67.forgets}"
            # (b) Current unsubscribe(s2) timing out must close/retire the WS generation before returning!
            ws_r67.stall_forgets = True
            got_to_67 = False
            try:
                await c_r67.unsubscribe(s2)
            except _ex_d.DerivAPIError:
                got_to_67 = True
            assert got_to_67, "R67b stalled unsubscribe(cur_sub) did not raise DerivAPIError!"
            assert ws_r67.closed, "R67b stalled unsubscribe(cur_sub) released lock without closing uncertain WS!"
        finally:
            await c_r67.close()

    asyncio.run(_run_r67_unsubscribe_reuse_and_timeout_safety())

    # Regression R68 (Pass-11 Blocking #5):
    # (a) Ready over-age sole survivor with shadow_fail_streak >= 2 and elapsed backoff MUST retire via hard_max_lifetime_exceeded
    #     BEFORE launching another shadow!
    # (b) Hung shadow_task MUST NOT exempt over-age survivor past abs_hard_max_life_s!
    r68a_hold = asyncio.Event()
    r68a_entered = asyncio.Event()

    async def _driver_r68a(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        ws_all[0].force_drop()
        wall[0] = float(base_mon + 10)
        # Conn #3 fails connect (streak=1); conn #4 blocks until Slot 1 exceeds hard_max_life_s (0.50s), then drops (streak=2)!
        await asyncio.wait_for(r68a_entered.wait(), timeout=1.5)
        await asyncio.sleep(0.46)
        ws_all[3].force_drop()
        r68a_hold.set()
        for _ in range(120):
            if any("hard_max_lifetime_exceeded" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                if any(cid >= 5 for cid, _, _, _ in hl):
                    break
            await asyncio.sleep(0.025)

    evs_r68a, ws_r68a, hl_r68a, _um68a = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c == 3),
            hold_sub_sym=("frxUSDJPY" if c == 4 else None),
            hold_sub_ev=(r68a_hold if c == 4 else None),
            sub_held_ev=(r68a_entered if c == 4 else None),
        ),
        _driver_r68a,
        max_life_s=0.20,
        stagger_s=0.10,
        shadow_backoff_s=0.0,
        duration_s=2.0,
    )
    assert r68a_entered.is_set(), "R68a conn #4 never entered held shadow subscribe!"
    assert any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "hard_max_lifetime_exceeded"
        for e in evs_r68a
    ), f"R68a shadow redial exempted over-age survivor after failure budget exhausted: {evs_r68a}"
    assert any(cid == 5 for cid, _, _, _ in hl_r68a), f"R68a launched a 3rd shadow instead of hard retirement + full probe on conn #5: {hl_r68a}"
    assert all(w.closed for w in ws_r68a if not w.fail_connect)

    r68b_hold = asyncio.Event()
    r68b_entered = asyncio.Event()

    async def _driver_r68b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        ws_all[0].force_drop()
        await asyncio.wait_for(r68b_entered.wait(), timeout=1.5)
        for _ in range(120):
            if any("hard_max_lifetime_exceeded" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.025)
        r68b_hold.set()

    evs_r68b, ws_r68b, _hl68b, _um68b = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c, w, hl,
            hold_sub_sym=("frxUSDJPY" if c == 3 else None),
            hold_sub_ev=(r68b_hold if c == 3 else None),
            sub_held_ev=(r68b_entered if c == 3 else None),
        ),
        _driver_r68b,
        max_life_s=0.18,
        stagger_s=0.09,
        shadow_backoff_s=0.02,
        duration_s=2.0,
    )
    assert r68b_entered.is_set(), "R68b hung shadow never entered!"
    assert any(
        e.get("event") == "public_tick_slot_rolled_over" and e.get("reason") == "hard_max_lifetime_exceeded"
        for e in evs_r68b
    ), f"R68b hung shadow exempted over-age survivor past abs_hard_max_life_s: {evs_r68b}"
    assert ws_r68b[2].closed, "R68b hung shadow WS was not cancelled/closed!"
    assert all(w.closed for w in ws_r68b)

    # Regression R69 (Pass-11 Blocking #6): Feed admitted ready at close+1.3s, leading Slot 0 drops during reconcile,
    # and lagging Slot 1 catches up at close+4.65s BEFORE reconcile returns -> MUST NOT score!
    r69_hook_fired = [False]

    async def _r69_reconcile_hook(wall_r: list[float], ws_r: list[_DualPubWS]) -> None:
        if wall_r[0] >= float(base_mon + 61.0) and not r69_hook_fired[0] and len(ws_r) >= 2:
            r69_hook_fired[0] = True
            ws_r[0].force_drop()
            await ws_r[1].push_tick("frxUSDJPY", base_mon + 59, 155.7, advance_wall=False)
            wall_r[0] = float(base_mon + 64.65)
            await asyncio.sleep(0.03)

    async def _driver_r69(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.7)
        await asyncio.sleep(0.05)
        wall[0] = float(base_mon + 61.3)
        for _ in range(80):
            if r69_hook_fired[0]:
                break
            await asyncio.sleep(0.015)
        assert r69_hook_fired[0], "R69 reconcile hook never fired!"
        await asyncio.sleep(0.15)

    evs_r69, ws_r69, _hl69, _um69 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r69,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
        reconcile_hook=_r69_reconcile_hook,
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r69), f"R69 scored catch-up completed at close+4.65s during reconcile: {evs_r69}"
    assert all(w.closed for w in ws_r69)

    # Regression R64c (Pass-12 Blocking #1): Warmup receiving pre-ACK E:156 followed by older ACK E:155 MUST fail closed!
    async def _driver_r64c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], _ld: Path) -> None:
        for _ in range(150):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    evs_r64c, ws_r64c, _hl64c, _um64c = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            pre_ack_ticks=({"frxUSDJPY": [(base_mon, 156.0)]} if c == 1 else None),
            initial_quote_override=({"frxUSDJPY": (base_mon, 155.0)} if c == 1 else None),
        ),
        _driver_r64c,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=1.5,
        expect_error=True,
        expect_error_substr="ambiguous_pre_ack_quote",
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r64c)
    assert all(w.closed for w in ws_r64c)

    # Regression R65b (Pass-12 Blocking #2): Late abandoned ACK arriving AFTER Subscribe B already bound same reused ID
    # MUST invalidate B, remove it from _subs, and prevent subsequent frames from routing to B!
    async def _run_r65b_late_abandoned_ack_post_bind_collision() -> None:
        class _R65bWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0
                self.abandoned_rid: int | None = None
                self.forgets: list[str] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))
                    return
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 1:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65b-reuse"},
                            "tick": {"epoch": 1700000001, "quote": 155.0},
                        }))
                    elif self.sub_calls == 2:
                        self.abandoned_rid = rid
                    elif self.sub_calls == 3:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65b-reuse"},
                            "tick": {"epoch": 1700000010, "quote": 155.2},
                        }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r65b = _R65bWS()
        c_r65b = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r65b, reconnect_max_attempts=0
        )
        await c_r65b.connect()
        try:
            s1 = await c_r65b.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_r65b.clear_optional_market_closed_subscription(s1)
            sub_a_to = False
            try:
                await asyncio.wait_for(c_r65b.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}), timeout=0.08)
            except (asyncio.TimeoutError, _ex_d.DerivAPIError):
                sub_a_to = True
            assert sub_a_to
            await asyncio.sleep(0.01)
            sub_b = await c_r65b.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            while not sub_b.queue.empty():
                sub_b.queue.get_nowait()
            # Now deliver A's late abandoned ACK for the SAME sub_id AFTER B bound, followed by another stream frame!
            assert ws_r65b.abandoned_rid is not None
            await ws_r65b.q.put(_json_d.dumps({
                "req_id": ws_r65b.abandoned_rid,
                "subscription": {"id": "sub-r65b-reuse"},
                "tick": {"epoch": 1700000005, "quote": 155.1},
            }))
            await ws_r65b.q.put(_json_d.dumps({
                "subscription": {"id": "sub-r65b-reuse"},
                "tick": {"epoch": 1700000020, "quote": 155.3},
            }))
            await asyncio.sleep(0.05)
            assert not sub_b.active, "R65b collided sub_b remained active!"
            assert "sub-r65b-reuse" not in c_r65b._subs, "R65b collided sub_id remained in _subs!"
            assert sub_b.overflow >= 1, f"R65b did not record overflow on collision: {sub_b.overflow}"
            assert sub_b.error is not None and "ambiguous_abandoned_ack_sub_id_collision" in sub_b.error, f"R65b missing error: {sub_b.error}"
            assert sub_b.queue.empty(), "R65b routed post-collision frame to invalidated sub_b!"
        finally:
            await c_r65b.close()

    asyncio.run(_run_r65b_late_abandoned_ack_post_bind_collision())

    # Regression R67c (Pass-12 Blocking #4): Caller cancelling in-flight unsubscribe() MUST synchronously retire the WS generation
    # before releasing _sub_lifecycle_lock so a replacement subscribe() cannot send on the uncertain generation!
    async def _run_r67c_cancelled_unsubscribe_retires_generation() -> None:
        forget_sent_67c = asyncio.Event()

        class _R67cWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "ticks" in req:
                    self.sub_calls += 1
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": f"sub-r67c-{self.sub_calls}"},
                        "tick": {"epoch": 1700000000 + self.sub_calls, "quote": 155.0},
                    }))
                    return
                if "forget" in req:
                    forget_sent_67c.set()

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_r67c = _R67cWS()
        c_r67c = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_r67c, reconnect_max_attempts=0
        )
        await c_r67c.connect()
        try:
            s1 = await c_r67c.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            gen_before = c_r67c.generation
            unsub_t = asyncio.create_task(c_r67c.unsubscribe(s1))
            await asyncio.wait_for(forget_sent_67c.wait(), timeout=1.0)
            unsub_t.cancel()
            got_cancel = False
            try:
                await unsub_t
            except asyncio.CancelledError:
                got_cancel = True
            assert got_cancel, "R67c unsubscribe did not propagate CancelledError!"
            assert c_r67c._retired_ws is ws_r67c, "R67c cancelled unsubscribe did not synchronously mark WS retired!"
            assert not c_r67c.is_connected(), "R67c cancelled unsubscribe left client connected!"
            assert ws_r67c.closed, "R67c cancelled unsubscribe did not close WS!"
            # Replacement subscribe on the retired generation MUST fail (never send on uncertain generation)!
            sub_refused = False
            try:
                await c_r67c.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}, expected_generation=gen_before)
            except (_ex_d.DerivAPIError, _ex_d.ExecutorError):
                sub_refused = True
            assert sub_refused, "R67c replacement subscribe succeeded on retired generation!"
            assert ws_r67c.sub_calls == 1, f"R67c replacement subscribe sent on retired socket: sub_calls={ws_r67c.sub_calls}"
        finally:
            await c_r67c.close()

    asyncio.run(_run_r67c_cancelled_unsubscribe_retires_generation())

    # Regression R69b (Pass-12 Blocking #5): First scoring attempt starts at close+4.6s with ready leader + lagging survivor;
    # reconcile queues a malformed leader tick AND survivor catch-up tick -> _drain_live_slots() retires leader, detects unready
    # transition before survivor ingests catch-up, and rejects scoring!
    r69b_hook_fired = [False]

    async def _r69b_reconcile_hook(wall_r: list[float], ws_r: list[_DualPubWS]) -> None:
        if wall_r[0] >= float(base_mon + 64.0) and not r69b_hook_fired[0] and len(ws_r) >= 2:
            r69b_hook_fired[0] = True
            await ws_r[0].push_tick("frxUSDJPY", base_mon + 59, None, advance_wall=False)
            await ws_r[1].push_tick("frxUSDJPY", base_mon + 59, 155.7, advance_wall=False)
            wall_r[0] = float(base_mon + 64.65)
            await asyncio.sleep(0.03)

    async def _driver_r69b(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_tick("frxUSDJPY", base_mon + 59, 155.7)
        await asyncio.sleep(0.05)
        # First scoring attempt begins already at close+4.6s!
        wall[0] = float(base_mon + 64.6)
        for _ in range(80):
            if r69b_hook_fired[0]:
                break
            await asyncio.sleep(0.015)
        assert r69b_hook_fired[0], "R69b reconcile hook never fired!"
        await asyncio.sleep(0.15)

    evs_r69b, ws_r69b, _hl69b, _um69b = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r69b,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.0,
        reconcile_hook=_r69b_reconcile_hook,
    )
    assert any(e.get("event") == "public_tick_slot_dropped" and "drain_error" in str(e.get("reason", "")) for e in evs_r69b), f"R69b malformed leader was not dropped on drain: {evs_r69b}"
    assert not any(e.get("event") == "book_scored" for e in evs_r69b), f"R69b scored late catch-up at close+4.65s after malformed leader drop: {evs_r69b}"
    assert all(w.closed for w in ws_r69b)

    # Regression R64d (Pass-13 Blocking #1): Retrograde pre-ACK tick [(E, 156), (E-1, 154)] followed by ACK (E, 155)
    # MUST still fail closed with ambiguous_pre_ack_quote (never rewind E to 155)!
    evs_r64d, ws_r64d, _hl64d, _um64d = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            pre_ack_ticks=({"frxUSDJPY": [(base_mon, 156.0), (base_mon - 1, 154.0)]} if c == 1 else None),
            initial_quote_override=({"frxUSDJPY": (base_mon, 155.0)} if c == 1 else None),
        ),
        _driver_r64c,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=1.5,
        expect_error=True,
        expect_error_substr="ambiguous_pre_ack_quote",
    )
    assert not any(e.get("event") == "book_scored" for e in evs_r64d)
    assert all(w.closed for w in ws_r64d)

    # Regression R65c (Pass-13 Blocking #2):
    # (a) Correlated ACK claiming an already-active ID MUST fail closed on BOTH owners and remove both from _subs/_registry!
    # (b) Late abandoned ACK arriving after provisional bind BEFORE subscribe() resumes MUST reject subscribe() and leave _registry empty!
    async def _run_r65c_active_id_collision_and_pre_resume_abandoned_ack() -> None:
        # (a) Duplicate active ID on correlated ACK
        class _R65cActiveWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "forget" in req:
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))
                    return
                if "ticks" in req:
                    self.sub_calls += 1
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r65c-active"},
                        "tick": {"epoch": 1700000000 + self.sub_calls, "quote": 155.0},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_65ca = _R65cActiveWS()
        c_65ca = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_65ca, reconnect_max_attempts=0
        )
        await c_65ca.connect()
        try:
            s1 = await c_65ca.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            while not s1.queue.empty():
                s1.queue.get_nowait()
            got_dup_err = False
            try:
                await c_65ca.subscribe({"ticks": "frxEURUSD", "subscribe": 1})
            except _ex_d.DerivAPIError as exc_dup:
                got_dup_err = "ambiguous_duplicate_active_sub_id" in str(exc_dup)
            assert got_dup_err, "R65c(a) duplicate active ID subscribe did not raise DerivAPIError!"
            assert not s1.active, "R65c(a) previous owner s1 remained active!"
            assert "sub-r65c-active" not in c_65ca._subs, "R65c(a) collided ID remained in _subs!"
            assert not c_65ca._registry, f"R65c(a) collided subs remained in _registry: {c_65ca._registry}"
            await ws_65ca.q.put(_json_d.dumps({
                "subscription": {"id": "sub-r65c-active"},
                "tick": {"epoch": 1700000099, "quote": 156.0},
            }))
            await asyncio.sleep(0.03)
            assert s1.queue.empty(), "R65c(a) routed post-collision frame to invalidated s1!"
        finally:
            await c_65ca.close()

        # (b) Late abandoned ACK queued IMMEDIATELY after B's ACK (before subscribe() resumes from await!)
        class _R65cPreResumeWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.sub_calls = 0
                self.abandoned_rid: int | None = None

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "forget" in req:
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))
                    return
                if "ticks" in req:
                    self.sub_calls += 1
                    if self.sub_calls == 1:
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65c-preresume"},
                            "tick": {"epoch": 1700000001, "quote": 155.0},
                        }))
                    elif self.sub_calls == 2:
                        self.abandoned_rid = rid
                    elif self.sub_calls == 3:
                        assert self.abandoned_rid is not None
                        # Put B's ACK FIRST, followed IMMEDIATELY by A's late abandoned ACK before B's subscribe() coroutine resumes!
                        await self.q.put(_json_d.dumps({
                            "req_id": rid,
                            "subscription": {"id": "sub-r65c-preresume"},
                            "tick": {"epoch": 1700000010, "quote": 155.2},
                        }))
                        await self.q.put(_json_d.dumps({
                            "req_id": self.abandoned_rid,
                            "subscription": {"id": "sub-r65c-preresume"},
                            "tick": {"epoch": 1700000005, "quote": 155.1},
                        }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_65cb = _R65cPreResumeWS()
        c_65cb = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_65cb, reconnect_max_attempts=0
        )
        await c_65cb.connect()
        try:
            s1 = await c_65cb.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            c_65cb.clear_optional_market_closed_subscription(s1)
            try:
                await asyncio.wait_for(c_65cb.subscribe({"ticks": "frxAUDNZD", "subscribe": 1}), timeout=0.08)
            except (asyncio.TimeoutError, _ex_d.DerivAPIError):
                pass
            await asyncio.sleep(0.01)
            got_col_err = False
            try:
                await c_65cb.subscribe({"ticks": "frxAUDNZD", "subscribe": 1})
            except _ex_d.DerivAPIError as exc_col:
                got_col_err = "ambiguous_abandoned_ack_sub_id_collision" in str(exc_col)
            assert got_col_err, "R65c(b) pre-resume abandoned ACK collision did not reject subscribe()!"
            assert not c_65cb._registry, f"R65c(b) added invalidated sub back to _registry: {c_65cb._registry}"
            assert "sub-r65c-preresume" not in c_65cb._subs, "R65c(b) left collided ID in _subs!"
        finally:
            await c_65cb.close()

    asyncio.run(_run_r65c_active_id_collision_and_pre_resume_abandoned_ack())

    # Regression R64e (Pass-14 Non-blocking): Optional reprobe receiving retrograde pre-ACK [(ep, 1.15), (ep-1, 1.12)]
    # followed by older ACK (ep, 1.13) MUST fail closed (ambiguous_pre_ack_quote) without reopening AUDNZD!
    async def _driver_r64e(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("optional_pair_market_closed" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        wall[0] = float(base_mon + 400)
        for _ in range(100):
            if any("ambiguous_pre_ack_quote" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r64e, ws_r64e, _hl64e, _um64e = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c >= 3),
            close_audnzd_on_hist=(c == 2),
            reprobe_pre_ack_ticks=({"frxAUDNZD": [(base_mon + 400, 1.15), (base_mon + 399, 1.12)]} if c == 1 else None),
            reprobe_ack_override=({"frxAUDNZD": (base_mon + 400, 1.13)} if c == 1 else None),
        ),
        _driver_r64e,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=2.5,
    )
    assert any(
        e.get("event") == "public_tick_slot_dropped" and "ambiguous_pre_ack_quote" in str(e.get("reason", ""))
        for e in evs_r64e
    ), f"R64e optional reprobe retrograde pre-ACK did not fail closed: {evs_r64e}"
    assert not any(e.get("event") == "optional_pair_reopened" for e in evs_r64e), f"R64e reopened AUDNZD with ambiguous ACK: {evs_r64e}"
    assert all(w.closed for w in ws_r64e)

    # Regression R65d (Pass-14 Blocking #1): Pre-ACK tick misrouted onto an active core pair's sub_id (wrong or missing tick.symbol)
    # MUST immediately invalidate the subscription / drop the slot and NEVER reach scoring!
    async def _run_r65d_misrouted_symbol_on_active_sub() -> None:
        class _R65dWS:
            def __init__(self) -> None:
                self.q: asyncio.Queue[str] = asyncio.Queue()
                self.closed = False
                self.forgets: list[str] = []

            async def send(self, text: str) -> None:
                req = _json_d.loads(text)
                rid = req["req_id"]
                if "forget" in req:
                    self.forgets.append(str(req["forget"]))
                    await self.q.put(_json_d.dumps({"req_id": rid, "forget": 1}))
                    return
                if "ticks" in req:
                    await self.q.put(_json_d.dumps({
                        "req_id": rid,
                        "subscription": {"id": "sub-r65d-usdjpy"},
                        "tick": {"epoch": 1700000001, "quote": 155.0, "symbol": "frxUSDJPY"},
                    }))

            async def recv(self) -> str:
                if self.closed:
                    raise _wse_d.ConnectionClosedError(None, None)
                return await self.q.get()

            async def close(self, *a: Any, **kw: Any) -> None:
                self.closed = True
                self.q.put_nowait("")

        ws_65d = _R65dWS()
        c_65d = _ex_d.SotaDerivAsyncClient(
            _ex_d.PUBLIC_WS_URL, allow_buy=False, ws_opener=lambda _u: ws_65d, reconnect_max_attempts=0
        )
        await c_65d.connect()
        try:
            sub_u = await c_65d.subscribe({"ticks": "frxUSDJPY", "subscribe": 1})
            while not sub_u.queue.empty():
                sub_u.queue.get_nowait()
            # Deliver a pre-ACK tick carrying frxAUDNZD onto active frxUSDJPY sub_id BEFORE any colliding ACK!
            await ws_65d.q.put(_json_d.dumps({
                "subscription": {"id": "sub-r65d-usdjpy"},
                "tick": {"epoch": 1700000002, "quote": 1.09, "symbol": "frxAUDNZD"},
            }))
            await asyncio.sleep(0.05)
            assert not sub_u.active, "R65d mismatched-symbol tick left active USDJPY sub alive!"
            assert "sub-r65d-usdjpy" not in c_65d._subs, "R65d mismatched-symbol sub_id stayed in _subs!"
            assert "sub-r65d-usdjpy" in c_65d._retired_sub_ids, "R65d did not retire mismatched-symbol sub_id!"
            assert ws_65d.forgets == ["sub-r65d-usdjpy"], f"R65d did not send wire forget for mismatched sub_id: {ws_65d.forgets}"
            assert sub_u.error is not None and "ambiguous_symbol_mismatch_on_sub_id" in sub_u.error, f"R65d missing error: {sub_u.error}"
            assert sub_u.queue.empty(), "R65d delivered wrong-symbol quote into USDJPY queue!"
        finally:
            await c_65d.close()

    asyncio.run(_run_r65d_misrouted_symbol_on_active_sub())

    # End-to-end R65d(b): Missing tick.symbol on Slot 1 USDJPY stream MUST drop Slot 1 on drain (never score bad quote)!
    async def _driver_r65db(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        sid_u1 = ws_all[1].sub_ids["frxUSDJPY"]
        await ws_all[1].inbox.put(_json_d.dumps({"subscription": {"id": sid_u1}, "tick": {"epoch": base_mon + 2, "quote": 1.09}}))
        for _ in range(80):
            if any("mismatched or missing public tick symbol" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_r65db, ws_r65db, _hl65db, _um65db = _run_dual_scenario(
        base_mon, lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)), _driver_r65db, max_life_s=10.0, stagger_s=5.0, duration_s=2.0
    )
    assert any(
        e.get("event") == "public_tick_slot_dropped" and "mismatched or missing public tick symbol" in str(e.get("reason", ""))
        for e in evs_r65db
    ), f"R65d(b) missing tick.symbol did not drop Slot 1: {evs_r65db}"
    assert all(w.closed for w in ws_r65db)

    # Regression R66a (Pass-21 fail-closed MAX_SAME_SECOND_QUOTES = 4096 across live single-slot, dual-slot & peer replay):
    # (1) Sole live slot: 4,096 quotes at E succeed (zero eviction); tick #4,097 fails closed BEFORE mutating tick_buf!
    r66a1_e = base_mon + 43

    async def _driver_r66a1(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        ws_all[1].force_drop()
        for _ in range(80):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        for q_i in range(2050):
            await ws_all[0].push_tick("frxUSDJPY", r66a1_e, 150.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.05)
        for q_i in range(2050, 4096):
            await ws_all[0].push_tick("frxUSDJPY", r66a1_e, 150.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.05)
        assert not loop_t.done(), "R66a(1) falsely failed on exact 4,096 same-second quotes!"
        # Tick #4,097 MUST fail closed with excessive_same_second_ticks!
        await ws_all[0].push_tick("frxUSDJPY", r66a1_e, 199.0)
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    _evs_66a1, ws_66a1, _hl66a1, um_66a1 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r66a1,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.0,
        expect_error=True,
        expect_error_substr="excessive_same_second_ticks",
    )
    assert um_66a1.get(r66a1_e) != 199.0, f"R66a(1) persisted rejected tick #4,097: {um_66a1.get(r66a1_e)}"
    assert all(w.closed for w in ws_66a1 if not w.fail_connect)

    # (2) Dual live slots: Peer replaying ALL 4,096 matching quotes against owner succeeds without false cap trip;
    # tick #4,097 from Slot 1 drops ONLY Slot 1 while Slot 0 stays healthy and preserves close 151.0!
    r66a2_e = base_mon + 44

    async def _driver_r66a2(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        for q_i in range(2050):
            px_q = 150.0 + float(q_i) * 0.001
            await ws_all[0].push_tick("frxUSDJPY", r66a2_e, px_q)
        await asyncio.sleep(0.05)
        for q_i in range(2050, 4095):
            px_q = 150.0 + float(q_i) * 0.001
            await ws_all[0].push_tick("frxUSDJPY", r66a2_e, px_q)
        await ws_all[0].push_tick("frxUSDJPY", r66a2_e, 151.0)
        await asyncio.sleep(0.05)
        # Peer replays ALL 4,096 matching quotes across two batches -> MUST stay live (zero false cap trip)!
        for q_i in range(2050):
            await ws_all[1].push_tick("frxUSDJPY", r66a2_e, 150.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.05)
        for q_i in range(2050, 4095):
            await ws_all[1].push_tick("frxUSDJPY", r66a2_e, 150.0 + float(q_i) * 0.001)
        await ws_all[1].push_tick("frxUSDJPY", r66a2_e, 151.0)
        await asyncio.sleep(0.05)
        assert not ws_all[1].closed, "R66a(2) falsely dropped peer replaying 4,096 matching quotes!"
        # Tick #4,097 on Slot 1 MUST drop ONLY Slot 1 (drain_error:excessive_same_second_ticks) while Slot 0 stays healthy!
        await ws_all[1].push_tick("frxUSDJPY", r66a2_e, 199.0)
        for _ in range(80):
            if any("excessive_same_second_ticks" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        assert not ws_all[0].closed, "R66a(2) dropped healthy Slot 0 when peer Slot 1 flooded tick #4,097!"
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_66a2, ws_66a2, _hl66a2, um_66a2 = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(c, w, hl, fail_connect=(c >= 3)),
        _driver_r66a2,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.5,
    )
    assert any(
        e.get("event") == "public_tick_slot_dropped" and "excessive_same_second_ticks" in str(e.get("reason", ""))
        for e in evs_66a2
    ), f"R66a(2) did not drop flooding Slot 1: {evs_66a2}"
    assert um_66a2.get(r66a2_e) == 151.0, f"R66a(2) flooding peer mutated close: got {um_66a2.get(r66a2_e)}"
    assert all(w.closed for w in ws_66a2 if not w.fail_connect)

    # Regression R66b (Pass-20 Blocking #2 + Pass-21 parity): Warmup AND optional reprobe preserve >256 staged live quotes
    # (zero 1-quote or 256-quote truncation!) AND enforce the exact same 4,096 same-second fail-closed cap before committing!
    # (1) Warmup stages 300 live quotes at base_mon (1 ACK + 299 post-ACK); post-warmup 3,796 more ticks succeed (=4,096),
    # and tick #4,097 fails closed with excessive_same_second_ticks (proving all 300 warmup quotes were preserved)!
    r66b1_hold = asyncio.Event()
    r66b1_ent = asyncio.Event()

    async def _driver_r66b1(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        await asyncio.wait_for(r66b1_ent.wait(), timeout=2.5)
        for q_i in range(299):
            await ws_all[0].push_tick("frxUSDJPY", base_mon, 160.0 + float(q_i) * 0.001)
        r66b1_hold.set()
        for _ in range(120):
            if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        ws_all[1].force_drop()
        for _ in range(80):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        # 300 staged + 1,898 + 1,898 = 4,096 -> MUST succeed!
        for q_i in range(1898):
            await ws_all[0].push_tick("frxUSDJPY", base_mon, 161.0 + float(q_i) * 0.0001)
        await asyncio.sleep(0.05)
        for q_i in range(1898, 3796):
            await ws_all[0].push_tick("frxUSDJPY", base_mon, 161.0 + float(q_i) * 0.0001)
        await asyncio.sleep(0.05)
        assert not loop_t.done(), "R66b(1) failed prematurely before tick #4,097!"
        # Tick #4,097 MUST fail closed (would NOT trip if warmup had collapsed 300 quotes to 1)!
        await ws_all[0].push_tick("frxUSDJPY", base_mon, 199.0)
        for _ in range(100):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    try:
        _evs_66b1, ws_66b1, _hl66b1, _um66b1 = _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _DualPubWS(
                c,
                w,
                hl,
                fail_connect=(c >= 3),
                hold_hist_ev=(r66b1_hold if c == 1 else None),
                hist_entered_ev=(r66b1_ent if c == 1 else None),
            ),
            _driver_r66b1,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=4.5,
            expect_error=True,
            expect_error_substr="excessive_same_second_ticks",
        )
        assert all(w.closed for w in ws_66b1 if not w.fail_connect)
    finally:
        r66b1_hold.set()

    # (2) Optional AUDNZD reprobe stages 300 live quotes (>256!) at base_mon+400 (1 ACK + 299 post-ACK);
    # post-reopen 3,796 more ticks succeed (=4,096), and tick #4,097 fails closed (proving NO 256-quote truncation)!
    r66b2_e = base_mon + 400
    r66b2_hold = asyncio.Event()
    r66b2_hold.set()
    r66b2_ent = asyncio.Event()

    async def _driver_r66b2(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
            await asyncio.sleep(0.015)
        ws_all[1].force_drop()
        for _ in range(80):
            if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("optional_pair_market_closed" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.015)
        r66b2_hold.clear()
        r66b2_ent.clear()
        wall[0] = float(r66b2_e)
        await asyncio.wait_for(r66b2_ent.wait(), timeout=2.5)
        for q_i in range(299):
            await ws_all[0].push_tick("frxAUDNZD", r66b2_e, 1.20 + float(q_i) * 1e-4)
        r66b2_hold.set()
        for _ in range(120):
            if any("optional_pair_reopened" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        # 300 staged + 1,898 + 1,898 = 4,096 -> MUST succeed!
        for q_i in range(1898):
            await ws_all[0].push_tick("frxAUDNZD", r66b2_e, 1.25 + float(q_i) * 1e-5)
        await asyncio.sleep(0.05)
        for q_i in range(1898, 3796):
            await ws_all[0].push_tick("frxAUDNZD", r66b2_e, 1.25 + float(q_i) * 1e-5)
        await asyncio.sleep(0.05)
        assert not loop_t.done(), "R66b(2) failed prematurely before tick #4,097!"
        # Tick #4,097 MUST fail closed (would NOT trip if optional reprobe had sliced [-256:]!)
        await ws_all[0].push_tick("frxAUDNZD", r66b2_e, 1.99)
        for _ in range(100):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    try:
        evs_66b2, ws_66b2, _hl66b2, _um66b2 = _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _DualPubWS(
                c,
                w,
                hl,
                fail_connect=(c >= 3),
                hold_hist_ev=(r66b2_hold if c == 1 else None),
                hist_entered_ev=(r66b2_ent if c == 1 else None),
            ),
            _driver_r66b2,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=5.0,
            expect_error=True,
            expect_error_substr="excessive_same_second_ticks",
        )
        assert any(e.get("event") == "optional_pair_reopened" for e in evs_66b2)
        assert all(w.closed for w in ws_66b2 if not w.fail_connect)
    finally:
        r66b2_hold.set()

    # (3) Warmup staging 4,097 quotes at one second across two drained rounds (100 pre-ACK + matching ACK + 3,997 post-ACK)
    # MUST fail closed BEFORE mutating tick_buf or persisted parquet!
    r66b3_hold = asyncio.Event()
    r66b3_ent = asyncio.Event()
    r66b3_pre = [(base_mon, 150.0 + float(q_i) * 0.001) for q_i in range(100)]
    r66b3_pre_disk: list[dict[int, float]] = []

    async def _driver_r66b3(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        try:
            await asyncio.wait_for(r66b3_ent.wait(), timeout=2.5)
            pq_66b3 = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "USDJPY_ticks.parquet"
            t_pre_66b3 = _pq_d.read_table(pq_66b3)
            r66b3_pre_disk.append(dict(zip(t_pre_66b3["epoch"].to_pylist(), t_pre_66b3["price"].to_pylist())))
            for q_i in range(100, 4096):
                await ws_all[0].push_tick("frxUSDJPY", base_mon, 150.0 + float(q_i) * 0.001)
            await ws_all[0].push_tick("frxUSDJPY", base_mon, 199.0)
            r66b3_hold.set()
            for _ in range(100):
                if loop_t.done():
                    break
                await asyncio.sleep(0.02)
        finally:
            r66b3_hold.set()

    try:
        _evs_66b3, _ws_66b3, _hl66b3, um_66b3 = _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _DualPubWS(
                c,
                w,
                hl,
                fail_connect=(c >= 2),
                pre_ack_ticks=({"frxUSDJPY": r66b3_pre} if c == 1 else None),
                initial_quote_override=({"frxUSDJPY": (base_mon, 150.0 + 99 * 0.001)} if c == 1 else None),
                hold_hist_ev=(r66b3_hold if c == 1 else None),
                hist_entered_ev=(r66b3_ent if c == 1 else None),
            ),
            _driver_r66b3,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=4.0,
            expect_error=True,
            expect_error_substr="excessive_same_second_ticks",
        )
        assert r66b3_pre_disk and um_66b3 == r66b3_pre_disk[0], (
            f"R66b(3) mutated persisted parquet before rejecting 4,097 warmup quotes: {um_66b3.get(base_mon)}"
        )
    finally:
        r66b3_hold.set()

    # Regression R66c (Pass-21): Shadow arriving FIRST at a new second E with conflicting pre-ACK vs subscribe ACK
    # MUST be rejected BEFORE adoption with ambiguous_pre_ack_quote (never mutating tick_buf or harming Slot 0)!
    r66c_e = base_mon + 2

    async def _driver_r66c(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if any("ambiguous_pre_ack_quote" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)
        await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
        for _ in range(80):
            if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                break
            await asyncio.sleep(0.02)

    evs_66c, ws_66c, _hl66c, um_66c = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c >= 3),
            pre_ack_ticks=({"frxUSDJPY": [(r66c_e, 156.0)]} if c == 2 else None),
            initial_quote_override=({"frxUSDJPY": (r66c_e, 155.0)} if c == 2 else None),
        ),
        _driver_r66c,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=3.0,
    )
    assert any(
        e.get("event") == "public_tick_shadow_dial_failed" and "ambiguous_pre_ack_quote" in str(e.get("error", ""))
        for e in evs_66c
    ), f"R66c self-owned ambiguous shadow pre-ACK/ACK was not rejected: {evs_66c}"
    assert r66c_e not in um_66c, f"R66c rejected shadow committed {r66c_e} to tick_buf: {um_66c.get(r66c_e)}"
    assert all(w.closed for w in ws_66c if not w.fail_connect)

    # Regression R66d (Pass-21 Blocking #1 + Pass-22/23 Non-blocking #1): Owner commits 4,096 quotes at E and advances to E+1;
    # shadow gated BEFORE USDJPY subscribed_mono is captured (held on earlier pair frxEURUSD) then released strictly AFTER
    # owner's USDJPY queue has drained E+1 -> MUST adopt cleanly and retain exact close!
    r66d_e = base_mon + 3
    r66d_hold_sh = asyncio.Event()
    r66d_held_sh = asyncio.Event()
    r66d_clis: list[Any] = []

    async def _driver_r66d(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        try:
            await asyncio.wait_for(r66d_held_sh.wait(), timeout=2.5)
            for q_i in range(2050):
                await ws_all[0].push_tick("frxUSDJPY", r66d_e, 150.0 + float(q_i) * 0.001)
            await _wait_owner_drained_usdjpy(ws_all[0], r66d_clis)
            for q_i in range(2050, 4096):
                await ws_all[0].push_tick("frxUSDJPY", r66d_e, 150.0 + float(q_i) * 0.001)
            await ws_all[0].push_tick("frxUSDJPY", r66d_e + 1, 156.0)
            await _wait_owner_drained_usdjpy(ws_all[0], r66d_clis)
            # Release shadow ONLY AFTER owner's 4,096 commits at r66d_e and advance to r66d_e+1 are confirmed drained,
            # guaranteeing shadow's USDJPY subscribed_mono > owner's commit_ms[-1] at r66d_e!
            r66d_hold_sh.set()
            for _ in range(120):
                if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)
            await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
            for _ in range(80):
                if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)
        finally:
            r66d_hold_sh.set()

    evs_66d, ws_66d, _hl66d, um_66d = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c >= 3),
            hold_sub_sym=("frxEURUSD" if c == 2 else None),
            hold_sub_ev=(r66d_hold_sh if c == 2 else None),
            sub_held_ev=(r66d_held_sh if c == 2 else None),
            pre_ack_ticks=({"frxUSDJPY": [(r66d_e, 199.0)]} if c == 2 else None),
            initial_quote_override=({"frxUSDJPY": (r66d_e + 1, 156.0)} if c == 2 else None),
        ),
        _driver_r66d,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.5,
        pub_clients_out=r66d_clis,
    )
    assert any(e.get("event") == "public_tick_slot_ready" for e in evs_66d), f"R66d healthy shadow falsely rejected: {evs_66d}"
    assert um_66d.get(r66d_e) == 150.0 + 4095 * 0.001, f"R66d did not retain exact close at E: {um_66d.get(r66d_e)}"
    assert um_66d.get(r66d_e + 1) == 156.0
    assert all(w.closed for w in ws_66d if not w.fail_connect)

    # Regression R66e (Pass-21 Blocking #2): Optional AUDNZD reprobe staging E-1 (1.12) and E (1.13)
    # MUST set pair_max_seen_epoch[AUDNZD] == E so a retrograde live tick (E-1, 1.99) cannot rewrite E-1!
    r66e_e = base_mon + 400
    r66e_hold = asyncio.Event()
    r66e_hold.set()
    r66e_ent = asyncio.Event()
    r66e_an_prev = [None]

    async def _driver_r66e(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        try:
            for _ in range(100):
                if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                    if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                await asyncio.sleep(0.015)
            ws_all[1].force_drop()
            for _ in range(80):
                if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
            for _ in range(80):
                if any("optional_pair_market_closed" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.015)
            r66e_hold.clear()
            r66e_ent.clear()
            wall[0] = float(r66e_e)
            await asyncio.wait_for(r66e_ent.wait(), timeout=2.5)
            await ws_all[0].push_tick("frxAUDNZD", r66e_e - 1, 1.12)
            await ws_all[0].push_tick("frxAUDNZD", r66e_e, 1.13)
            r66e_hold.set()
            for _ in range(120):
                if any("optional_pair_reopened" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)
            # First live tick after reopen is retrograde (E-1, 1.99) -> MUST be ignored!
            await ws_all[0].push_tick("frxAUDNZD", r66e_e - 1, 1.99)
            await asyncio.sleep(0.06)
            await ws_all[0].push_error("frxUSDJPY", "MarketIsClosed", "This market is presently closed.")
            for _ in range(80):
                if any("market_closed_standby" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                    break
                await asyncio.sleep(0.02)
            pq_an_66e = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "AUDNZD_ticks.parquet"
            t_an_66e = _pq_d.read_table(pq_an_66e)
            r66e_an_prev[0] = dict(zip(t_an_66e["epoch"].to_pylist(), t_an_66e["price"].to_pylist())).get(r66e_e - 1)
        finally:
            r66e_hold.set()

    evs_66e, ws_66e, _hl66e, _um66e = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c >= 3),
            reprobe_ack_override=({"frxAUDNZD": (r66e_e - 1, 1.12)} if c == 1 else None),
            hold_hist_ev=(r66e_hold if c == 1 else None),
            hist_entered_ev=(r66e_ent if c == 1 else None),
        ),
        _driver_r66e,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.5,
    )
    assert any(e.get("event") == "optional_pair_reopened" for e in evs_66e)
    assert r66e_an_prev[0] == 1.12, f"R66e retrograde post-reopen tick rewrote E-1 close: got {r66e_an_prev[0]}"
    assert all(w.closed for w in ws_66e if not w.fail_connect)

    # Regression R66f (Pass-21 Blocking #3): History-only maximum E+3 ahead of live E MUST NOT consume a live quote slot
    # in recent_second_state -> live stream delivering all 4,096 quotes at E+3 succeeds, and quote #4,097 fails closed!
    r66f_live_e = base_mon + 13
    r66f_hist_e = base_mon + 16

    async def _driver_r66f(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
        for _ in range(100):
            if len(ws_all) >= 1 and len(ws_all[0].sub_ids) == n_all_pairs:
                pq_66f = ld.parent.parent / "deriv_data" / "sota_ticks_1s" / "USDJPY_ticks.parquet"
                if pq_66f.exists() and r66f_hist_e in set(_pq_d.read_table(pq_66f)["epoch"].to_pylist()):
                    break
            await asyncio.sleep(0.015)
        # Deliver all 4,096 live quotes at history-only max r66f_hist_e -> MUST succeed (not reject quote #4,096)!
        for q_i in range(2050):
            await ws_all[0].push_tick("frxUSDJPY", r66f_hist_e, 155.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.05)
        for q_i in range(2050, 4096):
            await ws_all[0].push_tick("frxUSDJPY", r66f_hist_e, 155.0 + float(q_i) * 0.001)
        await asyncio.sleep(0.05)
        assert not loop_t.done(), "R66f history-only max consumed a live quote slot and rejected live quote #4,096!"
        # Quote #4,097 MUST still fail closed!
        await ws_all[0].push_tick("frxUSDJPY", r66f_hist_e, 199.0)
        for _ in range(80):
            if loop_t.done():
                break
            await asyncio.sleep(0.02)

    _evs_66f, ws_66f, _hl66f, _um66f = _run_dual_scenario(
        base_mon,
        lambda c, w, hl: _DualPubWS(
            c,
            w,
            hl,
            fail_connect=(c >= 2),
            history_cap_epoch=r66f_hist_e,
            initial_quote_override=({"frxUSDJPY": (r66f_live_e, 154.0)} if c == 1 else None),
        ),
        _driver_r66f,
        max_life_s=10.0,
        stagger_s=5.0,
        duration_s=4.5,
        expect_error=True,
        expect_error_substr="excessive_same_second_ticks",
        public_tick_slots=1,
        wall_start_offset_s=16.0,
    )
    assert all(w.closed for w in ws_66f if not w.fail_connect)

    # Regression R66o (Pass-19 Blocking #4): Cancellation during teardown MUST NOT replace an active fatal failure
    # across BOTH (a) inner loop finally closing_tasks AND (b) outer SotaDerivAsyncClient.__aexit__!
    orig_grace_r66o = _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S
    _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = 1.0  # type: ignore[misc]
    arm_close_66o = [False]
    close_entered_66o = asyncio.Event()
    release_close_66o = asyncio.Event()

    class _SlowCloseOnFailWS(_DualPubWS):
        async def close(self, *a: Any, **kw: Any) -> None:
            if self.conn_id == 1 and arm_close_66o[0]:
                close_entered_66o.set()
                await release_close_66o.wait()
            await super().close(*a, **kw)

    try:
        r66o_close_seen = [False]
        r66o_cancel_sent = [False]

        async def _driver_r66o(loop_t: asyncio.Task[Any], wall: list[float], ws_all: list[_DualPubWS], _hl: list[Any], ld: Path) -> None:
            try:
                for _ in range(100):
                    if len(ws_all) >= 2 and len(ws_all[1].sub_ids) == n_all_pairs:
                        if any("public_tick_slot_ready" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                            break
                    await asyncio.sleep(0.015)
                ws_all[1].force_drop()
                for _ in range(80):
                    if any("public_tick_slot_dropped" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                    await asyncio.sleep(0.015)
                await ws_all[0].push_error("frxAUDNZD", "MarketIsClosed", "This market is presently closed.")
                for _ in range(80):
                    if any("optional_pair_market_closed" in p.read_text(encoding="utf-8") for p in (ld / "sota_executor_demo").glob("*.jsonl")):
                        break
                    await asyncio.sleep(0.015)
                arm_close_66o[0] = True
                # Trigger AUDNZD reprobe with malformed history -> _fail_optional_reprobe_slot raises ExecutorError on sole Slot 0!
                wall[0] = float(base_mon + 400)
                await asyncio.wait_for(close_entered_66o.wait(), timeout=2.5)
                r66o_close_seen[0] = True
                loop_t.cancel()
                r66o_cancel_sent[0] = True
                await asyncio.sleep(0.03)
            finally:
                release_close_66o.set()

        _run_dual_scenario(
            base_mon,
            lambda c, w, hl: _SlowCloseOnFailWS(c, w, hl, fail_connect=(c >= 3), malformed_audnzd_hist=(c == 1)),
            _driver_r66o,
            max_life_s=10.0,
            stagger_s=5.0,
            duration_s=5.0,
            expect_error=True,
            expect_error_substr="malformed_history",
        )
        assert r66o_close_seen[0] and r66o_cancel_sent[0], "R66o(a) did not exercise cancellation during close!"
    finally:
        release_close_66o.set()
        _ex_d.PUBLIC_SLOT_PAIR_STALE_GRACE_S = orig_grace_r66o  # type: ignore[misc]

    # R66o(b): Outer SotaDerivAsyncClient.__aexit__ preserves active non-CancelledError failure across close-time cancel
    # AND still propagates CancelledError on normal exit!
    async def _check_aexit_cancel_preservation() -> None:
        for raise_fatal in (True, False):
            cli_ax = _ex_d.SotaDerivAsyncClient("wss://example.invalid/ws")
            entered_ax = asyncio.Event()
            release_ax = asyncio.Event()
            close_done_ax = [False]
            orig_cl_ax = cli_ax.close

            async def _noop_connect_ax() -> None:
                return None

            async def _slow_cl() -> None:
                entered_ax.set()
                await release_ax.wait()
                await orig_cl_ax()
                close_done_ax[0] = True

            cli_ax.connect = _noop_connect_ax  # type: ignore[method-assign]
            cli_ax.close = _slow_cl  # type: ignore[method-assign]

            async def _body() -> None:
                async with cli_ax:
                    if raise_fatal:
                        raise OSError("outer shutdown scrub failed")

            t_ax = asyncio.create_task(_body())
            await asyncio.wait_for(entered_ax.wait(), timeout=1.0)
            t_ax.cancel()
            await asyncio.sleep(0.01)
            release_ax.set()
            if raise_fatal:
                try:
                    await t_ax
                    raise AssertionError("R66o(b) expected OSError to propagate")
                except OSError as exc_ax:
                    assert "outer shutdown scrub failed" in str(exc_ax)
            else:
                try:
                    await t_ax
                    raise AssertionError("R66o(b) expected CancelledError on normal exit")
                except asyncio.CancelledError:
                    pass
            assert close_done_ax[0], "R66o(b) close did not finish cleanly!"

    asyncio.run(_check_aexit_cancel_preservation())

def main() -> int:
    tests = [
        test_quote_parser_and_dual_ev_gate,
        test_account_mode_isolation,
        test_session_cutoffs_blackout_and_haircut,
        test_currency_legs_and_risk_circuit_breakers,
        test_book_freeze_parity_and_certificate_gates,
        test_tick_feature_strict_causality,
        test_async_executor_and_live_pnl_promotion_gate,
        test_real_frozen_sota_books_end_to_end,
        test_nystroem_ens_multiplier_and_barrier_extensions,
        test_da2_adversarial_hardening_regressions,
        test_phase1_stack05_runtime_and_freezer,
        test_phase1_certifier_reducers_and_verify_bundle,
        test_phase1_tick_warmup_and_standalone_consumer,
        test_phase1_sota_client_and_buy_intent_recovery,
        test_phase1_v3_queue_and_6shape_adoption,
        test_phase1_prospective_g6_and_preflight,
        test_phase1_portfolio_replay_fixtures_a_to_f,
        test_portfolio_mvt_validator_and_options_proposal_ccy,
        test_rolling_policy_index_journal_and_watermark,
        test_rolling_midflight_revocation_lock_and_send_timeout,
        test_rolling_4book_cutover_config_and_preflight,
        test_rolling_refitter_downloader_and_4book_g6_mvt_e2e,
        test_weekend_market_closed_standby_and_reopen,
        test_audnzd_5book_cutover_config_preflight_and_mvt,
        test_audnzd_5book_adversarial_hardening,
        test_app_ping_keepalive_and_bounded_outbound_log,
        test_dual_redundant_public_tick_slots,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} SOTA RUNTIME SAFETY SUITES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
