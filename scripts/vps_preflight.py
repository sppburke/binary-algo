"""One-command VPS readiness & read-only Deriv Options/v3 proposal smoke check (Phase 1 hardened).

Never sends `buy` or `sell` (`SotaDerivAsyncClient(..., allow_buy=False)`).
Supports:
- Mutually exclusive `--offline-only` and `--live-smoke` (spec §3.6).
- Non-bypassable `resolve_and_validate_sota_runtime_config()` under `--phase1-policy`.
- Test-only `--fixture-home` + `--fixture-repo-root` (admitted strictly on `--offline-only` and
  verified outside real `<PW_HOME>`, `/home/sean/git/binary-algo*`, and `/mnt/data/deriv*`;
  unconditionally refused on `--live-smoke`).
- Strict per-book `--live-smoke` quote-floor success predicate (exact rational `1.76`/`1.78`
  defeating `1.7799999999`, exact `100`-cent stake, `USD`, `effective_floor`, reporting
  `row_calibrated_evidence: false, decision5_satisfied: false`).
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import importlib
import json
import math
import os
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from deriv_client import DerivEnv
from deriv_no_legacy_buy_guard import cmdline, offender
from deriv_runtime_core_v2 import (
    SOTA_DERIV_SYMBOLS,
    assert_non_us_deriv_host,
    canonical_lock_root,
    contract_type_for,
    evaluate_sota_multiplier_gate,
    evaluate_sota_payout_gate,
    finite_positive_number,
    format_barrier_levels,
    validate_account_mode,
)
from deriv_sota_executor import (
    AUDNZD_5BOOK_ID,
    AUDNZD_6BOOK_ID,
    OPTION1_ADDED_BOOK_IDS,
    OPTION2_ADDED_BOOK_IDS,
    OPTION3_ADDED_BOOK_IDS,
    OPTION3A_ADDED_BOOK_IDS,
    OPTION4_ADDED_BOOK_IDS,
    SotaDerivAsyncClient,
    _build_option1_expected_added_books,
    _build_option2_expected_added_books,
    _build_option3_expected_added_books,
    _build_option3a_expected_added_books,
    _build_option4_expected_added_books,
    acquire_ordered_locks,
    assert_4book_cutover_cutoff_sealed,
    assert_5book_cutover_activated,
    assert_5book_cutover_cutoff_sealed,
    assert_6book_cutover_activated,
    assert_6book_cutover_cutoff_sealed,
    assert_option1_cutover_activated,
    assert_option1_cutover_cutoff_sealed,
    assert_option2_cutover_activated,
    assert_option2_cutover_cutoff_sealed,
    assert_option3_cutover_activated,
    assert_option3a_cutover_activated,
    assert_option4_cutover_activated,
    assert_option3_cutover_cutoff_sealed,
    assert_option3a_cutover_cutoff_sealed,
    assert_option4_cutover_cutoff_sealed,
    check_exact_rational_quote_floor,
    connect_sota_queue,
    default_queue_db_path,
    is_safety_latch_set,
    open_sota_queue_readonly,
    parse_exact_whole_cents,
    redact_account_id,
    request_authenticated_ws_url,
    resolve_and_validate_sota_runtime_config,
    verify_v3_queue_binding,
)
from sota_book_runtime import REPO_ROOT, load_enabled_sota_books, load_sota_index, parse_book_ids_spec
from sota_rolling_runtime import (
    DEFAULT_ROLLING_VINTAGE_DIR_REL,
    RollingSotaBookHandle,
    canonical_vps_connection_paths,
    load_enabled_sota_books_any,
    load_rolling_index,
)

LOCAL_HOST_CONN_LOCK = Path("/mnt/data/deriv/.connection.lock")


def default_smoke_timeout_s(num_books: int, *, pace_s: float = 2.6) -> float:
    """Budget shared --live-smoke deadline: 10.0s for <=3 books; >=20.0s (pacing + 12.0s network allowance) for >=4."""
    if int(num_books) <= 3:
        return 10.0
    return max(20.0, float(pace_s) * max(0, int(num_books) - 1) + 12.0)


def _check_vps_admission_cooldown(admission_path: Path) -> None:
    """Refuse --live-smoke if durable host public-WS admission state records an active rate-limit cooldown."""
    if admission_path.is_symlink():
        raise RuntimeError(f"host connection admission symlink refused: {admission_path}")
    if not admission_path.exists():
        return
    fd = os.open(str(admission_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"host connection admission is not a regular file: {admission_path}")
        raw = os.read(fd, 1 << 16)
    finally:
        os.close(fd)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"corrupt host connection admission file: {admission_path}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"corrupt host connection admission object: {admission_path}")
    now_wall = time.time()
    cur_boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    cur_boot = time.clock_gettime(time.CLOCK_BOOTTIME)
    if obj.get("boot_id") == cur_boot_id:
        nb_boot = obj.get("not_before_boot")
        if isinstance(nb_boot, (int, float)) and not isinstance(nb_boot, bool) and float(nb_boot) > cur_boot:
            raise RuntimeError(f"host connection admission cooldown active ({float(nb_boot) - cur_boot:.1f}s remaining)")
    nb_utc = obj.get("not_before_utc")
    if isinstance(nb_utc, (int, float)) and not isinstance(nb_utc, bool) and float(nb_utc) > now_wall:
        raise RuntimeError(f"host connection admission cooldown active ({float(nb_utc) - now_wall:.1f}s remaining)")


@contextmanager
def maybe_host_connection_lock(*, pw_home: Path | None = None) -> Iterator[None]:
    """Acquire non-blocking LOCK_EX on VPS public connection lock (creating atomically with O_NOFOLLOW) and check admission cooldown."""
    vps_lock, vps_admission = canonical_vps_connection_paths(pw_home=pw_home)
    cand_items = sorted(
        [(LOCAL_HOST_CONN_LOCK, False), (vps_lock, True)],
        key=lambda item: str(item[0]),
    )
    # Deduplicate if equal (preserving create=True)
    dedup: list[tuple[Path, bool]] = []
    for lp, create_flag in cand_items:
        if dedup and dedup[-1][0] == lp:
            dedup[-1] = (lp, dedup[-1][1] or create_flag)
        else:
            dedup.append((lp, create_flag))
    fds: list[tuple[Path, int]] = []
    try:
        for lp, create_if_missing in dedup:
            if create_if_missing:
                if lp.parent.is_symlink():
                    raise RuntimeError(f"host connection lock parent symlink refused: {lp.parent}")
                lp.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if lp.parent.is_symlink():
                    raise RuntimeError(f"host connection lock parent symlink refused: {lp.parent}")
                open_flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
            else:
                if not lp.exists():
                    continue
                open_flags = os.O_RDWR | os.O_NOFOLLOW
            if lp.is_symlink():
                raise RuntimeError(f"host connection lock symlink refused: {lp}")
            fd = os.open(str(lp), open_flags, 0o600)
            try:
                st_open = os.fstat(fd)
                if not stat.S_ISREG(st_open.st_mode):
                    raise RuntimeError(f"host connection lock is not a regular file: {lp}")
                if create_if_missing:
                    os.fchmod(fd, 0o600)
                os.set_inheritable(fd, False)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f"host connection lock busy: {lp}") from exc
                st_live = os.lstat(str(lp))
                if (int(st_open.st_dev), int(st_open.st_ino)) != (int(st_live.st_dev), int(st_live.st_ino)):
                    raise RuntimeError(f"host connection lock inode replaced: {lp}")
            except BaseException:
                os.close(fd)
                raise
            fds.append((lp, fd))
        _check_vps_admission_cooldown(vps_admission)
        yield
    finally:
        for _lp, fd in reversed(fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def check_no_legacy_buyers() -> None:
    self_pid = os.getpid()
    for item in Path("/proc").iterdir():
        if item.name.isdigit() and int(item.name) != self_pid:
            parts = cmdline(item)
            is_v1_trade_exec = any("deriv_trade_executor.py" in tok for tok in parts) and (
                "--run" in parts or "--once" in parts
            )
            if offender(parts) or is_v1_trade_exec:
                raise RuntimeError(f"legacy buy-capable process running (pid={item.name}): {' '.join(parts)}")


_UNSET = object()


def _proposal_currency_is_usd(prop: dict[str, Any], echo_req: Any = _UNSET) -> bool:
    """Require exact 'USD' currency in every supplied currency field, admitting omitted prop['currency'] only when echo_req['currency'] == 'USD'."""
    has_prop = "currency" in prop
    if has_prop:
        raw_prop_ccy = prop["currency"]
        if type(raw_prop_ccy) is not str or raw_prop_ccy != "USD":
            return False
    has_echo = False
    if echo_req is not _UNSET:
        if not isinstance(echo_req, dict):
            return False
        if "currency" in echo_req:
            has_echo = True
            raw_echo_ccy = echo_req["currency"]
            if type(raw_echo_ccy) is not str or raw_echo_ccy != "USD":
                return False
    return bool(has_prop or has_echo)


def evaluate_live_smoke_proposal_result(
    book: Any,
    prop: dict[str, Any],
    *,
    expected_stake_cents: int = 100,
    absolute_breakeven_ceiling: float = 0.60,
    ev_margin: float = 0.005,
    echo_req: Any = _UNSET,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Strict per-book --live-smoke success predicate (spec §3.6 + B9)."""
    side = book.allowed_sides[0]
    ccy_ok = _proposal_currency_is_usd(prop, echo_req)
    if book.contract_family == "multiplier":
        exp_ev = (float(book.ev_floors[side]) - float(book.payout_edge_margin)) if (book.ev_floors and side in book.ev_floors) else 0.01
        mdec = evaluate_sota_multiplier_gate(
            prop,
            expected_ev=exp_ev,
            side=side,
            certified_commission_frac=book.certified_commission_frac,
            max_commission_frac=book.max_commission_frac,
            min_stop_out_rel_dist=book.min_stop_out_rel_dist,
        )
        structural_err = mdec.reason in {
            "missing_or_invalid_ask",
            "missing_or_invalid_spot",
            "missing_or_invalid_stop_out",
            "invalid_stop_out_side",
            "missing_or_invalid_commission",
            "non_usd_proposal_currency",
        }
        quote_ok = (
            bool(prop.get("id"))
            and ccy_ok
            and not structural_err
            and mdec.ask is not None
            and mdec.stop_out_rel_dist is not None
            and math.isfinite(mdec.stop_out_rel_dist)
        )
        m_reason = (None if ccy_ok else "missing_or_non_usd_proposal_currency") or mdec.reason
        res_m: dict[str, Any] = {
            "book_id": book.book_id,
            "pair": book.pair,
            "horizon_minutes": book.horizon_minutes,
            "side": side,
            "proposal_received": bool(quote_ok),
            "ask": mdec.ask,
            "commission": mdec.commission,
            "stop_out_rel_dist": mdec.stop_out_rel_dist,
            "gate_passed_at_floor": bool(ccy_ok and mdec.passed),
            "gate_reason": m_reason,
            "smoke_passed": bool(quote_ok and ccy_ok and (True if demo_ignore_payout_gate else mdec.passed)),
            "row_calibrated_evidence": False,
            "decision5_satisfied": False,
        }
        if demo_ignore_payout_gate:
            res_m["demo_ignore_payout_gate"] = True
        return res_m

    # Exact rational quote-floor check (rejects 1.7799999999 vs 1.78!) + exact whole-cent stake & payout + USD!
    ask_f, pay_f, rat_f, rat_err = check_exact_rational_quote_floor(prop, min_payout_ratio=book.min_payout_ratio)
    stake_ok = False
    if ask_f is not None:
        try:
            stake_ok = parse_exact_whole_cents(ask_f, allow_zero=False, allow_negative=False) == int(expected_stake_cents)
        except Exception:
            stake_ok = False
    payout_whole_cents_ok = False
    if pay_f is not None:
        try:
            payout_whole_cents_ok = parse_exact_whole_cents(pay_f, allow_zero=False, allow_negative=False) > 0
        except Exception:
            payout_whole_cents_ok = False

    is_raw_mode = str(getattr(book, "selection_mode", "platt_ev")) == "raw_top_cov"
    dec = evaluate_sota_payout_gate(
        prop,
        effective_floor=book.effective_floor(side),
        absolute_breakeven_ceiling=absolute_breakeven_ceiling,
        calibrated_win_prob=(None if is_raw_mode else book.side_floor(side)),
        ev_margin=ev_margin,
        min_payout_ratio=book.min_payout_ratio,
        require_calibrated_ev=(not is_raw_mode),
    )
    has_id = bool(str(prop.get("id") or "").strip())
    quote_ok = (
        has_id
        and ccy_ok
        and dec.ask is not None
        and dec.payout is not None
        and dec.payout_ratio is not None
        and math.isfinite(dec.payout_ratio)
        and dec.payout_ratio > 1.0
        and dec.live_breakeven is not None
        and math.isfinite(dec.live_breakeven)
        and dec.reason != "non_usd_proposal_currency"
    )
    gate_ok = bool(ccy_ok and rat_err is None and stake_ok and payout_whole_cents_ok and dec.passed)
    demo_struct_ok = bool(quote_ok and ccy_ok and stake_ok and payout_whole_cents_ok)
    reason = (
        (None if ccy_ok else "missing_or_non_usd_proposal_currency")
        or rat_err
        or (None if stake_ok else "ask_price_mismatch_configured_stake")
        or (None if payout_whole_cents_ok else "proposal_payout_not_exact_whole_cents")
        or dec.reason
    )
    res_rf: dict[str, Any] = {
        "book_id": book.book_id,
        "pair": book.pair,
        "horizon_minutes": book.horizon_minutes,
        "side": side,
        "proposal_received": bool(quote_ok),
        "ask": dec.ask,
        "payout": dec.payout,
        "payout_whole_cents_ok": bool(payout_whole_cents_ok),
        "payout_ratio": dec.payout_ratio,
        "live_breakeven": dec.live_breakeven,
        "gate_passed_at_floor": gate_ok,
        "gate_reason": reason,
        "smoke_passed": (demo_struct_ok if demo_ignore_payout_gate else bool(quote_ok and gate_ok)),
        "row_calibrated_evidence": False,
        "decision5_satisfied": False,
    }
    if demo_ignore_payout_gate:
        res_rf["demo_ignore_payout_gate"] = True
    return res_rf


async def run_network_proposal_smoke(
    account_mode: str,
    books: list[Any],
    stake: float,
    *,
    absolute_breakeven_ceiling: float = 0.60,
    ev_margin: float = 0.005,
    handoff_lock_path: Path | None = None,
    queue_db_path: Path | None = None,
    kill_path: Path | None = None,
    smoke_timeout_s: float = 10.0,
    client_override: SotaDerivAsyncClient | None = None,
    transport_kind_override: str | None = None,
    env_override: DerivEnv | None = None,
    pace_s: float = 2.6,
    demo_ignore_payout_gate: bool = False,
) -> list[dict[str, Any]]:
    """Read-only proposal smoke through SotaDerivAsyncClient(allow_buy=False) under ONE bounded deadline covering OTP -> teardown."""
    if demo_ignore_payout_gate and str(account_mode).strip().lower() != "demo":
        raise RuntimeError(
            f"demo_ignore_payout_gate is strictly forbidden outside account_mode='demo', got {account_mode!r}"
        )
    expected_stake_cents = parse_exact_whole_cents(stake, allow_zero=False, allow_negative=False)

    def _smoke_handoff_guard(_primary: str, _payload: dict[str, Any]) -> None:
        if kill_path is not None and kill_path.exists():
            raise RuntimeError("live-smoke aborted under handoff lock: KILL present")
        if queue_db_path is not None and queue_db_path.is_file():
            ro_g = open_sota_queue_readonly(queue_db_path)
            try:
                if is_safety_latch_set(ro_g) is not None:
                    raise RuntimeError("live-smoke aborted under handoff lock: phase1_safety_latch active")
            finally:
                ro_g.close()

    deadline_mono = time.monotonic() + float(smoke_timeout_s)

    async def _run_inner() -> list[dict[str, Any]]:
        if client_override is None:
            assert_non_us_deriv_host()
            env = env_override or DerivEnv.from_env()
            ws_url, transport_kind = await asyncio.to_thread(request_authenticated_ws_url, env, account_mode)
            validate_account_mode(account_mode=account_mode, account_id=env.account_id, ws_url=ws_url)
            client = SotaDerivAsyncClient(
                ws_url,
                allow_buy=False,
                expected_account_id=env.account_id,
                handoff_lock_path=handoff_lock_path,
                pre_send_guard_fn=_smoke_handoff_guard,
                silence_timeout_s=20.0,
            )
            owns_ctx = True
        else:
            env = env_override or DerivEnv(app_id="test", pat="test", account_id=client_override.expected_account_id or "VRTC999999")
            transport_kind = transport_kind_override or "options_otp"
            client = client_override
            if client.allow_buy:
                raise RuntimeError("live smoke client MUST have allow_buy=False")
            owns_ctx = False

        results: list[dict[str, Any]] = []
        try:
            if owns_ctx:
                await client.connect()
            if not client.is_identity_verified():
                await client.establish_identity(
                    account_id=env.account_id,
                    account_mode=account_mode,
                    transport_kind=transport_kind,
                    pat=env.pat,
                    timeout=min(10.0, smoke_timeout_s),
                )
            sym_key = "symbol" if transport_kind == "v3_authorize" else "underlying_symbol"
            for idx_b, b in enumerate(books):
                side = b.allowed_sides[0]
                bct = b.barrier_contract_type
                ctype = contract_type_for(side, family=b.contract_family, barrier_contract_type=bct)
                try:
                    if b.contract_family == "multiplier":
                        mult = int(b.multiplier or 100)
                        req: dict[str, Any] = {
                            "proposal": 1,
                            "amount": float(stake),
                            "basis": "stake",
                            "contract_type": ctype,
                            "currency": "USD",
                            "multiplier": mult,
                            sym_key: SOTA_DERIV_SYMBOLS[b.pair],
                        }
                    elif b.contract_family == "barrier_1d":
                        spot_probe = await client.request_proposal(
                            {
                                "proposal": 1,
                                "amount": float(stake),
                                "basis": "stake",
                                "contract_type": "CALL",
                                "currency": "USD",
                                "duration": 15,
                                "duration_unit": "m",
                                sym_key: SOTA_DERIV_SYMBOLS[b.pair],
                            },
                            timeout=min(8.0, smoke_timeout_s),
                        )
                        spot_now = finite_positive_number((spot_probe.get("proposal") or {}).get("spot"))
                        if spot_now is None:
                            raise RuntimeError(f"{b.book_id}: spot probe returned no valid positive spot")
                        hi_s, lo_s = format_barrier_levels(
                            b.pair, spot_now, float(b.barrier_rel_half_width or 0.005), ctype, side=side
                        )
                        req = {
                            "proposal": 1,
                            "amount": float(stake),
                            "basis": "stake",
                            "contract_type": ctype,
                            "currency": "USD",
                            "duration": 1,
                            "duration_unit": "d",
                            "barrier": hi_s,
                            sym_key: SOTA_DERIV_SYMBOLS[b.pair],
                        }
                        if lo_s is not None:
                            req["barrier2"] = lo_s
                    else:
                        req = {
                            "proposal": 1,
                            "amount": float(stake),
                            "basis": "stake",
                            "contract_type": ctype,
                            "currency": "USD",
                            "duration": int(b.horizon_minutes),
                            "duration_unit": "m",
                            sym_key: SOTA_DERIV_SYMBOLS[b.pair],
                        }
                    resp = await client.request_proposal(req, timeout=min(8.0, smoke_timeout_s))
                    prop = resp.get("proposal") or {}
                    results.append(
                        evaluate_live_smoke_proposal_result(
                            b,
                            prop,
                            expected_stake_cents=expected_stake_cents,
                            absolute_breakeven_ceiling=absolute_breakeven_ceiling,
                            ev_margin=ev_margin,
                            echo_req=(False if resp["echo_req"] is None else resp["echo_req"]) if "echo_req" in resp else _UNSET,
                            demo_ignore_payout_gate=bool(demo_ignore_payout_gate),
                        )
                    )
                except Exception as exc:
                    results.append(
                        {
                            "book_id": b.book_id,
                            "pair": b.pair,
                            "horizon_minutes": b.horizon_minutes,
                            "side": side,
                            "proposal_received": False,
                            "gate_passed_at_floor": False,
                            "smoke_passed": False,
                            "row_calibrated_evidence": False,
                            "decision5_satisfied": False,
                            "error": "proposal_request_failed",
                        }
                    )
                if idx_b + 1 < len(books) and pace_s > 0:
                    await asyncio.sleep(pace_s)
        finally:
            if owns_ctx:
                rem_close = max(0.0, deadline_mono - time.monotonic())
                if rem_close > 0.005:
                    try:
                        await asyncio.wait_for(client.close(), timeout=min(1.0, rem_close))
                    except Exception:
                        pass
                else:
                    # Deadline already expired: schedule non-blocking close without extending past smoke_timeout_s!
                    try:
                        asyncio.get_running_loop().create_task(client.close())
                    except Exception:
                        pass
        return results

    return await asyncio.wait_for(_run_inner(), timeout=float(smoke_timeout_s))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-policy", action="store_true")
    ap.add_argument("--require-explicit-book-ids", action="store_true")
    ap.add_argument("--enforce-3book-cutover", action="store_true")
    ap.add_argument("--enforce-4book-cutover", action="store_true")
    ap.add_argument("--enforce-5book-cutover", action="store_true")
    ap.add_argument("--enforce-6book-cutover", action="store_true")
    ap.add_argument("--cutover", choices=("option1", "option2", "option3", "option3a", "option4"), default=None)
    ap.add_argument("--strict-rolling-vintage-state", action="store_true")
    ap.add_argument("--account-mode", choices=("demo", "live"), default=os.environ.get("DERIV_ACCOUNT_MODE", "demo"))
    ap.add_argument("--book-ids", default=os.environ.get("DERIV_SOTA_BOOK_IDS", ""))
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--live-smoke", action="store_true")
    ap.add_argument("--demo-ignore-payout-gate", action="store_true")
    ap.add_argument("--allow-empty-index", action="store_true")
    ap.add_argument("--allow-unprovisioned-queue", action="store_true")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--fixture-home", default=None)
    ap.add_argument("--fixture-repo-root", default=None)
    ap.add_argument("--log-dir", default=os.environ.get("DERIV_SOTA_LOG_DIR", "logs/sota_runtime"))
    ap.add_argument("--lock-root", default=os.environ.get("DERIV_RUNTIME_LOCK_ROOT", ""))
    ap.add_argument("--queue-db", default=os.environ.get("DERIV_SOTA_QUEUE_DB", ""))
    ap.add_argument("--rolling-vintage-dir", default=os.environ.get("DERIV_SOTA_ROLLING_VINTAGE_DIR", str(DEFAULT_ROLLING_VINTAGE_DIR_REL)))
    ap.add_argument("--stake", default=os.environ.get("DERIV_SOTA_STAKE", "1.0"))
    ap.add_argument("--max-stake-usd", type=float, default=float(os.environ.get("DERIV_SOTA_MAX_STAKE_USD", "5.0")))
    ap.add_argument("--max-daily-loss-usd", type=float, default=float(os.environ.get("DERIV_SOTA_MAX_DAILY_LOSS_USD", "25.0")))
    ap.add_argument("--max-drawdown-usd", type=float, default=float(os.environ.get("DERIV_SOTA_MAX_DRAWDOWN_USD", "50.0")))
    ap.add_argument("--max-open-contracts", type=int, default=int(os.environ.get("DERIV_SOTA_MAX_OPEN_CONTRACTS", "3")))
    ap.add_argument("--max-usd-factor-open", type=int, default=int(os.environ.get("DERIV_SOTA_MAX_USD_FACTOR_OPEN", "3")))
    ap.add_argument("--max-jpy-factor-open", type=int, default=int(os.environ.get("DERIV_SOTA_MAX_JPY_FACTOR_OPEN", "3")))
    ap.add_argument("--absolute-breakeven-ceiling", type=float, default=float(os.environ.get("DERIV_SOTA_BREAKEVEN_CEILING", "0.60")))
    ap.add_argument("--ev-margin", type=float, default=float(os.environ.get("DERIV_SOTA_EV_MARGIN", "0.005")))
    ap.add_argument("--max-buy-dispatch-delay-s", type=float, default=float(os.environ.get("DERIV_SOTA_MAX_BUY_DISPATCH_DELAY_S", "4.0")))
    ap.add_argument("--credential-isolation-receipt", default=os.environ.get("DERIV_SOTA_CREDENTIAL_ISOLATION_RECEIPT", ""))
    ap.add_argument("--smoke-timeout-s", type=float, default=None)
    args = ap.parse_args(argv)

    # Mutually exclusive mode check (spec §3.6); require explicit --offline-only or --live-smoke
    if args.offline_only and args.live_smoke:
        print(json.dumps({"passed": False, "error": "--offline-only and --live-smoke are mutually exclusive"}))
        return 2
    if not args.offline_only and not args.live_smoke:
        print(json.dumps({"passed": False, "error": "must specify either --offline-only or --live-smoke"}))
        return 2
    if args.demo_ignore_payout_gate:
        if not args.live_smoke:
            print(json.dumps({"passed": False, "error": "--demo-ignore-payout-gate is permitted only with --live-smoke"}))
            return 2
        if str(args.account_mode).strip().lower() != "demo":
            print(json.dumps({"passed": False, "error": "--demo-ignore-payout-gate is strictly forbidden outside --account-mode demo"}))
            return 2

    # BLOCKER #1: Non-empty fixture paths required AND only admitted with --offline-only!
    has_fh = args.fixture_home is not None
    has_fr = args.fixture_repo_root is not None
    using_fixture = has_fh or has_fr
    if using_fixture:
        if not args.offline_only:
            print(json.dumps({"passed": False, "error": "--fixture-home/--fixture-repo-root admitted ONLY with --offline-only"}))
            return 2
        if not (has_fh and has_fr and str(args.fixture_home).strip() and str(args.fixture_repo_root).strip()):
            print(json.dumps({"passed": False, "error": "both non-empty --fixture-home and --fixture-repo-root are required together"}))
            return 2
    if args.allow_unprovisioned_queue and not using_fixture:
        print(json.dumps({"passed": False, "error": "--allow-unprovisioned-queue admitted ONLY inside validated fixture root"}))
        return 2
    if Path(args.repo_root).resolve() != REPO_ROOT.resolve():
        print(json.dumps({"passed": False, "error": "--repo-root override is forbidden"}))
        return 2

    checks: list[dict[str, Any]] = []
    failed = False
    reconciliation_only = False

    def record(name: str, ok: bool, **detail: Any) -> None:
        nonlocal failed
        if not ok:
            failed = True
        checks.append({"check": name, "passed": ok, **detail})

    # 1. Python & required libs
    missing_libs = []
    for mod in ("numpy", "pandas", "pyarrow", "lightgbm", "websockets", "websocket"):
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing_libs.append(f"{mod}:{exc}")
    record("python_dependencies", len(missing_libs) == 0, python=sys.version.split()[0], missing=missing_libs)

    # 2. BLOCKER #1: Unconditional Phase 1 non-bypassable config validation (policy markers cannot relax checks!)
    cfg = None
    try:
        cfg = resolve_and_validate_sota_runtime_config(
            account_mode=args.account_mode,
            account_id=os.environ.get("DERIV_ACCOUNT_ID", ""),
            book_ids_raw=args.book_ids,
            stake_raw=args.stake,
            max_stake_usd=args.max_stake_usd,
            max_daily_loss_usd=args.max_daily_loss_usd,
            max_drawdown_usd=args.max_drawdown_usd,
            max_open_contracts=args.max_open_contracts,
            max_usd_factor_open=args.max_usd_factor_open,
            max_jpy_factor_open=args.max_jpy_factor_open,
            absolute_breakeven_ceiling=args.absolute_breakeven_ceiling,
            ev_margin=args.ev_margin,
            max_buy_dispatch_delay_s=args.max_buy_dispatch_delay_s,
            queue_db_raw=args.queue_db,
            log_dir_raw=args.log_dir,
            credential_isolation_receipt_raw=args.credential_isolation_receipt,
            enforce_3book_cutover=bool(args.enforce_3book_cutover),
            enforce_4book_cutover=bool(args.enforce_4book_cutover),
            enforce_5book_cutover=bool(args.enforce_5book_cutover),
            enforce_6book_cutover=bool(args.enforce_6book_cutover),
            cutover=args.cutover,
            rolling_vintage_dir_raw=args.rolling_vintage_dir,
            require_explicit_book_ids=True,
            fixture_home=Path(args.fixture_home) if using_fixture else None,
            fixture_repo_root=Path(args.fixture_repo_root) if using_fixture else None,
            allow_fixture=bool(args.offline_only and using_fixture),
        )
        record("phase1_runtime_config", True, account_id_sha256=redact_account_id(cfg.account_id), book_ids=list(cfg.book_ids))
    except Exception as exc:
        record("phase1_runtime_config", False, error=str(exc))

    if cfg is not None:
        # Activation hold check
        hold_absent = not cfg.lock_paths["hold"].exists()
        record("activation_hold_absent", hold_absent, hold_path=str(cfg.lock_paths["hold"]))

        # Legacy buyers check (supplementary /proc scan)
        try:
            check_no_legacy_buyers()
            record("no_legacy_buyers", True)
        except Exception as exc:
            record("no_legacy_buyers", False, error=str(exc))

        # Queue & locks check (read-only snapshot; NEVER mutates canonical DB!)
        kill_present = (cfg.log_dir / "KILL").exists()
        try:
            if args.allow_unprovisioned_queue and using_fixture and not cfg.queue_db.exists():
                record("sqlite_v3_queue", True, status="unprovisioned_fixture_allowed", db_path=str(cfg.queue_db))
                if cfg.cutover == "option4":
                    record("option3a_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_option3a_cohort_cutoff")
                    if args.offline_only:
                        record("option4_activation_recorded", False, error="unprovisioned_queue_missing_option4_activation")
                elif cfg.cutover == "option3a":
                    record("option2_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_option2_cohort_cutoff")
                    if args.offline_only:
                        record("option3a_activation_recorded", False, error="unprovisioned_queue_missing_option3a_activation")
                elif cfg.cutover == "option3":
                    record("option2_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_option2_cohort_cutoff")
                    if args.offline_only:
                        record("option3_activation_recorded", False, error="unprovisioned_queue_missing_option3_activation")
                elif cfg.cutover == "option2":
                    record("option1_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_option1_cohort_cutoff")
                    if args.offline_only:
                        record("option2_activation_recorded", False, error="unprovisioned_queue_missing_option2_activation")
                elif cfg.cutover == "option1":
                    record("six_book_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_6book_cohort_cutoff")
                    if args.offline_only:
                        record("option1_activation_recorded", False, error="unprovisioned_queue_missing_option1_activation")
                elif cfg.enforce_6book_cutover:
                    record("five_book_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_5book_cohort_cutoff")
                    if args.offline_only:
                        record("six_book_activation_recorded", False, error="unprovisioned_queue_missing_6book_activation")
                elif cfg.enforce_5book_cutover:
                    record("four_book_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_4book_cohort_cutoff")
                    if args.offline_only:
                        record("five_book_activation_recorded", False, error="unprovisioned_queue_missing_5book_activation")
                elif cfg.enforce_4book_cutover:
                    record("three_book_cohort_cutoff_sealed", False, error="unprovisioned_queue_missing_3book_cohort_cutoff")
            else:
                lock_seq = [(cfg.lock_paths["queue"], False, True), (cfg.lock_paths["handoff"], False, True)]
                with acquire_ordered_locks(lock_seq):
                    ro = open_sota_queue_readonly(cfg.queue_db)
                    try:
                        binding = verify_v3_queue_binding(ro, expected_account_id=cfg.account_id, expected_account_mode="demo")
                        latch = is_safety_latch_set(ro)
                        if latch is not None or kill_present:
                            reconciliation_only = True
                            if args.live_smoke:
                                raise RuntimeError("live-smoke refused on latched or KILL queue")
                        record("sqlite_v3_queue", True, db_path=str(cfg.queue_db), bound_account_sha256=redact_account_id(binding["account_id"]), latched=latch is not None)
                        if cfg.cutover == "option4":
                            try:
                                cut_opt3a_rec = assert_option4_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("option3a_cohort_cutoff_sealed", True, cutoff_utc=cut_opt3a_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("option3a_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    opt4_added_b = load_enabled_sota_books_any(
                                        repo_root=cfg.repo_root,
                                        account_mode="demo",
                                        book_ids=list(OPTION4_ADDED_BOOK_IDS),
                                        runtime_vintage_root=cfg.rolling_vintage_dir,
                                    )
                                    act_opt4_rec = assert_option4_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_added_books=_build_option4_expected_added_books(opt4_added_b),
                                        allow_demo_ignore_payout_gate=(cfg.account_mode == "demo"),
                                    )
                                    record(
                                        "option4_activation_recorded",
                                        True,
                                        activated_utc=act_opt4_rec["activated_utc"],
                                        ny_smoke_captured_utc=act_opt4_rec["ny_smoke_captured_utc"],
                                        demo_ignore_payout_gate=bool(act_opt4_rec.get("demo_ignore_payout_gate", False)),
                                    )
                                except Exception as act_exc:
                                    record("option4_activation_recorded", False, error=str(act_exc))
                        elif cfg.cutover == "option3a":
                            try:
                                cut_opt2_rec = assert_option3a_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("option2_cohort_cutoff_sealed", True, cutoff_utc=cut_opt2_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("option2_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    opt3a_added_b = load_enabled_sota_books_any(
                                        repo_root=cfg.repo_root,
                                        account_mode="demo",
                                        book_ids=list(OPTION3A_ADDED_BOOK_IDS),
                                        runtime_vintage_root=cfg.rolling_vintage_dir,
                                    )
                                    act_opt3a_rec = assert_option3a_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_added_books=_build_option3a_expected_added_books(opt3a_added_b),
                                        allow_demo_ignore_payout_gate=(cfg.account_mode == "demo"),
                                    )
                                    record(
                                        "option3a_activation_recorded",
                                        True,
                                        activated_utc=act_opt3a_rec["activated_utc"],
                                        ny_smoke_captured_utc=act_opt3a_rec["ny_smoke_captured_utc"],
                                        demo_ignore_payout_gate=bool(act_opt3a_rec.get("demo_ignore_payout_gate", False)),
                                    )
                                except Exception as act_exc:
                                    record("option3a_activation_recorded", False, error=str(act_exc))
                        elif cfg.cutover == "option3":
                            try:
                                cut_opt2_rec = assert_option3_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("option2_cohort_cutoff_sealed", True, cutoff_utc=cut_opt2_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("option2_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    opt3_added_b = load_enabled_sota_books_any(
                                        repo_root=cfg.repo_root,
                                        account_mode="demo",
                                        book_ids=list(OPTION3_ADDED_BOOK_IDS),
                                        runtime_vintage_root=cfg.rolling_vintage_dir,
                                    )
                                    act_opt3_rec = assert_option3_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_added_books=_build_option3_expected_added_books(opt3_added_b),
                                        allow_demo_ignore_payout_gate=(cfg.account_mode == "demo"),
                                    )
                                    record(
                                        "option3_activation_recorded",
                                        True,
                                        activated_utc=act_opt3_rec["activated_utc"],
                                        ny_smoke_captured_utc=act_opt3_rec["ny_smoke_captured_utc"],
                                        demo_ignore_payout_gate=bool(act_opt3_rec.get("demo_ignore_payout_gate", False)),
                                    )
                                except Exception as act_exc:
                                    record("option3_activation_recorded", False, error=str(act_exc))
                        elif cfg.cutover == "option2":
                            try:
                                cut_opt1_rec = assert_option2_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("option1_cohort_cutoff_sealed", True, cutoff_utc=cut_opt1_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("option1_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    opt2_added_b = load_enabled_sota_books_any(
                                        repo_root=cfg.repo_root,
                                        account_mode="demo",
                                        book_ids=list(OPTION2_ADDED_BOOK_IDS),
                                        runtime_vintage_root=cfg.rolling_vintage_dir,
                                    )
                                    act_opt2_rec = assert_option2_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_added_books=_build_option2_expected_added_books(opt2_added_b),
                                        allow_demo_ignore_payout_gate=(cfg.account_mode == "demo"),
                                    )
                                    record(
                                        "option2_activation_recorded",
                                        True,
                                        activated_utc=act_opt2_rec["activated_utc"],
                                        ny_smoke_captured_utc=act_opt2_rec["ny_smoke_captured_utc"],
                                        demo_ignore_payout_gate=bool(act_opt2_rec.get("demo_ignore_payout_gate", False)),
                                    )
                                except Exception as act_exc:
                                    record("option2_activation_recorded", False, error=str(act_exc))
                        elif cfg.cutover == "option1":
                            try:
                                cut6_rec = assert_option1_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("six_book_cohort_cutoff_sealed", True, cutoff_utc=cut6_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("six_book_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    opt1_added_b = load_enabled_sota_books_any(
                                        repo_root=cfg.repo_root,
                                        account_mode="demo",
                                        book_ids=list(OPTION1_ADDED_BOOK_IDS),
                                        runtime_vintage_root=cfg.rolling_vintage_dir,
                                    )
                                    act_opt1_rec = assert_option1_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_added_books=_build_option1_expected_added_books(opt1_added_b),
                                        allow_demo_ignore_payout_gate=(cfg.account_mode == "demo"),
                                    )
                                    record(
                                        "option1_activation_recorded",
                                        True,
                                        activated_utc=act_opt1_rec["activated_utc"],
                                        ny_smoke_captured_utc=act_opt1_rec["ny_smoke_captured_utc"],
                                        demo_ignore_payout_gate=bool(act_opt1_rec.get("demo_ignore_payout_gate", False)),
                                    )
                                except Exception as act_exc:
                                    record("option1_activation_recorded", False, error=str(act_exc))
                        elif cfg.enforce_6book_cutover:
                            try:
                                cut5_rec = assert_6book_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("five_book_cohort_cutoff_sealed", True, cutoff_utc=cut5_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("five_book_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                try:
                                    an6_chk_b = load_enabled_sota_books(
                                        repo_root=cfg.repo_root, account_mode="demo", book_ids=[AUDNZD_6BOOK_ID]
                                    )[0]
                                    act6_rec = assert_6book_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_audnzd_content_id=an6_chk_b.content_id,
                                        expected_audnzd_effective_floor=float(an6_chk_b.effective_floor("UP")),
                                    )
                                    record(
                                        "six_book_activation_recorded",
                                        True,
                                        activated_utc=act6_rec["activated_utc"],
                                        ny_smoke_captured_utc=act6_rec["ny_smoke_captured_utc"],
                                    )
                                except Exception as act_exc:
                                    record("six_book_activation_recorded", False, error=str(act_exc))
                        elif cfg.enforce_5book_cutover:
                            try:
                                cut4_rec = assert_5book_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("four_book_cohort_cutoff_sealed", True, cutoff_utc=cut4_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("four_book_cohort_cutoff_sealed", False, error=str(cut_exc))
                            if args.offline_only:
                                # ExecStartPre offline readiness MUST verify recorded 5-book activation (anchor + NY smoke + locked drain)!
                                try:
                                    an_chk_b = load_enabled_sota_books(
                                        repo_root=cfg.repo_root, account_mode="demo", book_ids=[AUDNZD_5BOOK_ID]
                                    )[0]
                                    act5_rec = assert_5book_cutover_activated(
                                        ro,
                                        expected_account_id=cfg.account_id,
                                        expected_audnzd_content_id=an_chk_b.content_id,
                                        expected_audnzd_effective_floor=float(an_chk_b.effective_floor("UP")),
                                    )
                                    record(
                                        "five_book_activation_recorded",
                                        True,
                                        activated_utc=act5_rec["activated_utc"],
                                        ny_smoke_captured_utc=act5_rec["ny_smoke_captured_utc"],
                                    )
                                except Exception as act_exc:
                                    record("five_book_activation_recorded", False, error=str(act_exc))
                        elif cfg.enforce_4book_cutover:
                            try:
                                cut_rec = assert_4book_cutover_cutoff_sealed(ro, expected_account_id=cfg.account_id)
                                record("three_book_cohort_cutoff_sealed", True, cutoff_utc=cut_rec["cutoff_utc"])
                            except Exception as cut_exc:
                                record("three_book_cohort_cutoff_sealed", False, error=str(cut_exc))
                    finally:
                        ro.close()
        except Exception as exc:
            record("sqlite_v3_queue", False, error=str(exc))

        # Load & verify exact requested books AFTER config admission (B7!)
        # Static-only restarts NEVER touch books/SOTA_ROLLING_INDEX.json!
        books: list[Any] = []
        try:
            idx = load_sota_index(repo_root=cfg.repo_root)
            if cfg.enforce_4book_cutover or cfg.enforce_5book_cutover or cfg.enforce_6book_cutover or cfg.cutover in {"option1", "option2", "option3", "option3a", "option4"}:
                r_idx = load_rolling_index(repo_root=cfg.repo_root)
                books = load_enabled_sota_books_any(
                    repo_root=cfg.repo_root,
                    account_mode="demo",
                    book_ids=list(cfg.book_ids),
                    runtime_vintage_root=cfg.rolling_vintage_dir,
                )
                reg_total = len(idx) + len(r_idx)
            else:
                books = load_enabled_sota_books(
                    repo_root=cfg.repo_root,
                    account_mode="demo",
                    book_ids=list(cfg.book_ids),
                )
                reg_total = len(idx)
            record(
                "certified_sota_books",
                len(books) == len(cfg.book_ids),
                registered_total=reg_total,
                loaded_book_ids=[b.book_id for b in books],
            )
        except Exception as exc:
            record("certified_sota_books", False, error=str(exc))

        # Inspect rolling vintage state read-only:
        # - Default ExecStartPre restart mode reports status without blocking the 3 live static books.
        # - --strict-rolling-vintage-state (cutover readiness) requires active valid vintage OR current-block abstention.
        rolling_handles = [b for b in books if isinstance(b, RollingSotaBookHandle)]
        if rolling_handles:
            rolling_statuses: list[dict[str, Any]] = []
            all_strict_ok = True
            ro_wm = None
            try:
                if cfg.queue_db.is_file():
                    ro_wm = open_sota_queue_readonly(cfg.queue_db)
                now_ep = int(time.time())
                for rh in rolling_handles:
                    v_book, v_trans, v_reason = rh.resolve_active_vintage(now_ep, conn=ro_wm, persist_watermark=False)
                    if v_book is not None and v_trans is not None:
                        st_label = "active"
                        strict_ok = True
                    elif (
                        v_reason
                        and str(v_reason).startswith("rolling_vintage_abstained:")
                        and isinstance(v_trans, dict)
                        and v_trans.get("status") == "abstained"
                        and type(v_trans.get("scheduled_refit_epoch")) is int
                        and type(v_trans.get("published_epoch")) is int
                        and type(v_trans.get("next_refit_epoch")) is int
                        and int(v_trans["scheduled_refit_epoch"]) <= now_ep
                        and int(v_trans["published_epoch"]) <= now_ep < int(v_trans["next_refit_epoch"])
                    ):
                        st_label = "abstained"
                        strict_ok = True
                    else:
                        st_label = "inactive_or_invalid"
                        strict_ok = False
                    if not strict_ok:
                        all_strict_ok = False
                    rolling_statuses.append(
                        {
                            "book_id": rh.book_id,
                            "policy_content_id": rh.content_id,
                            "status": st_label,
                            "vintage_id": v_trans.get("vintage_id") if isinstance(v_trans, dict) else None,
                            "reason": v_reason,
                        }
                    )
            except Exception as exc:
                all_strict_ok = False
                rolling_statuses.append({"error": str(exc)})
            finally:
                if ro_wm is not None:
                    ro_wm.close()
            record(
                "rolling_vintage_state",
                all_strict_ok if args.strict_rolling_vintage_state else True,
                strict_mode=bool(args.strict_rolling_vintage_state),
                strict_passed=all_strict_ok,
                books=rolling_statuses,
            )

        # Live smoke (never buys/sells; strict exact rational quote floor; holds LOCK_SH|LOCK_NB sota_queue!)
        effective_smoke_timeout_s = (
            float(args.smoke_timeout_s)
            if args.smoke_timeout_s is not None
            else default_smoke_timeout_s(len(books))
        )
        if args.live_smoke and not failed:
            try:
                with maybe_host_connection_lock(pw_home=cfg.pw_home), acquire_ordered_locks([(cfg.lock_paths["queue"], False, True)]):
                    smoke = asyncio.run(
                        run_network_proposal_smoke(
                            "demo",
                            books,
                            cfg.stake_usd,
                            absolute_breakeven_ceiling=cfg.absolute_breakeven_ceiling,
                            ev_margin=cfg.ev_margin,
                            handoff_lock_path=cfg.lock_paths["handoff"],
                            queue_db_path=cfg.queue_db,
                            kill_path=cfg.log_dir / "KILL",
                            smoke_timeout_s=effective_smoke_timeout_s,
                            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
                        )
                    )
                all_ok = bool(smoke) and all(x.get("smoke_passed") is True for x in smoke)
                smoke_extra: dict[str, Any] = {"proposals": smoke}
                if args.demo_ignore_payout_gate:
                    smoke_extra["demo_ignore_payout_gate"] = True
                record("network_proposal_smoke", all_ok, **smoke_extra)
            except Exception:
                record("network_proposal_smoke", False, error="network_proposal_smoke_failed")

    report = {
        "schema": "deriv-sota-vps-preflight/v1",
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "account_mode": args.account_mode,
        "reconciliation_only": reconciliation_only,
        "passed": not failed,
        "checks": checks,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
