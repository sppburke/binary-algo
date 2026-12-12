"""Durable multi-model, multi-horizon, EV-gated Deriv SOTA VPS executor (Phase 1 v3 hardened).

Sibling to scripts/deriv_trade_executor.py and scripts/deriv_trade_queue.py (both kept
byte-frozen for PARITY_TRACKED_PATHS and historical seals).

Phase 1 hardening (spec §§3.3–3.6):
- Exact wire decimal decoding (`_WireDecimal`, duplicate-key & non-finite rejection) and exact
  rational `Fraction` quote-floor enforcement (`1.76` m15 / `1.78` m30, defeating `1.7799999999`),
  exact `100`-cent submitted stake, whole-cent settlement, and unbounded Python `int` risk sums.
- `SotaDerivAsyncClient(DerivAsyncClient)`: single `_exclusive_send_text(send_class, ...)` gate
  forbidding generic `request()`, enforcing 5 capability classes (`public_read`, `identity` with
  both `options_otp` bootstrap `balance` and `v3_authorize`, `account_read`, `proposal`,
  `trade_mutation`), invalidating generation on reconnect, and blocking BOTH `buy` AND `sell`
  with 0 bytes sent whenever `allow_buy=False`.
- Canonical `pwd.getpwuid` absolute queue and 3-flock namespace (`sota_acct -> sota_queue ->
  sota_handoff`), read-only vs writable PRAGMAs outside `BEGIN`, atomic single-transaction `v3`
  SQLite DDL (`UNIQUE(book_id, pair, horizon_minutes, side, lane, offset_id, signal_close_utc)`,
  `sota_contracts.signal_id UNIQUE`, venue provenance columns, `user_version = 3`).
- Pre-export coherent SQLite backup, 6-shape predecessor adoption with `install_intent.json`
  recovery-first dispatch (recognizing exact single-file installed `v3` + re-syncing both rename
  dirs, bottom-up ancestry fsync before canonical unlinks, syncing removals before
  `renameat2(RENAME_NOREPLACE)`, migrated multiplier `payout_cents = 0 -> NULL`, and absent/null
  `signal_close_utc` backfill from linked `sota_signals`).
- Non-bypassable `resolve_and_validate_sota_runtime_config()`, once-per-pair feature caching,
  prospective `G6` cohort anchor registration, stale-lock cleanup, and `--request-stop-latch`.
"""

from __future__ import annotations

import argparse
import asyncio
import errno
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator
from zoneinfo import ZoneInfo

import websockets
import websockets.exceptions

from deriv_async_client import DerivAsyncClient, Subscription
from deriv_client import API_BASE, PUBLIC_WS_URL, DerivAPIError, DerivEnv
from deriv_no_legacy_buy_guard import cmdline as proc_cmdline, offender as proc_offender
from deriv_runtime_core import _json_default as _core_json_default
from deriv_runtime_core_v2 import (
    SOTA_DERIV_SYMBOLS,
    ExecutorError,
    ExecutorLock,
    JsonlLogger,
    SotaMultiplierDecision,
    SotaPayoutDecision,
    after_last_start_cutoff_v2,
    assert_non_us_deriv_host,
    canonical_lock_root,
    check_kill_switch,
    contract_type_for,
    currency_leg_exposure,
    evaluate_sota_multiplier_gate,
    evaluate_sota_payout_gate,
    executor_lock_path,
    finite_positive_number,
    format_barrier_levels,
    is_ny_16h_haircut_window,
    is_ny_session,
    is_valid_demo_account_id,
    is_venue_sub5h_open,
    raw_hash,
    sota_account_lock_key,
    validate_account_mode,
)
from deriv_sota_tick_stream import (
    DEFAULT_SOTA_TICK_STORE,
    DEFAULT_WARMUP_MIN_BARS,
    MAJORS,
    WARMUP_CANONICAL_PAGE_S,
    LiveTickBuffer,
    SotaFeatureError,
    build_pair_decision_snapshot,
    extract_decision_feature_row,
    is_retryable_history_error,
    read_tick_store_watermark,
    required_pairs_for_features,
)
from sota_book_freeze import (
    atomic_write_file_bytes,
    fsync_ancestry,
    fsync_dir,
    fsync_file,
    rename_noreplace,
)
from sota_book_runtime import (
    REPO_ROOT as LEXICAL_REPO_ROOT,
    SotaBookError,
    load_enabled_sota_books,
    load_sota_book,
    parse_book_ids_spec,
)
from sota_rolling_runtime import (
    DEFAULT_ROLLING_VINTAGE_DIR_REL,
    IDEA5_SESSION_HOURS,
    ROLLING_BOOK_MODE,
    VALID_SESSION_MODES,
    RollingSotaBookHandle,
    RollingTransitionLockBusyError,
    RollingVintageError,
    acquire_rolling_transition_lock,
    canonical_rolling_vintage_root,
    is_idea5_entry_session_utc,
    is_idea5_session_decision_utc,
    is_idea5_whole_contract_tradeable_utc,
    is_tokyo_asia_session_utc,
    load_enabled_sota_books_any,
    load_sota_book_any,
)

CLASSIC_V3_WS_TEMPLATE = "wss://ws.derivws.com/websockets/v3?app_id={app_id}"
TERMINAL_CONTRACT_STATUSES = frozenset({"won", "lost", "sold", "expired", "cancelled"})
OVERDUE_OPEN_GRACE_S = 600.0
PHASE1_ORDERED_BOOK_IDS: tuple[str, ...] = (
    "USDJPY.sota_ens5_m30_up.v1",
    "USDJPY.sota_stack05_m30_up.v1",
    "USDJPY.sota_ens5_m15_up.v1",
)
PHASE1_4BOOK_ORDERED_BOOK_IDS: tuple[str, ...] = (
    "USDJPY.sota_ens5_m30_up.v1",
    "USDJPY.sota_stack05_m30_up.v1",
    "USDJPY.sota_ens5_m15_up.v1",
    "USDJPY.sota_roll14d_m60_up.v1",
)
PHASE1_5BOOK_ORDERED_BOOK_IDS: tuple[str, ...] = (
    "USDJPY.sota_ens5_m30_up.v1",
    "USDJPY.sota_stack05_m30_up.v1",
    "USDJPY.sota_ens5_m15_up.v1",
    "USDJPY.sota_roll14d_m60_up.v1",
    "AUDNZD.sota_ens30_m15_up.v1",
)
AUDNZD_6BOOK_ID = "AUDNZD.sota_stack30_m30_up.v1"
PHASE1_6BOOK_ORDERED_BOOK_IDS: tuple[str, ...] = PHASE1_5BOOK_ORDERED_BOOK_IDS + (AUDNZD_6BOOK_ID,)
OPTION1_ORDERED_BOOK_IDS: tuple[str, ...] = PHASE1_6BOOK_ORDERED_BOOK_IDS + (
    "USDJPY.sota_absstack15_m45_up.v1",
    "USDJPY.sota_absstack15_m90_up.v1",
    "AUDJPY.sota_roll14d_w180d_absstack_m45_up.v1",
    "USDJPY.sota_roll14d_m30_up.v1",
    "AUDNZD.sota_roll14d_stack_m30_up.v1",
    "USDJPY.sota_roll14d_w180d_absstack_m60_up.v1",
    "AUDNZD.sota_roll14d_absret_m90_up.v1",
    "AUDNZD.sota_roll14d_w180d_ens5_m60_up.v1",
    "AUDNZD.sota_roll14d_w180d_absret_m15_up.v1",
    "AUDNZD.sota_roll7d_w120d_absret_m90_up.v1",
    "USDJPY.sota_roll14d_w180d_absstack_m30_up.v1",
    "USDJPY.sota_roll7d_w180d_stack_m90_up.v1",
)
OPTION1_ADDED_BOOK_IDS: tuple[str, ...] = OPTION1_ORDERED_BOOK_IDS[len(PHASE1_6BOOK_ORDERED_BOOK_IDS):]
OPTION2_ORDERED_BOOK_IDS: tuple[str, ...] = OPTION1_ORDERED_BOOK_IDS + (
    "USDJPY.sota_roll7d_w180d_nypm_absstack_m30_up.v1",
    "USDJPY.sota_roll7d_w180d_rec60_absstack_m90_up.v1",
)
OPTION2_ADDED_BOOK_IDS: tuple[str, ...] = OPTION2_ORDERED_BOOK_IDS[len(OPTION1_ORDERED_BOOK_IDS):]
OPTION3_ORDERED_BOOK_IDS: tuple[str, ...] = OPTION2_ORDERED_BOOK_IDS + (
    "AUDJPY.sota_roll14d_w180d_lf_m1s_ens5_m30_up.v1",
    "AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1",
    "AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1",
)
OPTION3_ADDED_BOOK_IDS: tuple[str, ...] = OPTION3_ORDERED_BOOK_IDS[len(OPTION2_ORDERED_BOOK_IDS):]
OPTION3A_ORDERED_BOOK_IDS: tuple[str, ...] = (
    "USDJPY.sota_ens5_m30_up.v1",
    "USDJPY.sota_stack05_m30_up.v1",
    "USDJPY.sota_absstack15_m45_up.v1",
    "AUDJPY.sota_roll14d_w180d_absstack_m45_up.v1",
    "USDJPY.sota_roll14d_m30_up.v1",
    "AUDNZD.sota_roll14d_stack_m30_up.v1",
    "USDJPY.sota_roll14d_w180d_absstack_m60_up.v1",
    "AUDNZD.sota_roll14d_absret_m90_up.v1",
    "AUDNZD.sota_roll14d_w180d_ens5_m60_up.v1",
    "AUDNZD.sota_roll14d_w180d_absret_m15_up.v1",
    "USDJPY.sota_roll14d_w180d_absstack_m30_up.v1",
    "USDJPY.sota_roll7d_w180d_nypm_absstack_m30_up.v1",
    "AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1",
    "AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1",
)
OPTION3A_ADDED_BOOK_IDS: tuple[str, ...] = (
    "AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1",
    "AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1",
)
OPTION4_ADDED_BOOK_IDS: tuple[str, ...] = (
    "AUDJPY.sota_roll7d_w120d_lf_rec60_stack_m120_up.v1",
    "USDJPY.sota_roll7d_w120d_tk_rec60_stack_m120_up.v1",
    "AUDNZD.sota_roll7d_w120d_nypm_tribasis_rec60_stack_m30_up.v1",
)
OPTION4_ORDERED_BOOK_IDS: tuple[str, ...] = OPTION3A_ORDERED_BOOK_IDS + OPTION4_ADDED_BOOK_IDS
SUPPORTED_CUTOVER_PROFILES: frozenset[str] = frozenset({"option1", "option2", "option3", "option3a", "option4"})
SQLITE_INT64_MIN = -(1 << 63)
SQLITE_INT64_MAX = (1 << 63) - 1
_STRICT_DEC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
CREDENTIAL_RECEIPT_SCHEMA = "sota-credential-isolation-receipt/v1"
FIRST_USE_RECORD_SCHEMA = "sota-first-use-record/v1"
CREDENTIAL_ISOLATION_MODE_REVOKED = "revoked"
CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED = "single_host_units_masked"
LEGACY_MASKED_UNIT_NAMES: tuple[str, ...] = (
    "deriv-trade-executor.service",
    "deriv-runtime-supervisor.service",
    "deriv-demo-executor.service",
    "deriv-demo-executor.timer",
)
DEMO_ENV_ACCOUNT_SENTINEL = "VRTC_FROM_ENV"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(ts: datetime | None = None) -> str:
    return (ts or utc_now()).astimezone(timezone.utc).isoformat()


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt_v = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt_v.tzinfo is None:
            return None
        return dt_v.astimezone(timezone.utc)
    except Exception:
        return None


def _wire_contract_id(cid: str | int) -> int | str:
    s = str(cid).strip()
    return int(s) if s.isdigit() else s


def _safe_int_epoch(value: Any, fallback: int) -> int:
    if value is None or isinstance(value, bool):
        return fallback
    try:
        fv = float(value)
        if not math.isfinite(fv):
            return fallback
        ep = int(fv)
        return ep if (0 < ep <= 4_102_444_800) else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


# ---------------------------------------------------------------------------
# Exact Wire Decimal Decoding & Rational Money Enforcement (spec §§3.3-3.4)
# ---------------------------------------------------------------------------


class _WireDecimal(str):
    """Raw JSON decimal token preserving exact lexical precision alongside float compatibility."""

    def __float__(self) -> float:
        return float(str(self))


def strict_json_loads_wire(raw: str | bytes) -> Any:
    """Decode inbound WS JSON rejecting duplicate keys & non-finite constants and preserving _WireDecimal."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise DerivAPIError(f"duplicate JSON key rejected on wire: {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise DerivAPIError(f"non-finite JSON constant rejected on wire: {tok!r}")

    return json.loads(
        text,
        object_pairs_hook=_no_dup_pairs,
        parse_float=_WireDecimal,
        parse_constant=_reject_const,
    )


def parse_exact_money_fraction(
    raw: Any,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> Fraction:
    """Parse strict decimal text, int, or _WireDecimal into an exact Fraction within SQLite int64 cent bounds."""
    if isinstance(raw, bool) or raw is None:
        raise ExecutorError(f"invalid money value: {raw!r}")
    if isinstance(raw, Fraction):
        fr = raw
    elif isinstance(raw, int):
        fr = Fraction(raw, 1)
    elif isinstance(raw, (_WireDecimal, str)):
        s = str(raw)
        if not _STRICT_DEC_RE.fullmatch(s):
            raise ExecutorError(f"malformed decimal money token: {s!r}")
        fr = Fraction(s)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise ExecutorError(f"non-finite float money value: {raw!r}")
        s = repr(raw)
        if not _STRICT_DEC_RE.fullmatch(s):
            raise ExecutorError(f"non-plain float money value: {raw!r}")
        fr = Fraction(s)
    else:
        raise ExecutorError(f"unsupported money type {type(raw).__name__}")

    if not allow_negative and fr < 0:
        raise ExecutorError(f"negative money value refused: {raw!r}")
    if not allow_zero and fr == 0:
        raise ExecutorError(f"zero money value refused: {raw!r}")
    cents_f = fr * 100
    if cents_f < SQLITE_INT64_MIN or cents_f > SQLITE_INT64_MAX:
        raise ExecutorError(f"money value out of signed 64-bit SQLite cent range: {raw!r}")
    return fr


def parse_exact_whole_cents(
    raw: Any,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> int:
    fr = parse_exact_money_fraction(raw, allow_zero=allow_zero, allow_negative=allow_negative)
    cents_f = fr * 100
    if cents_f.denominator != 1:
        raise ExecutorError(f"fractional-cent money value refused where whole cents required: {raw!r}")
    return int(cents_f.numerator)


def check_exact_rational_quote_floor(
    prop: dict[str, Any],
    *,
    min_payout_ratio: float | str | Fraction | None,
) -> tuple[Fraction | None, Fraction | None, Fraction | None, str | None]:
    """Exact rational payout/ask >= min_payout_ratio pre-check defeating float tolerance (e.g. 1.7799999999 < 1.78)."""
    if not isinstance(prop, dict):
        return None, None, None, "missing_or_invalid_ask"
    ccy = prop.get("currency")
    if ccy is not None and str(ccy).upper() != "USD":
        return None, None, None, "non_usd_proposal_currency"
    try:
        ask_f = parse_exact_money_fraction(prop.get("ask_price"), allow_zero=False, allow_negative=False)
    except ExecutorError:
        return None, None, None, "missing_or_invalid_ask"
    try:
        pay_f = parse_exact_money_fraction(prop.get("payout"), allow_zero=False, allow_negative=False)
    except ExecutorError:
        return ask_f, None, None, "missing_or_invalid_payout"
    ratio = pay_f / ask_f
    if min_payout_ratio is not None:
        floor_f = (
            min_payout_ratio
            if isinstance(min_payout_ratio, Fraction)
            else Fraction(str(min_payout_ratio))
        )
        if ratio < floor_f:
            return ask_f, pay_f, ratio, "payout_below_exact_rational_floor"
    return ask_f, pay_f, ratio, None


# ---------------------------------------------------------------------------
# Canonical passwd-home Absolute Queue, Locks & Fixture Isolation (spec §§3.4, 3.6)
# ---------------------------------------------------------------------------


def canonical_pw_home(*, fixture_home: Path | None = None, allow_fixture: bool = False) -> Path:
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
    if fixture_home is None:
        return real_home
    if not allow_fixture:
        raise ExecutorError("--fixture-home is forbidden on production actions")
    fh = Path(fixture_home)
    if not fh.is_absolute() or fh.is_symlink() or not fh.is_dir():
        raise ExecutorError(f"invalid --fixture-home: {fixture_home}")
    res = fh.resolve(strict=True)
    _assert_outside_protected_roots(res, real_home)
    return res


def _assert_outside_protected_roots(candidate: Path, real_home: Path) -> None:
    forbidden = [
        real_home,
        Path("/home/sean/git/binary-algo"),
        Path("/home/sean/git/binary-algo-vps"),
        Path("/mnt/data/deriv"),
        Path("/mnt/data/deriv-sota-lab"),
    ]
    for fb in forbidden:
        try:
            fb_res = fb.resolve()
        except OSError:
            fb_res = fb
        try:
            candidate.relative_to(fb_res)
            raise ExecutorError(f"fixture path {candidate} must lie strictly outside protected root {fb_res}")
        except ValueError:
            pass


def validate_fixture_roots(fixture_home: Path | None, fixture_repo_root: Path | None, *, allow_fixture: bool) -> tuple[Path | None, Path | None]:
    if fixture_home is None and fixture_repo_root is None:
        return None, None
    if not allow_fixture:
        raise ExecutorError("--fixture-home/--fixture-repo-root are strictly forbidden on production actions")
    if fixture_home is None or fixture_repo_root is None:
        raise ExecutorError("--fixture-home and --fixture-repo-root must be provided together")
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
    fh = canonical_pw_home(fixture_home=fixture_home, allow_fixture=True)
    fr = Path(fixture_repo_root)
    if not fr.is_absolute() or fr.is_symlink() or not fr.is_dir():
        raise ExecutorError(f"invalid --fixture-repo-root: {fixture_repo_root}")
    fr_res = fr.resolve(strict=True)
    _assert_outside_protected_roots(fr_res, real_home)
    return fh, fr_res


def _nofollow_ensure_dir(path: Path, mode: int = 0o700) -> Path:
    parts = list(path.parts)
    if not parts or parts[0] != "/":
        raise ExecutorError(f"expected absolute path, got {path}")
    cur = Path("/")
    for comp in parts[1:]:
        cur = cur / comp
        if cur.is_symlink():
            raise ExecutorError(f"refusing symlink in canonical lock/queue path: {cur}")
        if not cur.exists():
            cur.mkdir(mode=mode)
    return path


def default_queue_db_path(account_mode: str, runtime_dir: Path | None = None) -> Path:
    mode = str(account_mode).strip().lower()
    if mode not in {"demo", "live"}:
        raise ExecutorError(f"invalid account_mode {account_mode!r}")
    rdir = runtime_dir if runtime_dir is not None else (LEXICAL_REPO_ROOT / "deriv_data" / "runtime")
    return Path(rdir) / f"sota_trade_queue_{mode}.sqlite"


def canonical_sota_queue_path(account_mode: str, *, repo_root: Path = LEXICAL_REPO_ROOT) -> Path:
    return default_queue_db_path(account_mode, runtime_dir=Path(repo_root) / "deriv_data" / "runtime")


def canonical_sota_lock_paths(queue_path: Path, *, pw_home: Path | None = None) -> dict[str, Path]:
    home = pw_home if pw_home is not None else canonical_pw_home()
    locks_dir = home / ".local" / "state" / "binary-algo" / "locks"
    q_norm = os.path.abspath(str(queue_path))
    sha12 = hashlib.sha256(q_norm.encode("utf-8")).hexdigest()[:12]
    return {
        "dir": locks_dir,
        "acct": locks_dir / f"sota_acct_{sha12}.flock",
        "queue": locks_dir / f"sota_queue_{sha12}.flock",
        "handoff": locks_dir / f"sota_handoff_{sha12}.flock",
        "hold": locks_dir / "sota_activation.hold",
    }


@contextmanager
def acquire_sota_flock(lock_path: Path, *, exclusive: bool = True, nonblocking: bool = True) -> Iterator[int]:
    """Acquire persistent 0600 flock without unlinking on release (O_NOFOLLOW)."""
    _nofollow_ensure_dir(lock_path.parent, mode=0o700)
    if lock_path.is_symlink():
        raise ExecutorError(f"refusing symlinked flock file: {lock_path}")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        flags = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            fcntl.flock(fd, flags)
        except BlockingIOError as exc:
            raise ExecutorError(f"lock busy: {lock_path}") from exc
        yield fd
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextmanager
def acquire_ordered_locks(lock_specs: list[tuple[Path, bool, bool]]) -> Iterator[None]:
    """Acquire locks strictly in order (e.g. sota_acct -> sota_queue -> sota_handoff)."""
    if not lock_specs:
        yield
        return
    p, ex, nb = lock_specs[0]
    with acquire_sota_flock(p, exclusive=ex, nonblocking=nb):
        with acquire_ordered_locks(lock_specs[1:]):
            yield


def _scrub_secret_text(text: str, *, pat: str = "", account_id: str = "") -> str:
    safe = str(text)
    if pat:
        safe = safe.replace(pat, "[REDACTED_PAT]")
    if account_id:
        safe = safe.replace(account_id, "[REDACTED_ACCT]")
    return re.sub(r"\b(?:(?:VRTC|VRW|CR|MF|MLT|MX)[A-Za-z0-9_-]*|D[A-Z]{2}[0-9]+)\b", "[REDACTED_ACCT]", safe, flags=re.IGNORECASE)


def redact_account_id(account_id: str) -> str:
    """Return a non-reversible SHA-256 prefix fingerprint for logs/CLI output (never prints raw account_id)."""
    raw = str(account_id or "").strip()
    return f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


def _has_symlink_ancestor(path: Path) -> bool:
    """Return True if path contains '..', is a symlink, or traverses any symlinked ancestor component."""
    raw = Path(path)
    if ".." in raw.parts:
        return True
    full = raw if raw.is_absolute() else (Path.cwd() / raw)
    if ".." in full.parts:
        return True
    cur = Path(full.parts[0])
    if cur.is_symlink():
        return True
    for part in full.parts[1:]:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def query_systemd_user_unit_states(units: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Query the live systemd --user manager for effective LoadState/UnitFileState/ActiveState."""
    systemctl_bin = shutil.which("systemctl") or "/usr/bin/systemctl"
    try:
        proc = subprocess.run(
            [systemctl_bin, "--user", "show", *units, "-p", "Id", "-p", "LoadState", "-p", "UnitFileState", "-p", "ActiveState"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except Exception as exc:
        raise ExecutorError(f"failed to query systemd --user manager for masked legacy units: {exc}") from exc
    if proc.returncode != 0:
        raise ExecutorError(f"systemctl --user show failed (rc={proc.returncode})")
    states: dict[str, dict[str, str]] = {}
    for block in proc.stdout.strip().split("\n\n"):
        rec: dict[str, str] = {}
        for line in block.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                rec[k.strip()] = v.strip()
        uid = rec.get("Id")
        if uid:
            states[uid] = rec
    return states


def validate_credential_isolation_receipt(
    receipt_path: Path,
    *,
    expected_account_id: str,
    expected_account_mode: str = "demo",
    pw_home: Path | None = None,
    systemd_state_probe: Callable[[tuple[str, ...]], dict[str, dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Authenticate non-secret sota-credential-isolation-receipt/v1 (never contains tokens).

    Supports two explicit modes:
    - `"revoked"` (default): requires exact matching `account_id` and `legacy_credentials_revoked=true`.
    - `"single_host_units_masked"` (Demo VRTC* ONLY): requires `legacy_credentials_revoked=false`,
      exact 4 legacy unit names in `legacy_units_masked`, verified `/dev/null` mask symlinks in
      `<pw_home>/.config/systemd/user/`, effective `systemd --user` `LoadState=masked` /
      `UnitFileState=masked` / `ActiveState=inactive` on real host (or via `systemd_state_probe`),
      and either exact `account_id` or `"VRTC_FROM_ENV"`.
    """
    exp_acct = str(expected_account_id or "").strip()
    if not exp_acct or exp_acct.upper() == DEMO_ENV_ACCOUNT_SENTINEL:
        raise ExecutorError("expected_account_id must be a concrete account_id, not empty or sentinel")
    p = Path(receipt_path)
    if _has_symlink_ancestor(p) or not p.is_file():
        raise ExecutorError(f"missing or symlinked credential isolation receipt (or symlink ancestor): {p}")
    try:
        obj = strict_json_loads_wire(p.read_bytes())
    except Exception:
        raise ExecutorError(f"malformed JSON in credential isolation receipt: {p.name}") from None
    if not isinstance(obj, dict) or obj.get("schema") != CREDENTIAL_RECEIPT_SCHEMA:
        raise ExecutorError(f"invalid credential isolation receipt schema at {p}")
    # Guard against accidentally storing secrets inside the receipt
    for forbidden_k in ("pat", "token", "deriv_pat", "secret", "password"):
        if forbidden_k in {str(k).lower() for k in obj.keys()}:
            raise ExecutorError(f"forbidden secret key {forbidden_k!r} inside non-secret receipt")
    if type(obj.get("account_mode")) is not str or obj["account_mode"].lower() != expected_account_mode.lower():
        raise ExecutorError(f"receipt account_mode does not match expected mode {expected_account_mode!r}")
    attested_by = obj.get("attested_by")
    if type(attested_by) is not str or not attested_by.strip() or _parse_iso_utc(obj.get("attested_utc")) is None:
        raise ExecutorError("credential isolation receipt missing string attested_by or valid attested_utc")

    if "credential_isolation_mode" in obj:
        mode_raw = obj["credential_isolation_mode"]
        if type(mode_raw) is not str:
            raise ExecutorError("credential_isolation_mode must be a string when present")
        iso_mode = mode_raw
    else:
        iso_mode = CREDENTIAL_ISOLATION_MODE_REVOKED

    rcpt_acct_raw = obj.get("account_id")
    if type(rcpt_acct_raw) is not str or not rcpt_acct_raw.strip():
        raise ExecutorError("credential isolation receipt missing string account_id")
    rcpt_acct = rcpt_acct_raw

    if iso_mode == CREDENTIAL_ISOLATION_MODE_REVOKED:
        if expected_account_mode.lower() == "demo" and not is_valid_demo_account_id(exp_acct):
            raise ExecutorError("demo credential isolation receipt requires a valid concrete Deriv Demo account_id")
        if rcpt_acct != exp_acct:
            raise ExecutorError("receipt account_id does not match expected account_id")
        if obj.get("legacy_credentials_revoked") is not True:
            raise ExecutorError("credential isolation receipt does not attest legacy_credentials_revoked=true")
        return obj

    if iso_mode == CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED:
        if expected_account_mode.lower() != "demo" or not is_valid_demo_account_id(exp_acct):
            raise ExecutorError("single_host_units_masked credential mode is permitted ONLY for Demo accounts")
        if rcpt_acct not in (exp_acct, DEMO_ENV_ACCOUNT_SENTINEL):
            raise ExecutorError(f"receipt account_id does not match expected Demo account or {DEMO_ENV_ACCOUNT_SENTINEL!r}")
        if obj.get("legacy_credentials_revoked") is not False:
            raise ExecutorError("single_host_units_masked receipt must explicitly set legacy_credentials_revoked=false")
        masked_decl = obj.get("legacy_units_masked")
        if (
            not isinstance(masked_decl, list)
            or not all(type(x) is str for x in masked_decl)
            or len(masked_decl) != len(LEGACY_MASKED_UNIT_NAMES)
            or set(masked_decl) != set(LEGACY_MASKED_UNIT_NAMES)
        ):
            raise ExecutorError(
                f"single_host_units_masked receipt must declare exact legacy_units_masked={list(LEGACY_MASKED_UNIT_NAMES)}"
            )
        real_home = canonical_pw_home()
        home_base = Path(pw_home) if pw_home is not None else real_home
        is_real_host = (pw_home is None) or (os.path.abspath(str(home_base)) == os.path.abspath(str(real_home)))
        if is_real_host:
            xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
            if xdg_cfg and xdg_cfg != str(home_base / ".config"):
                raise ExecutorError("single_host_units_masked refuses redirected XDG_CONFIG_HOME")
        systemd_dir = home_base / ".config" / "systemd" / "user"
        for ancestor in (home_base / ".config", home_base / ".config" / "systemd", systemd_dir):
            if ancestor.is_symlink() or not ancestor.is_dir():
                raise ExecutorError(f"single_host_units_masked requires real non-symlink directory {ancestor}")
        for unit_name in LEGACY_MASKED_UNIT_NAMES:
            u_path = systemd_dir / unit_name
            if not u_path.is_symlink() or os.readlink(u_path) != "/dev/null":
                raise ExecutorError(f"single_host_units_masked requires masked /dev/null symlink at {u_path}")
        if is_real_host or systemd_state_probe is not None:
            probe_fn = systemd_state_probe if systemd_state_probe is not None else query_systemd_user_unit_states
            states = probe_fn(LEGACY_MASKED_UNIT_NAMES)
            for unit_name in LEGACY_MASKED_UNIT_NAMES:
                st = states.get(unit_name) or {}
                if (
                    st.get("LoadState") != "masked"
                    or st.get("UnitFileState") != "masked"
                    or st.get("ActiveState") != "inactive"
                ):
                    raise ExecutorError(
                        f"single_host_units_masked requires systemd --user LoadState=masked, UnitFileState=masked, "
                        f"ActiveState=inactive for {unit_name}; got LoadState={st.get('LoadState')!r}, "
                        f"UnitFileState={st.get('UnitFileState')!r}, ActiveState={st.get('ActiveState')!r}"
                    )
        return obj

    raise ExecutorError("unsupported credential_isolation_mode")


# ---------------------------------------------------------------------------
# Non-Bypassable Shared Phase 1 Runtime Config Validation (spec §3.6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidatedSotaRuntimeConfig:
    account_mode: str
    account_id: str
    book_ids: tuple[str, ...]
    stake_cents: int
    stake_usd: float
    max_stake_usd: float
    max_daily_loss_usd: float
    max_drawdown_usd: float
    max_open_contracts: int
    max_usd_factor_open: int
    max_jpy_factor_open: int
    absolute_breakeven_ceiling: float
    ev_margin: float
    max_buy_dispatch_delay_s: float
    queue_db: Path
    log_dir: Path
    credential_isolation_receipt: Path
    repo_root: Path
    pw_home: Path
    lock_paths: dict[str, Path]
    rolling_vintage_dir: Path | None = None
    enforce_4book_cutover: bool = False
    enforce_5book_cutover: bool = False
    enforce_6book_cutover: bool = False
    cutover: str | None = None


def resolve_and_validate_sota_runtime_config(
    *,
    account_mode: str,
    account_id: str,
    book_ids_raw: str | None,
    stake_raw: Any,
    max_stake_usd: float,
    max_daily_loss_usd: float,
    max_drawdown_usd: float,
    max_open_contracts: int,
    max_usd_factor_open: int,
    max_jpy_factor_open: int,
    absolute_breakeven_ceiling: float,
    ev_margin: float,
    max_buy_dispatch_delay_s: float,
    queue_db_raw: str | None,
    log_dir_raw: str,
    credential_isolation_receipt_raw: str | None,
    enforce_3book_cutover: bool = False,
    enforce_4book_cutover: bool = False,
    enforce_5book_cutover: bool = False,
    enforce_6book_cutover: bool = False,
    cutover: str | None = None,
    rolling_vintage_dir_raw: str | None = None,
    require_explicit_book_ids: bool = True,
    fixture_home: Path | None = None,
    fixture_repo_root: Path | None = None,
    allow_fixture: bool = False,
) -> ValidatedSotaRuntimeConfig:
    """Single non-bypassable Phase 1 Demo runtime configuration validator (spec §3.6 + Decisions 15-17)."""
    fh, fr = validate_fixture_roots(fixture_home, fixture_repo_root, allow_fixture=allow_fixture)
    pw_home = fh if fh is not None else canonical_pw_home()
    repo_root = fr if fr is not None else LEXICAL_REPO_ROOT

    cutover_norm = str(cutover).strip().lower() if cutover else None
    if cutover_norm is not None and cutover_norm not in SUPPORTED_CUTOVER_PROFILES:
        raise ExecutorError(f"unsupported --cutover profile: {cutover!r}")

    cutover_flags_on = sum(
        (
            bool(enforce_3book_cutover),
            bool(enforce_4book_cutover),
            bool(enforce_5book_cutover),
            bool(enforce_6book_cutover),
            bool(cutover_norm),
        )
    )
    if cutover_flags_on > 1:
        raise ExecutorError(
            "--enforce-3book-cutover, --enforce-4book-cutover, --enforce-5book-cutover, "
            "--enforce-6book-cutover, and --cutover are mutually exclusive"
        )

    mode = str(account_mode).strip().lower()
    if mode != "demo":
        raise ExecutorError(f"Phase 1 runtime policy permits account_mode='demo' only, got {account_mode!r}")
    transport = os.environ.get("DERIV_WS_TRANSPORT", "options_otp").strip().lower()
    if transport not in {"options_otp", "v3_authorize"}:
        raise ExecutorError(f"unsupported DERIV_WS_TRANSPORT: {transport!r}")
    acct = str(account_id or "").strip()
    if not is_valid_demo_account_id(acct, allow_v3_only=(transport == "v3_authorize")):
        raise ExecutorError("Phase 1 Demo mode requires a concrete Deriv Demo account_id compatible with DERIV_WS_TRANSPORT")

    parsed_books = parse_book_ids_spec(book_ids_raw)
    if require_explicit_book_ids and not parsed_books:
        raise ExecutorError("explicit non-empty --book-ids is required")
    assert parsed_books is not None
    # Rolling 4th-book, AUDNZD 5th/6th-book, and Option 1/2/3/3A/4 admission are strictly gated on cutover flags!
    if cutover_norm == "option4":
        if tuple(parsed_books) != OPTION4_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--cutover option4 requires exact ordered {len(OPTION4_ORDERED_BOOK_IDS)} books {OPTION4_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (17, 8, 10):
            raise ExecutorError(
                f"--cutover option4 requires 17/8/10 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 17
        usd_cap_upper = 8
        jpy_cap_upper = 10
    elif cutover_norm == "option3a":
        if tuple(parsed_books) != OPTION3A_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--cutover option3a requires exact ordered {len(OPTION3A_ORDERED_BOOK_IDS)} books {OPTION3A_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (14, 7, 8):
            raise ExecutorError(
                f"--cutover option3a requires 14/7/8 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 14
        usd_cap_upper = 7
        jpy_cap_upper = 8
    elif cutover_norm == "option3":
        if tuple(parsed_books) != OPTION3_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--cutover option3 requires exact ordered {len(OPTION3_ORDERED_BOOK_IDS)} books {OPTION3_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (23, 12, 14):
            raise ExecutorError(
                f"--cutover option3 requires 23/12/14 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 23
        usd_cap_upper = 12
        jpy_cap_upper = 14
    elif cutover_norm == "option2":
        if tuple(parsed_books) != OPTION2_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--cutover option2 requires exact ordered {len(OPTION2_ORDERED_BOOK_IDS)} books {OPTION2_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (20, 12, 13):
            raise ExecutorError(
                f"--cutover option2 requires 20/12/13 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 20
        usd_cap_upper = 12
        jpy_cap_upper = 13
    elif cutover_norm == "option1":
        if tuple(parsed_books) != OPTION1_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--cutover option1 requires exact ordered {len(OPTION1_ORDERED_BOOK_IDS)} books {OPTION1_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (18, 10, 11):
            raise ExecutorError(
                f"--cutover option1 requires 18/10/11 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 18
        usd_cap_upper = 10
        jpy_cap_upper = 11
    elif enforce_6book_cutover:
        if tuple(parsed_books) != PHASE1_6BOOK_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--enforce-6book-cutover requires exact ordered 6 books {PHASE1_6BOOK_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (6, 4, 4):
            raise ExecutorError(
                f"--enforce-6book-cutover requires 6/4/4 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 6
        usd_cap_upper = 4
        jpy_cap_upper = 4
    elif enforce_5book_cutover:
        if tuple(parsed_books) != PHASE1_5BOOK_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--enforce-5book-cutover requires exact ordered 5 books {PHASE1_5BOOK_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (5, 4, 4):
            raise ExecutorError(
                f"--enforce-5book-cutover requires 5/4/4 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 5
        usd_cap_upper = 4
        jpy_cap_upper = 4
    elif enforce_4book_cutover:
        if tuple(parsed_books) != PHASE1_4BOOK_ORDERED_BOOK_IDS:
            raise ExecutorError(
                f"--enforce-4book-cutover requires exact ordered 4 books {PHASE1_4BOOK_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
            )
        if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (4, 4, 4):
            raise ExecutorError(
                f"--enforce-4book-cutover requires 4/4/4 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
            )
        open_cap_upper = 4
        usd_cap_upper = 4
        jpy_cap_upper = 4
    else:
        allowed_set = set(PHASE1_ORDERED_BOOK_IDS)
        for b in parsed_books:
            if b not in allowed_set:
                raise ExecutorError(f"unauthorized Phase 1 book_id: {b!r}")
        idx_pos = [PHASE1_ORDERED_BOOK_IDS.index(b) for b in parsed_books]
        if idx_pos != sorted(idx_pos):
            raise ExecutorError(f"--book-ids violates Phase 1 priority order {PHASE1_ORDERED_BOOK_IDS}: {parsed_books}")
        if enforce_3book_cutover:
            if tuple(parsed_books) != PHASE1_ORDERED_BOOK_IDS:
                raise ExecutorError(
                    f"--enforce-3book-cutover requires exact ordered 3 books {PHASE1_ORDERED_BOOK_IDS}, got {tuple(parsed_books)}"
                )
            if (max_open_contracts, max_usd_factor_open, max_jpy_factor_open) != (3, 3, 3):
                raise ExecutorError(
                    f"--enforce-3book-cutover requires 3/3/3 caps, got {(max_open_contracts, max_usd_factor_open, max_jpy_factor_open)}"
                )
        open_cap_upper = 3
        usd_cap_upper = 3
        jpy_cap_upper = 3

    stake_cents = parse_exact_whole_cents(stake_raw, allow_zero=False, allow_negative=False)
    if stake_cents != 100:
        raise ExecutorError(f"Phase 1 flat stake must be exact 100 USD cents ($1.00), got {stake_cents} cents ({stake_raw!r})")

    if not (1.0 <= float(max_stake_usd) <= 5.0):
        raise ExecutorError(f"max_stake_usd={max_stake_usd} outside [1, 5]")
    if not (1.0 <= float(max_daily_loss_usd) <= 25.0):
        raise ExecutorError(f"max_daily_loss_usd={max_daily_loss_usd} outside [1, 25]")
    if not (1.0 <= float(max_drawdown_usd) <= 50.0):
        raise ExecutorError(f"max_drawdown_usd={max_drawdown_usd} outside [1, 50]")
    for cap_name, cap_val, cap_hi in (
        ("max_open_contracts", max_open_contracts, open_cap_upper),
        ("max_usd_factor_open", max_usd_factor_open, usd_cap_upper),
        ("max_jpy_factor_open", max_jpy_factor_open, jpy_cap_upper),
    ):
        if isinstance(cap_val, bool) or not (1 <= int(cap_val) <= cap_hi):
            raise ExecutorError(f"{cap_name}={cap_val} outside [1, {cap_hi}]")
    if not (0.0 < float(absolute_breakeven_ceiling) <= 0.60):
        raise ExecutorError(f"absolute_breakeven_ceiling={absolute_breakeven_ceiling} > 0.60")
    if not (0.005 <= float(ev_margin) < 1.0):
        raise ExecutorError(f"ev_margin={ev_margin} < 0.005")
    if not (0.0 < float(max_buy_dispatch_delay_s) <= 4.0):
        raise ExecutorError(f"max_buy_dispatch_delay_s={max_buy_dispatch_delay_s} outside (0, 4.0]")

    canon_q = canonical_sota_queue_path("demo", repo_root=repo_root)
    if queue_db_raw:
        q_in = Path(queue_db_raw)
        q_abs = q_in if q_in.is_absolute() else (repo_root / q_in)
        if os.path.abspath(str(q_abs)) != os.path.abspath(str(canon_q)):
            raise ExecutorError(f"non-canonical --queue-db refused: {q_abs} != {canon_q}")
    q_path = canon_q

    canon_vdir = canonical_rolling_vintage_root(repo_root=repo_root)
    if rolling_vintage_dir_raw:
        v_in = Path(rolling_vintage_dir_raw)
        if ".." in v_in.parts:
            raise ExecutorError(f"unsafe --rolling-vintage-dir refused: {rolling_vintage_dir_raw!r}")
        v_abs = v_in if v_in.is_absolute() else (repo_root / v_in)
        if os.path.abspath(str(v_abs)) != os.path.abspath(str(canon_vdir)):
            raise ExecutorError(f"non-canonical --rolling-vintage-dir refused: {v_abs} != {canon_vdir}")
    v_path = canon_vdir

    if not credential_isolation_receipt_raw:
        raise ExecutorError("missing --credential-isolation-receipt")
    rcpt_path = Path(credential_isolation_receipt_raw)
    validate_credential_isolation_receipt(rcpt_path, expected_account_id=acct, expected_account_mode="demo", pw_home=pw_home)

    log_dir = Path(log_dir_raw) if Path(log_dir_raw).is_absolute() else (repo_root / log_dir_raw)
    lock_paths = canonical_sota_lock_paths(q_path, pw_home=pw_home)

    return ValidatedSotaRuntimeConfig(
        account_mode="demo",
        account_id=acct,
        book_ids=tuple(parsed_books),
        stake_cents=100,
        stake_usd=1.0,
        max_stake_usd=float(max_stake_usd),
        max_daily_loss_usd=float(max_daily_loss_usd),
        max_drawdown_usd=float(max_drawdown_usd),
        max_open_contracts=int(max_open_contracts),
        max_usd_factor_open=int(max_usd_factor_open),
        max_jpy_factor_open=int(max_jpy_factor_open),
        absolute_breakeven_ceiling=float(absolute_breakeven_ceiling),
        ev_margin=float(ev_margin),
        max_buy_dispatch_delay_s=float(max_buy_dispatch_delay_s),
        queue_db=q_path,
        log_dir=log_dir,
        credential_isolation_receipt=rcpt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        lock_paths=lock_paths,
        rolling_vintage_dir=v_path,
        enforce_4book_cutover=bool(enforce_4book_cutover),
        enforce_5book_cutover=bool(enforce_5book_cutover),
        enforce_6book_cutover=bool(enforce_6book_cutover),
        cutover=cutover_norm,
    )


# ---------------------------------------------------------------------------
# 5-Class Generation-Bound Async Client (spec §3.3)
# ---------------------------------------------------------------------------

_CLASS_ALLOWED_PRIMARY_KEYS: dict[str, frozenset[str]] = {
    "public_read": frozenset({"ticks", "ticks_history", "forget", "ping"}),
    "identity": frozenset({"authorize", "balance", "time"}),
    "account_read": frozenset({"portfolio", "statement", "profit_table", "proposal_open_contract", "balance"}),
    "proposal": frozenset({"proposal"}),
    "trade_mutation": frozenset({"buy", "sell"}),
}
_ALL_MUTATION_KEYS = frozenset({"buy", "sell"})
OUTBOUND_LOG_MAXLEN = 256
_PING_REQ_ID_BASE = 1_000_000_000
_MAX_ACTIVE_OPT_SEND_TASKS = 4
_TRANSIENT_IDENTITY_ERR_PREFIXES = (
    "stale transport generation ",
    "not connected within request timeout",
    "timeout waiting for ",
    "timeout before send",
    "websocket closed before send",
    "connection lost:",
    "connection lost during send:",
    "connection lost during request:",
    "transport send failed:",
    "ws_send_timeout_uncertain:",
)


class _TransientAuthReconnectError(ExecutorError):
    """Transient transport disconnect/rotation during auth identity establishment; safe to retry on replacement generation."""


_TRANSIENT_OS_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("ENETUNREACH", "EHOSTUNREACH", "ENETDOWN", "EHOSTDOWN", "ECONNRESET", "ECONNREFUSED", "ECONNABORTED", "ETIMEDOUT", "EPIPE")
    if hasattr(errno, name)
)
_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def _is_transient_transport_error(exc: BaseException) -> bool:
    """True strictly for confirmed transient network/WebSocket/timeout disconnects (never protocol, auth, or storage errors)."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, socket.gaierror)):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _TRANSIENT_OS_ERRNOS:
        return True
    if isinstance(exc, websockets.exceptions.ConnectionClosed):
        return True
    if isinstance(exc, websockets.exceptions.InvalidHandshake):
        resp_obj = getattr(exc, "response", None)
        status_code = getattr(resp_obj, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "status_code", None)
        return isinstance(status_code, int) and status_code in _TRANSIENT_HTTP_STATUSES
    if is_retryable_history_error(exc)[0]:
        return True
    if isinstance(exc, DerivAPIError):
        if exc.code is not None:
            return False
        if isinstance(
            exc.__cause__,
            (websockets.exceptions.ConnectionClosed, ConnectionError, TimeoutError, asyncio.TimeoutError, socket.gaierror),
        ):
            return True
        if isinstance(exc.__cause__, OSError) and getattr(exc.__cause__, "errno", None) in _TRANSIENT_OS_ERRNOS:
            return True
        txt = str(exc)
        return txt.startswith(_TRANSIENT_IDENTITY_ERR_PREFIXES) or txt.startswith(
            ("connection lost during subscribe:", "connection lost during history warmup")
        )
    return False


class SotaDerivAsyncClient(DerivAsyncClient):
    """5-class capability & generation-bound WebSocket client forbidding untyped generic request()."""

    def __init__(
        self,
        url: str = PUBLIC_WS_URL,
        *,
        allow_buy: bool = False,
        expected_account_id: str | None = None,
        handoff_lock_path: Path | None = None,
        pre_send_guard_fn: Callable[[str, dict[str, Any]], None] | None = None,
        ws_opener: Callable[[str], Any] | None = None,
        app_ping_interval_s: float | None = None,
        **kwargs: Any,
    ):
        if app_ping_interval_s is not None:
            if isinstance(app_ping_interval_s, bool) or not math.isfinite(float(app_ping_interval_s)) or float(app_ping_interval_s) <= 0.0:
                raise ValueError(f"app_ping_interval_s must be finite > 0, got {app_ping_interval_s!r}")
        super().__init__(url=url, **kwargs)
        self.allow_buy = bool(allow_buy)
        self.expected_account_id = expected_account_id
        self.handoff_lock_path = handoff_lock_path
        self.pre_send_guard_fn = pre_send_guard_fn
        self._ws_opener = ws_opener
        self.app_ping_interval_s: float | None = float(app_ping_interval_s) if app_ping_interval_s is not None else None
        self._app_ping_task: asyncio.Task[Any] | None = None
        self._opened_mono: float = time.monotonic()
        self._last_outbound_json_at: float = self._opened_mono
        self._retired_sub_ids: deque[str] = deque(maxlen=64)
        self._in_flight_sub_req_ids: set[tuple[int, int]] = set()
        self._abandoned_sub_req_ids: deque[tuple[int, int]] = deque(maxlen=64)
        self._forget_tasks: set[asyncio.Task[Any]] = set()
        self._connect_lock = asyncio.Lock()
        self._identity_lock = asyncio.Lock()
        self._identity_epoch: int = 0
        self._in_flight_otp: tuple[int, str, str, int] | None = None
        self._foreground_send_waiters: int = 0
        self._active_opportunistic_send: tuple[asyncio.Task[Any], asyncio.Event] | None = None
        self._active_opt_send_tasks: list[asyncio.Task[Any]] = []
        self._retired_ws: Any = None
        self._ws_close_tasks: list[tuple[Any, asyncio.Task[None]]] = []
        self._retired_reap_tasks: list[asyncio.Task[None]] = []
        self._close_task: asyncio.Task[None] | None = None
        self._ping_req_id: int = _PING_REQ_ID_BASE
        self._generation: int = 0
        self._verified_generation: int | None = None
        self._verified_account_id: str | None = None
        self._identity_bootstrap_complete_gen: int | None = None
        self._bootstrap_balance_used_gen: int | None = None
        self._background_error_code: str | None = None
        self._sticky_non_closed_error: str | None = None
        self._send_lock = asyncio.Lock()
        self.outbound_log: deque[tuple[str, dict[str, Any]]] = deque(maxlen=OUTBOUND_LOG_MAXLEN)
        self.stats["app_pings_sent"] = 0
        self.stats["app_ping_errors"] = 0
        self.stats["app_ping_skipped_busy"] = 0
        self._frame_recv_ts: dict[int, tuple[float, float]] = {}
        self._forget_scheduled_sub_ids: deque[str] = deque(maxlen=256)
        self._sub_id_revisions: dict[str, int] = {}
        self._pre_sub_overflow: dict[str, int] = {}
        self._retired_pending_frames: dict[str, list[dict[str, Any]]] = {}
        self._retired_pending_overflow: dict[str, int] = {}
        self._in_flight_sub_objs: dict[tuple[int, int], Subscription] = {}
        self._sub_lifecycle_lock = asyncio.Lock()
        self._pending_sub_registrations: int = 0
        self._resubscribing: bool = False
        self._dead_ev = asyncio.Event()
        self._state_ev = asyncio.Event()
        self._transient_exhausted_otp_gen: int | None = None

    def _notify_state_change(self) -> None:
        ev = self._state_ev
        self._state_ev = asyncio.Event()
        ev.set()

    def _latch_background_failure(
        self, worker: str, error_class: str, error: str, *, mark_dead: bool = False
    ) -> None:
        super()._latch_background_failure(worker, error_class, error, mark_dead=mark_dead)
        if mark_dead or self._dead is not None:
            self._dead_ev.set()
            self._notify_state_change()

    @property
    def is_terminal(self) -> bool:
        return self._dead is not None or self._closing

    def transient_exhausted_otp_generation(self) -> int | None:
        if self._transient_exhausted_otp_gen is not None and self._transient_exhausted_otp_gen == self._generation:
            return self._transient_exhausted_otp_gen
        return None

    def _mark_otp_gen_transiently_exhausted(self, gen: int) -> None:
        if self._bootstrap_balance_used_gen != gen or self._dead is not None or self._closing:
            return
        self._transient_exhausted_otp_gen = gen
        if self._generation == gen and self._ws is not None and self._ws is not self._retired_ws:
            self._close_ws_once(self._ws, code=1012, reason="otp_bootstrap_transient_exhausted")

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def opened_mono(self) -> float:
        return self._opened_mono

    def _has_verified_account_on_gen(self) -> bool:
        return (
            self._ws is not None
            and self._verified_generation is not None
            and self._verified_generation == self._generation
            and bool(self._verified_account_id)
        )

    @property
    def verified_account_id(self) -> str | None:
        return self._verified_account_id if self.is_identity_verified() else None

    def is_identity_verified(self) -> bool:
        return (
            self.is_connected()
            and self._has_verified_account_on_gen()
            and self._identity_bootstrap_complete_gen == self._generation
        )

    async def wait_connected(self, *, timeout: float = 10.0, min_generation: int | None = None) -> int:
        """Wait for an active WebSocket generation (>= min_generation if set), failing fast if closed or dead."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if self._dead is not None:
                raise DerivAPIError(f"client dead: {self._dead}")
            if self._closing:
                raise DerivAPIError("client closed")
            if self._connected.is_set() and (min_generation is None or self._generation >= min_generation):
                return self._generation
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise DerivAPIError("not connected within request timeout")
            wait_coro = (
                self._state_ev.wait()
                if (min_generation is not None and self._connected.is_set())
                else self._connected.wait()
            )
            conn_t = asyncio.create_task(wait_coro)
            dead_t = asyncio.create_task(self._dead_ev.wait())
            try:
                done, pending = await asyncio.wait({conn_t, dead_t}, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
                for p_t in pending:
                    p_t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            except BaseException:
                for t_c in (conn_t, dead_t):
                    if not t_c.done():
                        t_c.cancel()
                await asyncio.gather(conn_t, dead_t, return_exceptions=True)
                raise
            if not done:
                if self._dead is not None:
                    raise DerivAPIError(f"client dead: {self._dead}")
                if self._closing:
                    raise DerivAPIError("client closed")
                if self._connected.is_set() and (min_generation is None or self._generation >= min_generation):
                    return self._generation
                raise DerivAPIError("not connected within request timeout")

    def _is_transient_identity_transport_error(self, exc: Exception, *, expected_gen: int) -> bool:
        if self._dead is not None or self._closing:
            return False
        if isinstance(exc, _TransientAuthReconnectError):
            return True
        if isinstance(exc, DerivAPIError) and getattr(exc, "code", None) is not None:
            return False
        msg = str(exc)
        if isinstance(exc, ExecutorError):
            return msg.startswith("stale transport generation ")
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError, websockets.exceptions.ConnectionClosed)):
            return True
        if self._generation != expected_gen:
            return True
        return any(msg.startswith(p) for p in _TRANSIENT_IDENTITY_ERR_PREFIXES)

    def _invalidate_identity(self, *, clear_bootstrap_balance: bool = True) -> None:
        self._verified_generation = None
        self._verified_account_id = None
        self._identity_bootstrap_complete_gen = None
        if clear_bootstrap_balance:
            self._bootstrap_balance_used_gen = None
            self._transient_exhausted_otp_gen = None

    async def _open(self, *, refresh_url: bool = False) -> Any:
        self._invalidate_identity()
        self._generation += 1
        self._notify_state_change()
        if refresh_url:
            await self._refresh_url()
        if self._ws_opener is not None:
            ws = self._ws_opener(self.url)
            if asyncio.iscoroutine(ws):
                ws = await ws
            self._retired_ws = None
            self._retired_sub_ids.clear()
            self._forget_scheduled_sub_ids.clear()
            self._sub_id_revisions.clear()
            self._pre_sub_overflow.clear()
            self._retired_pending_frames.clear()
            self._retired_pending_overflow.clear()
            self._in_flight_sub_req_ids.clear()
            self._in_flight_sub_objs.clear()
            self._abandoned_sub_req_ids.clear()
            self._frame_recv_ts.clear()
            now_op = time.monotonic()
            self._opened_mono = now_op
            self._last_outbound_json_at = now_op
            return ws
        conn = websockets.connect(
            self.url,
            compression=None,
            open_timeout=self.open_timeout,
            ping_interval=self.ping_interval,
            ping_timeout=self.ping_interval * 2,
            max_size=2**24,
        )
        # Never follow HTTP 3xx redirects after URL validation (prevents /demo -> /live redirect bypass!)
        conn.process_redirect = lambda exc: exc  # type: ignore[method-assign]
        ws = await conn
        self._retired_ws = None
        self._retired_sub_ids.clear()
        self._forget_scheduled_sub_ids.clear()
        self._sub_id_revisions.clear()
        self._pre_sub_overflow.clear()
        self._retired_pending_frames.clear()
        self._retired_pending_overflow.clear()
        self._in_flight_sub_req_ids.clear()
        self._in_flight_sub_objs.clear()
        self._abandoned_sub_req_ids.clear()
        self._frame_recv_ts.clear()
        now_op2 = time.monotonic()
        self._opened_mono = now_op2
        self._last_outbound_json_at = now_op2
        return ws

    async def connect(self) -> None:
        async with self._connect_lock:
            if self._closing:
                raise DerivAPIError("client closed")
            try:
                await super().connect()
            except Exception:
                if self._closing:
                    raise DerivAPIError("client closed") from None
                raise
            if self._closing:
                await self.close()
                raise DerivAPIError("client closed")
            if self.app_ping_interval_s is not None and self._app_ping_task is None:
                self._last_outbound_json_at = time.monotonic()
                self._app_ping_task = asyncio.create_task(self._app_ping_loop(), name="sota-app-ping")
                self._watch_background_task("app_ping", self._app_ping_task)

    async def _app_ping_loop(self) -> None:
        assert self.app_ping_interval_s is not None
        interval = float(self.app_ping_interval_s)
        poll_s = min(1.0, max(0.01, interval / 4.0))
        ping_timeout = min(10.0, max(0.2, interval / 2.0))
        ping_write_timeout = min(0.25, ping_timeout)
        next_retry_at = 0.0
        while not self._closing:
            await asyncio.sleep(poll_s)
            if self._closing or self._dead is not None:
                continue
            if not self.is_connected():
                continue
            if self.expected_account_id is not None and not self.is_identity_verified():
                continue
            now = time.monotonic()
            if now < next_retry_at or (now - self._last_outbound_json_at) < interval:
                continue
            gen_before = self._generation
            try:
                resp = await self.request_public_read(
                    {"ping": 1},
                    timeout=ping_timeout,
                    expected_generation=gen_before,
                    opportunistic=True,
                    send_timeout_fn=lambda: ping_write_timeout,
                )
                if resp.get("ping") != "pong":
                    raise DerivAPIError(f"unexpected ping response: {resp!r}")
                self.stats["app_pings_sent"] = int(self.stats.get("app_pings_sent", 0)) + 1
                next_retry_at = 0.0
            except asyncio.CancelledError:
                raise
            except DerivAPIError as exc:
                if self._closing:
                    return
                if str(exc) in ("opportunistic_send_skipped_busy", "opportunistic_send_preempted_by_foreground"):
                    self.stats["app_ping_skipped_busy"] = int(self.stats.get("app_ping_skipped_busy", 0)) + 1
                    next_retry_at = time.monotonic() + min(1.0, interval)
                    continue
                self.stats["app_ping_errors"] = int(self.stats.get("app_ping_errors", 0)) + 1
                self._emit("app_ping_failed", error=str(exc)[:160], generation=gen_before)
                next_retry_at = time.monotonic() + min(5.0, interval)
            except Exception as exc:
                if self._closing:
                    return
                self.stats["app_ping_errors"] = int(self.stats.get("app_ping_errors", 0)) + 1
                self._emit("app_ping_failed", error=str(exc)[:160], generation=gen_before)
                next_retry_at = time.monotonic() + min(5.0, interval)

    def _opportunistic_budget_exhausted(self) -> bool:
        self._active_opt_send_tasks = [t for t in self._active_opt_send_tasks if not t.done()]
        self._retired_reap_tasks = [t for t in self._retired_reap_tasks if not t.done()]
        active_closes = sum(1 for _, t in self._ws_close_tasks if not t.done())
        return (
            len(self._active_opt_send_tasks) >= _MAX_ACTIVE_OPT_SEND_TASKS
            or len(self._retired_reap_tasks) >= _MAX_ACTIVE_OPT_SEND_TASKS
            or active_closes >= _MAX_ACTIVE_OPT_SEND_TASKS
        )

    def _close_ws_once(
        self,
        ws_ref: Any,
        *,
        code: int | None = None,
        reason: str | None = None,
    ) -> asyncio.Task[None]:
        """Return a single deduplicated close task for ws_ref so ws_ref.close() is invoked at most once."""
        for existing_ws, existing_task in self._ws_close_tasks:
            if existing_ws is ws_ref:
                return existing_task

        w_ct = getattr(ws_ref, "close_timeout", None)
        if isinstance(w_ct, (int, float)) and not isinstance(w_ct, bool) and math.isfinite(w_ct) and w_ct > 0:
            close_deadline = min(float(w_ct), 2.0)
        else:
            close_deadline = 2.0

        async def _do_close(w: Any) -> None:
            try:
                if code is not None or reason is not None:
                    coro = w.close(code=code, reason=reason)
                else:
                    coro = w.close()
                await asyncio.wait_for(coro, timeout=close_deadline)
            except asyncio.TimeoutError:
                tr = getattr(w, "transport", None)
                abort_fn = getattr(tr, "abort", None)
                if callable(abort_fn):
                    try:
                        abort_fn()
                    except Exception:
                        pass
            except Exception:
                pass

        task = asyncio.create_task(_do_close(ws_ref), name="sota-ws-close")
        self._ws_close_tasks.append((ws_ref, task))
        if len(self._ws_close_tasks) > 16:
            active = [(w, t) for (w, t) in self._ws_close_tasks if not t.done()]
            done = [(w, t) for (w, t) in self._ws_close_tasks if t.done()][-8:]
            self._ws_close_tasks = active + done
        return task

    async def _silence_watchdog(self) -> None:
        interval = min(2.0, (self.silence_timeout_s or 2.0) / 2)
        while not self._closing:
            await asyncio.sleep(interval)
            if not self._subs or not self._connected.is_set():
                self._last_frame_at = time.monotonic()
                continue
            silent = time.monotonic() - self._last_frame_at
            if silent > self.silence_timeout_s:
                self.stats["watchdog_trips"] = self.stats.get("watchdog_trips", 0) + 1
                self._emit("silence_watchdog_tripped", silent_s=round(silent, 1))
                self._last_frame_at = time.monotonic()  # no re-trip while reconnecting
                ws_w = self._ws
                if ws_w is not None:
                    try:
                        await asyncio.shield(
                            self._close_ws_once(ws_w, code=1011, reason="silence watchdog")
                        )
                    except Exception:
                        pass

    def _has_open_close_resources(self) -> bool:
        return (
            self._ws is not None
            or self._retired_ws is not None
            or self._app_ping_task is not None
            or self._watchdog_task is not None
            or self._reader_task is not None
            or any(not f.done() for f in self._pending.values())
            or any(not t.done() for _, t in self._ws_close_tasks)
            or any(not t.done() for t in self._active_opt_send_tasks)
            or any(not t.done() for t in self._retired_reap_tasks)
            or any(not t.done() for t in self._forget_tasks)
        )

    @staticmethod
    def _as_strict_wire_sub_id(raw_id: Any) -> str | None:
        """Return exact non-empty plain JSON string subscription ID without stripping/normalizing, rejecting _WireDecimal, padded IDs, ints, bools, and containers."""
        if type(raw_id) is str and raw_id and raw_id == raw_id.strip():
            return raw_id
        return None

    @staticmethod
    def _extract_sub_id(frame: Any) -> str | None:
        if not isinstance(frame, dict):
            return None
        sub_obj = frame.get("subscription")
        raw_id = sub_obj.get("id") if isinstance(sub_obj, dict) else None
        if raw_id is None:
            mt_raw = frame.get("msg_type")
            body = frame.get(mt_raw) if type(mt_raw) is str else None
            if isinstance(body, dict):
                raw_id = body.get("id")
        return SotaDerivAsyncClient._as_strict_wire_sub_id(raw_id)

    def schedule_retired_forget(self, expected_gen: int, sub_id: str) -> None:
        """Retire a venue subscription ID locally, retry generation-bound forget, and recycle socket if un-forgettable."""
        sid_s = self._as_strict_wire_sub_id(sub_id)
        if sid_s is None:
            return
        if self._closing or self._generation != expected_gen:
            return
        if self._pending_sub_registrations == 0 and not self._resubscribing:
            for dropped_fr in self._pre_sub.pop(sid_s, []):
                self._frame_recv_ts.pop(id(dropped_fr), None)
            self._pre_sub_overflow.pop(sid_s, None)
            for ret_fr_d in self._retired_pending_frames.pop(sid_s, []):
                self._frame_recv_ts.pop(id(ret_fr_d), None)
            self._retired_pending_overflow.pop(sid_s, None)
        else:
            # Preserve active quarantine & mark collision if an abandoned ACK retired sid_s while another subscribe is pending!
            self._retired_pending_overflow[sid_s] = self._retired_pending_overflow.get(sid_s, 0) + 1
        if sid_s not in self._retired_sub_ids:
            self._retired_sub_ids.append(sid_s)
        if sid_s in self._forget_scheduled_sub_ids:
            return
        self._forget_scheduled_sub_ids.append(sid_s)
        reg_rev = self._sub_id_revisions.get(sid_s, 0)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _do_forget() -> None:
            def _still_owned_for_forget() -> bool:
                return (
                    not self._closing
                    and self._generation == expected_gen
                    and self._sub_id_revisions.get(sid_s, 0) == reg_rev
                    and sid_s not in self._subs
                )

            for delay_s in (0.0, 0.05, 0.15):
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                async with self._sub_lifecycle_lock:
                    if not _still_owned_for_forget():
                        return
                    try:
                        await self.request_public_read(
                            {"forget": sid_s},
                            timeout=2.0,
                            expected_generation=expected_gen,
                            opportunistic=False,
                        )
                        return
                    except asyncio.CancelledError:
                        raise
                    except DerivAPIError as exc_fg:
                        if type(exc_fg.code) is str and exc_fg.code in {"InvalidRequest", "AlreadyExpired", "NotFound", "SubscriptionNotFound"}:
                            return
                        err_txt_fg = str(exc_fg)
                        if (
                            exc_fg.code is None
                            and (err_txt_fg.startswith("timeout waiting for req_id=") or err_txt_fg.startswith("ws_send_timeout_uncertain"))
                            and _still_owned_for_forget()
                            and self._ws is not None
                        ):
                            ws_unc = self._ws
                            self._emit("retired_sub_forget_uncertain", sub_id=sid_s, generation=expected_gen)
                            try:
                                await asyncio.shield(self._close_ws_once(ws_unc, code=1011, reason="uncertain_retired_sub_forget"))
                            except Exception:
                                pass
                            return
                    except (ExecutorError, Exception):
                        if not _still_owned_for_forget():
                            return
            # All forget retries failed while socket remained on same generation & sub was NOT re-registered: recycle transport!
            async with self._sub_lifecycle_lock:
                if _still_owned_for_forget() and self._ws is not None:
                    ws_rec = self._ws
                    self._emit("retired_sub_forget_exhausted", sub_id=sid_s, generation=expected_gen)
                    try:
                        await asyncio.shield(self._close_ws_once(ws_rec, code=1011, reason="unforgettable_retired_sub"))
                    except Exception:
                        pass

        t_fg = asyncio.create_task(_do_forget())
        self._forget_tasks.add(t_fg)
        t_fg.add_done_callback(self._forget_tasks.discard)

    async def _close_once(self) -> None:
        self._closing = True
        self._dead_ev.set()
        self._notify_state_change()
        self._connected.clear()
        self._invalidate_identity()
        self._frame_recv_ts.clear()
        opt_active = self._active_opportunistic_send
        if opt_active is not None:
            opt_task, opt_ev = opt_active
            opt_ev.set()
            if not opt_task.done():
                opt_task.cancel()
        if self._app_ping_task is not None:
            ping_t = self._app_ping_task
            self._app_ping_task = None
            ping_t.cancel()
            try:
                await asyncio.shield(ping_t)
            except asyncio.CancelledError:
                cur_t = asyncio.current_task()
                if cur_t is not None and cur_t.cancelling() > 0:
                    raise
            except Exception:
                pass
        if self._watchdog_task is not None:
            wd_t = self._watchdog_task
            self._watchdog_task = None
            wd_t.cancel()
            try:
                await asyncio.shield(wd_t)
            except asyncio.CancelledError:
                cur_t = asyncio.current_task()
                if cur_t is not None and cur_t.cancelling() > 0:
                    raise
            except Exception:
                pass
        if self._reader_task is not None:
            rd_t = self._reader_task
            self._reader_task = None
            rd_t.cancel()
            try:
                await asyncio.shield(rd_t)
            except asyncio.CancelledError:
                cur_t = asyncio.current_task()
                if cur_t is not None and cur_t.cancelling() > 0:
                    raise
            except Exception:
                pass
        self._pre_sub.clear()
        self._pre_sub_overflow.clear()
        self._retired_pending_frames.clear()
        self._retired_pending_overflow.clear()
        self._sub_id_revisions.clear()
        self._in_flight_sub_objs.clear()
        self._frame_recv_ts.clear()
        ws_cur = self._ws
        self._ws = None
        ws_ret = self._retired_ws
        self._retired_ws = None
        close_tasks: list[asyncio.Task[None]] = []
        if ws_cur is not None:
            close_tasks.append(self._close_ws_once(ws_cur))
        if ws_ret is not None and ws_ret is not ws_cur:
            close_tasks.append(self._close_ws_once(ws_ret))
        for _, existing_t in list(self._ws_close_tasks):
            if existing_t not in close_tasks:
                close_tasks.append(existing_t)
        for ct in close_tasks:
            try:
                await asyncio.shield(ct)
            except Exception:
                pass
        for ot in list(self._active_opt_send_tasks):
            if not ot.done():
                if ot.cancelling() == 0:
                    ot.cancel()
                try:
                    await asyncio.shield(ot)
                except asyncio.CancelledError:
                    cur_ot = asyncio.current_task()
                    if cur_ot is not None and cur_ot.cancelling() > 0:
                        raise
                except Exception:
                    pass
        self._active_opt_send_tasks = [t for t in self._active_opt_send_tasks if not t.done()]
        for rt in list(self._retired_reap_tasks):
            if not rt.done():
                try:
                    await asyncio.shield(rt)
                except Exception:
                    pass
        self._retired_reap_tasks = [t for t in self._retired_reap_tasks if not t.done()]
        for ft in list(self._forget_tasks):
            if not ft.done():
                if ft.cancelling() == 0:
                    ft.cancel()
                try:
                    await asyncio.shield(ft)
                except asyncio.CancelledError:
                    cur_ft = asyncio.current_task()
                    if cur_ft is not None and cur_ft.cancelling() > 0:
                        raise
                except Exception:
                    pass
        self._forget_tasks = {t for t in self._forget_tasks if not t.done()}
        await super().close()

    async def close(self) -> None:
        self._closing = True
        self._dead_ev.set()
        self._notify_state_change()
        self._connected.clear()
        self._invalidate_identity()
        while True:
            if self._close_task is None or (
                self._close_task.done()
                and not self._close_task.cancelled()
                and self._has_open_close_resources()
            ):
                self._close_task = asyncio.create_task(self._close_once(), name="sota-close")
            await asyncio.shield(self._close_task)
            if not self._has_open_close_resources():
                return

    async def __aexit__(self, *exc: object) -> None:
        active_exc = exc[1] if len(exc) >= 2 else None
        cancelled_during_exit: asyncio.CancelledError | None = None
        while True:
            try:
                await self.close()
                break
            except asyncio.CancelledError as err:
                if self._close_task is not None and self._close_task.cancelled():
                    if active_exc is None or isinstance(active_exc, asyncio.CancelledError):
                        raise
                    return
                cancelled_during_exit = err
        if cancelled_during_exit is not None and (
            active_exc is None or isinstance(active_exc, asyncio.CancelledError)
        ):
            raise cancelled_during_exit

    async def request(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        raise ExecutorError("generic request() is forbidden on SotaDerivAsyncClient; use typed capability methods")

    def _validate_send_capability(
        self,
        send_class: str,
        payload: dict[str, Any],
        *,
        expected_generation: int | None = None,
    ) -> None:
        if send_class not in _CLASS_ALLOWED_PRIMARY_KEYS:
            raise ExecutorError(f"unknown send_class {send_class!r}")
        allowed_keys = _CLASS_ALLOWED_PRIMARY_KEYS[send_class]
        present = [k for k in payload.keys() if k in allowed_keys]
        if len(present) != 1:
            raise ExecutorError(f"payload keys {sorted(payload.keys())} invalid for send_class {send_class!r}")
        primary = present[0]
        # Reject mixed cross-class primary keys
        all_known = set().union(*_CLASS_ALLOWED_PRIMARY_KEYS.values())
        other_primary = [k for k in payload.keys() if k in all_known and k != primary]
        if other_primary:
            raise ExecutorError(f"mixed capability keys rejected: {primary} + {other_primary}")

        if expected_generation is not None and expected_generation != self._generation:
            raise ExecutorError(f"stale transport generation {expected_generation} != current {self._generation}")

        if send_class == "public_read":
            if primary == "ping" and self.expected_account_id is not None and not self.is_identity_verified():
                raise ExecutorError("authenticated ping requires completed identity establishment")
            return

        if send_class == "identity":
            if primary == "time" and not self._has_verified_account_on_gen():
                raise ExecutorError("venue time request requires verified identity on current generation")
            if primary == "balance" and self._bootstrap_balance_used_gen == self._generation:
                raise ExecutorError("options_otp bootstrap balance already consumed for current generation")
            return

        # account_read, proposal, trade_mutation all require currently verified (ws, generation, account_id)
        if not self.is_identity_verified():
            raise ExecutorError(f"send_class {send_class!r} requires verified identity on current generation")
        if self.expected_account_id and self._verified_account_id != self.expected_account_id:
            raise ExecutorError(
                f"verified account {redact_account_id(str(self._verified_account_id or ''))} != expected {redact_account_id(self.expected_account_id)}"
            )

        if send_class == "proposal":
            if self.pre_send_guard_fn is not None:
                self.pre_send_guard_fn(primary, payload)
        elif send_class == "trade_mutation":
            if not self.allow_buy:
                raise ExecutorError(f"trade_mutation ({primary}) refused with 0 bytes sent because allow_buy=False")
            if self.pre_send_guard_fn is not None:
                self.pre_send_guard_fn(primary, payload)

    async def _exclusive_send_text(
        self,
        send_class: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        expected_generation: int | None = None,
        expect_response: bool = True,
        send_guard_fn: Callable[[str, dict[str, Any]], None] | None = None,
        extra_send_lock_ctx: Callable[[], Any] | None = None,
        send_timeout_fn: Callable[[], float] | None = None,
        opportunistic: bool = False,
        sub_obj_for_reg: Subscription | None = None,
    ) -> dict[str, Any] | int:
        """Single gated outbound transport funnel enforcing capability class, generation, handoff & rolling transition lock."""
        payload = dict(payload)
        if self._dead:
            if send_class == "trade_mutation":
                raise ExecutorError(f"pre_send_client_dead: {self._dead}")
            raise DerivAPIError(f"client dead: {self._dead}")
        if self._closing:
            if send_class == "trade_mutation":
                raise ExecutorError("pre_send_client_closed")
            raise DerivAPIError("client closed")
        req_timeout = float(timeout if timeout is not None else self.request_timeout)
        req_deadline = time.monotonic() + req_timeout
        if expect_response:
            rem_conn = req_deadline - time.monotonic()
            if rem_conn <= 0.0:
                if send_class == "trade_mutation":
                    raise ExecutorError("pre_send_not_connected_within_timeout")
                raise DerivAPIError("not connected within request timeout")
            if opportunistic and not self._connected.is_set():
                raise DerivAPIError("opportunistic_send_skipped_busy")
            try:
                await asyncio.wait_for(self._connected.wait(), rem_conn)
            except asyncio.TimeoutError:
                if send_class == "trade_mutation":
                    raise ExecutorError("pre_send_not_connected_within_timeout") from None
                raise DerivAPIError("not connected within request timeout") from None

        if opportunistic:
            if (
                self._send_lock.locked()
                or self._foreground_send_waiters > 0
                or self._opportunistic_budget_exhausted()
            ):
                raise DerivAPIError("opportunistic_send_skipped_busy")
            ws_pre = self._ws
            tr_pre = getattr(ws_pre, "transport", None) if ws_pre is not None else None
            if tr_pre is not None and callable(getattr(tr_pre, "get_write_buffer_size", None)):
                if int(tr_pre.get_write_buffer_size()) > 0:
                    raise DerivAPIError("opportunistic_send_skipped_busy")
            await self._send_lock.acquire()
        else:
            rem_lock = req_deadline - time.monotonic()
            if rem_lock <= 0.0:
                if send_class == "trade_mutation":
                    raise ExecutorError("send_window_expired_before_ws_send")
                raise DerivAPIError(f"timeout waiting for send lock class={send_class}")
            self._foreground_send_waiters += 1
            try:
                opt_active = self._active_opportunistic_send
                if opt_active is not None:
                    opt_t, opt_ev = opt_active
                    opt_ev.set()
                    if not opt_t.done():
                        opt_t.cancel()
                await asyncio.wait_for(self._send_lock.acquire(), timeout=rem_lock)
            except asyncio.TimeoutError:
                if send_class == "trade_mutation":
                    raise ExecutorError("send_window_expired_before_ws_send") from None
                raise DerivAPIError(f"timeout waiting for send lock class={send_class}") from None
            finally:
                self._foreground_send_waiters -= 1
        try:
            if self._dead:
                if send_class == "trade_mutation":
                    raise ExecutorError(f"pre_send_client_dead: {self._dead}")
                raise DerivAPIError(f"client dead: {self._dead}")
            if self._closing:
                if send_class == "trade_mutation":
                    raise ExecutorError("pre_send_client_closed")
                raise DerivAPIError("client closed")
            if opportunistic:
                if self._foreground_send_waiters > 0 or self._opportunistic_budget_exhausted():
                    raise DerivAPIError("opportunistic_send_skipped_busy")
            self._validate_send_capability(send_class, payload, expected_generation=expected_generation)
            if send_class == "identity" and "balance" in payload:
                self._bootstrap_balance_used_gen = self._generation

            ws = self._ws
            if ws is None or ws is self._retired_ws:
                if send_class == "trade_mutation":
                    raise ExecutorError("pre_send_websocket_closed")
                raise DerivAPIError("websocket closed before send")
            if opportunistic:
                tr_cur = getattr(ws, "transport", None)
                if tr_cur is not None and callable(getattr(tr_cur, "get_write_buffer_size", None)):
                    if int(tr_cur.get_write_buffer_size()) > 0:
                        raise DerivAPIError("opportunistic_send_skipped_busy")
            if send_class == "public_read" and "ping" in payload:
                self._ping_req_id += 1
                rid = self._ping_req_id
            else:
                self._req_id += 1
                if self._req_id >= _PING_REQ_ID_BASE:
                    self._req_id = 1
                rid = self._req_id
            msg = dict(payload)
            msg["req_id"] = rid
            # Reject non-finite values at outbound serialization too
            raw_text = json.dumps(msg, allow_nan=False)

            fut: asyncio.Future | None = None
            if expect_response:
                fut = asyncio.get_running_loop().create_future()
                self._pending[rid] = fut

            need_handoff_lock = send_class in ("proposal", "trade_mutation") and self.handoff_lock_path is not None
            ws_send_entered = False

            async def _run_guarded_send() -> None:
                nonlocal ws_send_entered
                if need_handoff_lock or extra_send_lock_ctx is not None:
                    self._validate_send_capability(send_class, payload, expected_generation=expected_generation)
                if send_guard_fn is not None:
                    send_guard_fn(send_class, payload)
                ws_t = send_timeout_fn() if send_timeout_fn is not None else None
                if ws_t is not None and ws_t <= 0.0:
                    raise ExecutorError("send_window_expired_before_ws_send")
                rem_send = req_deadline - time.monotonic()
                if rem_send <= 0.0:
                    if send_class == "trade_mutation":
                        raise ExecutorError("send_window_expired_before_ws_send")
                    raise DerivAPIError(f"timeout before send for req_id={rid} class={send_class}")
                ws_t = rem_send if ws_t is None else min(ws_t, rem_send)
                if opportunistic:
                    preempt_ev = asyncio.Event()

                    async def _do_opt_send() -> None:
                        nonlocal ws_send_entered
                        if self._closing:
                            raise DerivAPIError("client closed")
                        if self._dead is not None:
                            raise DerivAPIError(f"client dead: {self._dead}")
                        if self._ws is not ws or ws is self._retired_ws:
                            raise DerivAPIError("websocket closed before send")
                        if self._foreground_send_waiters > 0:
                            raise DerivAPIError("opportunistic_send_skipped_busy")
                        self._validate_send_capability(
                            send_class, msg, expected_generation=expected_generation
                        )
                        tr_now = getattr(ws, "transport", None)
                        if tr_now is not None and callable(getattr(tr_now, "get_write_buffer_size", None)):
                            if int(tr_now.get_write_buffer_size()) > 0:
                                raise DerivAPIError("opportunistic_send_skipped_busy")
                        self.outbound_log.append((send_class, dict(msg)))
                        ws_send_entered = True
                        await ws.send(raw_text)

                    if self._opportunistic_budget_exhausted():
                        raise DerivAPIError("opportunistic_send_skipped_busy")
                    send_task = asyncio.create_task(_do_opt_send())
                    self._active_opt_send_tasks.append(send_task)
                    preempt_waiter = asyncio.create_task(preempt_ev.wait())
                    self._active_opportunistic_send = (send_task, preempt_ev)
                    retired_once = False
                    cleanup_started = False

                    def _retire_wedged_ws(st: asyncio.Task[Any], ws_ref: Any) -> None:
                        nonlocal retired_once
                        if retired_once:
                            return
                        retired_once = True
                        if self._ws is ws_ref:
                            self._retired_ws = ws_ref
                            self._connected.clear()
                            self._invalidate_identity()
                        if self._closing:
                            return
                        close_t = self._close_ws_once(ws_ref)

                        async def _reap_send(t_s: asyncio.Task[Any], c_t: asyncio.Task[None]) -> None:
                            try:
                                await asyncio.shield(c_t)
                            except Exception:
                                pass
                            try:
                                await t_s
                            except BaseException:
                                pass

                        reap_t = asyncio.create_task(_reap_send(st, close_t), name="sota-reap-opt-send")
                        self._retired_reap_tasks.append(reap_t)
                        if len(self._retired_reap_tasks) > 16:
                            self._retired_reap_tasks = [t for t in self._retired_reap_tasks if not t.done()]

                    async def _cleanup_opt_send(st: asyncio.Task[Any], ws_ref: Any) -> None:
                        nonlocal cleanup_started
                        if not st.done():
                            st.cancel()
                        if cleanup_started:
                            if not st.done():
                                _retire_wedged_ws(st, ws_ref)
                            return
                        cleanup_started = True
                        try:
                            await asyncio.wait_for(asyncio.shield(st), timeout=0.05)
                        except asyncio.TimeoutError:
                            _retire_wedged_ws(st, ws_ref)
                        except asyncio.CancelledError:
                            cur_c = asyncio.current_task()
                            if not st.done():
                                st.cancel()
                                _retire_wedged_ws(st, ws_ref)
                            if cur_c is not None and cur_c.cancelling() > 0:
                                raise
                        except Exception:
                            pass

                    try:
                        done_set, _ = await asyncio.wait(
                            (send_task, preempt_waiter),
                            timeout=ws_t,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if send_task in done_set:
                            send_task.result()
                        elif preempt_waiter in done_set:
                            await _cleanup_opt_send(send_task, ws)
                            cur_p = asyncio.current_task()
                            if cur_p is not None and cur_p.cancelling() > 0:
                                raise asyncio.CancelledError()
                            if self._closing:
                                raise DerivAPIError("client closed")
                            raise DerivAPIError("opportunistic_send_preempted_by_foreground")
                        else:
                            await _cleanup_opt_send(send_task, ws)
                            raise DerivAPIError(f"ws_send_timeout_uncertain:{ws_t:.3f}s")
                    except asyncio.CancelledError:
                        cur_t = asyncio.current_task()
                        outer_cancelled = cur_t is not None and cur_t.cancelling() > 0
                        if not cleanup_started:
                            await _cleanup_opt_send(send_task, ws)
                        elif not send_task.done():
                            _retire_wedged_ws(send_task, ws)
                        if outer_cancelled or (cur_t is not None and cur_t.cancelling() > 0):
                            raise
                        if self._closing:
                            raise DerivAPIError("client closed") from None
                        raise DerivAPIError("opportunistic_send_preempted_by_foreground") from None
                    finally:
                        if self._active_opportunistic_send is not None and self._active_opportunistic_send[0] is send_task:
                            self._active_opportunistic_send = None
                        if send_task.done() and send_task in self._active_opt_send_tasks:
                            self._active_opt_send_tasks.remove(send_task)
                        if not preempt_waiter.done():
                            preempt_waiter.cancel()
                else:
                    self.outbound_log.append((send_class, dict(msg)))
                    ws_send_entered = True
                    if ws_t is not None:
                        try:
                            await asyncio.wait_for(ws.send(raw_text), timeout=ws_t)
                        except asyncio.TimeoutError:
                            # Bytes may have left socket before send timeout -> MUST raise DerivAPIError so buy_unknown is preserved!
                            raise DerivAPIError(f"ws_send_timeout_uncertain:{ws_t:.3f}s") from None
                    else:
                        await ws.send(raw_text)
                self._last_outbound_json_at = time.monotonic()

            send_gen_recorded = self._generation
            is_sub_req = bool(expect_response and payload.get("subscribe") == 1)
            sub_req_key = (send_gen_recorded, rid)
            if is_sub_req:
                self._in_flight_sub_req_ids.add(sub_req_key)
                if sub_obj_for_reg is not None:
                    self._in_flight_sub_objs[sub_req_key] = sub_obj_for_reg

            def _rollback_early_registered_sub() -> bool:
                if sub_obj_for_reg is None or sub_obj_for_reg.sub_id is None:
                    return False
                reg_sid = str(sub_obj_for_reg.sub_id)
                sub_obj_for_reg.active = False
                if sub_obj_for_reg in self._registry:
                    self._registry.remove(sub_obj_for_reg)
                if self._subs.get(reg_sid) is sub_obj_for_reg:
                    self._subs.pop(reg_sid, None)
                while not sub_obj_for_reg.queue.empty():
                    try:
                        dr_fr = sub_obj_for_reg.queue.get_nowait()
                        self._frame_recv_ts.pop(id(dr_fr), None)
                    except Exception:
                        break
                for meta_attr in ("_recv_monos", "_recv_walls", "_is_ack_flags"):
                    meta_q = getattr(sub_obj_for_reg, meta_attr, None)
                    if meta_q is not None:
                        meta_q.clear()
                if not self._closing and self._generation == send_gen_recorded:
                    self.schedule_retired_forget(send_gen_recorded, reg_sid)
                return True

            try:
                if need_handoff_lock and extra_send_lock_ctx is not None:
                    assert self.handoff_lock_path is not None
                    with acquire_sota_flock(self.handoff_lock_path, exclusive=False, nonblocking=True):
                        with extra_send_lock_ctx():
                            await _run_guarded_send()
                elif need_handoff_lock:
                    assert self.handoff_lock_path is not None
                    with acquire_sota_flock(self.handoff_lock_path, exclusive=False, nonblocking=True):
                        await _run_guarded_send()
                elif extra_send_lock_ctx is not None:
                    with extra_send_lock_ctx():
                        await _run_guarded_send()
                else:
                    await _run_guarded_send()
            except BaseException as exc:
                if expect_response:
                    popped = self._pending.pop(rid, None)
                    if popped is not None:
                        if popped.done():
                            if not popped.cancelled():
                                exc_p0 = popped.exception()
                                if exc_p0 is None:
                                    self._frame_recv_ts.pop(id(popped.result()), None)
                        else:
                            popped.cancel()
                    if is_sub_req:
                        still_in_flight0 = sub_req_key in self._in_flight_sub_req_ids
                        self._in_flight_sub_req_ids.discard(sub_req_key)
                        self._in_flight_sub_objs.pop(sub_req_key, None)
                        if not _rollback_early_registered_sub():
                            if still_in_flight0 and ws_send_entered and not self._closing and self._generation == send_gen_recorded:
                                if popped is not None and popped.done() and not popped.cancelled() and popped.exception() is None:
                                    ab_sid0 = self._extract_sub_id(popped.result())
                                    if ab_sid0 is not None and ab_sid0 not in self._subs:
                                        self.schedule_retired_forget(send_gen_recorded, ab_sid0)
                                elif popped is None or not popped.done() or popped.cancelled():
                                    self._abandoned_sub_req_ids.append(sub_req_key)
                if isinstance(exc, (ExecutorError, DerivAPIError)):
                    raise
                if not isinstance(exc, Exception):
                    raise
                if not ws_send_entered:
                    raise ExecutorError(f"pre_send_guard_or_lock_failed: {exc}") from exc
                if isinstance(exc, (websockets.exceptions.ConnectionClosed, OSError)):
                    raise DerivAPIError(f"connection lost during send: {exc}") from exc
                raise DerivAPIError(f"transport send failed: {exc}") from exc
        finally:
            self._send_lock.release()

        if not expect_response:
            return rid

        assert fut is not None
        resp_returned = False
        try:
            rem_resp = req_deadline - time.monotonic()
            if rem_resp <= 0.0:
                raise DerivAPIError(f"timeout waiting for req_id={rid} class={send_class}")
            res_frame = await asyncio.wait_for(fut, rem_resp)
            resp_returned = True
            if not is_sub_req:
                self._frame_recv_ts.pop(id(res_frame), None)
            return res_frame
        except asyncio.TimeoutError:
            raise DerivAPIError(f"timeout waiting for req_id={rid} class={send_class}") from None
        except websockets.exceptions.ConnectionClosed as exc:
            raise DerivAPIError(f"connection lost during request: {exc}") from exc
        finally:
            popped_f = self._pending.pop(rid, None)
            if popped_f is not None and popped_f.done() and not popped_f.cancelled():
                exc_pf = popped_f.exception()
                if exc_pf is None and not resp_returned:
                    self._frame_recv_ts.pop(id(popped_f.result()), None)
            if is_sub_req:
                still_in_flight = sub_req_key in self._in_flight_sub_req_ids
                self._in_flight_sub_req_ids.discard(sub_req_key)
                self._in_flight_sub_objs.pop(sub_req_key, None)
                if not resp_returned:
                    if not _rollback_early_registered_sub():
                        if still_in_flight and not self._closing and self._generation == send_gen_recorded:
                            if popped_f is not None and popped_f.done() and not popped_f.cancelled() and popped_f.exception() is None:
                                ab_sid = self._extract_sub_id(popped_f.result())
                                if ab_sid is not None and ab_sid not in self._subs:
                                    self.schedule_retired_forget(send_gen_recorded, ab_sid)
                            elif popped_f is None or not popped_f.done() or popped_f.cancelled():
                                self._abandoned_sub_req_ids.append(sub_req_key)

    async def request_public_read(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
        *,
        expected_generation: int | None = None,
        opportunistic: bool = False,
        send_timeout_fn: Callable[[], float] | None = None,
        sub_obj_for_reg: Subscription | None = None,
    ) -> dict[str, Any]:
        res = await self._exclusive_send_text(
            "public_read",
            payload,
            timeout=timeout,
            expected_generation=expected_generation,
            expect_response=True,
            opportunistic=opportunistic,
            send_timeout_fn=send_timeout_fn,
            sub_obj_for_reg=sub_obj_for_reg,
        )
        assert isinstance(res, dict)
        return res

    async def request_identity(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
        *,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        res = await self._exclusive_send_text(
            "identity",
            payload,
            timeout=timeout,
            expected_generation=expected_generation,
            expect_response=True,
        )
        assert isinstance(res, dict)
        return res

    async def request_account_read(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
        *,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        res = await self._exclusive_send_text(
            "account_read", payload, timeout=timeout, expected_generation=expected_generation, expect_response=True
        )
        assert isinstance(res, dict)
        return res

    async def request_proposal(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
        *,
        expected_generation: int | None = None,
        send_guard_fn: Callable[[str, dict[str, Any]], None] | None = None,
        extra_send_lock_ctx: Callable[[], Any] | None = None,
        send_timeout_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        res = await self._exclusive_send_text(
            "proposal",
            payload,
            timeout=timeout,
            expected_generation=expected_generation,
            expect_response=True,
            send_guard_fn=send_guard_fn,
            extra_send_lock_ctx=extra_send_lock_ctx,
            send_timeout_fn=send_timeout_fn,
        )
        assert isinstance(res, dict)
        return res

    async def request_trade_mutation(
        self,
        payload: dict[str, Any],
        timeout: float | None = None,
        *,
        expected_generation: int | None = None,
        send_guard_fn: Callable[[str, dict[str, Any]], None] | None = None,
        extra_send_lock_ctx: Callable[[], Any] | None = None,
        send_timeout_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        res = await self._exclusive_send_text(
            "trade_mutation",
            payload,
            timeout=timeout,
            expected_generation=expected_generation,
            expect_response=True,
            send_guard_fn=send_guard_fn,
            extra_send_lock_ctx=extra_send_lock_ctx,
            send_timeout_fn=send_timeout_fn,
        )
        assert isinstance(res, dict)
        return res

    async def fetch_venue_time_epoch(self, *, timeout: float = 5.0, expected_generation: int | None = None) -> int:
        """Fetch fresh same-generation venue time epoch on a verified transport."""
        time_resp = await self._exclusive_send_text(
            "identity", {"time": 1}, timeout=timeout, expected_generation=expected_generation, expect_response=True
        )
        assert isinstance(time_resp, dict)
        t_raw = time_resp.get("time")
        if isinstance(t_raw, bool) or t_raw is None:
            raise ExecutorError(f"invalid venue time response: {time_resp!r}")
        try:
            venue_ep = int(str(t_raw))
        except Exception as exc:
            raise ExecutorError(f"non-integer venue time: {t_raw!r}") from exc
        if venue_ep <= 0:
            raise ExecutorError(f"non-positive venue time: {venue_ep}")
        return venue_ep

    async def establish_identity(
        self,
        *,
        account_id: str,
        account_mode: str,
        transport_kind: str,
        pat: str = "",
        timeout: float = 10.0,
    ) -> int:
        """Establish generation-bound identity via v3_authorize OR options_otp bootstrap balance, then venue time."""
        if self._dead is not None:
            raise ExecutorError(f"auth client dead: {self._dead}")
        if self._closing:
            raise ExecutorError("auth client closed")
        deadline_mono = time.monotonic() + max(0.0, float(timeout))
        # Capture generation BEFORE waiting on _identity_lock so a queued OTP attempt cannot jump onto a replacement
        # generation and consume its single-use balance allowance.
        entry_gen = self._generation
        in_flight = self._in_flight_otp
        share_otp = (
            transport_kind == "options_otp"
            and in_flight is not None
            and in_flight[0] == entry_gen
            and in_flight[1] == account_id
            and in_flight[2] == account_mode
        )
        shared_gen: int | None = None
        shared_epoch: int | None = None
        if share_otp:
            assert in_flight is not None
            shared_gen = in_flight[0]
            shared_epoch = in_flight[3]
            my_epoch = shared_epoch
        else:
            self._identity_epoch += 1
            my_epoch = self._identity_epoch
            self._invalidate_identity(clear_bootstrap_balance=False)
        rem_lock = deadline_mono - time.monotonic()
        if rem_lock <= 0.0:
            if not self._dead and not self._closing:
                raise _TransientAuthReconnectError("auth identity handshake timed out before lock")
            raise ExecutorError("auth identity handshake timed out before lock")
        try:
            await asyncio.wait_for(self._identity_lock.acquire(), timeout=rem_lock)
        except asyncio.TimeoutError:
            if not self._dead and not self._closing:
                raise _TransientAuthReconnectError("auth identity lock timed out") from None
            raise ExecutorError("auth identity lock timed out") from None
        try:
            if share_otp:
                assert shared_gen is not None and shared_epoch is not None
                if (
                    self._generation != shared_gen
                    or self._identity_epoch != shared_epoch
                    or not self.is_identity_verified()
                    or self._verified_account_id != account_id
                ):
                    if not self._dead and not self._closing and (
                        self._generation != shared_gen
                        or not self.is_connected()
                        or self._transient_exhausted_otp_gen == shared_gen
                    ):
                        raise _TransientAuthReconnectError("shared OTP bootstrap failed or superseded")
                    raise ExecutorError("shared OTP bootstrap failed or superseded")
                rem_sh_t = deadline_mono - time.monotonic()
                if rem_sh_t <= 0.0:
                    if not self._dead and not self._closing:
                        raise _TransientAuthReconnectError("shared OTP venue clock timed out")
                    raise ExecutorError("shared OTP venue clock timed out")
                try:
                    venue_ep = await self.fetch_venue_time_epoch(timeout=rem_sh_t, expected_generation=shared_gen)
                except Exception as exc:
                    safe_sh_msg = _scrub_secret_text(str(exc), pat=pat, account_id=account_id)[:180]
                    if self._is_transient_identity_transport_error(exc, expected_gen=shared_gen):
                        raise _TransientAuthReconnectError(f"shared OTP venue clock failed: {safe_sh_msg}") from None
                    raise
                if (
                    self._generation != shared_gen
                    or self._identity_epoch != shared_epoch
                    or not self.is_identity_verified()
                    or self._verified_account_id != account_id
                ):
                    if not self._dead and not self._closing and (self._generation != shared_gen or not self.is_connected()):
                        raise _TransientAuthReconnectError("shared OTP bootstrap superseded during venue clock")
                    raise ExecutorError("shared OTP bootstrap superseded during venue clock")
                return venue_ep
            if self._generation != entry_gen:
                self._invalidate_identity(clear_bootstrap_balance=False)
                if not self._dead and not self._closing:
                    raise _TransientAuthReconnectError("transport rotated while waiting for identity lock")
                raise ExecutorError("transport rotated while waiting for identity lock")
            if my_epoch != self._identity_epoch:
                self._invalidate_identity(clear_bootstrap_balance=False)
                raise ExecutorError("identity establishment superseded by newer attempt")
            self._invalidate_identity(clear_bootstrap_balance=False)
            gen = entry_gen
            if transport_kind == "options_otp":
                self._in_flight_otp = (gen, account_id, account_mode, my_epoch)
            try:
                rem_auth = deadline_mono - time.monotonic()
                if rem_auth <= 0.0:
                    if not self._dead and not self._closing:
                        raise _TransientAuthReconnectError("auth identity handshake timed out before request")
                    raise ExecutorError("auth identity handshake timed out before request")
                if transport_kind == "v3_authorize":
                    try:
                        auth_resp = await self.request_identity(
                            {"authorize": pat}, timeout=rem_auth, expected_generation=gen
                        )
                    except Exception as exc:
                        safe_msg = _scrub_secret_text(str(exc), pat=pat, account_id=account_id)
                        if self._is_transient_identity_transport_error(exc, expected_gen=gen):
                            raise _TransientAuthReconnectError(f"v3_authorize failed: {safe_msg}") from None
                        raise ExecutorError(f"v3_authorize failed: {safe_msg}") from None
                    info = auth_resp.get("authorize") or {}
                    loginid = str(info.get("loginid") or "").strip()
                    ccy = str(info.get("currency") or "").strip().upper()
                    is_virt = info.get("is_virtual")
                    if not loginid or loginid != account_id:
                        raise ExecutorError(
                            f"PAT authorized account mismatch: got={redact_account_id(loginid)} != expected={redact_account_id(account_id)}"
                        )
                    if ccy != "USD":
                        raise ExecutorError(f"account currency must be USD, got {ccy!r}")
                    if account_mode == "demo" and is_virt not in {1, True}:
                        raise ExecutorError("demo mode refused: token authorized non-virtual account")
                    if account_mode == "demo" and not is_valid_demo_account_id(loginid, allow_v3_only=True):
                        raise ExecutorError(f"v3_authorize non-demo account ({redact_account_id(loginid)}) in demo mode")
                    if account_mode == "live" and is_virt in {1, True}:
                        raise ExecutorError("live mode refused: token authorized virtual account")
                elif transport_kind == "options_otp":
                    try:
                        bal_resp = await self.request_identity(
                            {"balance": 1}, timeout=rem_auth, expected_generation=gen
                        )
                    except Exception as exc:
                        safe_msg = _scrub_secret_text(str(exc), pat=pat, account_id=account_id)
                        if self._is_transient_identity_transport_error(exc, expected_gen=gen):
                            self._mark_otp_gen_transiently_exhausted(gen)
                            raise _TransientAuthReconnectError(f"OTP bootstrap balance failed: {safe_msg}") from None
                        raise ExecutorError(f"OTP bootstrap balance failed: {safe_msg}") from None
                    binfo = bal_resp.get("balance") or {}
                    loginid = str(binfo.get("loginid") or "").strip()
                    ccy = str(binfo.get("currency") or "").strip().upper()
                    is_virt_otp = binfo.get("is_virtual")
                    if not loginid or loginid != account_id:
                        raise ExecutorError(
                            f"OTP bootstrap balance missing or mismatched account: got={redact_account_id(loginid)} != expected={redact_account_id(account_id)}"
                        )
                    if account_mode == "demo" and not is_valid_demo_account_id(loginid):
                        raise ExecutorError(f"OTP bootstrap balance non-demo account ({redact_account_id(loginid)}) in demo mode")
                    # MAJOR #1: reject conflicting virtual-account evidence on OTP bootstrap balance!
                    if is_virt_otp is not None:
                        if account_mode == "demo" and is_virt_otp not in {1, True}:
                            raise ExecutorError(f"OTP bootstrap conflicting is_virtual={is_virt_otp!r} in demo mode")
                        if account_mode == "live" and is_virt_otp in {1, True}:
                            raise ExecutorError(f"OTP bootstrap conflicting is_virtual={is_virt_otp!r} in live mode")
                    if ccy != "USD":
                        raise ExecutorError(f"OTP account currency must be USD, got {ccy!r}")
                else:
                    raise ExecutorError(f"unsupported transport_kind {transport_kind!r}")

                if gen != self._generation or my_epoch != self._identity_epoch:
                    self._invalidate_identity(clear_bootstrap_balance=False)
                    if gen != self._generation and not self._dead and not self._closing:
                        raise _TransientAuthReconnectError("transport rotated or superseded during identity establishment")
                    raise ExecutorError("transport rotated or superseded during identity establishment")
                self._verified_generation = gen
                self._verified_account_id = account_id
                # Fetch verified venue clock on same generation; clear verification immediately on ANY failure/cancel (MAJOR #1)!
                try:
                    rem_time = deadline_mono - time.monotonic()
                    if rem_time <= 0.0:
                        if transport_kind == "options_otp":
                            self._mark_otp_gen_transiently_exhausted(gen)
                        if not self._dead and not self._closing:
                            raise _TransientAuthReconnectError("venue clock bootstrap timed out")
                        raise ExecutorError("venue clock bootstrap timed out")
                    try:
                        venue_ep = await self.fetch_venue_time_epoch(timeout=rem_time, expected_generation=gen)
                    except Exception as exc:
                        safe_t_msg = _scrub_secret_text(str(exc), pat=pat, account_id=account_id)[:180]
                        if self._is_transient_identity_transport_error(exc, expected_gen=gen):
                            if transport_kind == "options_otp":
                                self._mark_otp_gen_transiently_exhausted(gen)
                            raise _TransientAuthReconnectError(f"venue clock bootstrap failed: {safe_t_msg}") from None
                        raise
                    if (
                        gen != self._generation
                        or my_epoch != self._identity_epoch
                        or not self._has_verified_account_on_gen()
                        or not self.is_connected()
                    ):
                        self._invalidate_identity(clear_bootstrap_balance=False)
                        if (gen != self._generation or not self.is_connected()) and not self._dead and not self._closing:
                            if transport_kind == "options_otp":
                                self._mark_otp_gen_transiently_exhausted(gen)
                            raise _TransientAuthReconnectError(
                                "transport rotated, invalidated, or superseded during venue clock bootstrap"
                            )
                        raise ExecutorError("transport rotated, invalidated, or superseded during venue clock bootstrap")
                    self._identity_bootstrap_complete_gen = gen
                    return venue_ep
                except BaseException:
                    self._invalidate_identity(clear_bootstrap_balance=False)
                    raise
            finally:
                if transport_kind == "options_otp" and self._in_flight_otp == (gen, account_id, account_mode, my_epoch):
                    self._in_flight_otp = None
        finally:
            self._identity_lock.release()

    def _record_stream_error(self, sub: Subscription, err_obj: Any) -> str | None:
        raw_ec = err_obj.get("code") if isinstance(err_obj, dict) else None
        err_code = raw_ec if type(raw_ec) is str else None
        setattr(sub, "error_code", err_code)
        if err_code != "MarketIsClosed":
            err_txt = str(err_obj)
            if getattr(sub, "non_closed_error", None) is None:
                setattr(sub, "non_closed_error", err_txt)
            if self._sticky_non_closed_error is None:
                self._sticky_non_closed_error = err_txt
        if not self._background_failed.is_set():
            self._background_error_code = err_code
        return err_code

    def _invalidate_collided_sub(self, sub_obj: Subscription, col_msg: str) -> None:
        sub_obj.active = False
        if sub_obj in self._registry:
            self._registry.remove(sub_obj)
        sub_obj.overflow += 1
        sub_obj.error = col_msg
        setattr(sub_obj, "error_code", None)
        if getattr(sub_obj, "non_closed_error", None) is None:
            setattr(sub_obj, "non_closed_error", col_msg)
        if self._sticky_non_closed_error is None:
            self._sticky_non_closed_error = col_msg
        self._latch_background_failure("subscription", "AmbiguousSubIdCollision", col_msg)

    def _register_sub_and_replay_presub(self, sub: Subscription, sub_id: str, initial_frame: dict[str, Any]) -> None:
        """Register live subscription and replay any pre-registration buffered frames through error tracking."""
        prev_owner = self._subs.get(sub_id)
        if prev_owner is not None and prev_owner is not sub:
            # Correlated ACK claimed an already-active subscription ID: fail closed on BOTH owners and retire the ID!
            self._subs.pop(sub_id, None)
            col_msg = f"ambiguous_duplicate_active_sub_id:{sub_id}"
            self._invalidate_collided_sub(prev_owner, col_msg)
            sub.sub_id = sub_id
            setattr(sub, "_registered_gen", self._generation)
            self._invalidate_collided_sub(sub, col_msg)
            for drop_f in self._pre_sub.pop(sub_id, []):
                self._frame_recv_ts.pop(id(drop_f), None)
            self._pre_sub_overflow.pop(sub_id, None)
            for drop_rf in self._retired_pending_frames.pop(sub_id, []):
                self._frame_recv_ts.pop(id(drop_rf), None)
            self._retired_pending_overflow.pop(sub_id, None)
            self._frame_recv_ts.pop(id(initial_frame), None)
            if sub_id not in self._retired_sub_ids:
                self._retired_sub_ids.append(sub_id)
            self.schedule_retired_forget(self._generation, sub_id)
            return
        self._sub_id_revisions[sub_id] = self._sub_id_revisions.get(sub_id, 0) + 1
        while sub_id in self._forget_scheduled_sub_ids:
            self._forget_scheduled_sub_ids.remove(sub_id)
        while sub_id in self._retired_sub_ids:
            self._retired_sub_ids.remove(sub_id)
        sub.sub_id = sub_id
        setattr(sub, "_registered_gen", self._generation)
        self._subs[sub_id] = sub
        pre_ov = self._pre_sub_overflow.pop(sub_id, 0)
        if pre_ov > 0:
            sub.overflow += pre_ov
        ret_frs = self._retired_pending_frames.pop(sub_id, [])
        ret_ov = self._retired_pending_overflow.pop(sub_id, 0)
        if ret_frs or ret_ov > 0:
            for r_fr in ret_frs:
                self._frame_recv_ts.pop(id(r_fr), None)
            amb_cnt = len(ret_frs) + ret_ov
            sub.overflow += amb_cnt
            amb_msg = f"ambiguous_reused_sub_id_pre_ack_frames:{sub_id}:count={amb_cnt}"
            sub.error = amb_msg
            setattr(sub, "error_code", None)
            if getattr(sub, "non_closed_error", None) is None:
                setattr(sub, "non_closed_error", amb_msg)
            if self._sticky_non_closed_error is None:
                self._sticky_non_closed_error = amb_msg
        # Preserve wire arrival order: replay pre-ACK buffered frames FIRST, then the correlated ACK frame!
        for frame in self._pre_sub.pop(sub_id, []):
            if "error" in frame:
                self.stats["error_frames"] += 1
                sub.error = str(frame["error"])
                self._record_stream_error(sub, frame["error"])
                self._emit("stream_error", sub_id=sub_id, error=sub.error)
                self._latch_background_failure("subscription", "StreamError", sub.error)
            self._offer(sub, frame, is_ack=False)
        self._offer(sub, initial_frame, is_ack=True)

    async def subscribe(
        self,
        payload: dict[str, Any],
        queue_maxsize: int | None = None,
        *,
        expected_generation: int | None = None,
    ) -> Subscription:
        sub_payload = dict(payload)
        sub_payload["subscribe"] = 1
        sub = Subscription(sub_payload, queue_maxsize or self.queue_maxsize)
        async with self._sub_lifecycle_lock:
            send_gen = self._generation if expected_generation is None else int(expected_generation)
            resp: dict[str, Any] | None = None
            self._pending_sub_registrations += 1
            try:
                try:
                    resp = await self.request_public_read(
                        sub_payload,
                        expected_generation=send_gen,
                        sub_obj_for_reg=sub,
                    )
                except ExecutorError as exc_sg:
                    if self._generation != send_gen:
                        raise DerivAPIError(
                            f"connection lost during subscribe: transport generation rotated before send ({exc_sg})"
                        ) from exc_sg
                    raise
                if self._generation != send_gen:
                    sub.active = False
                    if sub in self._registry:
                        self._registry.remove(sub)
                    if sub.sub_id and self._subs.get(sub.sub_id) is sub:
                        self._subs.pop(sub.sub_id, None)
                    raise DerivAPIError("connection lost during subscribe: transport generation rotated before registration")
                sub_obj = resp.get("subscription") if isinstance(resp, dict) else None
                raw_sub_id = sub_obj.get("id") if isinstance(sub_obj, dict) else None
                sub_id = self._as_strict_wire_sub_id(raw_sub_id)
                if sub_id is None:
                    raise DerivAPIError(
                        f"invalid or missing string subscription id in response keys={sorted(resp) if isinstance(resp, dict) else type(resp).__name__}"
                    )
                if sub.sub_id is None:
                    self._register_sub_and_replay_presub(sub, sub_id, resp)
                # Reject if invalidated by an active-ID collision or late abandoned ACK arriving before subscribe() resumed!
                if not sub.active or self._subs.get(sub_id) is not sub:
                    if sub in self._registry:
                        self._registry.remove(sub)
                    raise DerivAPIError(sub.error or f"subscription {sub_id} invalidated before registration completed")
                # Commit to reconnect registry ONLY after caller registration succeeds cleanly on send_gen!
                if sub not in self._registry:
                    self._registry.append(sub)
                return sub
            finally:
                if resp is not None:
                    self._frame_recv_ts.pop(id(resp), None)
                self._pending_sub_registrations = max(0, self._pending_sub_registrations - 1)
                if self._pending_sub_registrations == 0 and not self._resubscribing:
                    for orphan_sid in list(self._pre_sub):
                        for orphan_fr in self._pre_sub.pop(orphan_sid, []):
                            self._frame_recv_ts.pop(id(orphan_fr), None)
                    self._pre_sub_overflow.clear()
                    for ret_sid in list(self._retired_pending_frames):
                        for ret_fr in self._retired_pending_frames.pop(ret_sid, []):
                            self._frame_recv_ts.pop(id(ret_fr), None)
                    self._retired_pending_overflow.clear()

    async def unsubscribe(self, sub: Subscription) -> None:
        async with self._sub_lifecycle_lock:
            sub.active = False
            if sub in self._registry:
                self._registry.remove(sub)
            sid_u = self._as_strict_wire_sub_id(sub.sub_id)
            sub_gen = getattr(sub, "_registered_gen", None)
            if sid_u is None or self._subs.get(sid_u) is not sub or (sub_gen is not None and sub_gen != self._generation):
                return
            cur_gen = self._generation
            self._subs.pop(sid_u, None)
            if sid_u not in self._retired_sub_ids:
                self._retired_sub_ids.append(sid_u)
            try:
                await self.request_public_read({"forget": sid_u}, timeout=2.0, expected_generation=cur_gen)
            except BaseException as exc_u:
                is_uncertain_api = isinstance(exc_u, DerivAPIError) and (
                    exc_u.code is None
                    and (
                        str(exc_u).startswith("timeout waiting for req_id=")
                        or str(exc_u).startswith("ws_send_timeout_uncertain")
                    )
                )
                is_cancelled = isinstance(exc_u, asyncio.CancelledError)
                if (
                    (is_uncertain_api or is_cancelled)
                    and not self._closing
                    and self._generation == cur_gen
                    and self._ws is not None
                ):
                    ws_u = self._ws
                    self._emit(
                        "unsubscribe_forget_uncertain",
                        sub_id=sid_u,
                        generation=cur_gen,
                        cancelled=is_cancelled,
                    )
                    # Synchronously mark generation unsendable BEFORE awaiting close so cancellation cannot leave cur_gen usable!
                    self._retired_ws = ws_u
                    self._connected.clear()
                    self._invalidate_identity()
                    close_t = self._close_ws_once(ws_u, code=1011, reason="uncertain_unsubscribe_forget")
                    try:
                        await asyncio.shield(close_t)
                    except BaseException:
                        pass
                raise

    def clear_optional_market_closed_subscription(self, sub: Subscription | None) -> None:
        """Detach a MarketIsClosed optional-pair subscription and clear the background latch iff no other sub has errors."""
        if sub is not None:
            sub.active = False
            if sub in self._registry:
                self._registry.remove(sub)
            if sub.sub_id:
                sid_s = str(sub.sub_id)
                if self._subs.get(sid_s) is sub:
                    self._subs.pop(sid_s, None)
                if self._pending_sub_registrations == 0 and not self._resubscribing:
                    for dropped_fr in self._pre_sub.pop(sid_s, []):
                        self._frame_recv_ts.pop(id(dropped_fr), None)
                    self._pre_sub_overflow.pop(sid_s, None)
                if sid_s not in self._retired_sub_ids:
                    self._retired_sub_ids.append(sid_s)
        if (
            self._background_failed.is_set()
            and is_market_closed_error(self._background_error_code)
            and self._sticky_non_closed_error is None
            and not any(s.error is not None for s in self._subs.values())
        ):
            self._background_failed.clear()
            self._background_error = None
            self._background_error_code = None

    def _offer(self, sub: Subscription, frame: dict[str, Any], *, is_ack: bool = False) -> None:
        ts_pair = self._frame_recv_ts.pop(id(frame), None)
        prev_ov = sub.overflow
        super()._offer(sub, frame)
        if sub.overflow == prev_ov:
            rm_val, rw_val = ts_pair if ts_pair is not None else (time.monotonic(), time.time())
            arr = getattr(sub, "_recv_monos", None)
            if arr is None:
                arr = deque()
                setattr(sub, "_recv_monos", arr)
            arr.append(rm_val)
            w_arr = getattr(sub, "_recv_walls", None)
            if w_arr is None:
                w_arr = deque()
                setattr(sub, "_recv_walls", w_arr)
            w_arr.append(rw_val)
            a_arr = getattr(sub, "_is_ack_flags", None)
            if a_arr is None:
                a_arr = deque()
                setattr(sub, "_is_ack_flags", a_arr)
            a_arr.append(bool(is_ack))

    def _dispatch(
        self,
        frame: dict[str, Any],
        *,
        recv_mono: float | None = None,
        recv_wall: float | None = None,
    ) -> None:
        """Preserve structured Deriv wire error codes, isolate late ping/retired/abandoned/malformed frames, preserve receipt timestamps, and keep silence_timeout_s stream-driven."""
        if self._closing:
            return
        rm_in = recv_mono if recv_mono is not None else time.monotonic()
        rw_in = recv_wall if recv_wall is not None else time.time()
        if not isinstance(frame, dict):
            self.stats["frames"] += 1
            self.stats["unmatched_frames"] += 1
            return
        rid_raw = frame.get("req_id")
        if rid_raw is not None and type(rid_raw) is not int:
            self.stats["frames"] += 1
            if "error" in frame:
                self.stats["error_frames"] += 1
            self.stats["unmatched_frames"] += 1
            self.unmatched_ring.append(frame)
            return
        rid = rid_raw
        fut = self._pending.get(rid) if rid is not None else None
        is_marked_ping = (
            frame.get("msg_type") == "ping"
            or "ping" in frame
            or (isinstance(frame.get("echo_req"), dict) and "ping" in frame["echo_req"])
        )
        is_ping_req_id = type(rid) is int and rid >= _PING_REQ_ID_BASE
        if (fut is None or fut.done()) and (is_marked_ping or is_ping_req_id):
            self.stats["frames"] += 1
            if "error" in frame:
                self.stats["error_frames"] += 1
            self.stats["unmatched_frames"] += 1
            self.unmatched_ring.append(frame)
            self._emit("late_ping_reply", req_id=rid, has_error=("error" in frame))
            return
        sub_id_early: str | None = None
        if fut is None or fut.done():
            raw_sub_obj = frame.get("subscription")
            if raw_sub_obj is not None and not isinstance(raw_sub_obj, dict):
                self.stats["frames"] += 1
                if "error" in frame:
                    self.stats["error_frames"] += 1
                self.stats["unmatched_frames"] += 1
                self.unmatched_ring.append(frame)
                return
            raw_sid_base = raw_sub_obj.get("id") if isinstance(raw_sub_obj, dict) else None
            if raw_sid_base is None:
                mt_raw = frame.get("msg_type")
                raw_body = frame.get(str(mt_raw))
                if isinstance(raw_body, dict):
                    raw_sid_base = raw_body.get("id")
            if raw_sid_base is not None and self._as_strict_wire_sub_id(raw_sid_base) is None:
                self.stats["frames"] += 1
                if "error" in frame:
                    self.stats["error_frames"] += 1
                self.stats["unmatched_frames"] += 1
                self.unmatched_ring.append(frame)
                return
            sub_id_early = self._as_strict_wire_sub_id(raw_sid_base)
            req_key_cur = (self._generation, rid) if type(rid) is int else None
            is_abandoned_in_flight = bool(
                req_key_cur is not None
                and req_key_cur in self._in_flight_sub_req_ids
                and (fut is None or fut.cancelled())
            )
            is_abandoned_recorded = bool(req_key_cur is not None and req_key_cur in self._abandoned_sub_req_ids)
            if is_abandoned_in_flight or is_abandoned_recorded:
                assert req_key_cur is not None
                self._in_flight_sub_req_ids.discard(req_key_cur)
                self._in_flight_sub_objs.pop(req_key_cur, None)
                try:
                    self._abandoned_sub_req_ids.remove(req_key_cur)
                except ValueError:
                    pass
                if sub_id_early is not None:
                    if sub_id_early in self._subs:
                        # Late abandoned ACK collides with an already-bound active subscription on the same ID: fail closed!
                        sub_col = self._subs.pop(sub_id_early, None)
                        if sub_col is not None:
                            self._invalidate_collided_sub(sub_col, f"ambiguous_abandoned_ack_sub_id_collision:{sub_id_early}")
                        if sub_id_early not in self._retired_sub_ids:
                            self._retired_sub_ids.append(sub_id_early)
                    self.schedule_retired_forget(self._generation, sub_id_early)
                self.stats["frames"] += 1
                if "error" in frame:
                    self.stats["error_frames"] += 1
                self.stats["unmatched_frames"] += 1
                self.unmatched_ring.append(frame)
                self._emit("late_abandoned_sub_reply", req_id=rid, sub_id=sub_id_early, has_error=("error" in frame))
                return
            if sub_id_early is not None and sub_id_early not in self._subs and sub_id_early in self._retired_sub_ids:
                if self._pending_sub_registrations > 0 or self._resubscribing:
                    # Quarantine pre-ACK frames for potentially reused retired IDs with bounded loss accounting!
                    q_ret = self._retired_pending_frames.setdefault(sub_id_early, [])
                    if len(q_ret) < 256:
                        q_ret.append(frame)
                    else:
                        self._retired_pending_overflow[sub_id_early] = self._retired_pending_overflow.get(sub_id_early, 0) + 1
                self.stats["frames"] += 1
                if "error" in frame:
                    self.stats["error_frames"] += 1
                self.stats["unmatched_frames"] += 1
                self.unmatched_ring.append(frame)
                return
            if (
                sub_id_early is not None
                and sub_id_early not in self._subs
                and self._pending_sub_registrations == 0
                and not self._resubscribing
            ):
                self.stats["frames"] += 1
                if "error" in frame:
                    self.stats["error_frames"] += 1
                self.stats["unmatched_frames"] += 1
                self.unmatched_ring.append(frame)
                return
            if sub_id_early is not None and sub_id_early in self._subs and isinstance(frame.get("tick"), dict):
                sub_active_sym = self._subs[sub_id_early]
                exp_sym_d = sub_active_sym.payload.get("ticks")
                if isinstance(exp_sym_d, str) and "symbol" in frame["tick"] and frame["tick"].get("symbol") != exp_sym_d:
                    self._subs.pop(sub_id_early, None)
                    self._invalidate_collided_sub(
                        sub_active_sym,
                        f"ambiguous_symbol_mismatch_on_sub_id:{sub_id_early}:got={frame['tick'].get('symbol')!r}:expected={exp_sym_d!r}",
                    )
                    if sub_id_early not in self._retired_sub_ids:
                        self._retired_sub_ids.append(sub_id_early)
                    self.schedule_retired_forget(self._generation, sub_id_early)
                    self.stats["frames"] += 1
                    self.stats["unmatched_frames"] += 1
                    self.unmatched_ring.append(frame)
                    return
            if "error" in frame:
                sub = self._subs.get(sub_id_early) if sub_id_early else None
                if sub is not None:
                    self._record_stream_error(sub, frame["error"])
        had_subs = bool(self._subs)
        prev_last_frame_at = self._last_frame_at
        prev_stream_frames = self.stats["stream_frames"]
        prev_unmatched = self.stats["unmatched_frames"]
        prev_pre_len = len(self._pre_sub.get(sub_id_early, ())) if sub_id_early is not None else 0
        was_pending_live = bool(fut is not None and not fut.done())
        self._frame_recv_ts[id(frame)] = (rm_in, rw_in)
        super()._dispatch(frame)
        # Provisionally bind correlated subscribe ACK on the receive path for frame delivery (reconnect registry updated only after subscribe() succeeds)!
        if was_pending_live and type(rid) is int:
            sub_obj_ack = self._in_flight_sub_objs.pop((self._generation, rid), None)
            if sub_obj_ack is not None and "error" not in frame:
                raw_ack_sub = frame.get("subscription")
                ack_sid = self._as_strict_wire_sub_id(
                    raw_ack_sub.get("id") if isinstance(raw_ack_sub, dict) else None
                )
                if ack_sid is not None:
                    self._register_sub_and_replay_presub(sub_obj_ack, ack_sid, frame)
        # Keep receipt timestamp ONLY if frame was retained by a live pending future (no error, not yet offered) or appended into _pre_sub!
        kept_in_pending = was_pending_live and ("error" not in frame) and (id(frame) in self._frame_recv_ts)
        kept_in_presub = bool(
            sub_id_early is not None
            and not was_pending_live
            and self.stats["stream_frames"] == prev_stream_frames
            and len(self._pre_sub.get(sub_id_early, ())) > prev_pre_len
        )
        if (not kept_in_pending and not kept_in_presub) or self.stats["unmatched_frames"] != prev_unmatched:
            self._frame_recv_ts.pop(id(frame), None)
        if (
            sub_id_early is not None
            and not was_pending_live
            and sub_id_early not in self._subs
            and self.stats["stream_frames"] == prev_stream_frames
            and self.stats["unmatched_frames"] != prev_unmatched
        ):
            self._pre_sub_overflow[sub_id_early] = self._pre_sub_overflow.get(sub_id_early, 0) + 1
        # When subscriptions are active, ONLY subscription stream frames refresh silence_timeout_s;
        # request replies (ping/pong, bare req_id errors) and unmatched frames cannot mask a dead tick stream.
        if had_subs and self.stats["stream_frames"] == prev_stream_frames:
            self._last_frame_at = prev_last_frame_at

    async def _read_loop(self) -> None:
        while not self._closing:
            try:
                raw = await self._ws.recv()
            except websockets.exceptions.ConnectionClosed as exc:
                self._invalidate_identity()
                if self._closing:
                    return
                if not await self._reconnect_and_resubscribe(exc):
                    return
                continue
            except asyncio.CancelledError:
                return
            rm_rd, rw_rd = time.monotonic(), time.time()
            try:
                frame = strict_json_loads_wire(raw)
            except (json.JSONDecodeError, DerivAPIError, TypeError) as exc:
                self.stats["decode_errors"] += 1
                self._emit("decode_error", raw_prefix=str(raw)[:80], error=str(exc)[:120])
                continue
            self._dispatch(frame, recv_mono=rm_rd, recv_wall=rw_rd)

    async def _reconnect_and_resubscribe(self, exc: Exception) -> bool:
        t0 = time.monotonic()
        self._invalidate_identity()
        self._connected.clear()
        self.stats["reconnects"] += 1
        self._fail_pending(DerivAPIError(f"connection lost: {exc}"))
        self._emit("disconnected", reason=str(exc))
        delay = self.reconnect_base_s
        attempts = 0
        while not self._closing:
            attempts += 1
            if self.reconnect_max_attempts is not None and attempts > self.reconnect_max_attempts:
                self._dead = f"reconnect exhausted after {attempts - 1} attempts"
                self._dead_ev.set()
                self._notify_state_change()
                self._fail_pending(DerivAPIError(self._dead))
                self._emit("reconnect_exhausted", attempts=attempts - 1)
                return False
            try:
                self._ws = await self._open(refresh_url=self._url_factory is not None)
                break
            except Exception as open_exc:
                open_err_s = str(open_exc)[:120]
                if isinstance(open_exc, ExecutorError) or (
                    self.expected_account_id is not None and bool(re.search(r"HTTP (?:401|403)\b", str(open_exc)))
                ):
                    self._dead = f"permanent reconnect error: {open_err_s}"
                    self._dead_ev.set()
                    self._notify_state_change()
                    self._fail_pending(DerivAPIError(self._dead))
                    self._emit("reconnect_permanent_failure", attempt=attempts, error=open_err_s)
                    return False
                self._emit("reconnect_failed", attempt=attempts, error=open_err_s)
                await asyncio.sleep(delay)
                delay = min(delay * 2, self.reconnect_cap_s)
        if self._closing:
            return False
        self._subs.clear()
        self._pre_sub.clear()
        self._pre_sub_overflow.clear()
        self._retired_pending_frames.clear()
        self._retired_pending_overflow.clear()
        self._in_flight_sub_objs.clear()
        self._frame_recv_ts.clear()
        active_subs = [s for s in list(self._registry) if s.active]
        resolved_ids: set[int] = set()
        pending_subs: dict[int, Subscription] = {}
        sub_transport_err: str | None = None
        self._resubscribing = True
        try:
            for sub in active_subs:
                rid = await self._exclusive_send_text(
                    "public_read", dict(sub.payload), timeout=self.request_timeout, expect_response=False
                )
                assert isinstance(rid, int)
                pending_subs[rid] = sub
            deadline = time.monotonic() + self.request_timeout
            while pending_subs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    sub_transport_err = f"resubscribe timeout after {self.request_timeout}s"
                    break
                raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
                rm_rc, rw_rc = time.monotonic(), time.time()
                try:
                    frame = strict_json_loads_wire(raw)
                except (json.JSONDecodeError, DerivAPIError, TypeError):
                    self.stats["decode_errors"] += 1
                    continue
                if not isinstance(frame, dict):
                    self.stats["frames"] += 1
                    self.stats["unmatched_frames"] += 1
                    continue
                rid = frame.get("req_id")
                if type(rid) is int and rid in pending_subs:
                    sub = pending_subs.pop(rid)
                    resolved_ids.add(id(sub))
                    if "error" in frame:
                        err_obj = frame["error"]
                        sub.error = f"resubscribe failed: {err_obj}"
                        raw_ec = err_obj.get("code") if isinstance(err_obj, dict) else None
                        err_code = raw_ec if type(raw_ec) is str else None
                        setattr(sub, "error_code", err_code)
                        if err_code != "MarketIsClosed":
                            if getattr(sub, "non_closed_error", None) is None:
                                setattr(sub, "non_closed_error", sub.error)
                            if self._sticky_non_closed_error is None:
                                self._sticky_non_closed_error = sub.error
                        continue
                    raw_sub_obj = frame.get("subscription")
                    raw_new_id = raw_sub_obj.get("id") if isinstance(raw_sub_obj, dict) else None
                    new_id = self._as_strict_wire_sub_id(raw_new_id)
                    if new_id is None:
                        sub.error = f"resubscribe returned invalid subscription id: {raw_new_id!r}"
                        setattr(sub, "error_code", None)
                        if getattr(sub, "non_closed_error", None) is None:
                            setattr(sub, "non_closed_error", sub.error)
                        if self._sticky_non_closed_error is None:
                            self._sticky_non_closed_error = sub.error
                        continue
                    sub.resubscribes += 1
                    sub.error = None
                    setattr(sub, "error_code", None)
                    self._frame_recv_ts[id(frame)] = (rm_rc, rw_rc)
                    try:
                        self._register_sub_and_replay_presub(sub, new_id, frame)
                    finally:
                        self._frame_recv_ts.pop(id(frame), None)
                else:
                    self._dispatch(frame, recv_mono=rm_rc, recv_wall=rw_rc)
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed, DerivAPIError) as sub_exc:
            sub_transport_err = str(sub_exc)[:200] or type(sub_exc).__name__
            self._emit("resubscribe_transport_failure", error=sub_transport_err)
        finally:
            self._resubscribing = False
            if self._pending_sub_registrations == 0:
                for orphan_sid in list(self._pre_sub):
                    for orphan_fr in self._pre_sub.pop(orphan_sid, []):
                        self._frame_recv_ts.pop(id(orphan_fr), None)
                self._pre_sub_overflow.clear()
                for ret_sid in list(self._retired_pending_frames):
                    for ret_fr in self._retired_pending_frames.pop(ret_sid, []):
                        self._frame_recv_ts.pop(id(ret_fr), None)
                self._retired_pending_overflow.clear()
        for sub in active_subs:
            if id(sub) not in resolved_ids:
                inc_msg = f"resubscribe incomplete: {sub_transport_err or 'timeout'}"
                sub.error = inc_msg
                setattr(sub, "error_code", None)
                if getattr(sub, "non_closed_error", None) is None:
                    setattr(sub, "non_closed_error", inc_msg)
                if self._sticky_non_closed_error is None:
                    self._sticky_non_closed_error = inc_msg
        self._last_frame_at = time.monotonic()
        self._connected.set()
        self._notify_state_change()
        self.stats["resubscribe_latency_s"].append(round(time.monotonic() - t0, 3))
        return True


def request_authenticated_ws_url(env: DerivEnv, account_mode: str, timeout: float = 10.0) -> tuple[str, str]:
    """Obtain authenticated WebSocket URL via Options v1 OTP endpoint (or classic v3 token transport if configured)."""
    assert_non_us_deriv_host()
    transport = os.environ.get("DERIV_WS_TRANSPORT", "options_otp").strip().lower()
    if transport == "v3_authorize":
        ws_url = CLASSIC_V3_WS_TEMPLATE.format(app_id=env.app_id)
        validate_account_mode(
            account_mode=account_mode, account_id=env.account_id, ws_url=ws_url, expected_transport="v3_authorize"
        )
        return ws_url, "v3_authorize"
    if transport != "options_otp":
        raise ExecutorError(f"unsupported DERIV_WS_TRANSPORT: {transport!r}")

    url = f"{API_BASE}/trading/v1/options/accounts/{env.account_id}/otp"
    req = urllib.request.Request(
        url,
        method="POST",
        headers={
            "Deriv-App-ID": env.app_id,
            "Authorization": f"Bearer {env.pat}",
            "Content-Type": "application/json",
        },
        data=b"{}",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_payload = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        safe_body = _scrub_secret_text(re.sub(r"otp=[^&\s\"']+", "otp=[REDACTED]", body), pat=env.pat, account_id=env.account_id)[:200]
        raise DerivAPIError(f"OTP request failed: HTTP {exc.code}: {safe_body}") from None
    except urllib.error.URLError as exc:
        safe_err = _scrub_secret_text(re.sub(r"otp=[^&\s\"']+", "otp=[REDACTED]", str(exc)), pat=env.pat, account_id=env.account_id)[:200]
        raise DerivAPIError(f"OTP request failed: {safe_err}") from None
    try:
        payload = strict_json_loads_wire(raw_payload)
    except Exception:
        raise DerivAPIError("OTP response malformed JSON") from None

    data = payload.get("data", payload) if isinstance(payload, dict) else {}
    ws_url = data.get("url") or data.get("websocket_url") if isinstance(data, dict) else None
    if not isinstance(ws_url, str) or not ws_url.startswith("wss://"):
        raise DerivAPIError("OTP response missing wss:// URL")
    validate_account_mode(
        account_mode=account_mode, account_id=env.account_id, ws_url=ws_url, expected_transport="options_otp"
    )
    return ws_url, "options_otp"


# ---------------------------------------------------------------------------
# Account-Bound v3 SQLite Queue, Read-Only vs Writable PRAGMAs & Adoption (spec §3.4)
# ---------------------------------------------------------------------------

V3_SIGNALS_DDL = """
CREATE TABLE sota_signals (
    signal_id TEXT PRIMARY KEY,
    book_id TEXT NOT NULL,
    pair TEXT NOT NULL,
    horizon_minutes INTEGER NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('UP','DOWN','NEUTRAL')),
    lane TEXT NOT NULL DEFAULT 'wall',
    offset_id INTEGER NOT NULL DEFAULT 0,
    signal_close_utc TEXT NOT NULL,
    effective_floor REAL NOT NULL,
    calibrated_win_prob REAL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'queued','buy_intent','buy_unknown','bought',
        'buy_refused_pre_send','rejected','expired','cancelled'
    )),
    proposal_id TEXT,
    contract_id TEXT,
    reason TEXT,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    UNIQUE(book_id, pair, horizon_minutes, side, lane, offset_id, signal_close_utc)
)
"""

V3_CONTRACTS_DDL = """
CREATE TABLE sota_contracts (
    contract_id TEXT PRIMARY KEY,
    signal_id TEXT NOT NULL UNIQUE REFERENCES sota_signals(signal_id),
    book_id TEXT NOT NULL,
    book_content_id TEXT,
    account_id TEXT NOT NULL,
    account_mode TEXT NOT NULL CHECK(account_mode IN ('demo','live')),
    pair TEXT NOT NULL,
    horizon_minutes INTEGER NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('UP','DOWN')),
    contract_family TEXT NOT NULL DEFAULT 'risefall',
    is_migrated_legacy INTEGER NOT NULL DEFAULT 0 CHECK(is_migrated_legacy IN (0,1)),
    cost_unknown INTEGER NOT NULL DEFAULT 0 CHECK(cost_unknown IN (0,1)),
    buy_price_cents INTEGER CHECK(buy_price_cents IS NULL OR buy_price_cents > 0),
    payout_cents INTEGER CHECK(payout_cents IS NULL OR payout_cents > 0),
    sell_price_cents INTEGER CHECK(sell_price_cents IS NULL OR sell_price_cents >= 0),
    profit_cents INTEGER,
    stake_authoritative INTEGER NOT NULL DEFAULT 0 CHECK(stake_authoritative IN (0,1)),
    venue_start_epoch INTEGER,
    venue_end_epoch INTEGER,
    venue_terminal_status TEXT,
    venue_underlying_symbol TEXT,
    venue_contract_type TEXT,
    signal_close_utc TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('open','unknown','won','lost','sold','cancelled','expired')),
    proposal_id TEXT,
    expected_expiry_utc TEXT,
    raw_hash TEXT,
    sell_ack_cents INTEGER,
    opened_utc TEXT NOT NULL,
    closed_utc TEXT,
    updated_utc TEXT NOT NULL,
    CHECK(is_migrated_legacy = 1 OR (book_content_id IS NOT NULL AND length(book_content_id) > 0)),
    CHECK(status != 'expired' OR is_migrated_legacy = 1),
    CHECK(
        status NOT IN ('won','lost','sold')
        OR (
            cost_unknown = 0
            AND buy_price_cents IS NOT NULL
            AND sell_price_cents IS NOT NULL
            AND profit_cents IS NOT NULL
            AND (sell_price_cents - buy_price_cents) = profit_cents
        )
    )
)
"""

V3_RISK_STATE_DDL = """
CREATE TABLE sota_risk_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_utc TEXT NOT NULL
)
"""


def open_sota_queue_readonly(db_path: Path) -> sqlite3.Connection:
    """Open SQLite source strictly read-only without ANY writable PRAGMAs (zero file mutations)."""
    p = Path(db_path)
    if not p.is_file() or p.is_symlink():
        raise ExecutorError(f"missing or symlinked SQLite file: {p}")
    conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def _configure_writable_pragmas_outside_txn(conn: sqlite3.Connection) -> None:
    """Configure and assert writable SQLite 3.45.1 PRAGMAs OUTSIDE any transaction (spec §3.4)."""
    if conn.in_transaction:
        raise ExecutorError("writable PRAGMAs must be configured outside BEGIN")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    fk = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    if fk != 1:
        raise ExecutorError(f"PRAGMA foreign_keys did not become 1 (got {fk})")
    jm = str(conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower()
    if jm != "wal":
        raise ExecutorError(f"PRAGMA journal_mode did not become 'wal' (got {jm!r})")
    conn.execute("PRAGMA synchronous=FULL")


def create_v3_queue_schema_atomic(
    conn: sqlite3.Connection,
    *,
    account_id: str,
    account_mode: str = "demo",
    reason: str = "first_use",
) -> None:
    """Create full v3 DDL + queue_account_binding + user_version=3 inside ONE BEGIN IMMEDIATE (zero executescript)."""
    if conn.in_transaction:
        raise ExecutorError("cannot start v3 DDL transaction while already in transaction")
    now = utc_iso()
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(V3_SIGNALS_DDL)
        conn.execute(V3_CONTRACTS_DDL)
        conn.execute(V3_RISK_STATE_DDL)
        binding = {
            "account_id": account_id,
            "account_mode": account_mode,
            "bound_utc": now,
            "reason": reason,
            "schema_version": 3,
        }
        conn.execute(
            "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('queue_account_binding', ?, ?)",
            (json.dumps(binding, sort_keys=True), now),
        )
        conn.execute("PRAGMA user_version = 3")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def verify_v3_queue_binding(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_account_mode: str = "demo",
) -> dict[str, Any]:
    uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if uv != 3:
        raise ExecutorError(f"queue DB is not bound v3 (user_version={uv})")
    row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key='queue_account_binding'").fetchone()
    if row is None:
        raise ExecutorError("v3 queue missing queue_account_binding")
    binding = json.loads(str(row[0]))
    if binding.get("account_id") != expected_account_id or str(binding.get("account_mode") or "").lower() != expected_account_mode.lower():
        raw_mode = str(binding.get("account_mode") or "").lower()
        safe_mode = raw_mode if raw_mode in ("demo", "live") else "<invalid>"
        raise ExecutorError(
            f"queue account binding mismatch: got=({redact_account_id(str(binding.get('account_id') or ''))}, {safe_mode!r}) "
            f"!= expected=({redact_account_id(expected_account_id)}, {expected_account_mode!r})"
        )
    return binding


def connect_sota_queue_v3(
    db_path: Path,
    *,
    expected_account_id: str,
    expected_account_mode: str = "demo",
) -> sqlite3.Connection:
    """Open an already-bound writable v3 queue with PRAGMAs asserted outside BEGIN."""
    p = Path(db_path)
    if not p.is_file() or p.is_symlink():
        raise ExecutorError(f"missing or symlinked v3 queue DB: {p}")
    conn = sqlite3.connect(str(p), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        _configure_writable_pragmas_outside_txn(conn)
        verify_v3_queue_binding(conn, expected_account_id=expected_account_id, expected_account_mode=expected_account_mode)
        return conn
    except Exception:
        conn.close()
        raise


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def _is_empty_predecessor_db(conn: sqlite3.Connection) -> bool:
    uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if uv != 0:
        return False
    tables = _table_names(conn) - {"sqlite_sequence"}
    if not tables:
        return True
    for t in tables:
        if int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) > 0:
            return False
    return True


def _validate_first_use_record(
    first_use_record_path: Path,
    *,
    account_id: str,
    account_mode: str,
    rcpt_obj: dict[str, Any],
) -> dict[str, Any]:
    fur_p = Path(first_use_record_path)
    if _has_symlink_ancestor(fur_p) or not fur_p.is_file():
        raise ExecutorError(f"missing or symlinked first_use record JSON: {fur_p}")
    try:
        fur = strict_json_loads_wire(fur_p.read_bytes())
    except Exception:
        raise ExecutorError(f"malformed JSON in first_use record: {fur_p.name}") from None
    if not isinstance(fur, dict):
        raise ExecutorError("invalid first_use record: expected JSON object")
    for forbidden_k in ("pat", "token", "deriv_pat", "secret", "password"):
        if forbidden_k in {str(k).lower() for k in fur.keys()}:
            raise ExecutorError(f"forbidden secret key {forbidden_k!r} inside first_use record")
    allow_env_sentinel = (
        rcpt_obj.get("credential_isolation_mode") == CREDENTIAL_ISOLATION_MODE_SINGLE_HOST_MASKED
        and account_mode == "demo"
        and is_valid_demo_account_id(account_id)
    )
    fur_acct = fur.get("account_id")
    fur_acct_ok = (type(fur_acct) is str) and (
        fur_acct == account_id or (allow_env_sentinel and fur_acct == DEMO_ENV_ACCOUNT_SENTINEL)
    )
    if (
        fur.get("schema") != FIRST_USE_RECORD_SCHEMA
        or not fur_acct_ok
        or type(fur.get("account_mode")) is not str
        or fur["account_mode"].lower() != account_mode
    ):
        raise ExecutorError("invalid or mismatched first_use record")
    return fur


def init_v3_queue_first_use(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    first_use_record_path: Path,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """--init-queue --reason first_use: creates persistent 3 flocks + single-txn v3 DB (idempotent on empty v3)."""
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError("Phase 1 --init-queue requires a concrete demo account")
    rcpt_obj = validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    _validate_first_use_record(
        first_use_record_path, account_id=account_id, account_mode=account_mode, rcpt_obj=rcpt_obj
    )

    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        # Ensure persistent handoff lockfile exists (0600)
        with acquire_sota_flock(locks["handoff"], exclusive=True, nonblocking=True):
            pass
        queue_db.parent.mkdir(parents=True, exist_ok=True)
        if queue_db.exists():
            ro = open_sota_queue_readonly(queue_db)
            try:
                uv = int(ro.execute("PRAGMA user_version").fetchone()[0])
                if uv == 3:
                    verify_v3_queue_binding(ro, expected_account_id=account_id, expected_account_mode=account_mode)
                    n_sig = int(ro.execute("SELECT COUNT(*) FROM sota_signals").fetchone()[0])
                    n_con = int(ro.execute("SELECT COUNT(*) FROM sota_contracts").fetchone()[0])
                    if n_sig != 0 or n_con != 0:
                        raise ExecutorError("refusing first_use init on non-empty v3 queue")
                    return {"status": "idempotent_empty_v3", "queue_db": str(queue_db), "account_id": account_id}
                if not _is_empty_predecessor_db(ro):
                    raise ExecutorError("refusing first_use init on non-empty legacy predecessor DB; use adoption")
            finally:
                ro.close()
            # Empty user_version=0 interrupted-init state: drop any empty tables and create v3 atomically
            conn = sqlite3.connect(str(queue_db), timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                _configure_writable_pragmas_outside_txn(conn)
                tables = sorted(_table_names(conn) - {"sqlite_sequence"})
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for t in tables:
                        conn.execute(f'DROP TABLE "{t}"')
                    conn.execute(V3_SIGNALS_DDL)
                    conn.execute(V3_CONTRACTS_DDL)
                    conn.execute(V3_RISK_STATE_DDL)
                    now = utc_iso()
                    binding = {"account_id": account_id, "account_mode": account_mode, "bound_utc": now, "reason": "first_use", "schema_version": 3}
                    conn.execute(
                        "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('queue_account_binding', ?, ?)",
                        (json.dumps(binding, sort_keys=True), now),
                    )
                    conn.execute("PRAGMA user_version = 3")
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
            fsync_dir(queue_db.parent)
            return {"status": "initialized_from_empty_v0", "queue_db": str(queue_db), "account_id": account_id}

        conn = sqlite3.connect(str(queue_db), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            _configure_writable_pragmas_outside_txn(conn)
            create_v3_queue_schema_atomic(conn, account_id=account_id, account_mode=account_mode, reason="first_use")
        finally:
            conn.close()
        fsync_dir(queue_db.parent)
        return {"status": "initialized_v3", "queue_db": str(queue_db), "account_id": account_id}


def detect_predecessor_shape(conn: sqlite3.Connection) -> str:
    """Classify one of the 6 source-derived user_version==0 predecessor shapes (spec §3.4)."""
    uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if uv != 0:
        raise ExecutorError(f"predecessor must have user_version=0, got {uv}")
    tables = _table_names(conn)
    if not {"sota_signals", "sota_contracts"}.issubset(tables):
        raise ExecutorError(f"unrecognized predecessor tables: {sorted(tables)}")
    # BLOCKER #4: reject unexpected extra tables beyond known legacy queue schema!
    extra_tables = tables - {"sota_signals", "sota_contracts", "sota_risk_state", "sqlite_sequence"}
    if extra_tables:
        raise ExecutorError(f"unexpected extra tables in predecessor DB: {sorted(extra_tables)}")
    sig_sql = str(conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='sota_signals'").fetchone()[0] or "")
    con_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sota_contracts)").fetchall()}
    has_neutral = "'NEUTRAL'" in sig_sql
    has_sc = "signal_close_utc" in con_cols
    has_fam = "contract_family" in con_cols
    has_sack = "sell_ack_cents" in con_cols
    has_am = "account_mode" in con_cols
    has_bcid = "book_content_id" in con_cols
    if not has_neutral and not has_sc and not has_fam:
        return "shape1_earliest_v0"
    if not has_neutral and has_sc and not has_fam:
        return "shape2_signal_close_only"
    if has_neutral and has_fam and not has_sack:
        return "shape3_neutral_family"
    if has_neutral and has_fam and has_sack and not has_am:
        return "shape4_sell_ack_no_mode"
    if has_neutral and has_fam and has_sack and has_am and not has_bcid:
        return "shape5_cdd6475_no_bcid"
    if has_neutral and has_fam and has_sack and has_am and has_bcid:
        return "shape6_adf4ee2_latest_v0"
    raise ExecutorError(f"unrecognized predecessor column combination: {sorted(con_cols)}")


def _copy_sqlite_family_readonly(src_db: Path, dst_dir: Path) -> Path:
    """Copy canonical sqlite + optional -wal/-shm read-only into a private dir (0 bytes written to canonical)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_dir / src_db.name
    for suffix in ("", "-wal", "-shm"):
        sp = Path(f"{src_db}{suffix}")
        if sp.exists():
            if sp.is_symlink() or not sp.is_file():
                raise ExecutorError(f"non-regular sqlite family file refused: {sp}")
            dp = Path(f"{dst_db}{suffix}")
            dp.write_bytes(sp.read_bytes())
    return dst_db


def prepare_coherent_predecessor_backup(
    canonical_db: Path,
    quarantine_dir: Path,
    *,
    durable_ancestor: Path | None = None,
) -> dict[str, Any]:
    """Step 1: Take atomic coherent SQLite online backup BEFORE export without mutating canonical files."""
    if not canonical_db.is_file() or canonical_db.is_symlink():
        raise ExecutorError(f"missing or symlinked canonical predecessor DB: {canonical_db}")
    qdir = Path(quarantine_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    anc_stop = durable_ancestor if durable_ancestor is not None else Path(os.path.commonpath([str(qdir.resolve()), str(canonical_db.parent.resolve())]))
    backup_path = qdir / "predecessor_coherent_backup.sqlite"
    if backup_path.exists():
        # Verify existing backup integrity and return deterministically
        ro = open_sota_queue_readonly(backup_path)
        try:
            ic = str(ro.execute("PRAGMA integrity_check").fetchone()[0]).lower()
            if ic != "ok":
                raise ExecutorError(f"existing backup failed integrity_check: {ic}")
        finally:
            ro.close()
        raw = backup_path.read_bytes()
        fsync_file(backup_path)
        fsync_ancestry(qdir, stop_at=anc_stop)
        return {"backup_path": str(backup_path), "backup_sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

    tmp_bak = qdir / ".predecessor_coherent_backup.sqlite.tmp"
    if tmp_bak.exists():
        tmp_bak.unlink()
    # Read canonical predecessor strictly read-only into a private scratch dir first so SQLite .backup()
    # replays uncheckpointed -wal frames coherently with ZERO writes/mutations to canonical files!
    with tempfile.TemporaryDirectory(prefix=".bak_stage_", dir=qdir) as stage_td:
        staged_src = _copy_sqlite_family_readonly(canonical_db, Path(stage_td))
        src_conn = sqlite3.connect(str(staged_src), timeout=5.0, isolation_level=None)
        dst_conn = sqlite3.connect(str(tmp_bak), timeout=5.0, isolation_level=None)
        try:
            src_conn.backup(dst_conn)
            ic = str(dst_conn.execute("PRAGMA integrity_check").fetchone()[0]).lower()
            if ic != "ok":
                raise ExecutorError(f"coherent backup failed integrity_check: {ic}")
            dst_conn.close()
            dst_conn = None  # type: ignore[assignment]
        finally:
            src_conn.close()
            if dst_conn is not None:
                dst_conn.close()
    fsync_file(tmp_bak)
    rename_noreplace(tmp_bak, backup_path)
    fsync_ancestry(qdir, stop_at=anc_stop)
    raw = backup_path.read_bytes()
    return {"backup_path": str(backup_path), "backup_sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _read_predecessor_snapshot_rows(conn: sqlite3.Connection) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    shape = detect_predecessor_shape(conn)
    sigs = [dict(r) for r in conn.execute("SELECT * FROM sota_signals ORDER BY signal_id ASC").fetchall()]
    cons = [dict(r) for r in conn.execute("SELECT * FROM sota_contracts ORDER BY contract_id ASC").fetchall()]
    # Refuse undrained states and legacy contract 'NEUTRAL'
    for s in sigs:
        if str(s.get("status") or "") in ("buy_intent", "buy_unknown"):
            raise ExecutorError(f"undrained signal {s.get('signal_id')!r} with status={s.get('status')!r}")
    for c in cons:
        if str(c.get("status") or "") in ("open", "unknown"):
            raise ExecutorError(f"undrained contract {c.get('contract_id')!r} with status={c.get('status')!r}")
        if str(c.get("side") or "").upper() == "NEUTRAL":
            raise ExecutorError(f"contract {c.get('contract_id')!r} has disallowed side='NEUTRAL'")
    return shape, sigs, cons


def export_legacy_ownership_preimage(quarantine_dir: Path) -> dict[str, Any]:
    """Step 2: Read strictly read-only prepared coherent backup (0 bytes written to source)."""
    backup_path = Path(quarantine_dir) / "predecessor_coherent_backup.sqlite"
    if not backup_path.is_file() or backup_path.is_symlink():
        raise ExecutorError(f"prepared coherent backup missing: {backup_path}")
    b_sha = hashlib.sha256(backup_path.read_bytes()).hexdigest()
    ro = open_sota_queue_readonly(backup_path)
    try:
        shape, _, cons = _read_predecessor_snapshot_rows(ro)
    finally:
        ro.close()
    contracts_map = [
        {
            "contract_id": str(c["contract_id"]),
            "signal_id": str(c["signal_id"]),
            "book_id": str(c["book_id"]),
            "pair": str(c["pair"]).upper(),
            "horizon_minutes": int(c["horizon_minutes"]),
            "side": str(c["side"]).upper(),
            "status": str(c["status"]),
            "buy_price_cents": int(c["buy_price_cents"]),
            "sell_price_cents": int(c["sell_price_cents"]),
            "profit_cents": int(c["profit_cents"]),
        }
        for c in cons
    ]
    return {"backup_sha256": b_sha, "shape": shape, "contracts": contracts_map}


def _file_fingerprint(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    if p.is_symlink() or not p.is_file():
        raise ExecutorError(f"non-regular predecessor file refused: {p}")
    raw = p.read_bytes()
    return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _canonical_committed_signature(db_path: Path) -> str:
    """Deterministic digest of full sqlite_master DDL + all committed rows from a predecessor DB (read-only snapshot)."""
    with tempfile.TemporaryDirectory(prefix="sota_sig_") as td:
        staged = _copy_sqlite_family_readonly(db_path, Path(td))
        conn = sqlite3.connect(str(staged), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            shape, sigs, cons = _read_predecessor_snapshot_rows(conn)
            ddl = [
                (str(r[0]), str(r[1]), str(r[2] or ""))
                for r in conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type ASC, name ASC").fetchall()
            ]
            risk_rows = (
                [dict(r) for r in conn.execute("SELECT * FROM sota_risk_state ORDER BY key ASC").fetchall()]
                if "sota_risk_state" in _table_names(conn)
                else []
            )
            payload = {"shape": shape, "ddl": ddl, "signals": sigs, "contracts": cons, "risk_state": risk_rows}
            return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        finally:
            conn.close()


_LEGACY_SIGNAL_STATUS_MAP: dict[str, str] = {
    "queued": "queued",
    "claimed": "cancelled",
    "bought": "bought",
    "contract_closed": "bought",
    "terminal_skip": "rejected",
    "buy_blocked_risk": "rejected",
    "signal_expired": "expired",
}


def adopt_legacy_account(
    *,
    canonical_db: Path,
    quarantine_dir: Path,
    staged_v3_dir: Path,
    ownership_proof_path: Path,
    receipt_path: Path,
    account_id: str,
    account_mode: str = "demo",
    pw_home: Path | None = None,
    durable_ancestor: Path | None = None,
    crash_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Steps 3 & 4: Intent-first crash-safe 6-shape predecessor adoption (spec §3.4 + B5 + B6 + D3 + B4)."""
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError("Phase 1 adoption requires a concrete demo account")
    # B5: Receipt & credential isolation verified FIRST!
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )

    qdir = Path(quarantine_dir)
    sdir = Path(staged_v3_dir)
    backup_path = qdir / "predecessor_coherent_backup.sqlite"
    if not backup_path.is_file() or backup_path.is_symlink():
        raise ExecutorError(f"missing prepared coherent backup: {backup_path}")
    backup_sha = hashlib.sha256(backup_path.read_bytes()).hexdigest()

    # Authenticate venue ownership proof (backup_sha256 + 1-to-1 contract_ownership_records bijection)
    proof_p = Path(ownership_proof_path)
    if not proof_p.is_file() or proof_p.is_symlink():
        raise ExecutorError(f"missing ownership proof JSON: {proof_p}")
    proof = strict_json_loads_wire(proof_p.read_bytes())
    if proof.get("backup_sha256") != backup_sha or proof.get("account_id") != account_id:
        raise ExecutorError("ownership proof backup_sha256 or account_id mismatch")
    proof_recs = proof.get("contract_ownership_records")
    if not isinstance(proof_recs, list):
        raise ExecutorError("ownership proof missing contract_ownership_records list")

    ro_bak = open_sota_queue_readonly(backup_path)
    try:
        shape, bak_sigs, bak_cons = _read_predecessor_snapshot_rows(ro_bak)
    finally:
        ro_bak.close()

    proof_cids = [str(r.get("contract_id") or "") for r in proof_recs]
    if len(set(proof_cids)) != len(proof_cids):
        raise ExecutorError("duplicate contract_id in ownership proof")
    bak_cids = [str(c["contract_id"]) for c in bak_cons]
    if set(proof_cids) != set(bak_cids):
        raise ExecutorError(f"ownership proof bijection failed (proof={len(proof_cids)} vs backup={len(bak_cids)})")
    for rec in proof_recs:
        if rec.get("account_id") != account_id or rec.get("verified_against_venue") is not True:
            raise ExecutorError(f"unverified ownership proof record: {rec!r}")

    locks = canonical_sota_lock_paths(canonical_db, pw_home=pw_home)
    intent_path = sdir / "install_intent.json"
    staged_db_path = sdir / "staged_v3.sqlite"
    wal_p = Path(f"{canonical_db}-wal")
    shm_p = Path(f"{canonical_db}-shm")

    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        with acquire_sota_flock(locks["handoff"], exclusive=True, nonblocking=True):
            pass

        def _finish_install_from_intent(intent: dict[str, Any]) -> dict[str, Any]:
            if intent.get("backup_sha256") != backup_sha or intent.get("staged_v3_user_version") != 3:
                raise ExecutorError("install_intent.json backup_sha256 or user_version mismatch")
            want_v3_sha = str(intent["staged_v3_sha256"])

            # Step 4(a) (D3): Inspect canonical main file FIRST — recognize exact installed SINGLE-FILE v3
            # ONLY when canonical matches staged_v3_sha256 AND user_version==3 AND BOTH -wal/-shm are absent!
            if canonical_db.exists():
                if canonical_db.is_symlink() or not canonical_db.is_file():
                    raise ExecutorError("canonical DB path is not a regular file; holding without unlinking")
                cur_sha = hashlib.sha256(canonical_db.read_bytes()).hexdigest()
                if cur_sha == want_v3_sha:
                    # Verify user_version == 3 read-only
                    ro_c = open_sota_queue_readonly(canonical_db)
                    try:
                        uv_c = int(ro_c.execute("PRAGMA user_version").fetchone()[0])
                    finally:
                        ro_c.close()
                    if uv_c != 3:
                        raise ExecutorError(f"canonical file matches sha but user_version={uv_c} != 3; holding")
                    # D3: Hold on ANY unexpected sidecar without unlinking the v3!
                    if wal_p.exists() or shm_p.exists():
                        raise ExecutorError(
                            "unexpected canonical -wal/-shm sidecar coexists with installed v3; holding without unlinking v3"
                        )
                    # D3: Re-fsync BOTH rename directories before reporting completion!
                    fsync_dir(sdir)
                    fsync_dir(canonical_db.parent)
                    return {
                        "status": "adopted_installed_v3_verified",
                        "queue_db": str(canonical_db),
                        "staged_v3_sha256": want_v3_sha,
                        "shape": shape,
                    }

            # Step 4(b) (B4 + D3 + BLOCKER #4): Validate same-filesystem rename feasibility BEFORE any canonical unlink!
            if not sdir.is_dir() or os.stat(sdir).st_dev != os.stat(canonical_db.parent).st_dev:
                raise ExecutorError(
                    f"staged_v3_dir ({sdir}) is not on the same filesystem as canonical queue ({canonical_db.parent}); refusing EXDEV before unlinking"
                )
            anc_q = durable_ancestor if durable_ancestor is not None else Path(os.path.commonpath([str(qdir.resolve()), str(canonical_db.parent.resolve())]))
            anc_s = durable_ancestor if durable_ancestor is not None else Path(os.path.commonpath([str(sdir.resolve()), str(canonical_db.parent.resolve())]))
            fsync_file(backup_path)
            fsync_ancestry(qdir, stop_at=anc_q)
            fsync_file(intent_path)
            fsync_ancestry(sdir, stop_at=anc_s)

            # Authenticate finalized staged v3 file before touching ANY canonical file
            if not staged_db_path.is_file() or staged_db_path.is_symlink():
                raise ExecutorError(f"staged v3 file missing during recovery: {staged_db_path}")
            if Path(f"{staged_db_path}-wal").exists() or Path(f"{staged_db_path}-shm").exists():
                raise ExecutorError("staged v3 file is not single-file (sidecars present)")
            if hashlib.sha256(staged_db_path.read_bytes()).hexdigest() != want_v3_sha:
                raise ExecutorError("staged v3 file digest mismatch vs install_intent.json; holding")

            # Authenticate EVERY remaining canonical predecessor file against install_intent.predecessor_files!
            pred_map = intent["predecessor_files"]
            targets = [("sqlite", canonical_db), ("wal", wal_p), ("shm", shm_p)]
            to_unlink: list[Path] = []
            for key, path_t in targets:
                if not path_t.exists():
                    continue
                exp_fp = pred_map.get(key)
                if exp_fp is None:
                    raise ExecutorError(f"unexpected canonical file {path_t} absent from install_intent; holding")
                got_fp = _file_fingerprint(path_t)
                if got_fp != exp_fp:
                    raise ExecutorError(f"unknown/modified canonical file {path_t} != install_intent; holding without unlinking")
                to_unlink.append(path_t)

            # Remove ONLY authenticated remaining predecessor files
            for idx_u, path_u in enumerate(to_unlink):
                path_u.unlink()
                if crash_hook is not None and idx_u == 0:
                    crash_hook("mid_canonical_removal")
            for _, path_t in targets:
                if path_t.exists():
                    raise ExecutorError(f"canonical predecessor name still exists after unlink: {path_t}")

            # D3: Fsync deriv_data/runtime/ to make predecessor removals durable BEFORE installing v3!
            fsync_dir(canonical_db.parent)
            if crash_hook is not None:
                crash_hook("after_sync_predecessor_removals")

            # Install finalized single-file v3 via atomic renameat2(RENAME_NOREPLACE)
            rename_noreplace(staged_db_path, canonical_db)
            if crash_hook is not None:
                crash_hook("after_rename_before_dir_fsync")
            fsync_dir(sdir)
            fsync_dir(canonical_db.parent)
            return {
                "status": "adopted_v3_installed",
                "queue_db": str(canonical_db),
                "staged_v3_sha256": want_v3_sha,
                "shape": shape,
            }

        # B5: FIRST check whether install_intent.json already exists — dispatch recovery BEFORE fresh predecessor check!
        if intent_path.is_file():
            existing_intent = strict_json_loads_wire(intent_path.read_bytes())
            return _finish_install_from_intent(existing_intent)

        # Fresh adoption path: compare canonical committed schema & rows against prepared backup
        if not canonical_db.is_file():
            raise ExecutorError(f"fresh adoption requires existing canonical predecessor DB: {canonical_db}")
        if _canonical_committed_signature(canonical_db) != _canonical_committed_signature(backup_path):
            raise ExecutorError("canonical predecessor drifted from prepared coherent backup; refusing adoption")

        # Stage new v3 DB inside same-filesystem staged_v3_dir (BLOCKER #4: check st_dev before staging!)
        sdir.mkdir(parents=True, exist_ok=True)
        if os.stat(sdir).st_dev != os.stat(canonical_db.parent).st_dev:
            raise ExecutorError(
                f"staged_v3_dir ({sdir}) must reside on the same filesystem as canonical queue ({canonical_db.parent})"
            )
        if staged_db_path.exists():
            staged_db_path.unlink()
        for sc in (Path(f"{staged_db_path}-wal"), Path(f"{staged_db_path}-shm")):
            if sc.exists():
                sc.unlink()

        sig_by_id = {str(s["signal_id"]): s for s in bak_sigs}
        now = utc_iso()
        s_conn = sqlite3.connect(str(staged_db_path), timeout=5.0, isolation_level=None)
        s_conn.row_factory = sqlite3.Row
        try:
            _configure_writable_pragmas_outside_txn(s_conn)
            s_conn.execute("BEGIN IMMEDIATE")
            try:
                s_conn.execute(V3_SIGNALS_DDL)
                s_conn.execute(V3_CONTRACTS_DDL)
                s_conn.execute(V3_RISK_STATE_DDL)
                binding = {
                    "account_id": account_id,
                    "account_mode": account_mode,
                    "bound_utc": now,
                    "reason": f"adopted_{shape}",
                    "backup_sha256": backup_sha,
                    "schema_version": 3,
                }
                s_conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('queue_account_binding', ?, ?)",
                    (json.dumps(binding, sort_keys=True), now),
                )
                for s in bak_sigs:
                    old_st = str(s["status"])
                    if old_st not in _LEGACY_SIGNAL_STATUS_MAP:
                        raise ExecutorError(f"unmapped legacy signal status {old_st!r}")
                    new_st = _LEGACY_SIGNAL_STATUS_MAP[old_st]
                    s_conn.execute(
                        """
                        INSERT INTO sota_signals (
                            signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                            signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                            status, proposal_id, contract_id, reason, created_utc, updated_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)
                        """,
                        (
                            str(s["signal_id"]),
                            str(s["book_id"]),
                            str(s["pair"]).upper(),
                            int(s["horizon_minutes"]),
                            str(s["side"]).upper(),
                            str(s.get("lane") or "wall"),
                            int(s.get("offset_id") or 0),
                            str(s["signal_close_utc"]),
                            float(s["effective_floor"]),
                            float(s["calibrated_win_prob"]) if s.get("calibrated_win_prob") is not None else None,
                            str(s["payload_json"]),
                            new_st,
                            s.get("reason"),
                            str(s["created_utc"]),
                            str(s["updated_utc"]),
                        ),
                    )
                for c in bak_cons:
                    st_c = str(c["status"])
                    if st_c not in TERMINAL_CONTRACT_STATUSES:
                        raise ExecutorError(f"non-terminal legacy contract status {st_c!r}")
                    fam = str(c.get("contract_family") or "risefall")
                    # B6: For proven migrated multiplier history ONLY, map no-fixed-payout sentinel payout_cents=0 -> NULL!
                    raw_pay = c.get("payout_cents")
                    if fam == "multiplier" and raw_pay is not None and int(raw_pay) == 0:
                        pay_c: int | None = None
                    elif raw_pay is None:
                        pay_c = None
                    else:
                        pay_c = int(raw_pay)
                        if pay_c <= 0:
                            raise ExecutorError(f"non-multiplier contract {c['contract_id']!r} has invalid payout_cents={pay_c}")

                    # B6: Backfill absent or NULL legacy contract signal_close_utc from linked legacy signal!
                    linked_sig = sig_by_id.get(str(c["signal_id"]))
                    raw_c_sc = c.get("signal_close_utc")
                    sig_sc = str(linked_sig["signal_close_utc"]) if linked_sig is not None else None
                    if raw_c_sc is None or str(raw_c_sc).strip() == "":
                        if not sig_sc:
                            raise ExecutorError(f"contract {c['contract_id']!r} missing signal_close_utc and linked signal clock")
                        sc_utc = sig_sc
                    else:
                        sc_utc = str(raw_c_sc)
                        if sig_sc and sig_sc != sc_utc:
                            raise ExecutorError(f"contract {c['contract_id']!r} signal_close_utc conflicts with linked signal")

                    bcid = str(c["book_content_id"]).strip() if c.get("book_content_id") else None
                    if bcid == "":
                        bcid = None
                    s_conn.execute(
                        """
                        INSERT INTO sota_contracts (
                            contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                            pair, horizon_minutes, side, contract_family, is_migrated_legacy,
                            cost_unknown, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                            stake_authoritative, venue_start_epoch, venue_end_epoch, venue_terminal_status,
                            venue_underlying_symbol, venue_contract_type, signal_close_utc, status,
                            proposal_id, expected_expiry_utc, raw_hash, sell_ack_cents,
                            opened_utc, closed_utc, updated_utc
                        ) VALUES (
                            ?, ?, ?, ?, ?, 'demo', ?, ?, ?, ?, 1,
                            0, ?, ?, ?, ?, 0, NULL, NULL, NULL,
                            NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            str(c["contract_id"]),
                            str(c["signal_id"]),
                            str(c["book_id"]),
                            bcid,
                            account_id,
                            str(c["pair"]).upper(),
                            int(c["horizon_minutes"]),
                            str(c["side"]).upper(),
                            fam,
                            int(c["buy_price_cents"]),
                            pay_c,
                            int(c["sell_price_cents"]),
                            int(c["profit_cents"]),
                            sc_utc,
                            st_c,
                            str(c.get("proposal_id") or ""),
                            c.get("expected_expiry_utc"),
                            c.get("raw_hash"),
                            c.get("sell_ack_cents"),
                            str(c["opened_utc"]),
                            c.get("closed_utc"),
                            now,
                        ),
                    )
                s_conn.execute("PRAGMA user_version = 3")
                s_conn.execute("COMMIT")
            except Exception:
                s_conn.execute("ROLLBACK")
                raise

            # Finalize staged v3 into ONE single file (checkpoint TRUNCATE, DELETE journal mode, integrity + FK checks)
            s_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            s_conn.execute("PRAGMA journal_mode=DELETE")
            ic = str(s_conn.execute("PRAGMA integrity_check").fetchone()[0]).lower()
            if ic != "ok":
                raise ExecutorError(f"staged v3 failed integrity_check: {ic}")
            fk_errs = s_conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_errs:
                raise ExecutorError(f"staged v3 failed foreign_key_check: {fk_errs[:5]}")
        finally:
            s_conn.close()

        if Path(f"{staged_db_path}-wal").exists() or Path(f"{staged_db_path}-shm").exists():
            raise ExecutorError("staged v3 still has -wal/-shm sidecars after finalization")
        fsync_file(staged_db_path)
        staged_sha = hashlib.sha256(staged_db_path.read_bytes()).hexdigest()

        # Persist dual-digest install_intent.json BEFORE unlinking any canonical name!
        intent = {
            "schema": "sota-v3-install-intent/v1",
            "backup_sha256": backup_sha,
            "predecessor_files": {
                "sqlite": _file_fingerprint(canonical_db),
                "wal": _file_fingerprint(wal_p),
                "shm": _file_fingerprint(shm_p),
            },
            "staged_v3_sha256": staged_sha,
            "staged_v3_user_version": 3,
        }
        atomic_write_file_bytes(intent_path, (json.dumps(intent, indent=2, sort_keys=True) + "\n").encode("utf-8"), sync_parent=True)
        if crash_hook is not None:
            crash_hook("after_intent_before_unlink")
        return _finish_install_from_intent(intent)


# ---------------------------------------------------------------------------
# Backwards-Compatible Legacy Connect Helper (Preserves Existing Tests)
# ---------------------------------------------------------------------------


def _migrate_queue_schema_if_needed(conn: sqlite3.Connection) -> None:
    uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if uv == 3:
        return
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("BEGIN IMMEDIATE")
    try:
        sig_sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='sota_signals'"
        ).fetchone()
        con_sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='sota_contracts'"
        ).fetchone()
        need_sig = sig_sql_row is not None and "'NEUTRAL'" not in str(sig_sql_row[0] or "")
        con_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sota_contracts)").fetchall()} if con_sql_row else set()
        need_con = con_sql_row is not None and (
            "'NEUTRAL'" not in str(con_sql_row[0] or "")
            or "contract_family" not in con_cols
            or "signal_close_utc" not in con_cols
            or "sell_ack_cents" not in con_cols
            or "account_mode" not in con_cols
            or "book_content_id" not in con_cols
        )
        if not (need_sig or need_con):
            conn.execute("COMMIT")
            return
        if need_sig:
            conn.execute(
                """
                CREATE TABLE sota_signals_v2 (
                    signal_id TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    horizon_minutes INTEGER NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('UP','DOWN','NEUTRAL')),
                    lane TEXT NOT NULL DEFAULT 'wall',
                    offset_id INTEGER NOT NULL DEFAULT 0,
                    signal_close_utc TEXT NOT NULL,
                    effective_floor REAL NOT NULL,
                    calibrated_win_prob REAL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'queued','claimed','buy_intent','bought','contract_closed',
                        'terminal_skip','signal_expired','buy_blocked_risk','buy_unknown',
                        'buy_refused_pre_send','rejected','expired','cancelled'
                    )),
                    reason TEXT,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    UNIQUE(book_id, pair, horizon_minutes, side, lane, offset_id, signal_close_utc)
                )
                """
            )
            conn.execute(
                """
                INSERT INTO sota_signals_v2 (
                    signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                    signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                    status, reason, created_utc, updated_utc
                )
                SELECT signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                       signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                       status, reason, created_utc, updated_utc
                FROM sota_signals
                """
            )
            conn.execute("DROP TABLE sota_signals")
            conn.execute("ALTER TABLE sota_signals_v2 RENAME TO sota_signals")
        if need_con:
            sig_close_expr = "signal_close_utc" if "signal_close_utc" in con_cols else "NULL"
            fam_expr = "contract_family" if "contract_family" in con_cols else "'risefall'"
            sack_expr = "sell_ack_cents" if "sell_ack_cents" in con_cols else "NULL"
            am_expr = "account_mode" if "account_mode" in con_cols else "'demo'"
            bcid_expr = "book_content_id" if "book_content_id" in con_cols else "NULL"
            conn.execute(
                """
                CREATE TABLE sota_contracts_v2 (
                    contract_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL UNIQUE REFERENCES sota_signals(signal_id),
                    book_id TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    horizon_minutes INTEGER NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('UP','DOWN','NEUTRAL')),
                    proposal_id TEXT NOT NULL,
                    buy_price_cents INTEGER NOT NULL,
                    payout_cents INTEGER NOT NULL,
                    sell_price_cents INTEGER NOT NULL DEFAULT 0,
                    profit_cents INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL CHECK (status IN ('open','won','lost','sold','expired','cancelled','unknown')),
                    opened_utc TEXT NOT NULL,
                    expected_expiry_utc TEXT NOT NULL,
                    closed_utc TEXT,
                    raw_hash TEXT NOT NULL,
                    signal_close_utc TEXT,
                    contract_family TEXT NOT NULL DEFAULT 'risefall',
                    sell_ack_cents INTEGER DEFAULT NULL,
                    account_mode TEXT NOT NULL DEFAULT 'demo',
                    book_content_id TEXT DEFAULT NULL
                )
                """
            )
            conn.execute(
                f"""
                INSERT INTO sota_contracts_v2 (
                    contract_id, signal_id, book_id, pair, horizon_minutes, side,
                    proposal_id, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                    status, opened_utc, expected_expiry_utc, closed_utc, raw_hash,
                    signal_close_utc, contract_family, sell_ack_cents, account_mode, book_content_id
                )
                SELECT contract_id, signal_id, book_id, pair, horizon_minutes, side,
                       proposal_id, buy_price_cents, payout_cents, sell_price_cents, profit_cents,
                       status, opened_utc, expected_expiry_utc, closed_utc, raw_hash,
                       {sig_close_expr}, {fam_expr}, {sack_expr}, {am_expr}, {bcid_expr}
                FROM sota_contracts
                """
            )
            conn.execute("DROP TABLE sota_contracts")
            conn.execute("ALTER TABLE sota_contracts_v2 RENAME TO sota_contracts")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def connect_sota_queue(db_path: Path) -> sqlite3.Connection:
    """Connect to existing v3 or legacy test queue (PRAGMAs configured outside BEGIN, zero executescript)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    _configure_writable_pragmas_outside_txn(conn)
    uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if uv == 3:
        return conn
    _migrate_queue_schema_if_needed(conn)
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sota_signals (
                signal_id TEXT PRIMARY KEY,
                book_id TEXT NOT NULL,
                pair TEXT NOT NULL,
                horizon_minutes INTEGER NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('UP','DOWN','NEUTRAL')),
                lane TEXT NOT NULL DEFAULT 'wall',
                offset_id INTEGER NOT NULL DEFAULT 0,
                signal_close_utc TEXT NOT NULL,
                effective_floor REAL NOT NULL,
                calibrated_win_prob REAL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN (
                    'queued','claimed','buy_intent','bought','contract_closed',
                    'terminal_skip','signal_expired','buy_blocked_risk','buy_unknown',
                    'buy_refused_pre_send','rejected','expired','cancelled'
                )),
                reason TEXT,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                UNIQUE(book_id, pair, horizon_minutes, side, lane, offset_id, signal_close_utc)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sota_contracts (
                contract_id TEXT PRIMARY KEY,
                signal_id TEXT NOT NULL UNIQUE REFERENCES sota_signals(signal_id),
                book_id TEXT NOT NULL,
                pair TEXT NOT NULL,
                horizon_minutes INTEGER NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('UP','DOWN','NEUTRAL')),
                proposal_id TEXT NOT NULL,
                buy_price_cents INTEGER NOT NULL,
                payout_cents INTEGER NOT NULL,
                sell_price_cents INTEGER NOT NULL DEFAULT 0,
                profit_cents INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK (status IN ('open','won','lost','sold','expired','cancelled','unknown')),
                opened_utc TEXT NOT NULL,
                expected_expiry_utc TEXT NOT NULL,
                closed_utc TEXT,
                raw_hash TEXT NOT NULL,
                signal_close_utc TEXT,
                contract_family TEXT NOT NULL DEFAULT 'risefall',
                sell_ack_cents INTEGER DEFAULT NULL,
                account_mode TEXT NOT NULL DEFAULT 'demo',
                book_content_id TEXT DEFAULT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sota_risk_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            )
            """
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return conn


def sota_signal_id(signal: dict[str, Any]) -> str:
    parts = [
        str(signal["book_id"]),
        str(signal["pair"]).upper(),
        str(int(signal["horizon_minutes"])),
        str(signal["side"]).upper(),
        str(signal.get("lane", "wall")),
        str(int(signal.get("offset_id", 0))),
        str(signal["signal_close_utc"]),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def enqueue_sota_signal(conn: sqlite3.Connection, signal: dict[str, Any]) -> tuple[bool, str]:
    sid = sota_signal_id(signal)
    now = utc_iso()
    conn.execute("BEGIN IMMEDIATE")
    try:
        exists = conn.execute("SELECT 1 FROM sota_signals WHERE signal_id=?", (sid,)).fetchone()
        if exists is not None:
            conn.execute("COMMIT")
            return False, sid
        cur = conn.execute(
            """
            INSERT INTO sota_signals (
                signal_id, book_id, pair, horizon_minutes, side, lane, offset_id,
                signal_close_utc, effective_floor, calibrated_win_prob, payload_json,
                status, created_utc, updated_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
            ON CONFLICT(book_id, pair, horizon_minutes, side, lane, offset_id, signal_close_utc) DO NOTHING
            """,
            (
                sid,
                str(signal["book_id"]),
                str(signal["pair"]).upper(),
                int(signal["horizon_minutes"]),
                str(signal["side"]).upper(),
                str(signal.get("lane", "wall")),
                int(signal.get("offset_id", 0)),
                str(signal["signal_close_utc"]),
                float(signal["effective_floor"]),
                float(signal["calibrated_win_prob"]) if signal.get("calibrated_win_prob") is not None else None,
                json.dumps(signal, sort_keys=True),
                now,
                now,
            ),
        )
        conn.execute("COMMIT")
        return cur.rowcount == 1, sid
    except Exception:
        conn.execute("ROLLBACK")
        raise


# ---------------------------------------------------------------------------
# Safety Latch, Cohort Anchor, Stale Lock & Risk Breakers (spec §§3.4-3.6)
# ---------------------------------------------------------------------------


def is_safety_latch_set(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key='phase1_safety_latch'").fetchone()
    if row is None:
        return None
    try:
        return json.loads(str(row[0]))
    except Exception:
        return {"raw": str(row[0])}


def commit_safety_latch(
    conn: sqlite3.Connection, reason: str, *, preserve_existing: bool = False, **detail: Any
) -> dict[str, Any]:
    now = utc_iso()
    val = {"latched_utc": now, "reason": str(reason), **detail}
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Recovery diagnostics must not replace an operator stop, even across concurrent writes.
        if preserve_existing and (existing := is_safety_latch_set(conn)) is not None:
            conn.execute("COMMIT")
            return existing
        conn.execute(
            """
            INSERT INTO sota_risk_state (key, value_json, updated_utc)
            VALUES ('phase1_safety_latch', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc
            """,
            (json.dumps(val, sort_keys=True), now),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return val


def request_stop_latch(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    reason: str,
    log_dir: Path | None = None,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """--request-stop-latch: works while --run is alive & even if log_dir is unwritable (LOCK_EX sota_handoff)."""
    if account_mode != "demo":
        raise ExecutorError("--request-stop-latch refuses live mode in Phase 1")
    if not str(reason or "").strip():
        raise ExecutorError("--request-stop-latch requires non-empty --reason")
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_sota_flock(locks["handoff"], exclusive=True, nonblocking=False):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            latched = commit_safety_latch(conn, reason.strip())
        finally:
            conn.close()
    # Best-effort KILL marker (must NEVER fail if log_dir is unwritable!)
    if log_dir is not None:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / "KILL").write_text(json.dumps(latched, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            pass
    return latched


def register_cohort_anchor(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    book_id: str,
    cohort_start_utc: str,
    venue_time_epoch: int,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """--register-cohort-anchor: binds registered_utc to verified venue time epoch (spec §3.5)."""
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    book = load_sota_book_any(book_id, repo_root=repo_root, allow_demo_canary=(account_mode == "demo"))
    is_rolling = isinstance(book, RollingSotaBookHandle)
    start_dt = _parse_iso_utc(cohort_start_utc)
    if start_dt is None or start_dt.microsecond != 0:
        raise ExecutorError(f"cohort_start_utc must be whole-second RFC3339 UTC, got {cohort_start_utc!r}")
    start_ep = int(start_dt.timestamp())
    reg_ep = int(venue_time_epoch)
    reg_iso = datetime.fromtimestamp(reg_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    start_iso = datetime.fromtimestamp(start_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    anchor_key = f"g6_cohort_anchor:{account_id}:{book.book_id}:{book.content_id}"
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            ex_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (anchor_key,)).fetchone()
            if ex_row is not None:
                ex = json.loads(str(ex_row[0]))
                rolling_match = (not is_rolling) or (
                    ex.get("vintage_policy") == "rotating_vintages"
                    and ex.get("policy_content_id") == book.content_id
                )
                if (
                    ex.get("cohort_start_utc") == start_iso
                    and ex.get("required_stake_cents") == 100
                    and ex.get("account_id") == account_id
                    and ex.get("book_id") == book.book_id
                    and ex.get("book_content_id") == book.content_id
                    and rolling_match
                ):
                    return {"status": "idempotent_existing_anchor", "anchor": ex}
                raise ExecutorError(f"conflicting existing cohort anchor for book={book.book_id} content_id={book.content_id}")

            if start_ep <= reg_ep:
                raise ExecutorError(f"cohort_start_utc ({start_iso}) must be strictly > verified venue time ({reg_iso})")
            unresolved = int(
                conn.execute(
                    "SELECT COUNT(*) FROM sota_signals WHERE book_id=? AND status IN ('buy_intent','buy_unknown')",
                    (book.book_id,),
                ).fetchone()[0]
            )
            if unresolved > 0:
                raise ExecutorError(f"cannot register cohort anchor while {unresolved} unresolved signals exist for {book.book_id}")
            ambig = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM sota_contracts
                    WHERE book_id=? AND (
                        status IN ('open','unknown')
                        OR (venue_start_epoch IS NOT NULL AND venue_start_epoch >= ?)
                    )
                    """,
                    (book.book_id, start_ep),
                ).fetchone()[0]
            )
            if ambig > 0:
                raise ExecutorError(f"cannot register cohort anchor with {ambig} open/unknown/cohort contracts for {book.book_id}")

            anchor: dict[str, Any] = {
                "account_id": account_id,
                "book_id": book.book_id,
                "book_content_id": book.content_id,
                "pair": book.pair,
                "horizon_minutes": book.horizon_minutes,
                "side": book.allowed_sides[0],
                "contract_family": book.contract_family,
                "cohort_start_utc": start_iso,
                "registered_utc": reg_iso,
                "required_stake_cents": 100,
            }
            if is_rolling:
                anchor["vintage_policy"] = "rotating_vintages"
                anchor["policy_content_id"] = book.content_id
                anchor["protocol_amendment"] = book.policy.protocol_amendment
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES (?, ?, ?)",
                    (anchor_key, json.dumps(anchor, sort_keys=True), reg_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return {"status": "registered", "anchor": anchor}
        finally:
            conn.close()


def validate_3book_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_3book_cohort_cutoff record (typed schema, account binding, cutoff <= sealed_utc <= now)."""
    if not isinstance(rec, dict):
        raise ExecutorError("invalid phase1_3book_cohort_cutoff: not a JSON object")
    if rec.get("schema") != "sota-3book-cohort-cutoff/v1":
        raise ExecutorError(f"invalid phase1_3book_cohort_cutoff schema: {rec.get('schema')!r}")
    if rec.get("account_id") != expected_account_id:
        raise ExecutorError("phase1_3book_cohort_cutoff account_id mismatch")
    reason = rec.get("reason")
    if type(reason) is not str or not reason.strip():
        raise ExecutorError("phase1_3book_cohort_cutoff missing non-empty reason")
    cut_ep = rec.get("cutoff_epoch")
    if type(cut_ep) is not int or cut_ep <= 0:
        raise ExecutorError("phase1_3book_cohort_cutoff invalid cutoff_epoch")
    cut_dt = _parse_iso_utc(rec.get("cutoff_utc"))
    if cut_dt is None or cut_dt.microsecond != 0 or int(cut_dt.timestamp()) != cut_ep:
        raise ExecutorError("phase1_3book_cohort_cutoff cutoff_utc mismatch")
    sealed_dt = _parse_iso_utc(rec.get("sealed_utc"))
    if sealed_dt is None:
        raise ExecutorError("phase1_3book_cohort_cutoff invalid sealed_utc")
    sealed_ep = int(sealed_dt.timestamp())
    if cut_ep > sealed_ep:
        raise ExecutorError("phase1_3book_cohort_cutoff cutoff_epoch exceeds sealed_utc")
    ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
    if sealed_ep > ref_now or cut_ep > ref_now:
        raise ExecutorError("phase1_3book_cohort_cutoff is future-dated relative to current clock")
    return rec


def assert_4book_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains a valid account-bound phase1_3book_cohort_cutoff before 4-book activation."""
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_3book_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("4book_cutover_requires_sealed_3book_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"4book_cutover_corrupt_3book_cohort_cutoff: {exc}") from exc
    return validate_3book_cohort_cutoff_record(obj, expected_account_id=expected_account_id)


def seal_3book_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the original 3-book (3/3/3) observation cutoff in sota_risk_state prior to any 4-book cutover."""
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError("--seal-3book-cohort-cutoff requires a concrete demo account")
    if not str(reason or "").strip():
        raise ExecutorError("--seal-3book-cohort-cutoff requires non-empty --reason")
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    cut_dt = _parse_iso_utc(cutoff_utc)
    if cut_dt is None or cut_dt.microsecond != 0:
        raise ExecutorError(f"cutoff_utc must be whole-second RFC3339 UTC, got {cutoff_utc!r}")
    cut_ep = int(cut_dt.timestamp())
    now_dt = utc_now().astimezone(timezone.utc)
    now_ep = int(now_dt.timestamp())
    if cut_ep > now_ep:
        raise ExecutorError(f"cutoff_utc {cutoff_utc!r} is in the future relative to sealing time")
    cut_iso = datetime.fromtimestamp(cut_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            ex = conn.execute("SELECT value_json FROM sota_risk_state WHERE key='phase1_3book_cohort_cutoff'").fetchone()
            if ex is not None:
                ex_obj = json.loads(str(ex[0]))
                validate_3book_cohort_cutoff_record(ex_obj, expected_account_id=account_id)
                if ex_obj.get("cutoff_epoch") == cut_ep:
                    return {"status": "idempotent_existing_cutoff", "cutoff": ex_obj}
                raise ExecutorError("conflicting phase1_3book_cohort_cutoff already sealed")
            unresolved = int(conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent','buy_unknown')").fetchone()[0])
            open_c = int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status IN ('open','unknown')").fetchone()[0])
            if unresolved > 0 or open_c > 0:
                raise ExecutorError(f"cannot seal 3-book cutoff while unresolved={unresolved} or open/unknown={open_c}")
            sealed_dt = utc_now().astimezone(timezone.utc)
            if cut_ep > int(sealed_dt.timestamp()):
                raise ExecutorError(f"cutoff_utc {cutoff_utc!r} exceeds sealing clock")
            rec = {
                "schema": "sota-3book-cohort-cutoff/v1",
                "account_id": account_id,
                "cutoff_utc": cut_iso,
                "cutoff_epoch": cut_ep,
                "reason": str(reason).strip(),
                "sealed_utc": utc_iso(sealed_dt),
            }
            validate_3book_cohort_cutoff_record(rec, expected_account_id=account_id)
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('phase1_3book_cohort_cutoff', ?, ?)",
                    (json.dumps(rec, sort_keys=True), rec["sealed_utc"]),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return {"status": "sealed", "cutoff": rec}
        finally:
            conn.close()


def _validate_cohort_cutoff_record(
    rec: Any,
    *,
    label: str,
    expected_schema: str,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate a durable cohort cutoff record (typed schema, account binding, cutoff <= sealed_utc <= now)."""
    if not isinstance(rec, dict):
        raise ExecutorError(f"invalid {label}: not a JSON object")
    if rec.get("schema") != expected_schema:
        raise ExecutorError(f"invalid {label} schema: {rec.get('schema')!r}")
    if rec.get("account_id") != expected_account_id:
        raise ExecutorError(f"{label} account_id mismatch")
    reason = rec.get("reason")
    if type(reason) is not str or not reason.strip():
        raise ExecutorError(f"{label} missing non-empty reason")
    cut_ep = rec.get("cutoff_epoch")
    if type(cut_ep) is not int or cut_ep <= 0:
        raise ExecutorError(f"{label} invalid cutoff_epoch")
    cut_dt = _parse_iso_utc(rec.get("cutoff_utc"))
    if cut_dt is None or cut_dt.microsecond != 0 or int(cut_dt.timestamp()) != cut_ep:
        raise ExecutorError(f"{label} cutoff_utc mismatch")
    sealed_dt = _parse_iso_utc(rec.get("sealed_utc"))
    if sealed_dt is None:
        raise ExecutorError(f"{label} invalid sealed_utc")
    sealed_ep = int(sealed_dt.timestamp())
    if cut_ep > sealed_ep:
        raise ExecutorError(f"{label} cutoff_epoch exceeds sealed_utc")
    ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
    if sealed_ep > ref_now or cut_ep > ref_now:
        raise ExecutorError(f"{label} is future-dated relative to current clock")
    return rec


def validate_4book_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_4book_cohort_cutoff record (typed schema, account binding, cutoff <= sealed_utc <= now)."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_4book_cohort_cutoff",
        expected_schema="sota-4book-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


def validate_5book_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_5book_cohort_cutoff record (typed schema, account binding, cutoff <= sealed_utc <= now)."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_5book_cohort_cutoff",
        expected_schema="sota-5book-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


def validate_6book_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_6book_cohort_cutoff record (typed schema, account binding, cutoff <= sealed_utc <= now)."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_6book_cohort_cutoff",
        expected_schema="sota-6book-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


def validate_option1_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_option1_cohort_cutoff record stored in sota_risk_state."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_option1_cohort_cutoff",
        expected_schema="sota-option1-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


def validate_option2_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_option2_cohort_cutoff record stored in sota_risk_state."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_option2_cohort_cutoff",
        expected_schema="sota-option2-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


def validate_option3a_cohort_cutoff_record(
    rec: Any,
    *,
    expected_account_id: str,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_option3a_cohort_cutoff record stored in sota_risk_state."""
    return _validate_cohort_cutoff_record(
        rec,
        label="phase1_option3a_cohort_cutoff",
        expected_schema="sota-option3a-cohort-cutoff/v1",
        expected_account_id=expected_account_id,
        now_epoch=now_epoch,
    )


PHASE1_5BOOK_ACTIVATION_KEY = "phase1_5book_activation"
PHASE1_6BOOK_ACTIVATION_KEY = "phase1_6book_activation"
PHASE1_OPTION1_ACTIVATION_KEY = "phase1_option1_activation"
PHASE1_OPTION2_ACTIVATION_KEY = "phase1_option2_activation"
PHASE1_OPTION3_ACTIVATION_KEY = "phase1_option3_activation"
PHASE1_OPTION3A_ACTIVATION_KEY = "phase1_option3a_activation"
PHASE1_OPTION4_ACTIVATION_KEY = "phase1_option4_activation"
AUDNZD_5BOOK_ID = "AUDNZD.sota_ens30_m15_up.v1"
NY_TZ_EXEC = ZoneInfo("America/New_York")
LONDON_TZ_EXEC = ZoneInfo("Europe/London")
MAX_5BOOK_SMOKE_RECEIPT_AGE_S = 3600


def _is_ny_quote_window_utc(dt_utc: datetime) -> bool:
    """True when timestamp lies inside weekday NY cash window (08:00..16:35 America/New_York)."""
    ny = dt_utc.astimezone(NY_TZ_EXEC)
    if ny.weekday() >= 5:
        return False
    mins = ny.hour * 60 + ny.minute
    return (8 * 60) <= mins <= (16 * 60 + 35)


def _is_ny_pm_session_utc(dt_utc: datetime) -> bool:
    """True when timestamp lies inside weekday NY afternoon window (>= 12:30 America/New_York)."""
    ny = dt_utc.astimezone(NY_TZ_EXEC)
    if ny.weekday() >= 5:
        return False
    return (ny.hour * 60 + ny.minute) >= (12 * 60 + 30)


def _is_london_full_session_utc(dt_utc: datetime, horizon_minutes: int) -> bool:
    """True when timestamp lies inside weekday Full London window (08:00..16:00-H Europe/London) & Deriv venue hours."""
    u = dt_utc.astimezone(timezone.utc)
    if u.weekday() >= 5 or u.hour >= 21:
        return False
    ln = u.astimezone(LONDON_TZ_EXEC)
    if ln.weekday() >= 5:
        return False
    ln_mod = ln.hour * 60 + ln.minute
    if not ((8 * 60) <= ln_mod < (16 * 60 - int(horizon_minutes))):
        return False
    return not after_last_start_cutoff_v2(u, int(horizon_minutes))


def _is_option1_ny_quote_window_utc(dt_utc: datetime) -> bool:
    """True when timestamp lies inside shared weekday NY window where 90m contracts are live (08:00..15:19 NY)."""
    ny = dt_utc.astimezone(NY_TZ_EXEC)
    if ny.weekday() >= 5:
        return False
    mins = ny.hour * 60 + ny.minute
    return (8 * 60) <= mins < (15 * 60 + 20)


def _is_option3a_live_quote_window_utc(dt_utc: datetime) -> bool:
    """Weekday quote window from London open through the shared 90m NY cutoff."""
    u = dt_utc.astimezone(timezone.utc)
    if u.weekday() >= 5 or u.hour >= 21:
        return False
    ln = u.astimezone(LONDON_TZ_EXEC)
    ny = u.astimezone(NY_TZ_EXEC)
    return (
        ln.weekday() < 5
        and ln.hour * 60 + ln.minute >= 8 * 60
        and ny.weekday() < 5
        and ny.hour * 60 + ny.minute < 15 * 60 + 20
    )


def _is_option4_live_quote_window_utc(dt_utc: datetime) -> bool:
    """Weekday FX quote window covering Tokyo Asia, Full London, and NY through the 120m rollover cutoff."""
    u = dt_utc.astimezone(timezone.utc)
    if u.weekday() >= 5 or u.hour >= 21:
        return False
    return not after_last_start_cutoff_v2(u, 120)


def _build_expected_added_books(
    books: list[Any],
    added_book_ids: tuple[str, ...],
    *,
    cutover_label: str,
) -> dict[str, dict[str, Any]]:
    by_id = {b.book_id: b for b in books}
    out: dict[str, dict[str, Any]] = {}
    for bid in added_book_ids:
        b = by_id.get(bid)
        if b is None:
            raise ExecutorError(f"{cutover_label}_cutover_missing_loaded_{bid}")
        side = str(b.allowed_sides[0]).upper()
        min_pay = float(b.min_payout_ratio if b.min_payout_ratio is not None else 1.78)
        out[bid] = {
            "content_id": str(b.content_id),
            "pair": str(b.pair).upper(),
            "horizon_minutes": int(b.horizon_minutes),
            "side": side,
            "min_payout_ratio": min_pay,
            "effective_floor": float(b.effective_floor(side)),
        }
    return out


def _build_option1_expected_added_books(books: list[Any]) -> dict[str, dict[str, Any]]:
    return _build_expected_added_books(books, OPTION1_ADDED_BOOK_IDS, cutover_label="option1")


def _build_option2_expected_added_books(books: list[Any]) -> dict[str, dict[str, Any]]:
    return _build_expected_added_books(books, OPTION2_ADDED_BOOK_IDS, cutover_label="option2")


def _build_option3_expected_added_books(books: list[Any]) -> dict[str, dict[str, Any]]:
    return _build_expected_added_books(books, OPTION3_ADDED_BOOK_IDS, cutover_label="option3")


def _build_option3a_expected_added_books(books: list[Any]) -> dict[str, dict[str, Any]]:
    return _build_expected_added_books(books, OPTION3A_ADDED_BOOK_IDS, cutover_label="option3a")


def _build_option4_expected_added_books(books: list[Any]) -> dict[str, dict[str, Any]]:
    return _build_expected_added_books(books, OPTION4_ADDED_BOOK_IDS, cutover_label="option4")


def _latest_settled_contract_close_epoch(conn: sqlite3.Connection) -> int | None:
    """Return true numeric maximum close epoch across all settled contracts in sota_contracts."""
    settled_rows = conn.execute(
        "SELECT venue_end_epoch, closed_utc FROM sota_contracts WHERE status IN ('won','lost','sold','expired','cancelled')"
    ).fetchall()
    latest_ep: int | None = None
    for ve_raw, cls_raw in settled_rows:
        if ve_raw is not None:
            ve_i = int(ve_raw)
            latest_ep = ve_i if latest_ep is None else max(latest_ep, ve_i)
        if cls_raw is not None:
            cls_dt = _parse_iso_utc(cls_raw)
            if cls_dt is not None:
                cls_ep = int(math.ceil(cls_dt.timestamp()))
                latest_ep = cls_ep if latest_ep is None else max(latest_ep, cls_ep)
    return latest_ep


def _validate_staged_activation_record(
    rec: Any,
    *,
    label: str,
    expected_schema: str,
    book_id_field: str,
    content_id_field: str,
    cutoff_epoch_field: str,
    anchor_start_field: str,
    expected_account_id: str,
    expected_book_id: str,
    expected_cut_epoch: int,
    expected_book_content_id: str,
    expected_book_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate a durable staged cutover activation record (cutoff, added book content_id, prospective anchor, fresh NY whole-cent smoke)."""
    if not isinstance(rec, dict):
        raise ExecutorError(f"invalid {label}: not a JSON object")
    if rec.get("schema") != expected_schema:
        raise ExecutorError(f"invalid {label} schema: {rec.get('schema')!r}")
    if rec.get("account_id") != expected_account_id:
        raise ExecutorError(f"{label} account_id mismatch")
    if rec.get(book_id_field) != expected_book_id:
        raise ExecutorError(f"{label} {book_id_field} mismatch: {rec.get(book_id_field)!r}")
    if rec.get(content_id_field) != expected_book_content_id:
        raise ExecutorError(f"{label} {content_id_field} mismatch vs frozen book")
    if rec.get(cutoff_epoch_field) != int(expected_cut_epoch):
        raise ExecutorError(f"{label} {cutoff_epoch_field} mismatch")
    act_dt = _parse_iso_utc(rec.get("activated_utc"))
    if act_dt is None:
        raise ExecutorError(f"{label} invalid activated_utc")
    act_ep = int(act_dt.timestamp())
    ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
    if act_ep > ref_now or act_ep < int(expected_cut_epoch):
        raise ExecutorError(f"{label} activated_utc out of order")
    anc_coh_dt = _parse_iso_utc(rec.get(anchor_start_field))
    if anc_coh_dt is None or int(anc_coh_dt.timestamp()) < int(expected_cut_epoch):
        raise ExecutorError(f"{label} anchor cohort_start_utc precedes prior cutoff")
    smoke_dt = _parse_iso_utc(rec.get("ny_smoke_captured_utc"))
    if smoke_dt is None:
        raise ExecutorError(f"{label} missing valid ny_smoke_captured_utc")
    smoke_ep = int(smoke_dt.timestamp())
    if smoke_ep > ref_now or smoke_ep > act_ep or (act_ep - smoke_ep) > MAX_5BOOK_SMOKE_RECEIPT_AGE_S or not _is_ny_quote_window_utc(smoke_dt):
        raise ExecutorError(f"{label} ny_smoke_captured_utc stale, future, or outside weekday NY session")
    smoke_sha = rec.get("ny_smoke_receipt_sha256")
    if type(smoke_sha) is not str or len(smoke_sha) != 64 or any(c not in "0123456789abcdef" for c in smoke_sha):
        raise ExecutorError(f"{label} missing valid lowercase 64-hex ny_smoke_receipt_sha256")
    smoke_ask_c = rec.get("ny_smoke_ask_cents")
    smoke_pay_c = rec.get("ny_smoke_payout_cents")
    if type(smoke_ask_c) is not int or type(smoke_pay_c) is not int or smoke_ask_c != 100 or smoke_pay_c <= smoke_ask_c:
        raise ExecutorError(f"{label} invalid whole-cent NY smoke ask/payout (must be 100c stake)")
    if Fraction(smoke_pay_c, smoke_ask_c) < Fraction("1.80"):
        raise ExecutorError(f"{label} NY smoke payout ratio below 1.80 floor")
    if not (math.isfinite(float(expected_book_effective_floor)) and 0.0 < float(expected_book_effective_floor) < 1.0):
        raise ExecutorError("invalid expected_book_effective_floor")
    if Fraction(smoke_ask_c, smoke_pay_c) >= Fraction(str(float(expected_book_effective_floor))):
        raise ExecutorError(f"{label} NY smoke breakeven does not strictly clear added book effective_floor")
    if rec.get("drained_prior_cohort_verified") is not True:
        raise ExecutorError(f"{label} missing drained_prior_cohort_verified=true")
    return rec


_STAGED_ACTIVATION_SPECS: dict[str, dict[str, Any]] = {
    "5book": {
        "stage_prefix": "5book",
        "stage_label": "5-book",
        "cli_flag": "--record-5book-activation",
        "activation_key": PHASE1_5BOOK_ACTIVATION_KEY,
        "schema": "sota-5book-activation/v1",
        "ordered_book_ids": PHASE1_5BOOK_ORDERED_BOOK_IDS,
        "added_book_id": AUDNZD_5BOOK_ID,
        "expected_pair": "AUDNZD",
        "expected_horizon_minutes": 15,
        "expected_side": "UP",
        "book_id_field": "audnzd_book_id",
        "content_id_field": "audnzd_book_content_id",
        "cutoff_epoch_field": "four_book_cutoff_epoch",
        "cutoff_utc_field": "four_book_cutoff_utc",
        "anchor_start_field": "audnzd_anchor_cohort_start_utc",
    },
    "6book": {
        "stage_prefix": "6book",
        "stage_label": "6-book",
        "cli_flag": "--record-6book-activation",
        "activation_key": PHASE1_6BOOK_ACTIVATION_KEY,
        "schema": "sota-6book-activation/v1",
        "ordered_book_ids": PHASE1_6BOOK_ORDERED_BOOK_IDS,
        "added_book_id": AUDNZD_6BOOK_ID,
        "expected_pair": "AUDNZD",
        "expected_horizon_minutes": 30,
        "expected_side": "UP",
        "book_id_field": "added_book_id",
        "content_id_field": "added_book_content_id",
        "cutoff_epoch_field": "five_book_cutoff_epoch",
        "cutoff_utc_field": "five_book_cutoff_utc",
        "anchor_start_field": "added_book_anchor_cohort_start_utc",
    },
}


def validate_5book_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut4_epoch: int,
    expected_audnzd_content_id: str,
    expected_audnzd_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_5book_activation record (cutoff, AUDNZD content_id, prospective anchor, fresh NY whole-cent smoke)."""
    sp = _STAGED_ACTIVATION_SPECS["5book"]
    return _validate_staged_activation_record(
        rec, label=sp["activation_key"], expected_schema=sp["schema"],
        book_id_field=sp["book_id_field"], content_id_field=sp["content_id_field"],
        cutoff_epoch_field=sp["cutoff_epoch_field"], anchor_start_field=sp["anchor_start_field"],
        expected_account_id=expected_account_id, expected_book_id=sp["added_book_id"],
        expected_cut_epoch=expected_cut4_epoch, expected_book_content_id=expected_audnzd_content_id,
        expected_book_effective_floor=expected_audnzd_effective_floor, now_epoch=now_epoch,
    )


def validate_6book_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut5_epoch: int,
    expected_audnzd_content_id: str,
    expected_audnzd_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate durable phase1_6book_activation record (5-book cutoff, AUDNZD 30m content_id, prospective anchor, fresh NY whole-cent smoke)."""
    sp = _STAGED_ACTIVATION_SPECS["6book"]
    return _validate_staged_activation_record(
        rec, label=sp["activation_key"], expected_schema=sp["schema"],
        book_id_field=sp["book_id_field"], content_id_field=sp["content_id_field"],
        cutoff_epoch_field=sp["cutoff_epoch_field"], anchor_start_field=sp["anchor_start_field"],
        expected_account_id=expected_account_id, expected_book_id=sp["added_book_id"],
        expected_cut_epoch=expected_cut5_epoch, expected_book_content_id=expected_audnzd_content_id,
        expected_book_effective_floor=expected_audnzd_effective_floor, now_epoch=now_epoch,
    )


def _assert_staged_cutover_activated(
    conn: sqlite3.Connection,
    *,
    stage: str,
    require_cutoff_fn: Callable[..., dict[str, Any]],
    expected_account_id: str,
    expected_book_content_id: str,
    expected_book_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    sp = _STAGED_ACTIVATION_SPECS[stage]
    stage_prefix = sp["stage_prefix"]
    activation_key = sp["activation_key"]
    anchor_start_field = sp["anchor_start_field"]
    added_book_id = sp["added_book_id"]
    cut_rec = require_cutoff_fn(conn, expected_account_id=expected_account_id)
    cut_ep = int(cut_rec["cutoff_epoch"])
    anc_key = f"g6_cohort_anchor:{expected_account_id}:{added_book_id}:{expected_book_content_id}"
    anc_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (anc_key,)).fetchone()
    if anc_row is None:
        raise ExecutorError(f"{stage_prefix}_cutover_requires_registered_audnzd_g6_anchor")
    try:
        anc_obj = json.loads(str(anc_row[0]))
    except Exception as exc:
        raise ExecutorError(f"{stage_prefix}_cutover_corrupt_audnzd_g6_anchor: {exc}") from exc
    anc_reg_dt = _parse_iso_utc(anc_obj.get("registered_utc")) if isinstance(anc_obj, dict) else None
    anc_coh_dt = _parse_iso_utc(anc_obj.get("cohort_start_utc")) if isinstance(anc_obj, dict) else None
    if (
        not isinstance(anc_obj, dict)
        or anc_obj.get("account_id") != expected_account_id
        or anc_obj.get("book_id") != added_book_id
        or anc_obj.get("book_content_id") != expected_book_content_id
        or anc_reg_dt is None
        or anc_coh_dt is None
        or int(anc_reg_dt.timestamp()) >= int(anc_coh_dt.timestamp())
        or int(anc_coh_dt.timestamp()) < cut_ep
    ):
        raise ExecutorError(f"{stage_prefix}_cutover_invalid_audnzd_g6_anchor")
    act_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (activation_key,)).fetchone()
    if act_row is None:
        raise ExecutorError(f"{stage_prefix}_cutover_requires_recorded_{stage_prefix}_activation")
    try:
        act_obj = json.loads(str(act_row[0]))
    except Exception as exc:
        raise ExecutorError(f"{stage_prefix}_cutover_corrupt_{stage_prefix}_activation: {exc}") from exc
    act_valid = _validate_staged_activation_record(
        act_obj, label=activation_key, expected_schema=sp["schema"],
        book_id_field=sp["book_id_field"], content_id_field=sp["content_id_field"],
        cutoff_epoch_field=sp["cutoff_epoch_field"], anchor_start_field=anchor_start_field,
        expected_account_id=expected_account_id, expected_book_id=added_book_id,
        expected_cut_epoch=cut_ep, expected_book_content_id=expected_book_content_id,
        expected_book_effective_floor=expected_book_effective_floor, now_epoch=now_epoch,
    )
    if act_valid.get(anchor_start_field) != anc_coh_dt.strftime("%Y-%m-%dT%H:%M:%SZ"):
        raise ExecutorError(f"{activation_key} {anchor_start_field} mismatch vs registered anchor")
    return act_valid


def assert_5book_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_audnzd_content_id: str,
    expected_audnzd_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Verify valid 3-book/4-book cutoffs, prospective AUDNZD G6 anchor, AND durable phase1_5book_activation record."""
    return _assert_staged_cutover_activated(
        conn, stage="5book", require_cutoff_fn=assert_5book_cutover_cutoff_sealed,
        expected_account_id=expected_account_id, expected_book_content_id=expected_audnzd_content_id,
        expected_book_effective_floor=expected_audnzd_effective_floor, now_epoch=now_epoch,
    )


def assert_6book_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_audnzd_content_id: str,
    expected_audnzd_effective_floor: float,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Verify valid 3/4/5-book cutoffs, prospective AUDNZD 30m G6 anchor, AND durable phase1_6book_activation record."""
    return _assert_staged_cutover_activated(
        conn, stage="6book", require_cutoff_fn=assert_6book_cutover_cutoff_sealed,
        expected_account_id=expected_account_id, expected_book_content_id=expected_audnzd_content_id,
        expected_book_effective_floor=expected_audnzd_effective_floor, now_epoch=now_epoch,
    )


def _validate_ny_smoke_receipt_for_cutover(
    smoke_receipt_path: Path,
    *,
    stage: str,
    expected_account_id: str,
    expected_book_min_payout_ratio: float,
    expected_book_effective_floor: float,
    expected_cut_epoch: int,
    now_epoch: int,
) -> dict[str, Any]:
    """Verify non-symlink --live-smoke JSON receipt confirming fresh NY-session ordered smoke & added-book effective_floor clearance."""
    sp = _STAGED_ACTIVATION_SPECS[stage]
    ordered_book_ids = sp["ordered_book_ids"]
    added_book_id = sp["added_book_id"]
    if smoke_receipt_path.is_symlink():
        raise ExecutorError(f"symlinked smoke receipt refused: {smoke_receipt_path}")
    fd = os.open(str(smoke_receipt_path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ExecutorError(f"smoke receipt is not a regular file: {smoke_receipt_path}")
        raw_b = b""
        while True:
            ch = os.read(fd, 1 << 16)
            if not ch:
                break
            raw_b += ch
    finally:
        os.close(fd)
    receipt_sha = hashlib.sha256(raw_b).hexdigest()
    try:
        obj = json.loads(raw_b.decode("utf-8"))
    except Exception as exc:
        raise ExecutorError(f"invalid smoke receipt JSON: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("schema") != "deriv-sota-vps-preflight/v1":
        raise ExecutorError("smoke receipt schema must be deriv-sota-vps-preflight/v1")
    if obj.get("passed") is not True or obj.get("account_mode") != "demo":
        raise ExecutorError("smoke receipt must have passed=true and account_mode='demo'")
    cap_dt = _parse_iso_utc(obj.get("captured_utc"))
    if cap_dt is None:
        raise ExecutorError("smoke receipt missing valid captured_utc")
    cap_ep = int(cap_dt.timestamp())
    if cap_ep > now_epoch or (now_epoch - cap_ep) > MAX_5BOOK_SMOKE_RECEIPT_AGE_S or cap_ep < (expected_cut_epoch - MAX_5BOOK_SMOKE_RECEIPT_AGE_S):
        raise ExecutorError("smoke receipt captured_utc stale, future, or outside valid 60-minute cutover window")
    if not _is_ny_quote_window_utc(cap_dt):
        raise ExecutorError("smoke receipt captured_utc is outside weekday NY session (08:00-16:35 America/New_York)")
    want_acct_sha = redact_account_id(expected_account_id)
    checks = obj.get("checks") or []
    cfg_chk = next((c for c in checks if isinstance(c, dict) and c.get("check") == "phase1_runtime_config"), None)
    if (
        not isinstance(cfg_chk, dict)
        or cfg_chk.get("passed") is not True
        or cfg_chk.get("account_id_sha256") != want_acct_sha
        or tuple(cfg_chk.get("book_ids") or ()) != ordered_book_ids
    ):
        raise ExecutorError(f"smoke receipt account or {len(ordered_book_ids)}-book configuration binding mismatch")
    sm_chk = next((c for c in checks if isinstance(c, dict) and c.get("check") == "network_proposal_smoke"), None)
    if not isinstance(sm_chk, dict) or sm_chk.get("passed") is not True:
        raise ExecutorError("smoke receipt missing passed network_proposal_smoke check")
    props = sm_chk.get("proposals") or []
    if not isinstance(props, list) or len(props) != len(ordered_book_ids):
        raise ExecutorError(f"smoke receipt must include proposal results for all {len(ordered_book_ids)} ordered books")
    props_by_id: dict[str, dict[str, Any]] = {}
    for p_ent in props:
        if (
            not isinstance(p_ent, dict)
            or p_ent.get("smoke_passed") is not True
            or p_ent.get("gate_passed_at_floor") is not True
            or p_ent.get("payout_whole_cents_ok") is not True
            or not isinstance(p_ent.get("book_id"), str)
        ):
            raise ExecutorError(f"smoke receipt contains failing or non-whole-cent proposal: {p_ent!r}")
        p_ask = parse_exact_whole_cents(p_ent.get("ask"), allow_zero=False, allow_negative=False)
        p_pay = parse_exact_whole_cents(p_ent.get("payout"), allow_zero=False, allow_negative=False)
        if p_ask != 100 or p_pay <= p_ask:
            raise ExecutorError(f"smoke receipt invalid stake/payout cents for {p_ent.get('book_id')!r}")
        props_by_id[p_ent["book_id"]] = p_ent
    if tuple(p.get("book_id") for p in props) != ordered_book_ids:
        raise ExecutorError("smoke receipt proposals do not match exact ordered book IDs")
    an_prop = props_by_id.get(added_book_id)
    if (
        not isinstance(an_prop, dict)
        or an_prop.get("pair") != sp["expected_pair"]
        or an_prop.get("horizon_minutes") != sp["expected_horizon_minutes"]
        or an_prop.get("side") != sp["expected_side"]
    ):
        raise ExecutorError(f"smoke receipt missing valid {added_book_id} proposal metadata")
    ask_c = parse_exact_whole_cents(an_prop.get("ask"), allow_zero=False, allow_negative=False)
    pay_c = parse_exact_whole_cents(an_prop.get("payout"), allow_zero=False, allow_negative=False)
    if Fraction(pay_c, ask_c) < Fraction(str(expected_book_min_payout_ratio)):
        raise ExecutorError(f"smoke receipt {added_book_id} payout ratio below configured min_payout_ratio")
    if Fraction(ask_c, pay_c) >= Fraction(str(float(expected_book_effective_floor))):
        raise ExecutorError(f"smoke receipt {added_book_id} live breakeven does not strictly clear effective_floor")
    return {
        "captured_utc": cap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "receipt_sha256": receipt_sha,
        "ask_cents": ask_c,
        "payout_cents": pay_c,
    }


def _validate_ny_smoke_receipt_for_5book(
    smoke_receipt_path: Path,
    *,
    expected_account_id: str,
    expected_audnzd_min_payout_ratio: float,
    expected_audnzd_effective_floor: float,
    expected_cut4_epoch: int,
    now_epoch: int,
) -> dict[str, Any]:
    return _validate_ny_smoke_receipt_for_cutover(
        smoke_receipt_path, stage="5book", expected_account_id=expected_account_id,
        expected_book_min_payout_ratio=expected_audnzd_min_payout_ratio,
        expected_book_effective_floor=expected_audnzd_effective_floor,
        expected_cut_epoch=expected_cut4_epoch, now_epoch=now_epoch,
    )


def _record_staged_activation(
    *,
    stage: str,
    require_cutoff_fn: Callable[..., dict[str, Any]],
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    sp = _STAGED_ACTIVATION_SPECS[stage]
    activation_key = sp["activation_key"]
    added_book_id = sp["added_book_id"]
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError(f"{sp['cli_flag']} requires a concrete demo account")
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    an_book = load_sota_book(added_book_id, repo_root=repo_root, allow_demo_canary=True)
    an_min_pay = float(an_book.min_payout_ratio if an_book.min_payout_ratio is not None else 1.80)
    an_eff_floor = float(an_book.effective_floor(sp["expected_side"]))
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
            cut_rec = require_cutoff_fn(conn, expected_account_id=account_id)
            cut_ep = int(cut_rec["cutoff_epoch"])
            ex_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (activation_key,)).fetchone()
            if ex_row is not None:
                ex_obj = json.loads(str(ex_row[0]))
                _validate_staged_activation_record(
                    ex_obj, label=activation_key, expected_schema=sp["schema"],
                    book_id_field=sp["book_id_field"], content_id_field=sp["content_id_field"],
                    cutoff_epoch_field=sp["cutoff_epoch_field"], anchor_start_field=sp["anchor_start_field"],
                    expected_account_id=account_id, expected_book_id=added_book_id,
                    expected_cut_epoch=cut_ep, expected_book_content_id=an_book.content_id,
                    expected_book_effective_floor=an_eff_floor, now_epoch=ref_now,
                )
                return {"status": "idempotent_existing_activation", "activation": ex_obj}
            unresolved = int(conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent','buy_unknown')").fetchone()[0])
            open_c = int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status IN ('open','unknown')").fetchone()[0])
            if unresolved > 0 or open_c > 0:
                raise ExecutorError(f"cannot activate {sp['stage_label']} while prior cohort undrained (unresolved={unresolved}, open/unknown={open_c})")
            latest_settled_ep = _latest_settled_contract_close_epoch(conn)
            if latest_settled_ep is not None and latest_settled_ep > cut_ep:
                raise ExecutorError(
                    f"cannot activate {sp['stage_label']}: settled contract close ({latest_settled_ep}) post-dates sealed cutoff ({cut_ep})"
                )
            anc_key = f"g6_cohort_anchor:{account_id}:{added_book_id}:{an_book.content_id}"
            anc_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (anc_key,)).fetchone()
            if anc_row is None:
                raise ExecutorError(f"missing registered prospective G6 anchor for {added_book_id} ({an_book.content_id})")
            anc_obj = json.loads(str(anc_row[0]))
            anc_reg_dt = _parse_iso_utc(anc_obj.get("registered_utc"))
            anc_coh_dt = _parse_iso_utc(anc_obj.get("cohort_start_utc"))
            if anc_reg_dt is None or anc_coh_dt is None or int(anc_reg_dt.timestamp()) >= int(anc_coh_dt.timestamp()) or int(anc_coh_dt.timestamp()) < cut_ep:
                raise ExecutorError(f"{added_book_id} G6 anchor must be strictly prospective and >= prior cutoff")
            smoke_meta = _validate_ny_smoke_receipt_for_cutover(
                smoke_receipt_path, stage=stage, expected_account_id=account_id,
                expected_book_min_payout_ratio=an_min_pay, expected_book_effective_floor=an_eff_floor,
                expected_cut_epoch=cut_ep, now_epoch=ref_now,
            )
            act_iso = datetime.fromtimestamp(ref_now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rec = {
                "schema": sp["schema"],
                "account_id": account_id,
                sp["book_id_field"]: added_book_id,
                sp["content_id_field"]: an_book.content_id,
                sp["cutoff_epoch_field"]: cut_ep,
                sp["cutoff_utc_field"]: cut_rec["cutoff_utc"],
                sp["anchor_start_field"]: anc_coh_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ny_smoke_captured_utc": smoke_meta["captured_utc"],
                "ny_smoke_receipt_sha256": smoke_meta["receipt_sha256"],
                "ny_smoke_ask_cents": smoke_meta["ask_cents"],
                "ny_smoke_payout_cents": smoke_meta["payout_cents"],
                "drained_prior_cohort_verified": True,
                "activated_utc": act_iso,
            }
            _validate_staged_activation_record(
                rec, label=activation_key, expected_schema=sp["schema"],
                book_id_field=sp["book_id_field"], content_id_field=sp["content_id_field"],
                cutoff_epoch_field=sp["cutoff_epoch_field"], anchor_start_field=sp["anchor_start_field"],
                expected_account_id=account_id, expected_book_id=added_book_id,
                expected_cut_epoch=cut_ep, expected_book_content_id=an_book.content_id,
                expected_book_effective_floor=an_eff_floor, now_epoch=ref_now,
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES (?, ?, ?)",
                    (activation_key, json.dumps(rec, sort_keys=True), act_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return {"status": "activated", "activation": rec}
        finally:
            conn.close()


def record_5book_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Durably record 5-book activation under acct+queue locks after verifying drain, cutoffs, AUDNZD anchor, and fresh NY smoke receipt."""
    return _record_staged_activation(
        stage="5book", require_cutoff_fn=assert_5book_cutover_cutoff_sealed,
        queue_db=queue_db, account_id=account_id, account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path, receipt_path=receipt_path,
        repo_root=repo_root, pw_home=pw_home, now_epoch=now_epoch,
    )


def record_6book_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
) -> dict[str, Any]:
    """Durably record 6-book activation under acct+queue locks after verifying drain, cutoffs, AUDNZD 30m anchor, and fresh NY smoke receipt."""
    return _record_staged_activation(
        stage="6book", require_cutoff_fn=assert_6book_cutover_cutoff_sealed,
        queue_db=queue_db, account_id=account_id, account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path, receipt_path=receipt_path,
        repo_root=repo_root, pw_home=pw_home, now_epoch=now_epoch,
    )


def assert_5book_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3-book AND 4-book cohort cutoffs before 5-book activation."""
    cut3 = assert_4book_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_4book_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("5book_cutover_requires_sealed_4book_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"5book_cutover_corrupt_4book_cohort_cutoff: {exc}") from exc
    cut4 = validate_4book_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut4["cutoff_epoch"]) < int(cut3["cutoff_epoch"]):
        raise ExecutorError("5book_cutover_4book_cutoff_precedes_3book_cutoff")
    return cut4


def assert_6book_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3/4/5-book cohort cutoffs before 6-book activation."""
    cut4 = assert_5book_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_5book_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("6book_cutover_requires_sealed_5book_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"6book_cutover_corrupt_5book_cohort_cutoff: {exc}") from exc
    cut5 = validate_5book_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut5["cutoff_epoch"]) < int(cut4["cutoff_epoch"]):
        raise ExecutorError("6book_cutover_5book_cutoff_precedes_4book_cutoff")
    return cut5


def assert_option1_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3/4/5/6-book cohort cutoffs before Option 1 activation."""
    cut5 = assert_6book_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_6book_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("option1_cutover_requires_sealed_6book_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"option1_cutover_corrupt_6book_cohort_cutoff: {exc}") from exc
    cut6 = validate_6book_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut6["cutoff_epoch"]) < int(cut5["cutoff_epoch"]):
        raise ExecutorError("option1_cutover_6book_cutoff_precedes_5book_cutoff")
    return cut6


def assert_option2_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3/4/5/6/option1 cohort cutoffs before Option 2 activation."""
    cut6 = assert_option1_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_option1_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("option2_cutover_requires_sealed_option1_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"option2_cutover_corrupt_option1_cohort_cutoff: {exc}") from exc
    cut_opt1 = validate_option1_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut_opt1["cutoff_epoch"]) < int(cut6["cutoff_epoch"]):
        raise ExecutorError("option2_cutover_option1_cutoff_precedes_6book_cutoff")
    return cut_opt1


def assert_option3_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3/4/5/6/option1/option2 cohort cutoffs before Option 3 activation."""
    cut_opt1 = assert_option2_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_option2_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("option3_cutover_requires_sealed_option2_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"option3_cutover_corrupt_option2_cohort_cutoff: {exc}") from exc
    cut_opt2 = validate_option2_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut_opt2["cutoff_epoch"]) < int(cut_opt1["cutoff_epoch"]):
        raise ExecutorError("option3_cutover_option2_cutoff_precedes_option1_cutoff")
    return cut_opt2


def assert_option3a_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Option 3A replaces Option 2, using the same sealed cutoff chain as Option 3."""
    return assert_option3_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)


def assert_option4_cutover_cutoff_sealed(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
) -> dict[str, Any]:
    """Verify canonical v3 queue contains valid account-bound 3/4/5/6/option1/option2/option3a cohort cutoffs before Option 4 activation."""
    cut_opt2 = assert_option3a_cutover_cutoff_sealed(conn, expected_account_id=expected_account_id)
    row = conn.execute(
        "SELECT value_json FROM sota_risk_state WHERE key='phase1_option3a_cohort_cutoff'"
    ).fetchone()
    if row is None:
        raise ExecutorError("option4_cutover_requires_sealed_option3a_cohort_cutoff")
    try:
        obj = json.loads(str(row[0]))
    except Exception as exc:
        raise ExecutorError(f"option4_cutover_corrupt_option3a_cohort_cutoff: {exc}") from exc
    cut_opt3a = validate_option3a_cohort_cutoff_record(obj, expected_account_id=expected_account_id)
    if int(cut_opt3a["cutoff_epoch"]) < int(cut_opt2["cutoff_epoch"]):
        raise ExecutorError("option4_cutover_option3a_cutoff_precedes_option2_cutoff")
    return cut_opt3a


def _validate_option_activation_record(
    rec: Any,
    *,
    label: str,
    expected_schema: str,
    cutoff_epoch_field: str,
    prior_label: str,
    added_book_ids: tuple[str, ...],
    expected_account_id: str,
    expected_cut_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
    quote_window_fn: Callable[[datetime], bool] = _is_option1_ny_quote_window_utc,
) -> dict[str, Any]:
    """Validate durable multi-book Option cutover activation record across all added books."""
    if not isinstance(rec, dict):
        raise ExecutorError(f"invalid {label}: not a JSON object")
    if rec.get("schema") != expected_schema:
        raise ExecutorError(f"invalid {label} schema: {rec.get('schema')!r}")
    if rec.get("account_id") != expected_account_id:
        raise ExecutorError(f"{label} account_id mismatch")
    demo_bypass = rec.get("demo_ignore_payout_gate", False)
    if type(demo_bypass) is not bool:
        raise ExecutorError(f"{label} invalid demo_ignore_payout_gate")
    if demo_bypass and not (allow_demo_ignore_payout_gate and is_valid_demo_account_id(expected_account_id)):
        raise ExecutorError(f"{label} demo_ignore_payout_gate activation requires explicit demo bypass authorization")
    if rec.get(cutoff_epoch_field) != int(expected_cut_epoch):
        raise ExecutorError(f"{label} {cutoff_epoch_field} mismatch")
    act_dt = _parse_iso_utc(rec.get("activated_utc"))
    if act_dt is None:
        raise ExecutorError(f"{label} invalid activated_utc")
    act_ep = int(act_dt.timestamp())
    ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
    if act_ep > ref_now or act_ep < int(expected_cut_epoch):
        raise ExecutorError(f"{label} activated_utc out of order")
    smoke_dt = _parse_iso_utc(rec.get("ny_smoke_captured_utc"))
    if smoke_dt is None:
        raise ExecutorError(f"{label} missing valid ny_smoke_captured_utc")
    smoke_ep = int(smoke_dt.timestamp())
    if (
        smoke_ep > ref_now
        or smoke_ep > act_ep
        or (act_ep - smoke_ep) > MAX_5BOOK_SMOKE_RECEIPT_AGE_S
        or not quote_window_fn(smoke_dt)
    ):
        window = (
            "weekday 08:00-15:19 NY"
            if quote_window_fn is _is_option1_ny_quote_window_utc
            else ("Option 4 live quote" if quote_window_fn is _is_option4_live_quote_window_utc else "Option 3A live quote")
        )
        raise ExecutorError(f"{label} ny_smoke_captured_utc stale, future, or outside {window} window")
    smoke_sha = rec.get("ny_smoke_receipt_sha256")
    if type(smoke_sha) is not str or len(smoke_sha) != 64 or any(c not in "0123456789abcdef" for c in smoke_sha):
        raise ExecutorError(f"{label} missing valid lowercase 64-hex ny_smoke_receipt_sha256")
    if rec.get("drained_prior_cohort_verified") is not True:
        raise ExecutorError(f"{label} missing drained_prior_cohort_verified=true")
    added_map = rec.get("added_books")
    if not isinstance(added_map, dict) or set(added_map.keys()) != set(added_book_ids):
        raise ExecutorError(f"{label} added_books keys mismatch")
    for bid in added_book_ids:
        exp = expected_added_books[bid]
        ent = added_map.get(bid)
        if not isinstance(ent, dict):
            raise ExecutorError(f"{label} invalid added_books[{bid!r}]")
        if ent.get("content_id") != exp["content_id"]:
            raise ExecutorError(f"{label} content_id mismatch for {bid}")
        anc_dt = _parse_iso_utc(ent.get("anchor_cohort_start_utc"))
        if anc_dt is None or int(anc_dt.timestamp()) < int(expected_cut_epoch):
            raise ExecutorError(f"{label} anchor_cohort_start_utc invalid or precedes {prior_label} cutoff for {bid}")
        ask_c = ent.get("ny_smoke_ask_cents")
        pay_c = ent.get("ny_smoke_payout_cents")
        if type(ask_c) is not int or type(pay_c) is not int or ask_c != 100 or pay_c <= ask_c:
            raise ExecutorError(f"{label} invalid whole-cent NY smoke ask/payout for {bid}")
        eff_fl = float(exp["effective_floor"])
        if not (math.isfinite(eff_fl) and 0.0 < eff_fl < 1.0):
            raise ExecutorError(f"invalid expected effective_floor for {bid}")
        if not demo_bypass:
            if Fraction(pay_c, ask_c) < Fraction(str(exp["min_payout_ratio"])):
                raise ExecutorError(f"{label} NY smoke payout ratio below min_payout_ratio for {bid}")
            if Fraction(ask_c, pay_c) >= Fraction(str(eff_fl)):
                raise ExecutorError(f"{label} NY smoke breakeven does not strictly clear effective_floor for {bid}")
    return rec


def validate_option1_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut6_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Validate durable phase1_option1_activation record across all Option 1 added books."""
    return _validate_option_activation_record(
        rec,
        label=PHASE1_OPTION1_ACTIVATION_KEY,
        expected_schema="sota-option1-activation/v1",
        cutoff_epoch_field="six_book_cutoff_epoch",
        prior_label="6-book",
        added_book_ids=OPTION1_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_cut_epoch=expected_cut6_epoch,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def validate_option2_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut_opt1_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Validate durable phase1_option2_activation record across all Option 2 added books."""
    return _validate_option_activation_record(
        rec,
        label=PHASE1_OPTION2_ACTIVATION_KEY,
        expected_schema="sota-option2-activation/v1",
        cutoff_epoch_field="option1_cutoff_epoch",
        prior_label="option1",
        added_book_ids=OPTION2_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_cut_epoch=expected_cut_opt1_epoch,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def validate_option3_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut_opt2_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Validate durable phase1_option3_activation record across all Option 3 added books."""
    return _validate_option_activation_record(
        rec,
        label=PHASE1_OPTION3_ACTIVATION_KEY,
        expected_schema="sota-option3-activation/v1",
        cutoff_epoch_field="option2_cutoff_epoch",
        prior_label="option2",
        added_book_ids=OPTION3_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_cut_epoch=expected_cut_opt2_epoch,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def validate_option3a_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut_opt2_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Validate durable phase1_option3a_activation record across all Option 3A added books."""
    validated = _validate_option_activation_record(
        rec,
        label=PHASE1_OPTION3A_ACTIVATION_KEY,
        expected_schema="sota-option3a-activation/v1",
        cutoff_epoch_field="option2_cutoff_epoch",
        prior_label="option2",
        added_book_ids=OPTION3A_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_cut_epoch=expected_cut_opt2_epoch,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        quote_window_fn=_is_option3a_live_quote_window_utc,
    )
    if validated.get("ordered_book_ids") != list(OPTION3A_ORDERED_BOOK_IDS):
        raise ExecutorError(f"{PHASE1_OPTION3A_ACTIVATION_KEY} ordered_book_ids mismatch")
    return validated


def validate_option4_activation_record(
    rec: Any,
    *,
    expected_account_id: str,
    expected_cut_opt3a_epoch: int,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Validate durable phase1_option4_activation record across all Option 4 added books."""
    validated = _validate_option_activation_record(
        rec,
        label=PHASE1_OPTION4_ACTIVATION_KEY,
        expected_schema="sota-option4-activation/v1",
        cutoff_epoch_field="option3a_cutoff_epoch",
        prior_label="option3a",
        added_book_ids=OPTION4_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_cut_epoch=expected_cut_opt3a_epoch,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        quote_window_fn=_is_option4_live_quote_window_utc,
    )
    if validated.get("ordered_book_ids") != list(OPTION4_ORDERED_BOOK_IDS):
        raise ExecutorError(f"{PHASE1_OPTION4_ACTIVATION_KEY} ordered_book_ids mismatch")
    return validated


def _validate_ny_smoke_receipt_for_option(
    smoke_receipt_path: Path,
    *,
    cutover_label: str,
    ordered_book_ids: tuple[str, ...],
    added_book_ids: tuple[str, ...],
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    expected_cut_epoch: int,
    now_epoch: int,
    demo_ignore_payout_gate: bool = False,
    quote_window_fn: Callable[[datetime], bool] = _is_option1_ny_quote_window_utc,
) -> dict[str, Any]:
    """Verify non-symlink Option --live-smoke receipt in weekday 08:00-15:19 NY window clearing every added book floor."""
    if demo_ignore_payout_gate and not is_valid_demo_account_id(expected_account_id):
        raise ExecutorError("demo_ignore_payout_gate smoke validation requires a concrete demo account")
    if smoke_receipt_path.is_symlink():
        raise ExecutorError(f"symlinked smoke receipt refused: {smoke_receipt_path}")
    fd = os.open(str(smoke_receipt_path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ExecutorError(f"smoke receipt is not a regular file: {smoke_receipt_path}")
        raw_b = b""
        while True:
            ch = os.read(fd, 1 << 16)
            if not ch:
                break
            raw_b += ch
    finally:
        os.close(fd)
    receipt_sha = hashlib.sha256(raw_b).hexdigest()
    try:
        obj = json.loads(raw_b.decode("utf-8"))
    except Exception as exc:
        raise ExecutorError(f"invalid smoke receipt JSON: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("schema") != "deriv-sota-vps-preflight/v1":
        raise ExecutorError("smoke receipt schema must be deriv-sota-vps-preflight/v1")
    if obj.get("passed") is not True or obj.get("account_mode") != "demo":
        raise ExecutorError("smoke receipt must have passed=true and account_mode='demo'")
    cap_dt = _parse_iso_utc(obj.get("captured_utc"))
    if cap_dt is None:
        raise ExecutorError("smoke receipt missing valid captured_utc")
    cap_ep = int(cap_dt.timestamp())
    if (
        cap_ep > now_epoch
        or (now_epoch - cap_ep) > MAX_5BOOK_SMOKE_RECEIPT_AGE_S
        or cap_ep < (expected_cut_epoch - MAX_5BOOK_SMOKE_RECEIPT_AGE_S)
    ):
        raise ExecutorError("smoke receipt captured_utc stale, future, or outside valid 60-minute cutover window")
    if not quote_window_fn(cap_dt):
        if quote_window_fn is _is_option1_ny_quote_window_utc:
            raise ExecutorError("smoke receipt captured_utc is outside shared weekday NY window (08:00-15:19 America/New_York)")
        if quote_window_fn is _is_option4_live_quote_window_utc:
            raise ExecutorError("smoke receipt captured_utc is outside Option 4 live quote window")
        raise ExecutorError("smoke receipt captured_utc is outside Option 3A live quote window")
    want_acct_sha = redact_account_id(expected_account_id)
    checks = obj.get("checks") or []
    cfg_chk = next((c for c in checks if isinstance(c, dict) and c.get("check") == "phase1_runtime_config"), None)
    if (
        not isinstance(cfg_chk, dict)
        or cfg_chk.get("passed") is not True
        or cfg_chk.get("account_id_sha256") != want_acct_sha
        or tuple(cfg_chk.get("book_ids") or ()) != ordered_book_ids
    ):
        raise ExecutorError(f"smoke receipt account or {len(ordered_book_ids)}-book {cutover_label} configuration binding mismatch")
    sm_chk = next((c for c in checks if isinstance(c, dict) and c.get("check") == "network_proposal_smoke"), None)
    if not isinstance(sm_chk, dict) or sm_chk.get("passed") is not True:
        raise ExecutorError("smoke receipt missing passed network_proposal_smoke check")
    receipt_bypass = sm_chk.get("demo_ignore_payout_gate", False)
    if type(receipt_bypass) is not bool:
        raise ExecutorError("smoke receipt invalid demo_ignore_payout_gate flag")
    if receipt_bypass and not demo_ignore_payout_gate:
        raise ExecutorError(f"smoke receipt used demo_ignore_payout_gate; refusing strict {cutover_label} activation")
    if demo_ignore_payout_gate and not receipt_bypass:
        raise ExecutorError("smoke receipt missing demo_ignore_payout_gate=true for demo bypass activation")
    props = sm_chk.get("proposals") or []
    if not isinstance(props, list) or len(props) != len(ordered_book_ids):
        raise ExecutorError(f"smoke receipt must include proposal results for all {len(ordered_book_ids)} ordered books")
    props_by_id: dict[str, dict[str, Any]] = {}
    for p_ent in props:
        if (
            not isinstance(p_ent, dict)
            or p_ent.get("smoke_passed") is not True
            or (not demo_ignore_payout_gate and p_ent.get("gate_passed_at_floor") is not True)
            or (demo_ignore_payout_gate and p_ent.get("proposal_received") is not True)
            or p_ent.get("payout_whole_cents_ok") is not True
            or not isinstance(p_ent.get("book_id"), str)
        ):
            raise ExecutorError(f"smoke receipt contains failing or non-whole-cent proposal: {p_ent!r}")
        p_ask = parse_exact_whole_cents(p_ent.get("ask"), allow_zero=False, allow_negative=False)
        p_pay = parse_exact_whole_cents(p_ent.get("payout"), allow_zero=False, allow_negative=False)
        if p_ask != 100 or p_pay <= p_ask:
            raise ExecutorError(f"smoke receipt invalid stake/payout cents for {p_ent.get('book_id')!r}")
        props_by_id[p_ent["book_id"]] = p_ent
    if tuple(p.get("book_id") for p in props) != ordered_book_ids:
        raise ExecutorError(f"smoke receipt proposals do not match exact ordered {len(ordered_book_ids)} {cutover_label} book IDs")

    added_quotes: dict[str, dict[str, int]] = {}
    for bid in added_book_ids:
        exp = expected_added_books[bid]
        b_prop = props_by_id.get(bid)
        if (
            not isinstance(b_prop, dict)
            or b_prop.get("pair") != exp["pair"]
            or b_prop.get("horizon_minutes") != exp["horizon_minutes"]
            or b_prop.get("side") != exp["side"]
        ):
            raise ExecutorError(f"smoke receipt missing valid {bid} proposal metadata")
        ask_c = parse_exact_whole_cents(b_prop.get("ask"), allow_zero=False, allow_negative=False)
        pay_c = parse_exact_whole_cents(b_prop.get("payout"), allow_zero=False, allow_negative=False)
        if not demo_ignore_payout_gate:
            if Fraction(pay_c, ask_c) < Fraction(str(exp["min_payout_ratio"])):
                raise ExecutorError(f"smoke receipt {bid} payout ratio below configured min_payout_ratio")
            if Fraction(ask_c, pay_c) >= Fraction(str(float(exp["effective_floor"]))):
                raise ExecutorError(f"smoke receipt {bid} live breakeven does not strictly clear effective_floor")
        added_quotes[bid] = {"ask_cents": ask_c, "payout_cents": pay_c}
    return {
        "captured_utc": cap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "receipt_sha256": receipt_sha,
        "added_quotes": added_quotes,
    }


def _validate_ny_smoke_receipt_for_option1(
    smoke_receipt_path: Path,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    expected_cut6_epoch: int,
    now_epoch: int,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    return _validate_ny_smoke_receipt_for_option(
        smoke_receipt_path,
        cutover_label="option1",
        ordered_book_ids=OPTION1_ORDERED_BOOK_IDS,
        added_book_ids=OPTION1_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        expected_cut_epoch=expected_cut6_epoch,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def _validate_ny_smoke_receipt_for_option2(
    smoke_receipt_path: Path,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    expected_cut_opt1_epoch: int,
    now_epoch: int,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    return _validate_ny_smoke_receipt_for_option(
        smoke_receipt_path,
        cutover_label="option2",
        ordered_book_ids=OPTION2_ORDERED_BOOK_IDS,
        added_book_ids=OPTION2_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        expected_cut_epoch=expected_cut_opt1_epoch,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def _validate_ny_smoke_receipt_for_option3(
    smoke_receipt_path: Path,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    expected_cut_opt2_epoch: int,
    now_epoch: int,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    return _validate_ny_smoke_receipt_for_option(
        smoke_receipt_path,
        cutover_label="option3",
        ordered_book_ids=OPTION3_ORDERED_BOOK_IDS,
        added_book_ids=OPTION3_ADDED_BOOK_IDS,
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        expected_cut_epoch=expected_cut_opt2_epoch,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def _assert_option_cutover_activated(
    conn: sqlite3.Connection,
    *,
    cutover_label: str,
    activation_key: str,
    added_book_ids: tuple[str, ...],
    require_cutoff_fn: Callable[..., dict[str, Any]],
    validate_activation_fn: Callable[..., dict[str, Any]],
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    cut_rec = require_cutoff_fn(conn, expected_account_id=expected_account_id)
    cut_ep = int(cut_rec["cutoff_epoch"])
    anchor_starts: dict[str, str] = {}
    for bid in added_book_ids:
        exp = expected_added_books[bid]
        cid = exp["content_id"]
        anc_key = f"g6_cohort_anchor:{expected_account_id}:{bid}:{cid}"
        anc_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (anc_key,)).fetchone()
        if anc_row is None:
            raise ExecutorError(f"{cutover_label}_cutover_requires_registered_g6_anchor:{bid}")
        try:
            anc_obj = json.loads(str(anc_row[0]))
        except Exception as exc:
            raise ExecutorError(f"{cutover_label}_cutover_corrupt_g6_anchor:{bid}:{exc}") from exc
        anc_reg_dt = _parse_iso_utc(anc_obj.get("registered_utc")) if isinstance(anc_obj, dict) else None
        anc_coh_dt = _parse_iso_utc(anc_obj.get("cohort_start_utc")) if isinstance(anc_obj, dict) else None
        if (
            not isinstance(anc_obj, dict)
            or anc_obj.get("account_id") != expected_account_id
            or anc_obj.get("book_id") != bid
            or anc_obj.get("book_content_id") != cid
            or anc_reg_dt is None
            or anc_coh_dt is None
            or int(anc_reg_dt.timestamp()) >= int(anc_coh_dt.timestamp())
            or int(anc_coh_dt.timestamp()) < cut_ep
        ):
            raise ExecutorError(f"{cutover_label}_cutover_invalid_g6_anchor:{bid}")
        anchor_starts[bid] = anc_coh_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    act_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (activation_key,)).fetchone()
    if act_row is None:
        raise ExecutorError(f"{cutover_label}_cutover_requires_recorded_{cutover_label}_activation")
    try:
        act_obj = json.loads(str(act_row[0]))
    except Exception as exc:
        raise ExecutorError(f"{cutover_label}_cutover_corrupt_{cutover_label}_activation: {exc}") from exc
    act_valid = validate_activation_fn(
        act_obj,
        expected_account_id=expected_account_id,
        expected_cut_epoch=cut_ep,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=bool(allow_demo_ignore_payout_gate),
    )
    for bid in added_book_ids:
        if act_valid["added_books"][bid]["anchor_cohort_start_utc"] != anchor_starts[bid]:
            raise ExecutorError(f"{activation_key} anchor_cohort_start_utc mismatch for {bid}")
    return act_valid


def assert_option1_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Verify valid 3/4/5/6-book cutoffs, prospective anchors for all Option 1 added books, AND phase1_option1_activation."""
    return _assert_option_cutover_activated(
        conn,
        cutover_label="option1",
        activation_key=PHASE1_OPTION1_ACTIVATION_KEY,
        added_book_ids=OPTION1_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option1_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option1_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut6_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def assert_option2_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Verify valid 3/4/5/6/option1 cutoffs, prospective anchors for all Option 2 added books, AND phase1_option2_activation."""
    return _assert_option_cutover_activated(
        conn,
        cutover_label="option2",
        activation_key=PHASE1_OPTION2_ACTIVATION_KEY,
        added_book_ids=OPTION2_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option2_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option2_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt1_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def assert_option3_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Verify valid 3/4/5/6/option1/option2 cutoffs, prospective anchors for all Option 3 added books, AND phase1_option3_activation."""
    return _assert_option_cutover_activated(
        conn,
        cutover_label="option3",
        activation_key=PHASE1_OPTION3_ACTIVATION_KEY,
        added_book_ids=OPTION3_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option3_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option3_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt2_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def assert_option3a_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Verify valid 3/4/5/6/option1/option2 cutoffs, prospective anchors for all Option 3A added books, AND phase1_option3a_activation."""
    return _assert_option_cutover_activated(
        conn,
        cutover_label="option3a",
        activation_key=PHASE1_OPTION3A_ACTIVATION_KEY,
        added_book_ids=OPTION3A_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option3a_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option3a_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt2_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def assert_option4_cutover_activated(
    conn: sqlite3.Connection,
    *,
    expected_account_id: str,
    expected_added_books: dict[str, dict[str, Any]],
    now_epoch: int | None = None,
    allow_demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Verify valid 3/4/5/6/option1/option2/option3a cutoffs, prospective anchors for all Option 4 added books, AND phase1_option4_activation."""
    return _assert_option_cutover_activated(
        conn,
        cutover_label="option4",
        activation_key=PHASE1_OPTION4_ACTIVATION_KEY,
        added_book_ids=OPTION4_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option4_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option4_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt3a_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        expected_account_id=expected_account_id,
        expected_added_books=expected_added_books,
        now_epoch=now_epoch,
        allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
    )


def _record_option_activation(
    *,
    cutover_label: str,
    cli_flag: str,
    activation_key: str,
    schema: str,
    cutoff_epoch_field: str,
    cutoff_utc_field: str,
    prior_label: str,
    ordered_book_ids: tuple[str, ...],
    added_book_ids: tuple[str, ...],
    require_cutoff_fn: Callable[..., dict[str, Any]],
    validate_activation_fn: Callable[..., dict[str, Any]],
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
    quote_window_fn: Callable[[datetime], bool] = _is_option1_ny_quote_window_utc,
    require_added_rolling_vintages: bool = False,
) -> dict[str, Any]:
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError(f"{cli_flag} requires a concrete demo account")
    demo_bypass = bool(demo_ignore_payout_gate)
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    added_loaded = load_enabled_sota_books_any(
        repo_root=repo_root,
        account_mode="demo",
        book_ids=list(added_book_ids),
        runtime_vintage_root=canonical_rolling_vintage_root(repo_root=repo_root),
    )
    expected_added = _build_expected_added_books(added_loaded, added_book_ids, cutover_label=cutover_label)
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            ref_now = int(time.time()) if now_epoch is None else int(now_epoch)
            cut_rec = require_cutoff_fn(conn, expected_account_id=account_id)
            cut_ep = int(cut_rec["cutoff_epoch"])
            ex_row = conn.execute(
                "SELECT value_json FROM sota_risk_state WHERE key=?", (activation_key,)
            ).fetchone()
            if ex_row is not None:
                ex_obj = json.loads(str(ex_row[0]))
                validate_activation_fn(
                    ex_obj,
                    expected_account_id=account_id,
                    expected_cut_epoch=cut_ep,
                    expected_added_books=expected_added,
                    now_epoch=ref_now,
                    allow_demo_ignore_payout_gate=demo_bypass,
                )
                return {"status": "idempotent_existing_activation", "activation": ex_obj}
            unresolved = int(conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent','buy_unknown')").fetchone()[0])
            open_c = int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status IN ('open','unknown')").fetchone()[0])
            if unresolved > 0 or open_c > 0:
                raise ExecutorError(f"cannot activate {cutover_label} while prior cohort undrained (unresolved={unresolved}, open/unknown={open_c})")
            latest_settled_ep = _latest_settled_contract_close_epoch(conn)
            if latest_settled_ep is not None and latest_settled_ep > cut_ep:
                raise ExecutorError(
                    f"cannot activate {cutover_label}: settled contract close ({latest_settled_ep}) post-dates sealed {prior_label} cutoff ({cut_ep})"
                )
            anchor_starts: dict[str, str] = {}
            for bid in added_book_ids:
                cid = expected_added[bid]["content_id"]
                anc_key = f"g6_cohort_anchor:{account_id}:{bid}:{cid}"
                anc_row = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (anc_key,)).fetchone()
                if anc_row is None:
                    raise ExecutorError(f"missing registered prospective G6 anchor for {bid} ({cid})")
                anc_obj = json.loads(str(anc_row[0]))
                anc_reg_dt = _parse_iso_utc(anc_obj.get("registered_utc"))
                anc_coh_dt = _parse_iso_utc(anc_obj.get("cohort_start_utc"))
                if (
                    anc_reg_dt is None
                    or anc_coh_dt is None
                    or int(anc_reg_dt.timestamp()) >= int(anc_coh_dt.timestamp())
                    or int(anc_coh_dt.timestamp()) < cut_ep
                ):
                    raise ExecutorError(f"{bid} G6 anchor must be strictly prospective and >= {prior_label} cutoff")
                anchor_starts[bid] = anc_coh_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

            if require_added_rolling_vintages:
                for b_add in added_loaded:
                    if not isinstance(b_add, RollingSotaBookHandle):
                        continue
                    v_book, v_trans, v_reason = b_add.resolve_active_vintage(
                        ref_now, conn=conn, persist_watermark=False
                    )
                    active_ok = v_book is not None and v_trans is not None
                    abstained_ok = (
                        bool(v_reason)
                        and str(v_reason).startswith("rolling_vintage_abstained:")
                        and isinstance(v_trans, dict)
                        and v_trans.get("status") == "abstained"
                        and type(v_trans.get("scheduled_refit_epoch")) is int
                        and type(v_trans.get("published_epoch")) is int
                        and type(v_trans.get("next_refit_epoch")) is int
                        and int(v_trans["scheduled_refit_epoch"]) <= ref_now
                        and int(v_trans["published_epoch"]) <= ref_now < int(v_trans["next_refit_epoch"])
                    )
                    if not (active_ok or abstained_ok):
                        raise ExecutorError(
                            f"cannot activate {cutover_label}: missing verified current rolling refit for {b_add.book_id} ({v_reason})"
                        )

            smoke_meta = _validate_ny_smoke_receipt_for_option(
                smoke_receipt_path,
                cutover_label=cutover_label,
                ordered_book_ids=ordered_book_ids,
                added_book_ids=added_book_ids,
                expected_account_id=account_id,
                expected_added_books=expected_added,
                expected_cut_epoch=cut_ep,
                now_epoch=ref_now,
                demo_ignore_payout_gate=demo_bypass,
                quote_window_fn=quote_window_fn,
            )
            act_iso = datetime.fromtimestamp(ref_now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            added_rec: dict[str, dict[str, Any]] = {}
            for bid in added_book_ids:
                added_rec[bid] = {
                    "content_id": expected_added[bid]["content_id"],
                    "anchor_cohort_start_utc": anchor_starts[bid],
                    "ny_smoke_ask_cents": smoke_meta["added_quotes"][bid]["ask_cents"],
                    "ny_smoke_payout_cents": smoke_meta["added_quotes"][bid]["payout_cents"],
                }
            rec: dict[str, Any] = {
                "schema": schema,
                "account_id": account_id,
                "ordered_book_ids": list(ordered_book_ids),
                cutoff_epoch_field: cut_ep,
                cutoff_utc_field: cut_rec["cutoff_utc"],
                "ny_smoke_captured_utc": smoke_meta["captured_utc"],
                "ny_smoke_receipt_sha256": smoke_meta["receipt_sha256"],
                "added_books": added_rec,
                "drained_prior_cohort_verified": True,
                "activated_utc": act_iso,
            }
            if demo_bypass:
                rec["demo_ignore_payout_gate"] = True
            validate_activation_fn(
                rec,
                expected_account_id=account_id,
                expected_cut_epoch=cut_ep,
                expected_added_books=expected_added,
                now_epoch=ref_now,
                allow_demo_ignore_payout_gate=demo_bypass,
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES (?, ?, ?)",
                    (activation_key, json.dumps(rec, sort_keys=True), act_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return {"status": "activated", "activation": rec}
        finally:
            conn.close()


def record_option1_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Durably record Option 1 (18-book) activation after verifying drain, 6-book cutoff, added anchors, and NY smoke receipt."""
    return _record_option_activation(
        cutover_label="option1",
        cli_flag="--record-option1-activation",
        activation_key=PHASE1_OPTION1_ACTIVATION_KEY,
        schema="sota-option1-activation/v1",
        cutoff_epoch_field="six_book_cutoff_epoch",
        cutoff_utc_field="six_book_cutoff_utc",
        prior_label="6-book",
        ordered_book_ids=OPTION1_ORDERED_BOOK_IDS,
        added_book_ids=OPTION1_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option1_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option1_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut6_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path,
        receipt_path=receipt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def record_option2_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Durably record Option 2 (20-book) activation after verifying drain, option1 cutoff, added anchors, and NY smoke receipt."""
    return _record_option_activation(
        cutover_label="option2",
        cli_flag="--record-option2-activation",
        activation_key=PHASE1_OPTION2_ACTIVATION_KEY,
        schema="sota-option2-activation/v1",
        cutoff_epoch_field="option1_cutoff_epoch",
        cutoff_utc_field="option1_cutoff_utc",
        prior_label="option1",
        ordered_book_ids=OPTION2_ORDERED_BOOK_IDS,
        added_book_ids=OPTION2_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option2_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option2_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt1_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path,
        receipt_path=receipt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def record_option3_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Durably record Option 3 (23-book) activation after verifying drain, option2 cutoff, added anchors, and NY smoke receipt."""
    return _record_option_activation(
        cutover_label="option3",
        cli_flag="--record-option3-activation",
        activation_key=PHASE1_OPTION3_ACTIVATION_KEY,
        schema="sota-option3-activation/v1",
        cutoff_epoch_field="option2_cutoff_epoch",
        cutoff_utc_field="option2_cutoff_utc",
        prior_label="option2",
        ordered_book_ids=OPTION3_ORDERED_BOOK_IDS,
        added_book_ids=OPTION3_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option3_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option3_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt2_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path,
        receipt_path=receipt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
    )


def record_option3a_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Durably record Option 3A (14-book) activation after verifying drain, option2 cutoff, added anchors, and live quote smoke receipt."""
    return _record_option_activation(
        cutover_label="option3a",
        cli_flag="--record-option3a-activation",
        activation_key=PHASE1_OPTION3A_ACTIVATION_KEY,
        schema="sota-option3a-activation/v1",
        cutoff_epoch_field="option2_cutoff_epoch",
        cutoff_utc_field="option2_cutoff_utc",
        prior_label="option2",
        ordered_book_ids=OPTION3A_ORDERED_BOOK_IDS,
        added_book_ids=OPTION3A_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option3a_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option3a_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt2_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path,
        receipt_path=receipt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
        quote_window_fn=_is_option3a_live_quote_window_utc,
    )


def record_option4_activation(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    smoke_receipt_path: Path,
    receipt_path: Path,
    repo_root: Path = LEXICAL_REPO_ROOT,
    pw_home: Path | None = None,
    now_epoch: int | None = None,
    demo_ignore_payout_gate: bool = False,
) -> dict[str, Any]:
    """Durably record Option 4 (17-book) activation after verifying drain, option3a cutoff, added anchors, and live quote smoke receipt."""
    return _record_option_activation(
        cutover_label="option4",
        cli_flag="--record-option4-activation",
        activation_key=PHASE1_OPTION4_ACTIVATION_KEY,
        schema="sota-option4-activation/v1",
        cutoff_epoch_field="option3a_cutoff_epoch",
        cutoff_utc_field="option3a_cutoff_utc",
        prior_label="option3a",
        ordered_book_ids=OPTION4_ORDERED_BOOK_IDS,
        added_book_ids=OPTION4_ADDED_BOOK_IDS,
        require_cutoff_fn=assert_option4_cutover_cutoff_sealed,
        validate_activation_fn=lambda rec, *, expected_account_id, expected_cut_epoch, expected_added_books, now_epoch, allow_demo_ignore_payout_gate: validate_option4_activation_record(
            rec,
            expected_account_id=expected_account_id,
            expected_cut_opt3a_epoch=expected_cut_epoch,
            expected_added_books=expected_added_books,
            now_epoch=now_epoch,
            allow_demo_ignore_payout_gate=allow_demo_ignore_payout_gate,
        ),
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        smoke_receipt_path=smoke_receipt_path,
        receipt_path=receipt_path,
        repo_root=repo_root,
        pw_home=pw_home,
        now_epoch=now_epoch,
        demo_ignore_payout_gate=demo_ignore_payout_gate,
        quote_window_fn=_is_option4_live_quote_window_utc,
        require_added_rolling_vintages=True,
    )


def _seal_cohort_cutoff(
    *,
    cli_flag: str,
    state_key: str,
    schema: str,
    cohort_label: str,
    prior_key_label: str,
    require_prior_fn: Callable[..., dict[str, Any]],
    validate_fn: Callable[..., dict[str, Any]],
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    if account_mode != "demo" or not is_valid_demo_account_id(account_id):
        raise ExecutorError(f"{cli_flag} requires a concrete demo account")
    if not str(reason or "").strip():
        raise ExecutorError(f"{cli_flag} requires non-empty --reason")
    validate_credential_isolation_receipt(
        receipt_path, expected_account_id=account_id, expected_account_mode=account_mode, pw_home=pw_home
    )
    cut_dt = _parse_iso_utc(cutoff_utc)
    if cut_dt is None or cut_dt.microsecond != 0:
        raise ExecutorError(f"cutoff_utc must be whole-second RFC3339 UTC, got {cutoff_utc!r}")
    cut_ep = int(cut_dt.timestamp())
    now_dt = utc_now().astimezone(timezone.utc)
    now_ep = int(now_dt.timestamp())
    if cut_ep > now_ep:
        raise ExecutorError(f"cutoff_utc {cutoff_utc!r} is in the future relative to sealing time")
    cut_iso = datetime.fromtimestamp(cut_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    locks = canonical_sota_lock_paths(queue_db, pw_home=pw_home)
    with acquire_ordered_locks([(locks["acct"], True, True), (locks["queue"], True, True)]):
        conn = connect_sota_queue_v3(queue_db, expected_account_id=account_id, expected_account_mode=account_mode)
        try:
            prior_cut = require_prior_fn(conn, expected_account_id=account_id)
            if cut_ep < int(prior_cut["cutoff_epoch"]):
                raise ExecutorError(f"{cohort_label} cutoff_utc cannot precede sealed {prior_key_label}")
            ex = conn.execute("SELECT value_json FROM sota_risk_state WHERE key=?", (state_key,)).fetchone()
            if ex is not None:
                ex_obj = json.loads(str(ex[0]))
                validate_fn(ex_obj, expected_account_id=account_id)
                if ex_obj.get("cutoff_epoch") == cut_ep:
                    return {"status": "idempotent_existing_cutoff", "cutoff": ex_obj}
                raise ExecutorError(f"conflicting {state_key} already sealed")
            unresolved = int(conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent','buy_unknown')").fetchone()[0])
            open_c = int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status IN ('open','unknown')").fetchone()[0])
            if unresolved > 0 or open_c > 0:
                raise ExecutorError(f"cannot seal {cohort_label} cutoff while unresolved={unresolved} or open/unknown={open_c}")
            latest_settled_ep = _latest_settled_contract_close_epoch(conn)
            if latest_settled_ep is not None and cut_ep < latest_settled_ep:
                raise ExecutorError(
                    f"cannot backdate {cohort_label} cutoff ({cut_ep}) earlier than latest settled contract ({latest_settled_ep})"
                )
            sealed_dt = utc_now().astimezone(timezone.utc)
            if cut_ep > int(sealed_dt.timestamp()):
                raise ExecutorError(f"cutoff_utc {cutoff_utc!r} exceeds sealing clock")
            rec = {
                "schema": schema,
                "account_id": account_id,
                "cutoff_utc": cut_iso,
                "cutoff_epoch": cut_ep,
                "reason": str(reason).strip(),
                "sealed_utc": utc_iso(sealed_dt),
            }
            validate_fn(rec, expected_account_id=account_id)
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES (?, ?, ?)",
                    (state_key, json.dumps(rec, sort_keys=True), rec["sealed_utc"]),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return {"status": "sealed", "cutoff": rec}
        finally:
            conn.close()


def seal_4book_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the 4-book (4/4/4) observation cutoff in sota_risk_state prior to any 5-book cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-4book-cohort-cutoff",
        state_key="phase1_4book_cohort_cutoff",
        schema="sota-4book-cohort-cutoff/v1",
        cohort_label="4-book",
        prior_key_label="phase1_3book_cohort_cutoff",
        require_prior_fn=assert_4book_cutover_cutoff_sealed,
        validate_fn=validate_4book_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def seal_5book_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the 5-book (5/4/4) observation cutoff in sota_risk_state prior to any 6-book cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-5book-cohort-cutoff",
        state_key="phase1_5book_cohort_cutoff",
        schema="sota-5book-cohort-cutoff/v1",
        cohort_label="5-book",
        prior_key_label="phase1_4book_cohort_cutoff",
        require_prior_fn=assert_5book_cutover_cutoff_sealed,
        validate_fn=validate_5book_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def seal_6book_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the 6-book (6/4/4) observation cutoff in sota_risk_state prior to any Option 1 (18-book) cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-6book-cohort-cutoff",
        state_key="phase1_6book_cohort_cutoff",
        schema="sota-6book-cohort-cutoff/v1",
        cohort_label="6-book",
        prior_key_label="phase1_5book_cohort_cutoff",
        require_prior_fn=assert_6book_cutover_cutoff_sealed,
        validate_fn=validate_6book_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def seal_option1_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the Option 1 (18/10/11) observation cutoff in sota_risk_state prior to any Option 2 (20-book) cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-option1-cohort-cutoff",
        state_key="phase1_option1_cohort_cutoff",
        schema="sota-option1-cohort-cutoff/v1",
        cohort_label="option1",
        prior_key_label="phase1_6book_cohort_cutoff",
        require_prior_fn=assert_option1_cutover_cutoff_sealed,
        validate_fn=validate_option1_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def seal_option2_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the Option 2 (20/12/13) observation cutoff in sota_risk_state prior to any Option 3 (23-book) cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-option2-cohort-cutoff",
        state_key="phase1_option2_cohort_cutoff",
        schema="sota-option2-cohort-cutoff/v1",
        cohort_label="option2",
        prior_key_label="phase1_option1_cohort_cutoff",
        require_prior_fn=assert_option2_cutover_cutoff_sealed,
        validate_fn=validate_option2_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def seal_option3a_cohort_cutoff(
    *,
    queue_db: Path,
    account_id: str,
    account_mode: str,
    cutoff_utc: str,
    reason: str,
    receipt_path: Path,
    pw_home: Path | None = None,
) -> dict[str, Any]:
    """Durably seal the Option 3A (14/7/8) observation cutoff in sota_risk_state prior to any Option 4 (17-book) cutover."""
    return _seal_cohort_cutoff(
        cli_flag="--seal-option3a-cohort-cutoff",
        state_key="phase1_option3a_cohort_cutoff",
        schema="sota-option3a-cohort-cutoff/v1",
        cohort_label="option3a",
        prior_key_label="phase1_option2_cohort_cutoff",
        require_prior_fn=assert_option3a_cutover_cutoff_sealed,
        validate_fn=validate_option3a_cohort_cutoff_record,
        queue_db=queue_db,
        account_id=account_id,
        account_mode=account_mode,
        cutoff_utc=cutoff_utc,
        reason=reason,
        receipt_path=receipt_path,
        pw_home=pw_home,
    )


def clear_stale_legacy_lock(*, account_id: str, account_mode: str = "demo", lock_root: Path | None = None) -> dict[str, Any]:
    """--clear-stale-legacy-lock: verifies dead PID and unlinks stale legacy ExecutorLock (refuses live PID)."""
    lroot = canonical_lock_root(lock_root)
    lkey = sota_account_lock_key(account_id, account_mode)
    lpath = executor_lock_path(lroot, lkey)
    if not lpath.exists():
        return {"cleared": False, "reason": "not_present", "path": str(lpath)}
    try:
        meta = json.loads(lpath.read_text(encoding="utf-8"))
        pid = int(meta.get("pid", -1))
    except Exception as exc:
        raise ExecutorError(f"cannot parse legacy lockfile {lpath}: {exc}") from exc
    if pid <= 1:
        raise ExecutorError(f"refusing invalid PID {pid} in legacy lockfile {lpath}")
    # Verify PID is dead (os.kill(pid, 0) raises ProcessLookupError)
    try:
        os.kill(pid, 0)
        raise ExecutorError(f"refusing to clear legacy lock held by live PID {pid}: {lpath}")
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        raise ExecutorError(f"refusing to clear legacy lock held by live PID {pid} (EPERM): {lpath}") from exc
    lpath.unlink()
    return {"cleared": True, "dead_pid": pid, "path": str(lpath)}


@dataclass(frozen=True)
class RiskBreakerConfig:
    max_stake_usd: float = 5.0
    max_daily_loss_usd: float = 25.0
    max_drawdown_usd: float = 50.0
    max_open_contracts: int = 4
    max_usd_factor_open: int = 2
    max_jpy_factor_open: int = 2
    max_vol_pair_open: int = 1
    same_book_min_gap_seconds: int = 900


def check_risk_and_exposure(
    conn: sqlite3.Connection,
    *,
    book_id: str,
    pair: str,
    horizon_minutes: int,
    side: str,
    stake_usd: float,
    cfg: RiskBreakerConfig,
    now_utc: datetime | None = None,
    signal_close_utc: str | None = None,
    venue_time_epoch: int | None = None,
    ignore_portfolio_limits: bool = False,
    enforce_book_nonoverlap: bool = False,
    book_max_open: int = 1,
    book_cooldown_gap_s: int | None = None,
) -> str | None:
    """Return rejection reason if latch, unresolved buy, cooldown, currency-leg cap, or unbounded-int risk cap trips."""
    if isinstance(book_max_open, bool) or not isinstance(book_max_open, int) or book_max_open < 1:
        raise ValueError(f"book_max_open must be an integer >= 1, got {book_max_open!r}")
    if book_cooldown_gap_s is not None and (
        isinstance(book_cooldown_gap_s, bool) or not isinstance(book_cooldown_gap_s, int) or book_cooldown_gap_s < 0
    ):
        raise ValueError(f"book_cooldown_gap_s must be a non-negative integer, got {book_cooldown_gap_s!r}")
    now = (now_utc or utc_now()).astimezone(timezone.utc)
    if is_safety_latch_set(conn) is not None:
        return "phase1_safety_latch_active"
    if not math.isfinite(stake_usd) or stake_usd <= 0.0:
        return "invalid_stake"
    if stake_usd > cfg.max_stake_usd + 1e-9:
        return "stake_exceeds_max_stake_usd"

    uncertain_sigs = int(
        conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent', 'buy_unknown')").fetchone()[0]
    )
    unknown_contracts = int(
        conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status = 'unknown'").fetchone()[0]
    )
    if uncertain_sigs > 0 or unknown_contracts > 0:
        return "unresolved_buy_uncertainty_halt"
    if ignore_portfolio_limits and not enforce_book_nonoverlap:
        return None

    effective_book_max_open = int(book_max_open) if (ignore_portfolio_limits and enforce_book_nonoverlap) else 1
    stagger_gap_s = max(60, (int(horizon_minutes) * 60) // effective_book_max_open)

    open_rows = conn.execute(
        "SELECT book_id, pair, horizon_minutes, side, opened_utc FROM sota_contracts WHERE status = 'open'"
    ).fetchall()
    if not ignore_portfolio_limits and cfg.max_open_contracts > 0 and len(open_rows) >= cfg.max_open_contracts:
        return "max_open_contracts_reached"
    same_book_open = sum(1 for r in open_rows if str(r["book_id"]) == book_id)
    if same_book_open >= effective_book_max_open:
        return "same_book_open_contract_active"

    # Direct same-generation venue-time cooldown (spec §3.4: venue_epoch > venue_end_epoch when max_open==1,
    # or >= stagger_gap_s after latest venue_start_epoch when Demo staggered max_open > 1) + bar-close spacing
    con_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sota_contracts)").fetchall()}
    if venue_time_epoch is not None and "venue_end_epoch" in con_cols:
        if effective_book_max_open == 1:
            if "venue_start_epoch" in con_cols and "horizon_minutes" in con_cols:
                active_ve = conn.execute(
                    """
                    SELECT MAX(
                        COALESCE(
                            venue_end_epoch,
                            CASE
                                WHEN venue_start_epoch IS NOT NULL AND horizon_minutes IS NOT NULL AND horizon_minutes > 0
                                THEN venue_start_epoch + horizon_minutes * 60
                            END
                        )
                    ) FROM sota_contracts
                    WHERE book_id = ?
                      AND (
                          venue_end_epoch IS NOT NULL
                          OR (venue_start_epoch IS NOT NULL AND horizon_minutes IS NOT NULL AND horizon_minutes > 0)
                      )
                    """,
                    (book_id,),
                ).fetchone()[0]
            else:
                active_ve = conn.execute(
                    """
                    SELECT MAX(venue_end_epoch) FROM sota_contracts
                    WHERE book_id = ? AND venue_end_epoch IS NOT NULL
                    """,
                    (book_id,),
                ).fetchone()[0]
            if active_ve is not None and int(venue_time_epoch) <= int(active_ve):
                return "venue_clock_cooldown_active"
        else:
            if "venue_start_epoch" in con_cols and "horizon_minutes" in con_cols:
                if same_book_open > 0:
                    unanchored_open = conn.execute(
                        """
                        SELECT 1 FROM sota_contracts
                        WHERE book_id = ? AND status = 'open'
                          AND venue_start_epoch IS NULL
                          AND (venue_end_epoch IS NULL OR horizon_minutes IS NULL OR horizon_minutes <= 0)
                        LIMIT 1
                        """,
                        (book_id,),
                    ).fetchone()
                    if unanchored_open is not None:
                        return "venue_clock_cooldown_active"
                latest_vs = conn.execute(
                    """
                    SELECT MAX(
                        COALESCE(
                            venue_start_epoch,
                            CASE
                                WHEN venue_end_epoch IS NOT NULL AND horizon_minutes IS NOT NULL AND horizon_minutes > 0
                                THEN venue_end_epoch - horizon_minutes * 60
                            END
                        )
                    ) FROM sota_contracts
                    WHERE book_id = ?
                      AND (
                          venue_start_epoch IS NOT NULL
                          OR (venue_end_epoch IS NOT NULL AND horizon_minutes IS NOT NULL AND horizon_minutes > 0)
                      )
                    """,
                    (book_id,),
                ).fetchone()[0]
                if latest_vs is not None and int(venue_time_epoch) < int(latest_vs) + stagger_gap_s:
                    return "venue_clock_cooldown_active"

    min_gap = (
        max(int(horizon_minutes) * 60, int(book_cooldown_gap_s or 0), int(cfg.same_book_min_gap_seconds))
        if effective_book_max_open == 1
        else stagger_gap_s
    )
    if min_gap > 0:
        ref_dt = _parse_iso_utc(signal_close_utc) or now
        recent_rows = conn.execute(
            """
            SELECT c.opened_utc, COALESCE(c.signal_close_utc, s.signal_close_utc) AS sig_close
            FROM sota_contracts c
            LEFT JOIN sota_signals s ON s.signal_id = c.signal_id
            WHERE c.book_id = ? AND c.pair = ? AND c.horizon_minutes = ?
            ORDER BY c.opened_utc DESC LIMIT 20
            """,
            (book_id, pair.upper(), int(horizon_minutes)),
        ).fetchall()
        for r in recent_rows:
            prev_dt = _parse_iso_utc(r["sig_close"]) or _parse_iso_utc(r["opened_utc"])
            if prev_dt is not None and 0.0 <= (ref_dt - prev_dt).total_seconds() < float(min_gap) - 1e-6:
                return "same_pair_horizon_cooldown"

    if ignore_portfolio_limits:
        return None

    want_legs = currency_leg_exposure(pair, side)
    leg_counts: dict[str, int] = {}
    for r in open_rows:
        r_legs = currency_leg_exposure(str(r["pair"]), str(r["side"]))
        for ccy, sign in r_legs.items():
            if want_legs.get(ccy) == sign:
                leg_counts[ccy] = leg_counts.get(ccy, 0) + 1

    if cfg.max_usd_factor_open > 0 and "USD" in want_legs and leg_counts.get("USD", 0) >= cfg.max_usd_factor_open:
        return "max_usd_factor_open_reached"
    if cfg.max_jpy_factor_open > 0 and "JPY" in want_legs and leg_counts.get("JPY", 0) >= cfg.max_jpy_factor_open:
        return "max_jpy_factor_open_reached"
    if cfg.max_vol_pair_open > 0:
        for ccy in want_legs:
            if ccy.startswith("VOL_") and leg_counts.get(ccy, 0) >= cfg.max_vol_pair_open:
                return "max_vol_pair_open_reached"

    # Unbounded Python int risk sums (immune to SQLite 64-bit SUM overflow!)
    day_prefix = now.strftime("%Y-%m-%d")
    daily_profit_cents = sum(
        int(r[0])
        for r in conn.execute(
            """
            SELECT profit_cents FROM sota_contracts
            WHERE status IN ('won','lost','sold','expired','cancelled')
              AND closed_utc LIKE ? AND profit_cents IS NOT NULL
            """,
            (f"{day_prefix}%",),
        ).fetchall()
    )
    open_risk_cents = sum(
        int(r[0])
        for r in conn.execute(
            "SELECT buy_price_cents FROM sota_contracts WHERE status = 'open' AND buy_price_cents IS NOT NULL"
        ).fetchall()
    )
    new_stake_cents = int(round(stake_usd * 100))
    worst_daily_loss_cents = -daily_profit_cents + open_risk_cents + new_stake_cents
    if cfg.max_daily_loss_usd > 0 and worst_daily_loss_cents > int(round(cfg.max_daily_loss_usd * 100)):
        return "daily_loss_circuit_breaker"

    settled_profits = [
        int(r[0])
        for r in conn.execute(
            """
            SELECT profit_cents FROM sota_contracts
            WHERE status IN ('won','lost','sold','expired','cancelled') AND profit_cents IS NOT NULL
            ORDER BY closed_utc ASC, contract_id ASC
            """
        ).fetchall()
    ]
    cum = 0
    peak = 0
    for p_c in settled_profits:
        cum += p_c
        if cum > peak:
            peak = cum
    worst_drawdown_cents = (peak - cum) + open_risk_cents + new_stake_cents
    if cfg.max_drawdown_usd > 0 and worst_drawdown_cents > int(round(cfg.max_drawdown_usd * 100)):
        return "max_drawdown_circuit_breaker"

    return None


# ---------------------------------------------------------------------------
# SOTA Executor Engine
# ---------------------------------------------------------------------------

_UNSET = object()

_DEMO_BYPASSABLE_PAYOUT_REASONS: frozenset[str] = frozenset(
    {
        "payout_below_exact_rational_floor",
        "edge_not_positive",
        "breakeven_too_high",
        "payout_below_floor",
        "calibrated_ev_below_margin",
    }
)


def _demo_reference_payout_ratio(
    *,
    horizon_minutes: int,
    min_payout_ratio: Any = None,
) -> float:
    """Return fixed backtest reference payout ratio for calibrated EV parity under Demo payout bypass.

    Matches certified/reverified DEV reference payouts (1.80 for 15-minute contracts, 1.82 for 30+ minute
    contracts), raised to min_payout_ratio only when a book explicitly pins a higher payout floor.
    """
    if isinstance(horizon_minutes, bool) or not isinstance(horizon_minutes, int) or horizon_minutes <= 0:
        raise ExecutorError(f"invalid horizon_minutes for demo reference payout: {horizon_minutes!r}")
    base_ref = 1.82 if horizon_minutes >= 30 else 1.80
    if min_payout_ratio is None:
        return base_ref
    if isinstance(min_payout_ratio, bool) or not isinstance(min_payout_ratio, (int, float)):
        raise ExecutorError(f"invalid min_payout_ratio for demo reference payout: {min_payout_ratio!r}")
    mp = float(min_payout_ratio)
    if not math.isfinite(mp) or mp <= 1.0:
        raise ExecutorError(f"invalid min_payout_ratio for demo reference payout: {min_payout_ratio!r}")
    return max(base_ref, mp)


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


class _DailyRotatingJsonlLogger(JsonlLogger):
    """UTC-midnight-rotating JSONL logger keeping shared deriv_runtime_core.py byte-identical."""

    def write(self, event: str, **fields: Any) -> None:
        now_utc = datetime.now(timezone.utc)
        self.path = self.log_dir / f"{now_utc.date().isoformat()}.jsonl"
        row = {
            "event": event,
            "timestamp_utc": now_utc.isoformat(),
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True, default=_core_json_default) + "\n")


def _risefall_route_conflicts(
    evidence: dict[str, Any], symbol: str, contract_type: str, *, require_route: bool = False
) -> bool:
    """Reject inconsistent aliases. Recovery and settlement also require a complete POC route."""
    if require_route and (
        "contract_type" not in evidence or not ("underlying" in evidence or "underlying_symbol" in evidence)
    ):
        return True
    return ("contract_type" in evidence and evidence["contract_type"] != contract_type) or any(
        key in evidence and evidence[key] != symbol for key in ("symbol", "underlying_symbol", "underlying")
    )


class SotaTradeExecutor:
    def __init__(
        self,
        *,
        account_mode: str,
        stake_usd: float,
        db_path: Path,
        log_dir: Path,
        risk_cfg: RiskBreakerConfig,
        absolute_breakeven_ceiling: float = 0.60,
        ev_margin: float = 0.005,
        dry_run_proposal_only: bool = False,
        demo_ignore_payout_gate: bool = False,
        demo_ignore_risk_limits: bool = False,
        demo_enforce_book_nonoverlap: bool = False,
        demo_max_open_per_book: int = 1,
        max_signal_age_s: float = 45.0,
        max_buy_dispatch_delay_s: float = 4.0,
        env: DerivEnv | None = None,
        rolling_handles: dict[str, RollingSotaBookHandle] | None = None,
        portfolio_cohort_mode: str = "3book",
    ):
        self.account_mode = str(account_mode).strip().lower()
        self.demo_ignore_payout_gate = bool(demo_ignore_payout_gate)
        if self.demo_ignore_payout_gate and self.account_mode != "demo":
            raise ExecutorError(
                f"demo_ignore_payout_gate is strictly forbidden outside account_mode='demo', got {self.account_mode!r}"
            )
        self.demo_ignore_risk_limits = bool(demo_ignore_risk_limits)
        if self.demo_ignore_risk_limits and self.account_mode != "demo":
            raise ExecutorError(
                f"demo_ignore_risk_limits is strictly forbidden outside account_mode='demo', got {self.account_mode!r}"
            )
        self.demo_enforce_book_nonoverlap = bool(demo_enforce_book_nonoverlap)
        if self.demo_enforce_book_nonoverlap:
            if self.account_mode != "demo":
                raise ExecutorError(
                    f"demo_enforce_book_nonoverlap is strictly forbidden outside account_mode='demo', got {self.account_mode!r}"
                )
            if not self.demo_ignore_risk_limits:
                raise ExecutorError("demo_enforce_book_nonoverlap requires demo_ignore_risk_limits")
        if (
            isinstance(demo_max_open_per_book, bool)
            or not isinstance(demo_max_open_per_book, int)
            or demo_max_open_per_book < 1
        ):
            raise ExecutorError(f"demo_max_open_per_book must be an integer >= 1, got {demo_max_open_per_book!r}")
        self.demo_max_open_per_book = int(demo_max_open_per_book)
        if self.demo_max_open_per_book > 1:
            if self.account_mode != "demo":
                raise ExecutorError(
                    f"demo_max_open_per_book > 1 is strictly forbidden outside account_mode='demo', got {self.account_mode!r}"
                )
            if not (self.demo_ignore_risk_limits and self.demo_enforce_book_nonoverlap):
                raise ExecutorError(
                    "demo_max_open_per_book > 1 requires demo_ignore_risk_limits and demo_enforce_book_nonoverlap"
                )
        self.portfolio_cohort_mode = str(portfolio_cohort_mode)
        _validate_option3a_demo_risk_bypass(
            self.portfolio_cohort_mode, demo_ignore_risk_limits=self.demo_ignore_risk_limits,
            demo_enforce_book_nonoverlap=self.demo_enforce_book_nonoverlap,
            demo_max_open_per_book=self.demo_max_open_per_book,
        )
        self.stake_usd = float(stake_usd)
        self.db_path = Path(db_path)
        self.log_dir = Path(log_dir)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.kill_path = self.log_dir / "KILL"
        # MAJOR #2: Graceful fallback when log_dir is unwritable so latched reconciliation-only startup NEVER fails!
        self.logger: JsonlLogger | None = None
        try:
            self.logger = _DailyRotatingJsonlLogger(self.log_dir / f"sota_executor_{self.account_mode}")
        except OSError:
            self.logger = None
        self.risk_cfg = risk_cfg
        self.absolute_breakeven_ceiling = float(absolute_breakeven_ceiling)
        self.ev_margin = float(ev_margin)
        self.dry_run_proposal_only = bool(dry_run_proposal_only)
        self.max_signal_age_s = float(max_signal_age_s)
        self.max_buy_dispatch_delay_s = float(max_buy_dispatch_delay_s)
        self.env = env
        self.rolling_handles: dict[str, RollingSotaBookHandle] = dict(rolling_handles or {})
        self.client: Any = None
        self.transport_kind: str = "options_otp"
        self._authorized_reconnect_epoch: int = -1
        self.last_venue_time_epoch: int | None = None
        self.last_venue_time_mono: float | None = None
        self.consecutive_reconcile_errors = 0
        self._demo_auth_disconnect_paused = False

    def _demo_transient_auto_recover(self) -> bool:
        return bool(self.demo_ignore_risk_limits and self.account_mode == "demo")

    def _is_transient_account_read_error(self, exc: BaseException) -> bool:
        if _is_transient_transport_error(exc):
            return True
        return (
            isinstance(exc, ExecutorError)
            and str(exc) == "send_class 'account_read' requires verified identity on current generation"
            and isinstance(self.client, SotaDerivAsyncClient)
            and not self.client.is_identity_verified()
        )

    def _record_reconcile_failure(self, *, auto_recover_demo: bool, pause_reason: str, **pause_detail: Any) -> None:
        self.consecutive_reconcile_errors += 1
        if self.consecutive_reconcile_errors >= 5:
            if auto_recover_demo:
                if self.consecutive_reconcile_errors == 5:
                    self._safe_log(
                        "reconcile_transient_pause_demo",
                        reason=pause_reason,
                        count=self.consecutive_reconcile_errors,
                        **pause_detail,
                    )
            else:
                self.trip_kill_switch("consecutive_reconcile_errors", count=self.consecutive_reconcile_errors)

    def _clear_reconcile_error_streak(self) -> None:
        prev = self.consecutive_reconcile_errors
        was_paused = self._demo_auth_disconnect_paused
        self.consecutive_reconcile_errors = 0
        self._demo_auth_disconnect_paused = False
        if (prev > 0 or was_paused) and self._demo_transient_auto_recover():
            self._safe_log("reconcile_transient_recovered_demo", previous_error_streak=prev)

    def _set_venue_time_epoch(self, venue_ep: int) -> None:
        self.last_venue_time_epoch = int(venue_ep)
        self.last_venue_time_mono = time.monotonic()

    def _projected_venue_epoch(self) -> float | None:
        if self.last_venue_time_epoch is None:
            return None
        if self.last_venue_time_mono is None:
            return float(self.last_venue_time_epoch)
        return float(self.last_venue_time_epoch) + max(0.0, time.monotonic() - self.last_venue_time_mono)

    def _open_contract_counts(self, conn: sqlite3.Connection, book_id: str, pair: str) -> dict[str, int]:
        rows = conn.execute("SELECT book_id, pair FROM sota_contracts WHERE status = 'open'").fetchall()
        pair_u = str(pair).upper()
        return {
            "open_contracts_total": len(rows),
            "open_contracts_same_book": sum(1 for r in rows if str(r[0]) == book_id),
            "open_contracts_same_pair": sum(1 for r in rows if str(r[1]).upper() == pair_u),
        }

    def _safe_log(self, event: str, **fields: Any) -> None:
        if self.logger is None:
            return
        try:
            self.logger.write(event, **fields)
        except OSError:
            pass

    def trip_kill_switch(self, reason: str, **detail: Any) -> None:
        try:
            self.kill_path.write_text(json.dumps({"tripped_utc": utc_iso(), "reason": reason, **detail}) + "\n", encoding="utf-8")
        except OSError:
            pass
        self._safe_log("kill_switch_tripped", reason=reason, **detail)

    async def _call_typed(
        self,
        send_class: str,
        payload: dict[str, Any],
        *,
        timeout: float = 6.0,
        expected_generation: int | None = None,
        send_guard_fn: Callable[[str, dict[str, Any]], None] | None = None,
        extra_send_lock_ctx: Callable[[], Any] | None = None,
        send_timeout_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        assert self.client is not None
        if isinstance(self.client, SotaDerivAsyncClient):
            if send_class == "account_read":
                return await self.client.request_account_read(payload, timeout=timeout, expected_generation=expected_generation)
            if send_class == "proposal":
                return await self.client.request_proposal(
                    payload,
                    timeout=timeout,
                    expected_generation=expected_generation,
                    send_guard_fn=send_guard_fn,
                    extra_send_lock_ctx=extra_send_lock_ctx,
                    send_timeout_fn=send_timeout_fn,
                )
            if send_class == "trade_mutation":
                return await self.client.request_trade_mutation(
                    payload,
                    timeout=timeout,
                    expected_generation=expected_generation,
                    send_guard_fn=send_guard_fn,
                    extra_send_lock_ctx=extra_send_lock_ctx,
                    send_timeout_fn=send_timeout_fn,
                )
            if send_class == "identity":
                return await self.client.request_identity(payload, timeout=timeout)
            return await self.client.request_public_read(payload, timeout=timeout)
        return await self.client.request(payload, timeout=timeout)

    async def ensure_authenticated(self, *, timeout: float = 10.0) -> None:
        """Verify server-side account loginid, USD currency, virtual/real mode & venue clock across reconnects."""
        if self.client is None or self.env is None:
            return
        if isinstance(self.client, SotaDerivAsyncClient):
            if self.client.is_identity_verified():
                return
            deadline = time.monotonic() + max(0.0, float(timeout))
            last_transient: _TransientAuthReconnectError | None = None
            for attempt in range(5):
                if self.client.is_identity_verified():
                    return
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                ex_gen = (
                    self.client.transient_exhausted_otp_generation()
                    if self.transport_kind == "options_otp"
                    else None
                )
                try:
                    await self.client.wait_connected(
                        timeout=rem,
                        min_generation=(ex_gen + 1) if ex_gen is not None else None,
                    )
                except DerivAPIError as exc:
                    safe_c = _scrub_secret_text(str(exc), pat=self.env.pat, account_id=self.env.account_id)[:180]
                    if self.client.is_terminal:
                        raise ExecutorError(f"auth client unavailable: {safe_c}") from None
                    last_transient = _TransientAuthReconnectError(
                        "auth OTP bootstrap awaiting replacement generation"
                        if ex_gen is not None
                        else f"auth client not connected: {safe_c}"
                    )
                    break
                if self.client.is_identity_verified():
                    return
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    last_transient = _TransientAuthReconnectError("auth identity handshake timed out after reconnect")
                    break
                gen_before = self.client.generation
                try:
                    self._set_venue_time_epoch(
                        await self.client.establish_identity(
                            account_id=self.env.account_id,
                            account_mode=self.account_mode,
                            transport_kind=self.transport_kind,
                            pat=self.env.pat,
                            timeout=rem,
                        )
                    )
                    return
                except _TransientAuthReconnectError as exc:
                    last_transient = exc
                    safe_r = _scrub_secret_text(str(exc), pat=self.env.pat, account_id=self.env.account_id)[:180]
                    if self.client.is_terminal:
                        raise ExecutorError(safe_r) from None
                    self._safe_log(
                        "auth_identity_reconnect_retry",
                        attempt=attempt + 1,
                        generation_before=gen_before,
                        generation_now=self.client.generation,
                        error=safe_r,
                    )
                    if self.client.generation == gen_before and self.client.is_connected() and (
                        self.transport_kind != "options_otp"
                        or self.client.transient_exhausted_otp_generation() is None
                    ):
                        await asyncio.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            if last_transient is not None:
                raise last_transient
            raise _TransientAuthReconnectError("auth identity handshake timed out during reconnect")

        reconnects = int(getattr(self.client, "stats", {}).get("reconnects", 0))
        if reconnects == self._authorized_reconnect_epoch:
            return
        if self.transport_kind == "v3_authorize":
            try:
                auth_resp = await self.client.request({"authorize": self.env.pat}, timeout=10.0)
            except Exception as exc:
                safe_msg = str(exc).replace(self.env.pat, "[REDACTED_PAT]") if self.env.pat else str(exc)
                raise ExecutorError(f"v3_authorize request failed: {safe_msg}") from None
            auth_info = auth_resp.get("authorize") or {}
            loginid = str(auth_info.get("loginid") or "").strip()
            ccy = str(auth_info.get("currency") or "").strip().upper()
            is_virt = bool(auth_info.get("is_virtual"))
            if not loginid or loginid != self.env.account_id:
                raise ExecutorError(
                    f"PAT authorized account mismatch: got={redact_account_id(loginid)} != expected={redact_account_id(self.env.account_id)}"
                )
            if ccy != "USD":
                raise ExecutorError(f"SOTA executor requires USD account currency, got {ccy!r}")
            if self.account_mode == "live" and is_virt:
                raise ExecutorError("live mode refused: token authorized a virtual account")
            if self.account_mode == "demo" and not is_virt:
                raise ExecutorError("demo mode refused: token authorized a non-virtual account")
        else:
            bal_resp = await self.client.request({"balance": 1}, timeout=10.0)
            bal_info = bal_resp.get("balance") or {}
            loginid = str(bal_info.get("loginid") or "").strip()
            ccy = str(bal_info.get("currency") or "").strip().upper()
            if loginid and loginid != self.env.account_id:
                raise ExecutorError(
                    f"OTP socket account mismatch: got={redact_account_id(loginid)} != expected={redact_account_id(self.env.account_id)}"
                )
            if ccy != "USD":
                raise ExecutorError(f"SOTA executor requires USD account currency on OTP socket, got {ccy!r}")
        self._authorized_reconnect_epoch = reconnects

    def pre_proposal_gate(self, payload: dict[str, Any], now_utc: datetime | None = None) -> str | None:
        now = (now_utc or utc_now()).astimezone(timezone.utc)
        try:
            check_kill_switch(self.kill_path, self.logger)
        except ExecutorError:
            return "kill_switch_triggered"
        if self._demo_transient_auto_recover() and (self.consecutive_reconcile_errors > 0 or self._demo_auth_disconnect_paused):
            return "reconcile_transient_disconnect_pause"
        raw_session_mode = payload.get("session_mode", "ny")
        if type(raw_session_mode) is not str or raw_session_mode not in VALID_SESSION_MODES:
            return "unsupported_session_mode"
        raw_strict_session = payload.get("strict_whole_contract_session", False)
        if type(raw_strict_session) is not bool:
            return "invalid_strict_whole_contract_session"
        horizon = int(payload["horizon_minutes"])
        raw_cd = payload.get("cooldown_gap_s")
        if raw_cd is not None and (type(raw_cd) is not int or raw_cd < horizon * 60):
            return "invalid_cooldown_gap_s"
        if raw_strict_session and raw_session_mode not in IDEA5_SESSION_HOURS:
            return "unsupported_session_mode"
        if raw_session_mode not in {"london_full", "tokyo_asia"}:
            if not is_ny_session(now):
                return "outside_ny_session"
        if not is_venue_sub5h_open(now, horizon):
            return "venue_sub5h_blackout_21_24_utc"
        if after_last_start_cutoff_v2(now, horizon):
            return "after_last_start_cutoff"
        if payload.get("drop_ny_16h") and is_ny_16h_haircut_window(now):
            return "excluded_ny_16h_payout_haircut_window"

        close_dt = _parse_iso_utc(str(payload.get("signal_close_utc", "")))
        if close_dt is None:
            return "invalid_signal_close_utc"
        if raw_strict_session:
            if not is_idea5_whole_contract_tradeable_utc(now, horizon) or not is_idea5_whole_contract_tradeable_utc(
                close_dt, horizon
            ):
                return "venue_whole_contract_blackout_or_rollover"
            if not is_idea5_session_decision_utc(
                close_dt, horizon, raw_session_mode, delay_s=0
            ) or not is_idea5_entry_session_utc(now, horizon, raw_session_mode):
                return f"outside_{raw_session_mode}_session"
        else:
            if raw_session_mode == "ny_pm" and not _is_ny_pm_session_utc(close_dt):
                return "outside_ny_pm_session"
            if raw_session_mode == "london_full" and (
                not _is_london_full_session_utc(now, horizon) or not _is_london_full_session_utc(close_dt, horizon)
            ):
                return "outside_london_full_session"
            if raw_session_mode == "tokyo_asia" and (
                not is_tokyo_asia_session_utc(now, horizon) or not is_tokyo_asia_session_utc(close_dt, horizon)
            ):
                return "outside_tokyo_asia_session"
        age_s = (now - close_dt).total_seconds()
        if age_s < -1.0 or age_s > self.max_signal_age_s:
            return "signal_expired"
        return None

    def _is_v3_conn(self, conn: sqlite3.Connection) -> bool:
        return int(conn.execute("PRAGMA user_version").fetchone()[0]) == 3

    def _reject_status_for(self, conn: sqlite3.Connection, default_legacy: str) -> str:
        if not self._is_v3_conn(conn):
            return default_legacy
        return "expired" if default_legacy == "signal_expired" else "rejected"

    async def process_one_signal(
        self,
        conn: sqlite3.Connection,
        signal_id: str,
        payload: dict[str, Any],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        mono_start = time.monotonic()
        now = (now_utc or utc_now()).astimezone(timezone.utc)
        is_v3 = self._is_v3_conn(conn)

        def _set_sig_status(st_val: str, rsn: str, ts_dt: datetime, prop_id: str | None = None) -> None:
            if is_v3:
                conn.execute(
                    "UPDATE sota_signals SET status=?, reason=?, proposal_id=COALESCE(?, proposal_id), updated_utc=? WHERE signal_id=?",
                    (st_val, rsn, prop_id, utc_iso(ts_dt), signal_id),
                )
            else:
                conn.execute(
                    "UPDATE sota_signals SET status=?, reason=?, updated_utc=? WHERE signal_id=?",
                    (st_val, rsn, utc_iso(ts_dt), signal_id),
                )

        r_handle = self.rolling_handles.get(str(payload["book_id"]))

        def _rolling_epoch(is_post: bool, *, include_venue: bool = False) -> float:
            if is_post and getattr(self, "_post_quote_clock_fn", None) is not None:
                local_ep = float(self._post_quote_clock_fn().astimezone(timezone.utc).timestamp())
            elif now_utc is None:
                local_ep = time.time()
            else:
                local_ep = float((now + timedelta(seconds=max(0.0, time.monotonic() - mono_start))).timestamp())
            if include_venue:
                v_proj = self._projected_venue_epoch()
                if v_proj is not None:
                    return max(local_ep, v_proj)
            return local_ep

        auth_window_box: list[int | None] = [None, None]  # [valid_from_epoch, valid_until_epoch] from verified journal!

        def _verify_rolling(is_post: bool, *, include_venue: bool, persist_watermark: bool) -> float:
            assert r_handle is not None
            rem_v = r_handle.verify_vintage_active_for_signal(
                payload,
                _rolling_epoch(is_post, include_venue=include_venue),
                conn=conn,
                persist_watermark=persist_watermark,
            )
            auth_vf = r_handle._last_verified_valid_from_epoch
            auth_vu = r_handle._last_verified_valid_until_epoch
            if auth_vf is None or auth_vu is None:
                raise RollingVintageError("rolling_vintage_unauthenticated_window")
            auth_window_box[0] = auth_vf
            auth_window_box[1] = auth_vu
            if include_venue:
                v_proj = self._projected_venue_epoch()
                if v_proj is not None and v_proj < float(auth_vf):
                    raise RollingVintageError("rolling_vintage_not_yet_active_at_venue_clock")
            return rem_v

        def _fresh_rolling_remaining(is_post: bool, _fallback_rem: float) -> float:
            auth_vu = auth_window_box[1]
            if auth_vu is None:
                return 0.0
            return float(auth_vu) - _rolling_epoch(is_post, include_venue=True)

        pre_reason = self.pre_proposal_gate(payload, now_utc=now)
        if pre_reason is not None:
            status = self._reject_status_for(conn, "signal_expired" if pre_reason == "signal_expired" else "terminal_skip")
            _set_sig_status(status, pre_reason, now)
            self._safe_log("signal_rejected_pre_proposal", **{**payload, "signal_id": signal_id, "reason": pre_reason})
            return {"signal_id": signal_id, "status": status, "reason": pre_reason}

        if r_handle is not None:
            try:
                _verify_rolling(False, include_venue=False, persist_watermark=False)
            except RollingVintageError as exc:
                st_rv = self._reject_status_for(conn, "terminal_skip")
                rsn_rv = f"rolling_vintage_inactive:{str(exc)[:120]}"
                _set_sig_status(st_rv, rsn_rv, now)
                self._safe_log("signal_rejected_pre_proposal", **{**payload, "signal_id": signal_id, "reason": rsn_rv})
                return {"signal_id": signal_id, "status": st_rv, "reason": rsn_rv}

        assert self.client is not None
        try:
            await self.ensure_authenticated()
        except _TransientAuthReconnectError as exc:
            st_a = self._reject_status_for(conn, "terminal_skip")
            _set_sig_status(st_a, "auth_reconnect_unavailable", now)
            safe_sig_err = _scrub_secret_text(
                str(exc),
                pat=(self.env.pat if self.env is not None else ""),
                account_id=(self.env.account_id if self.env is not None else ""),
            )[:240]
            self._safe_log("signal_auth_unavailable", signal_id=signal_id, error=safe_sig_err)
            return {"signal_id": signal_id, "status": st_a, "reason": "auth_reconnect_unavailable"}
        expected_gen = self.client.generation if isinstance(self.client, SotaDerivAsyncClient) else None
        # MAJOR #1: Refresh same-generation venue clock on v3 before cooldown admission so cooldown never goes stale!
        if is_v3 and isinstance(self.client, SotaDerivAsyncClient):
            try:
                self._set_venue_time_epoch(
                    await self.client.fetch_venue_time_epoch(timeout=4.0, expected_generation=expected_gen)
                )
            except Exception as exc:
                st_f = self._reject_status_for(conn, "terminal_skip")
                _set_sig_status(st_f, "venue_time_refresh_failed", now)
                self._safe_log("venue_time_refresh_failed", signal_id=signal_id, error=str(exc)[:240])
                return {"signal_id": signal_id, "status": st_f, "reason": "venue_time_refresh_failed"}

        if r_handle is not None:
            try:
                _verify_rolling(False, include_venue=True, persist_watermark=True)
            except RollingVintageError as exc:
                st_rv = self._reject_status_for(conn, "terminal_skip")
                rsn_rv = f"rolling_vintage_inactive:{str(exc)[:120]}"
                _set_sig_status(st_rv, rsn_rv, now)
                self._safe_log("signal_rejected_pre_proposal", **{**payload, "signal_id": signal_id, "reason": rsn_rv})
                return {"signal_id": signal_id, "status": st_rv, "reason": rsn_rv}

        risk_reason = check_risk_and_exposure(
            conn,
            book_id=str(payload["book_id"]),
            pair=str(payload["pair"]),
            horizon_minutes=int(payload["horizon_minutes"]),
            side=str(payload["side"]),
            stake_usd=self.stake_usd,
            cfg=self.risk_cfg,
            now_utc=now,
            signal_close_utc=str(payload["signal_close_utc"]),
            venue_time_epoch=self.last_venue_time_epoch,
            ignore_portfolio_limits=(self.demo_ignore_risk_limits and self.account_mode == "demo"),
            enforce_book_nonoverlap=(self.demo_enforce_book_nonoverlap and self.account_mode == "demo"),
            book_max_open=(self.demo_max_open_per_book if (self.demo_enforce_book_nonoverlap and self.account_mode == "demo") else 1),
            book_cooldown_gap_s=payload.get("cooldown_gap_s"),
        )
        if risk_reason is not None:
            st_r = self._reject_status_for(conn, "buy_blocked_risk")
            _set_sig_status(st_r, risk_reason, now)
            self._safe_log("signal_blocked_risk", **{**payload, "signal_id": signal_id, "reason": risk_reason})
            return {"signal_id": signal_id, "status": st_r, "reason": risk_reason}
        pair = str(payload["pair"]).upper()
        side = str(payload["side"]).upper()
        horizon = int(payload["horizon_minutes"])
        family = str(payload.get("contract_family", "risefall"))
        bct = payload.get("barrier_contract_type")
        try:
            ctype = contract_type_for(side, family=family, barrier_contract_type=bct)
            sym_key = "symbol" if self.transport_kind == "v3_authorize" else "underlying_symbol"
            if family == "multiplier":
                raw_mult = payload.get("multiplier")
                if isinstance(raw_mult, bool) or raw_mult is None or int(raw_mult) < 1:
                    raise ExecutorError(f"invalid multiplier {raw_mult!r}")
                mult = int(raw_mult)
                prop_req: dict[str, Any] = {
                    "proposal": 1,
                    "amount": float(self.stake_usd),
                    "basis": "stake",
                    "contract_type": ctype,
                    "currency": "USD",
                    "multiplier": mult,
                    sym_key: SOTA_DERIV_SYMBOLS[pair],
                }
            elif family == "barrier_1d":
                if horizon != 1440:
                    raise ExecutorError(f"barrier_1d requires horizon_minutes=1440, got {horizon}")
                if payload.get("spot_ref") is None or payload.get("barrier_rel_half_width") is None:
                    raise ExecutorError("barrier_1d requires spot_ref and barrier_rel_half_width")
                hi_str, lo_str = format_barrier_levels(
                    pair, float(payload["spot_ref"]), float(payload["barrier_rel_half_width"]), ctype, side=side
                )
                prop_req = {
                    "proposal": 1,
                    "amount": float(self.stake_usd),
                    "basis": "stake",
                    "contract_type": ctype,
                    "currency": "USD",
                    "duration": 1,
                    "duration_unit": "d",
                    "barrier": hi_str,
                    sym_key: SOTA_DERIV_SYMBOLS[pair],
                }
                if lo_str is not None:
                    prop_req["barrier2"] = lo_str
            else:
                prop_req = {
                    "proposal": 1,
                    "amount": float(self.stake_usd),
                    "basis": "stake",
                    "contract_type": ctype,
                    "currency": "USD",
                    "duration": horizon,
                    "duration_unit": "m",
                    sym_key: SOTA_DERIV_SYMBOLS[pair],
                }
        except Exception as exc:
            st_f = self._reject_status_for(conn, "terminal_skip")
            _set_sig_status(st_f, "invalid_family_payload", now)
            self._safe_log("invalid_family_payload", **{**payload, "signal_id": signal_id, "error": str(exc)[:240]})
            return {"signal_id": signal_id, "status": st_f, "reason": "invalid_family_payload"}

        prop_rem_box = [2.0]

        def _rolling_prop_guard(_cls: str, _pay: dict[str, Any]) -> None:
            if r_handle is not None:
                rem_p = _verify_rolling(False, include_venue=True, persist_watermark=True)
                if rem_p <= 0.25:
                    raise ExecutorError("rolling_vintage_expiring_before_proposal_send")
                prop_rem_box[0] = rem_p

        prop_lock_ctx = (
            (lambda: r_handle.hold_transition_read_lock(nonblocking=True))
            if r_handle is not None
            else None
        )
        prop_send_timeout = (lambda: min(2.0, _fresh_rolling_remaining(False, prop_rem_box[0]))) if r_handle is not None else None

        try:
            prop_resp = await self._call_typed(
                "proposal",
                prop_req,
                timeout=4.0,
                expected_generation=expected_gen,
                send_guard_fn=_rolling_prop_guard if r_handle is not None else None,
                extra_send_lock_ctx=prop_lock_ctx,
                send_timeout_fn=prop_send_timeout,
            )
        except Exception as exc:
            st_f = self._reject_status_for(conn, "terminal_skip")
            rsn_pf = (
                f"rolling_vintage_pre_proposal_refused:{str(exc)[:120]}"
                if (r_handle is not None and isinstance(exc, ExecutorError))
                else "proposal_failed"
            )
            _set_sig_status(st_f, rsn_pf, now)
            err_code_p = getattr(exc, "code", None)
            self._safe_log(
                "proposal_failed",
                **{
                    **payload,
                    "signal_id": signal_id,
                    "error_code": str(err_code_p) if err_code_p else None,
                    "error": str(exc)[:240],
                    **self._open_contract_counts(conn, str(payload["book_id"]), pair),
                },
            )
            return {"signal_id": signal_id, "status": st_f, "reason": rsn_pf}

        prop = prop_resp.get("proposal") or {}
        if is_v3 and family == "risefall":
            echo = prop_resp.get("echo_req")
            if any(
                isinstance(src, dict) and _risefall_route_conflicts(src, SOTA_DERIV_SYMBOLS[pair], ctype)
                for src in (echo, prop)
            ):
                _set_sig_status("rejected", "proposal_route_conflict", now)
                return {"signal_id": signal_id, "status": "rejected", "reason": "proposal_route_conflict"}
        payout_exact_frac: Fraction | None = None
        if family == "multiplier":
            cert_cf = payload.get("certified_commission_frac")
            m_dec: SotaMultiplierDecision = evaluate_sota_multiplier_gate(
                prop,
                expected_ev=payload.get("expected_ev"),
                side=side,
                ev_margin=self.ev_margin,
                certified_commission_frac=float(cert_cf) if cert_cf is not None else None,
                max_commission_frac=float(payload.get("max_commission_frac", 0.20)),
                min_stop_out_rel_dist=float(payload.get("min_stop_out_rel_dist", 0.0008)),
            )
            self._safe_log("multiplier_gate_decision", **{**payload, "signal_id": signal_id, "passed": m_dec.passed, "reason": m_dec.reason, "dry_run": self.dry_run_proposal_only})
            if not m_dec.passed:
                st_f = self._reject_status_for(conn, "terminal_skip")
                _set_sig_status(st_f, str(m_dec.reason), now)
                return {"signal_id": signal_id, "status": st_f, "reason": m_dec.reason}
            ask_approved = m_dec.ask
            payout_approved: float | None = 0.0
            cal_ev_logged = m_dec.expected_ev
        else:
            # Exact rational quote-floor + exact whole-cent ask check BEFORE protected evaluate_sota_payout_gate!
            # Defeats BOTH 1.7799999999 < 1.78 AND 1.0000000000000001 != 100 cents (BLOCKER #2)!
            demo_override_eligible = bool(
                self.demo_ignore_payout_gate
                and self.account_mode == "demo"
                and is_v3
                and family == "risefall"
            )
            ask_exact_frac, payout_exact_frac, ratio_exact_frac, rat_err = check_exact_rational_quote_floor(
                prop, min_payout_ratio=payload.get("min_payout_ratio")
            )
            demo_bypassed_exact_floor = False
            if demo_override_eligible and rat_err == "payout_below_exact_rational_floor":
                demo_bypassed_exact_floor = True
                rat_err = None

            if rat_err is None and demo_override_eligible:
                echo_arg = prop_resp["echo_req"] if isinstance(prop_resp, dict) and "echo_req" in prop_resp else _UNSET
                if not _proposal_currency_is_usd(prop, echo_arg):
                    rat_err = "non_usd_proposal_currency"

            if rat_err is None and is_v3:
                try:
                    want_stake_cents = parse_exact_whole_cents(self.stake_usd, allow_zero=False, allow_negative=False)
                    got_ask_cents = parse_exact_whole_cents(prop.get("ask_price"), allow_zero=False, allow_negative=False)
                    if got_ask_cents != want_stake_cents:
                        rat_err = f"ask_price_cents_mismatch:{got_ask_cents}!={want_stake_cents}"
                except ExecutorError:
                    rat_err = "ask_price_not_exact_whole_cents"
                if rat_err is None:
                    try:
                        parse_exact_whole_cents(prop.get("payout"), allow_zero=False, allow_negative=False)
                    except ExecutorError:
                        rat_err = "proposal_payout_not_exact_whole_cents"

            if (
                rat_err is None
                and ask_exact_frac is not None
                and payout_exact_frac is not None
                and payout_exact_frac <= ask_exact_frac
            ):
                rat_err = "payout_not_gt_ask"

            is_raw_mode = str(payload.get("selection_mode") or "platt_ev") == "raw_top_cov"
            if rat_err is None and demo_override_eligible and not is_raw_mode:
                raw_cal_p = payload.get("calibrated_win_prob")
                if raw_cal_p is None:
                    rat_err = "missing_calibrated_probability"
                elif isinstance(raw_cal_p, bool) or not isinstance(raw_cal_p, (int, float)):
                    rat_err = "invalid_calibrated_probability"
                else:
                    cal_p_f = float(raw_cal_p)
                    if not math.isfinite(cal_p_f) or not (0.0 <= cal_p_f <= 1.0):
                        rat_err = "invalid_calibrated_probability"

            diag_ask_f = ask_exact_frac
            diag_pay_f = payout_exact_frac
            diag_rat_f = ratio_exact_frac
            if isinstance(prop, dict):
                if diag_ask_f is None:
                    try:
                        diag_ask_f = parse_exact_money_fraction(prop.get("ask_price"), allow_zero=False, allow_negative=False)
                    except ExecutorError:
                        diag_ask_f = None
                if diag_pay_f is None:
                    try:
                        diag_pay_f = parse_exact_money_fraction(prop.get("payout"), allow_zero=False, allow_negative=False)
                    except ExecutorError:
                        diag_pay_f = None
                if diag_rat_f is None and diag_ask_f is not None and diag_pay_f is not None and diag_ask_f > 0:
                    diag_rat_f = diag_pay_f / diag_ask_f
            diag_quote: dict[str, Any] = {}
            if diag_ask_f is not None:
                diag_quote["ask"] = float(diag_ask_f)
            if diag_pay_f is not None:
                diag_quote["payout"] = float(diag_pay_f)
            if diag_rat_f is not None and diag_rat_f > 0:
                diag_quote["payout_ratio"] = float(diag_rat_f)
                diag_quote["live_breakeven"] = float(Fraction(1, 1) / diag_rat_f)

            if rat_err is not None:
                strict_live_reason = (
                    "payout_below_exact_rational_floor" if demo_bypassed_exact_floor else rat_err
                )
                st_f = self._reject_status_for(conn, "terminal_skip")
                _set_sig_status(st_f, rat_err, now)
                self._safe_log(
                    "payout_gate_decision",
                    **{
                        **payload,
                        "signal_id": signal_id,
                        "passed": False,
                        "reason": rat_err,
                        "would_pass_live_payout_gate": False,
                        "live_payout_gate_reason": strict_live_reason,
                        "payout_gate_bypassed_demo": False,
                        **diag_quote,
                        "dry_run": self.dry_run_proposal_only,
                    },
                )
                return {"signal_id": signal_id, "status": st_f, "reason": rat_err}

            decision: SotaPayoutDecision = evaluate_sota_payout_gate(
                prop,
                effective_floor=float(payload["effective_floor"]),
                absolute_breakeven_ceiling=self.absolute_breakeven_ceiling,
                calibrated_win_prob=(None if is_raw_mode else payload.get("calibrated_win_prob")),
                ev_margin=self.ev_margin,
                min_payout_ratio=payload.get("min_payout_ratio"),
                require_calibrated_ev=(not is_raw_mode),
            )
            live_gate_reason = (
                "payout_below_exact_rational_floor" if demo_bypassed_exact_floor else decision.reason
            )
            would_pass_live = live_gate_reason is None
            demo_bypass_ok = bool(
                demo_override_eligible
                and not would_pass_live
                and live_gate_reason in _DEMO_BYPASSABLE_PAYOUT_REASONS
                and (decision.reason is None or decision.reason in _DEMO_BYPASSABLE_PAYOUT_REASONS)
            )
            demo_ref_payout: float | None = None
            demo_ref_cal_ev: float | None = None
            demo_ref_reject_reason: str | None = None
            if demo_override_eligible and (would_pass_live or demo_bypass_ok) and not is_raw_mode:
                try:
                    demo_ref_payout = _demo_reference_payout_ratio(
                        horizon_minutes=payload.get("horizon_minutes"),
                        min_payout_ratio=payload.get("min_payout_ratio"),
                    )
                except ExecutorError:
                    demo_bypass_ok = False
                    demo_ref_reject_reason = "invalid_demo_reference_payout"
                else:
                    cal_p_chk = decision.calibrated_win_prob
                    if cal_p_chk is None or not math.isfinite(float(cal_p_chk)):
                        demo_bypass_ok = False
                        demo_ref_reject_reason = "missing_calibrated_probability"
                    else:
                        demo_ref_cal_ev = float(cal_p_chk) * demo_ref_payout - 1.0
                        if (
                            not math.isfinite(demo_ref_cal_ev)
                            or not math.isfinite(float(self.ev_margin))
                            or demo_ref_cal_ev < float(self.ev_margin)
                        ):
                            demo_bypass_ok = False
                            demo_ref_reject_reason = "demo_reference_calibrated_ev_below_margin"
            admitted = (would_pass_live or demo_bypass_ok) and (demo_ref_reject_reason is None)
            demo_bypass_ok = demo_bypass_ok and admitted
            final_reason = None if admitted else (demo_ref_reject_reason or live_gate_reason)
            ref_diag: dict[str, Any] = {}
            if demo_ref_payout is not None:
                ref_diag["demo_reference_payout_ratio"] = demo_ref_payout
            if demo_ref_cal_ev is not None:
                ref_diag["demo_reference_calibrated_ev"] = demo_ref_cal_ev
            self._safe_log(
                "payout_gate_decision",
                **{
                    **payload,
                    "signal_id": signal_id,
                    "passed": admitted,
                    "reason": final_reason,
                    "would_pass_live_payout_gate": would_pass_live,
                    "live_payout_gate_reason": live_gate_reason,
                    "payout_gate_bypassed_demo": demo_bypass_ok,
                    "ask": decision.ask,
                    "payout": decision.payout,
                    "payout_ratio": decision.payout_ratio,
                    "live_breakeven": decision.live_breakeven,
                    "net_floor_edge": decision.net_floor_edge,
                    "calibrated_win_prob": decision.calibrated_win_prob,
                    "calibrated_ev": decision.calibrated_ev,
                    **ref_diag,
                    "dry_run": self.dry_run_proposal_only,
                },
            )
            if not admitted:
                st_f = self._reject_status_for(conn, "terminal_skip")
                _set_sig_status(st_f, str(final_reason), now)
                return {"signal_id": signal_id, "status": st_f, "reason": final_reason}
            ask_approved = decision.ask
            payout_approved = decision.payout
            cal_ev_logged = decision.calibrated_ev

        proposal_id = prop.get("id")
        if not proposal_id:
            st_f = self._reject_status_for(conn, "terminal_skip")
            _set_sig_status(st_f, "missing_proposal_id", now)
            return {"signal_id": signal_id, "status": st_f, "reason": "missing_proposal_id"}

        if self.dry_run_proposal_only:
            st_f = self._reject_status_for(conn, "terminal_skip")
            _set_sig_status(st_f, "dry_run_proposal_passed", now, prop_id=str(proposal_id))
            return {"signal_id": signal_id, "status": st_f, "reason": "dry_run_proposal_passed"}

        assert ask_approved is not None and payout_approved is not None
        post_now = (
            self._post_quote_clock_fn().astimezone(timezone.utc)
            if getattr(self, "_post_quote_clock_fn", None) is not None
            else (
                utc_now().astimezone(timezone.utc)
                if now_utc is None
                else (now + timedelta(seconds=max(0.0, time.monotonic() - mono_start)))
            )
        )
        post_pre_reason = self.pre_proposal_gate(payload, now_utc=post_now)
        if post_pre_reason is not None:
            status = self._reject_status_for(conn, "signal_expired" if post_pre_reason == "signal_expired" else "terminal_skip")
            _set_sig_status(status, post_pre_reason, post_now)
            self._safe_log("signal_rejected_post_quote", **{**payload, "signal_id": signal_id, "reason": post_pre_reason})
            return {"signal_id": signal_id, "status": status, "reason": post_pre_reason}

        post_quote_risk = check_risk_and_exposure(
            conn,
            book_id=str(payload["book_id"]),
            pair=pair,
            horizon_minutes=horizon,
            side=side,
            stake_usd=float(ask_approved),
            cfg=self.risk_cfg,
            now_utc=post_now,
            signal_close_utc=str(payload["signal_close_utc"]),
            venue_time_epoch=self.last_venue_time_epoch,
            ignore_portfolio_limits=(self.demo_ignore_risk_limits and self.account_mode == "demo"),
            enforce_book_nonoverlap=(self.demo_enforce_book_nonoverlap and self.account_mode == "demo"),
            book_max_open=(self.demo_max_open_per_book if (self.demo_enforce_book_nonoverlap and self.account_mode == "demo") else 1),
            book_cooldown_gap_s=payload.get("cooldown_gap_s"),
        )
        if post_quote_risk is not None:
            st_r = self._reject_status_for(conn, "buy_blocked_risk")
            _set_sig_status(st_r, post_quote_risk, post_now)
            self._safe_log("quote_ask_blocked_risk", **{**payload, "signal_id": signal_id, "ask": ask_approved, "reason": post_quote_risk})
            return {"signal_id": signal_id, "status": st_r, "reason": post_quote_risk}

        if r_handle is not None:
            try:
                rem_post = _verify_rolling(True, include_venue=True, persist_watermark=True)
                if rem_post <= 0.25:
                    raise RollingVintageError("rolling_vintage_expiring_post_quote")
            except RollingVintageError as exc:
                st_rvp = self._reject_status_for(conn, "terminal_skip")
                rsn_rvp = f"rolling_vintage_inactive:{str(exc)[:120]}"
                _set_sig_status(st_rvp, rsn_rvp, post_now, prop_id=str(proposal_id))
                self._safe_log("signal_rejected_post_quote", **{**payload, "signal_id": signal_id, "reason": rsn_rvp})
                return {"signal_id": signal_id, "status": st_rvp, "reason": rsn_rvp}

        # Atomically commit durable buy_intent BEFORE transport handoff!
        conn.execute("BEGIN IMMEDIATE")
        try:
            _set_sig_status("buy_intent", f"proposal_id:{proposal_id}", post_now, prop_id=str(proposal_id))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        # Pre-handoff refusal check (0 bytes sent -> buy_refused_pre_send on v3!)
        if isinstance(self.client, SotaDerivAsyncClient):
            pre_refusal: str | None = None
            if not self.client.allow_buy:
                pre_refusal = "allow_buy_false"
            elif is_safety_latch_set(conn) is not None or self.kill_path.exists():
                pre_refusal = "latch_or_kill_pre_handoff"
            elif expected_gen is not None and self.client.generation != expected_gen:
                pre_refusal = "generation_rotated_pre_handoff"
            elif (time.monotonic() - mono_start) > self.max_buy_dispatch_delay_s:
                pre_refusal = "buy_dispatch_delay_exceeded"
            if pre_refusal is not None:
                st_pre = "buy_refused_pre_send" if is_v3 else "terminal_skip"
                _set_sig_status(st_pre, pre_refusal, post_now, prop_id=str(proposal_id))
                self._safe_log("buy_refused_pre_send", signal_id=signal_id, reason=pre_refusal)
                return {"signal_id": signal_id, "status": st_pre, "reason": pre_refusal}

        # BLOCKER #2: Recheck live latch, KILL, dispatch deadline, exact 100-cent ask, quote binding & rolling vintage INSIDE locks!
        buy_price_wire = (
            parse_exact_whole_cents(self.stake_usd, allow_zero=False, allow_negative=False) / 100.0
            if (is_v3 and family != "multiplier")
            else float(ask_approved)
        )
        buy_rem_box = [2.0]

        def _handoff_buy_guard(_cls: str, _pay: dict[str, Any]) -> None:
            if is_safety_latch_set(conn) is not None or self.kill_path.exists():
                raise ExecutorError("latch_or_kill_detected_under_handoff_lock")
            if (time.monotonic() - mono_start) > self.max_buy_dispatch_delay_s:
                raise ExecutorError("buy_dispatch_delay_exceeded_under_handoff_lock")
            if expected_gen is not None and isinstance(self.client, SotaDerivAsyncClient) and self.client.generation != expected_gen:
                raise ExecutorError("generation_rotated_under_handoff_lock")
            if is_v3 and family != "multiplier":
                if parse_exact_whole_cents(prop.get("ask_price"), allow_zero=False, allow_negative=False) != parse_exact_whole_cents(self.stake_usd, allow_zero=False, allow_negative=False):
                    raise ExecutorError("exact_ask_cents_mismatch_under_handoff_lock")
            if r_handle is not None:
                rem_b = _verify_rolling(True, include_venue=True, persist_watermark=True)
                if rem_b <= 0.25:
                    raise ExecutorError("rolling_vintage_expiring_before_buy_send")
                buy_rem_box[0] = rem_b

        buy_lock_ctx = (
            (lambda: r_handle.hold_transition_read_lock(nonblocking=True))
            if r_handle is not None
            else None
        )
        buy_send_timeout = (
            (lambda: min(2.0, _fresh_rolling_remaining(True, buy_rem_box[0]), max(0.0, float(self.max_buy_dispatch_delay_s) - (time.monotonic() - mono_start))))
            if r_handle is not None
            else None
        )

        try:
            buy_resp = await self._call_typed(
                "trade_mutation",
                {"buy": str(proposal_id), "price": buy_price_wire, "passthrough": {"sota_signal_id": signal_id}},
                timeout=5.0,
                expected_generation=expected_gen,
                send_guard_fn=_handoff_buy_guard,
                extra_send_lock_ctx=buy_lock_ctx,
                send_timeout_fn=buy_send_timeout,
            )
        except ExecutorError as exc:
            # Pre-handoff client capability/guard refusal -> 0 bytes sent!
            st_pre = "buy_refused_pre_send" if is_v3 else "terminal_skip"
            _set_sig_status(st_pre, f"pre_send_refused:{str(exc)[:120]}", post_now, prop_id=str(proposal_id))
            self._safe_log("buy_refused_pre_send", signal_id=signal_id, error=str(exc)[:240])
            return {"signal_id": signal_id, "status": st_pre, "reason": "pre_send_refused"}
        except DerivAPIError as exc:
            err_code_b = getattr(exc, "code", None)
            open_cnts = self._open_contract_counts(conn, str(payload["book_id"]), pair)
            if (
                self.demo_ignore_risk_limits
                and self.account_mode == "demo"
                and isinstance(err_code_b, str)
                and err_code_b.strip()
            ):
                # Explicit structured broker rejection (not a transport drop/timeout): record exact open-trade count and keep collecting!
                st_rej = self._reject_status_for(conn, "terminal_skip")
                rsn_rej = f"broker_buy_rejected:{err_code_b.strip()[:80]}"
                _set_sig_status(st_rej, rsn_rej, post_now, prop_id=str(proposal_id))
                self._safe_log(
                    "broker_buy_rejected",
                    **{
                        **payload,
                        "signal_id": signal_id,
                        "proposal_id": str(proposal_id),
                        "error_code": err_code_b.strip(),
                        "error": str(exc)[:240],
                        **open_cnts,
                    },
                )
                return {"signal_id": signal_id, "status": st_rej, "reason": rsn_rej}
            _set_sig_status("buy_unknown", f"proposal_id:{proposal_id}|buy_transport_uncertain", post_now, prop_id=str(proposal_id))
            self._safe_log(
                "buy_unknown",
                **{
                    **payload,
                    "signal_id": signal_id,
                    "proposal_id": str(proposal_id),
                    "error_code": str(err_code_b) if err_code_b else None,
                    "error": str(exc)[:240],
                    **open_cnts,
                },
            )
            return {"signal_id": signal_id, "status": "buy_unknown", "reason": "buy_transport_uncertain"}
        except Exception as exc:
            _set_sig_status("buy_unknown", f"proposal_id:{proposal_id}|buy_transport_uncertain", post_now, prop_id=str(proposal_id))
            self._safe_log("buy_unknown", **{**payload, "signal_id": signal_id, "proposal_id": str(proposal_id), "error": str(exc)[:240]})
            return {"signal_id": signal_id, "status": "buy_unknown", "reason": "buy_transport_uncertain"}

        buy_obj = buy_resp.get("buy") or {}
        contract_id = buy_obj.get("contract_id")
        if not contract_id:
            _set_sig_status("buy_unknown", f"proposal_id:{proposal_id}|missing_contract_id", post_now, prop_id=str(proposal_id))
            return {"signal_id": signal_id, "status": "buy_unknown", "reason": "missing_contract_id"}

        if is_v3 and family == "risefall" and _risefall_route_conflicts(buy_obj, SOTA_DERIV_SYMBOLS[pair], ctype):
            # Retain the ACK on the signal even if a later operator stop replaces the account latch.
            reason = f"proposal_id:{proposal_id}|ack_route_conflict|raw_hash:{raw_hash(buy_resp)}"
            stamp = utc_iso(post_now)
            latch = {
                "latched_utc": stamp, "reason": "buy_ack_route_conflict",
                "signal_id": signal_id, "contract_id": str(contract_id),
            }
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE sota_signals SET status='buy_unknown', reason=?, proposal_id=?, contract_id=?, updated_utc=? "
                    "WHERE signal_id=?",
                    (reason, str(proposal_id), str(contract_id), stamp, signal_id),
                )
                conn.execute(
                    "INSERT INTO sota_risk_state (key, value_json, updated_utc) VALUES ('phase1_safety_latch', ?, ?) "
                    "ON CONFLICT(key) DO NOTHING",
                    (json.dumps(latch, sort_keys=True), stamp),
                )
            return {"signal_id": signal_id, "status": "buy_unknown", "reason": "ack_route_conflict"}

        # Parse buy_price & payout; on v3 detect differing venue buy cost -> persist & trip phase1_safety_latch!
        raw_bp = buy_obj.get("buy_price")
        cost_unknown_flag = 0
        stake_auth_flag = 1
        latch_reason: str | None = None
        if is_v3:
            try:
                buy_cents = parse_exact_whole_cents(raw_bp, allow_zero=False, allow_negative=False)
                expected_cents = parse_exact_whole_cents(ask_approved, allow_zero=False, allow_negative=False)
                if buy_cents != expected_cents:
                    latch_reason = f"venue_buy_price_differs:{buy_cents}!={expected_cents}"
            except ExecutorError:
                buy_cents = int(round(float(ask_approved) * 100))
                cost_unknown_flag = 1
                stake_auth_flag = 0
                latch_reason = f"venue_buy_price_unparseable:{raw_bp!r}"
            # Whole-cent proposal payout enforced pre-buy on v3; detect buy-ack payout conflict or fractional value -> latch!
            if family == "multiplier":
                payout_cents_v3: int | None = None
            else:
                prop_po_c = parse_exact_whole_cents(payout_exact_frac, allow_zero=False, allow_negative=False)
                raw_buy_po = buy_obj.get("payout")
                if raw_buy_po is not None:
                    try:
                        payout_cents_v3 = parse_exact_whole_cents(raw_buy_po, allow_zero=False, allow_negative=False)
                        if payout_cents_v3 != prop_po_c and latch_reason is None:
                            latch_reason = f"venue_buy_payout_differs:{payout_cents_v3}!={prop_po_c}"
                    except ExecutorError:
                        payout_cents_v3 = None
                        if latch_reason is None:
                            latch_reason = f"venue_buy_payout_unparseable:{raw_buy_po!r}"
                else:
                    # Buy acknowledgement omitted payout: leave NULL until terminal POC confirms authoritative venue payout!
                    payout_cents_v3 = None
            buy_price = buy_cents / 100.0
            payout_val = (payout_cents_v3 / 100.0) if payout_cents_v3 is not None else float(payout_approved)
        else:
            buy_price = finite_positive_number(raw_bp) or float(ask_approved)
            payout_val = 0.0 if family == "multiplier" else (finite_positive_number(buy_obj.get("payout")) or float(payout_approved))
            buy_cents = int(round(buy_price * 100))
            payout_cents_v3 = int(round(payout_val * 100))

        fallback_start = int(post_now.timestamp())
        start_ep = _safe_int_epoch(buy_obj.get("start_time"), _safe_int_epoch(buy_obj.get("date_start"), fallback_start))
        exp_ep = (
            start_ep + horizon * 60
            if family == "multiplier"
            else _safe_int_epoch(buy_obj.get("expiry_time"), start_ep + horizon * 60)
        )
        # On v3, NEVER populate authoritative venue_* columns from local clock/config fallbacks (populated strictly from venue responses/POC)!
        venue_start_v3 = _safe_int_epoch(buy_obj.get("start_time"), _safe_int_epoch(buy_obj.get("date_start"), 0)) or None
        venue_end_v3 = _safe_int_epoch(buy_obj.get("expiry_time"), _safe_int_epoch(buy_obj.get("date_expiry"), 0)) or None
        if is_v3 and family == "risefall" and venue_end_v3 is not None:
            exp_ep = venue_end_v3
        exp_utc = datetime.fromtimestamp(exp_ep, tz=timezone.utc).isoformat()
        sig_close = str(payload["signal_close_utc"])
        book_cid_opt = str(payload["book_content_id"]) if payload.get("book_content_id") else None
        acct_id = self.env.account_id if self.env is not None else "VRTC_LOCAL"

        conn.execute("BEGIN IMMEDIATE")
        try:
            if is_v3:
                conn.execute(
                    """
                    INSERT INTO sota_contracts (
                        contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                        pair, horizon_minutes, side, contract_family, is_migrated_legacy,
                        cost_unknown, buy_price_cents, payout_cents, stake_authoritative,
                        venue_start_epoch, venue_end_epoch, venue_underlying_symbol, venue_contract_type,
                        signal_close_utc, status, proposal_id, expected_expiry_utc, raw_hash,
                        opened_utc, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, 'open', ?, ?, ?, ?, ?)
                    """,
                    (
                        str(contract_id),
                        signal_id,
                        str(payload["book_id"]),
                        book_cid_opt,
                        acct_id,
                        self.account_mode,
                        pair,
                        horizon,
                        side,
                        family,
                        cost_unknown_flag,
                        buy_cents,
                        payout_cents_v3,
                        stake_auth_flag,
                        venue_start_v3,
                        venue_end_v3,
                        sig_close,
                        str(proposal_id),
                        exp_utc,
                        raw_hash(buy_resp),
                        utc_iso(post_now),
                        utc_iso(post_now),
                    ),
                )
                conn.execute(
                    "UPDATE sota_signals SET status='bought', reason='buy_confirmed', contract_id=?, updated_utc=? WHERE signal_id=?",
                    (str(contract_id), utc_iso(post_now), signal_id),
                )
                if latch_reason is not None:
                    now_l = utc_iso(post_now)
                    conn.execute(
                        """
                        INSERT INTO sota_risk_state (key, value_json, updated_utc)
                        VALUES ('phase1_safety_latch', ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc
                        """,
                        (json.dumps({"latched_utc": now_l, "reason": latch_reason, "contract_id": str(contract_id)}, sort_keys=True), now_l),
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO sota_contracts (
                        contract_id, signal_id, book_id, pair, horizon_minutes, side,
                        proposal_id, buy_price_cents, payout_cents, status,
                        opened_utc, expected_expiry_utc, raw_hash, signal_close_utc, contract_family,
                        account_mode, book_content_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(contract_id),
                        signal_id,
                        str(payload["book_id"]),
                        pair,
                        horizon,
                        side,
                        str(proposal_id),
                        buy_cents,
                        int(round(payout_val * 100)),
                        utc_iso(post_now),
                        exp_utc,
                        raw_hash(buy_resp),
                        sig_close,
                        family,
                        self.account_mode,
                        book_cid_opt,
                    ),
                )
                conn.execute(
                    "UPDATE sota_signals SET status='bought', reason='buy_confirmed', updated_utc=? WHERE signal_id=?",
                    (utc_iso(post_now), signal_id),
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        self._safe_log(
            "buy_confirmed",
            **{
                **payload,
                "signal_id": signal_id,
                "contract_id": str(contract_id),
                "buy_price": buy_price,
                "payout": payout_val,
                "calibrated_ev": cal_ev_logged,
                "account_mode": self.account_mode,
                "latch_reason": latch_reason,
                **self._open_contract_counts(conn, str(payload["book_id"]), pair),
            },
        )
        return {"signal_id": signal_id, "status": "bought", "contract_id": str(contract_id)}

    async def _reconcile_uncertain_signals(self, conn: sqlite3.Connection, now: datetime) -> int:
        assert self.client is not None
        is_v3 = self._is_v3_conn(conn)
        uncertain = conn.execute(
            """
            SELECT signal_id, book_id, pair, horizon_minutes, side, signal_close_utc, payload_json, reason, updated_utc
            FROM sota_signals WHERE status IN ('buy_intent', 'buy_unknown')
            """
        ).fetchall()
        if not uncertain:
            return 0

        errors = 0
        try:
            port_resp = await self._call_typed("account_read", {"portfolio": 1}, timeout=6.0)
            contracts = (port_resp.get("portfolio") or {}).get("contracts")
            if is_v3 and (not isinstance(contracts, list) or not all(isinstance(c, dict) for c in contracts)):
                raise ExecutorError("missing or malformed portfolio contracts")
            contracts = contracts or []
        except Exception as exc:
            self._safe_log("portfolio_reconcile_error", error=str(exc)[:240])
            if is_v3:
                return len(uncertain)
            contracts = []

        owned_cids = {str(r[0]) for r in conn.execute("SELECT contract_id FROM sota_contracts").fetchall()}
        stmt_txs: list[dict[str, Any]] | None = None
        acct_id = self.env.account_id if self.env is not None else "VRTC_LOCAL"

        for row in uncertain:
            sid = str(row["signal_id"])
            pair = str(row["pair"]).upper()
            horizon = int(row["horizon_minutes"])
            side = str(row["side"]).upper()
            sig_dt = _parse_iso_utc(str(row["signal_close_utc"])) or now
            payload = json.loads(str(row["payload_json"]))
            family = str(payload.get("contract_family", "risefall"))
            reason_str = str(row["reason"] or "")
            want_prop_id = reason_str.split("|", 1)[0][len("proposal_id:") :] if reason_str.startswith("proposal_id:") else ""
            ack_cid = None
            if is_v3:
                persisted, ack_cid = conn.execute(
                    "SELECT proposal_id, contract_id FROM sota_signals WHERE signal_id=?", (sid,)
                ).fetchone()
                if not ack_cid and "ack_route_conflict" in reason_str.split("|"):
                    commit_safety_latch(conn, "missing_ack_contract_id", preserve_existing=True, signal_id=sid)
                    errors += 1
                    continue
                if persisted and want_prop_id and str(persisted) != want_prop_id:
                    commit_safety_latch(conn, "conflicting_local_proposal_id", preserve_existing=True, signal_id=sid)
                    errors += 1
                    continue
                want_prop_id = str(persisted or want_prop_id)

            def conflicts(item: dict[str, Any]) -> bool:
                pt = item.get("passthrough")
                supplied_sid = pt.get("sota_signal_id") if isinstance(pt, dict) else None
                supplied_pid = item.get("proposal_id")
                return bool((supplied_sid is not None and supplied_sid != sid) or
                            (want_prop_id and supplied_pid is not None and str(supplied_pid) != want_prop_id))

            # BLOCKER #3: Collect ALL matching candidates across portfolio AND statement (refuse ambiguous duplicates!).
            matches_by_cid: dict[str, dict[str, Any]] = {}
            if ack_cid:
                # The ACK is sufficient to query this ID without tags. Any competing tag makes recovery ambiguous.
                matches_by_cid[ack_cid] = {"contract_id": ack_cid}
            for c in contracts:
                cid_cand = str(c.get("contract_id") or "")
                if not cid_cand or (not ack_cid and cid_cand in owned_cids):
                    continue
                pt_obj = c.get("passthrough") if isinstance(c.get("passthrough"), dict) else {}
                c_prop = str(c.get("proposal_id") or "")
                if pt_obj.get("sota_signal_id") == sid or (want_prop_id and c_prop == want_prop_id):
                    matches_by_cid[cid_cand] = c

            if stmt_txs is None:
                try:
                    st_resp = await self._call_typed("account_read", {"statement": 1, "description": 1, "limit": 25}, timeout=6.0)
                    transactions = (st_resp.get("statement") or {}).get("transactions")
                    if is_v3 and (not isinstance(transactions, list) or not all(isinstance(t, dict) for t in transactions)):
                        raise ExecutorError("missing or malformed statement transactions")
                    stmt_txs = transactions or []
                except Exception:
                    if is_v3:
                        self._safe_log("statement_reconcile_unavailable", signal_id=sid)
                        return errors + 1
                    stmt_txs = []
            for tx in stmt_txs:
                if str(tx.get("action_type") or "").lower() != "buy":
                    continue
                cid_tx = str(tx.get("contract_id") or "")
                if not cid_tx or (not ack_cid and cid_tx in owned_cids):
                    continue
                pt_tx = tx.get("passthrough") if isinstance(tx.get("passthrough"), dict) else {}
                tx_prop = str(tx.get("proposal_id") or "")
                if pt_tx.get("sota_signal_id") == sid or (want_prop_id and tx_prop == want_prop_id):
                    if is_v3:
                        matches_by_cid[cid_tx] = tx
                    elif cid_tx not in matches_by_cid:
                        matches_by_cid[cid_tx] = {
                            "contract_id": cid_tx,
                            "buy_price": abs(float(tx.get("amount") or self.stake_usd)),
                            "payout": tx.get("payout"),
                            "date_start": _safe_int_epoch(tx.get("transaction_time"), int(sig_dt.timestamp())),
                        }

            if is_v3 and any(
                str(item.get("contract_id") or "") in matches_by_cid and conflicts(item)
                for item in (*contracts, *(t for t in stmt_txs if str(t.get("action_type")).lower() == "buy"))
            ):
                commit_safety_latch(conn, "conflicting_recovery_identifiers", preserve_existing=True, signal_id=sid)
                errors += 1
                continue
            if len(matches_by_cid) > 1:
                errors += 1
                cand_list = sorted(matches_by_cid.keys())
                if is_v3:
                    commit_safety_latch(conn, f"ambiguous_uncertain_buy_candidates:{','.join(cand_list)}",
                                        preserve_existing=True, signal_id=sid)
                self._safe_log("buy_unknown_ambiguous_candidates", signal_id=sid, candidates=cand_list)
                continue

            matched_c: dict[str, Any] | None = next(iter(matches_by_cid.values())) if len(matches_by_cid) == 1 else None

            if matched_c is not None and matched_c.get("contract_id"):
                cid = str(matched_c["contract_id"])
                if is_v3:
                    # BLOCKER #3: On v3, NEVER clear uncertainty using inferred/rounded cost! Fetch authoritative POC FIRST!
                    try:
                        poc_r = await self._call_typed(
                            "account_read", {"proposal_open_contract": 1, "contract_id": _wire_contract_id(cid)}, timeout=6.0
                        )
                        poc_m = poc_r.get("proposal_open_contract") or {}
                    except Exception as exc:
                        errors += 1
                        self._safe_log("buy_unknown_poc_verify_failed", signal_id=sid, contract_id=cid, error=str(exc)[:240])
                        continue
                    if not poc_m or str(poc_m.get("contract_id") or "") != cid:
                        errors += 1
                        self._safe_log("buy_unknown_poc_incomplete", signal_id=sid, contract_id=cid)
                        continue
                    rec_latch: str | None = None
                    rec_cost_unknown = 0
                    rec_stake_auth = 1
                    want_c = parse_exact_whole_cents(self.stake_usd, allow_zero=False, allow_negative=False)
                    raw_poc_bp = poc_m.get("buy_price")
                    try:
                        bp_cents_v3: int | None = parse_exact_whole_cents(raw_poc_bp, allow_zero=False, allow_negative=False)
                        if bp_cents_v3 != want_c:
                            rec_stake_auth = 0
                            rec_latch = f"recovered_buy_price_differs:{bp_cents_v3}!={want_c}"
                    except ExecutorError:
                        bp_cents_v3 = None
                        rec_cost_unknown = 1
                        rec_stake_auth = 0
                        rec_latch = f"recovered_buy_price_unknown:{raw_poc_bp!r}"
                    raw_poc_po = poc_m.get("payout")
                    try:
                        po_cents_v3: int | None = None if (family == "multiplier" or raw_poc_po is None) else parse_exact_whole_cents(raw_poc_po, allow_zero=False, allow_negative=False)
                    except ExecutorError:
                        po_cents_v3 = None
                    v_start_rec = _safe_int_epoch(poc_m.get("date_start"), 0) or None
                    fallback_end = 0 if family == "risefall" else _safe_int_epoch(poc_m.get("sell_time"), 0)
                    v_end_rec = _safe_int_epoch(poc_m.get("date_expiry"), fallback_end) or None
                    if family == "risefall" and (
                        conflicts(poc_m)
                        or (ack_cid and (rec_latch is not None or po_cents_v3 is None))
                        or _risefall_route_conflicts(
                            poc_m, SOTA_DERIV_SYMBOLS[pair], contract_type_for(side, family=family), require_route=True
                        )
                        or not v_start_rec or v_start_rec < int(sig_dt.timestamp())
                        or v_end_rec != v_start_rec + horizon * 60
                    ):
                        commit_safety_latch(conn, "unverified_recovery_terms", preserve_existing=True,
                                            signal_id=sid, contract_id=cid)
                        errors += 1
                        continue
                    exp_epoch = (v_start_rec or int(sig_dt.timestamp())) + horizon * 60
                    if family == "risefall" and v_end_rec:
                        exp_epoch = v_end_rec
                    exp_iso = datetime.fromtimestamp(exp_epoch, tz=timezone.utc).isoformat()
                    book_cid_rec = str(payload["book_content_id"]) if payload.get("book_content_id") else None
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        cur = conn.execute(
                            """
                            INSERT INTO sota_contracts (
                                contract_id, signal_id, book_id, book_content_id, account_id, account_mode,
                                pair, horizon_minutes, side, contract_family, is_migrated_legacy,
                                cost_unknown, buy_price_cents, payout_cents, stake_authoritative,
                                venue_start_epoch, venue_end_epoch, signal_close_utc, status,
                                proposal_id, expected_expiry_utc, raw_hash, opened_utc, updated_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                cid,
                                sid,
                                str(row["book_id"]),
                                book_cid_rec,
                                acct_id,
                                self.account_mode,
                                pair,
                                horizon,
                                side,
                                family,
                                rec_cost_unknown,
                                bp_cents_v3,
                                po_cents_v3,
                                rec_stake_auth,
                                v_start_rec,
                                v_end_rec,
                                str(row["signal_close_utc"]),
                                want_prop_id or "recovered_verified",
                                exp_iso,
                                raw_hash(poc_r),
                                utc_iso(now),
                                utc_iso(now),
                            ),
                        )
                        if cur.rowcount == 1:
                            # Recheck ownership under the write lock, including ACKs awaiting recovery on other signals.
                            cur = conn.execute(
                                """UPDATE sota_signals SET status='bought', contract_id=?, updated_utc=?,
                                       reason=CASE WHEN contract_id IS NULL THEN 'recovered_from_portfolio_poc' ELSE reason END
                                   WHERE signal_id=? AND status IN ('buy_intent','buy_unknown')
                                     AND contract_id IS ? AND proposal_id IS ?
                                     AND NOT EXISTS (SELECT 1 FROM sota_signals WHERE contract_id=? AND signal_id<>?)""",
                                (cid, utc_iso(now), sid, ack_cid, persisted, cid, sid),
                            )
                        if cur.rowcount == 1:
                            if rec_latch is not None:
                                now_rl = utc_iso(now)
                                conn.execute(
                                    """
                                    INSERT INTO sota_risk_state (key, value_json, updated_utc)
                                    VALUES ('phase1_safety_latch', ?, ?)
                                    ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc
                                    """,
                                    (json.dumps({"latched_utc": now_rl, "reason": rec_latch, "contract_id": cid}, sort_keys=True), now_rl),
                                )
                            owned_cids.add(cid)
                            conn.execute("COMMIT")
                            self._safe_log("buy_unknown_recovered", signal_id=sid, contract_id=cid, latch_reason=rec_latch)
                        else:
                            conn.execute("ROLLBACK")
                            commit_safety_latch(conn, "buy_unknown_recovery_conflict", preserve_existing=True,
                                                signal_id=sid, contract_id=cid)
                            errors += 1
                            self._safe_log("buy_unknown_recovery_conflict", signal_id=sid, contract_id=cid)
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                        raise
                    continue

                bp = finite_positive_number(matched_c.get("buy_price")) or self.stake_usd
                raw_rec_po = finite_positive_number(matched_c.get("payout"))
                po = 0.0 if family == "multiplier" else (raw_rec_po or round(bp * 1.80, 2))
                dstart_ep = _safe_int_epoch(matched_c.get("date_start"), int(sig_dt.timestamp()))
                exp_epoch = (
                    dstart_ep + horizon * 60
                    if family == "multiplier"
                    else _safe_int_epoch(matched_c.get("expiry_time"), dstart_ep + horizon * 60)
                )
                exp_iso = datetime.fromtimestamp(exp_epoch, tz=timezone.utc).isoformat()
                book_cid_rec = str(payload["book_content_id"]) if payload.get("book_content_id") else None
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.execute(
                        """
                        INSERT INTO sota_contracts (
                            contract_id, signal_id, book_id, pair, horizon_minutes, side,
                            proposal_id, buy_price_cents, payout_cents, status,
                            opened_utc, expected_expiry_utc, raw_hash, signal_close_utc, contract_family,
                            account_mode, book_content_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(contract_id) DO NOTHING
                        """,
                        (
                            cid,
                            sid,
                            str(row["book_id"]),
                            pair,
                            horizon,
                            side,
                            want_prop_id or "recovered_verified",
                            int(round(bp * 100)),
                            int(round(po * 100)),
                            utc_iso(now),
                            exp_iso,
                            raw_hash(matched_c),
                            str(row["signal_close_utc"]),
                            family,
                            self.account_mode,
                            book_cid_rec,
                        ),
                    )
                    if cur.rowcount == 1:
                        conn.execute(
                            "UPDATE sota_signals SET status='bought', reason='recovered_from_portfolio', updated_utc=? WHERE signal_id=?",
                            (utc_iso(now), sid),
                        )
                        owned_cids.add(cid)
                        conn.execute("COMMIT")
                        self._safe_log("buy_unknown_recovered", signal_id=sid, contract_id=cid)
                    else:
                        conn.execute("ROLLBACK")
                        errors += 1
                        self._safe_log("buy_unknown_recovery_conflict", signal_id=sid, contract_id=cid)
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            else:
                errors += 1
                self._safe_log("buy_unknown_unmatched", signal_id=sid, pair=pair, horizon_minutes=horizon)
        return errors

    async def reconcile_open_contracts(self, conn: sqlite3.Connection, *, now_utc: datetime | None = None) -> None:
        assert self.client is not None
        try:
            await self.ensure_authenticated()
        except _TransientAuthReconnectError as auth_exc:
            open_cnt = int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status = 'open'").fetchone()[0])
            unk_cnt = int(
                conn.execute("SELECT COUNT(*) FROM sota_signals WHERE status IN ('buy_intent', 'buy_unknown')").fetchone()[0]
            )
            unk_cnt += int(conn.execute("SELECT COUNT(*) FROM sota_contracts WHERE status = 'unknown'").fetchone()[0])
            has_exposure = (open_cnt > 0) or (unk_cnt > 0)
            safe_rec_err = _scrub_secret_text(
                str(auth_exc),
                pat=(self.env.pat if self.env is not None else ""),
                account_id=(self.env.account_id if self.env is not None else ""),
            )[:240]
            if has_exposure:
                demo_auto_recover = self._demo_transient_auto_recover() and unk_cnt == 0
                self._safe_log(
                    "reconcile_auth_transient_error",
                    exposed=True,
                    open_contracts=open_cnt,
                    buy_unknown=unk_cnt,
                    consecutive_reconcile_errors=self.consecutive_reconcile_errors + 1,
                    error=safe_rec_err,
                    **({"auto_recover_demo": True} if demo_auto_recover else {}),
                )
                self._record_reconcile_failure(
                    auto_recover_demo=demo_auto_recover,
                    pause_reason="auth_transient_disconnect",
                    open_contracts=open_cnt,
                )
            else:
                if self._demo_transient_auto_recover():
                    self._demo_auth_disconnect_paused = True
                self._safe_log(
                    "reconcile_auth_transient_error",
                    exposed=False,
                    open_contracts=0,
                    buy_unknown=0,
                    error=safe_rec_err,
                    **({"auto_recover_demo": True} if self._demo_transient_auto_recover() else {}),
                )
            return
        is_v3 = self._is_v3_conn(conn)
        now = (now_utc or utc_now()).astimezone(timezone.utc)
        errors = await self._reconcile_uncertain_signals(conn, now)
        transient_errors = 0

        open_rows = conn.execute(
            (
                "SELECT contract_id, buy_price_cents, payout_cents, sell_price_cents, sell_ack_cents, expected_expiry_utc, "
                "contract_family, cost_unknown, pair, side, horizon_minutes, venue_start_epoch, venue_end_epoch, status "
                "FROM sota_contracts WHERE status = 'open' OR (status = 'unknown' AND contract_family = 'risefall')"
                if is_v3
                else "SELECT contract_id, buy_price_cents, payout_cents, sell_price_cents, sell_ack_cents, expected_expiry_utc, contract_family, 0 AS cost_unknown FROM sota_contracts WHERE status = 'open'"
            )
        ).fetchall()
        if self.demo_ignore_risk_limits and open_rows:
            # Under unlimited Demo collection, skip polling unexpired Rise/Fall contracts until within 10s of expiry to stay well inside venue rate limits.
            due_rows = []
            for r_open in open_rows:
                fam_o = str(r_open["contract_family"] or "risefall")
                exp_o = _parse_iso_utc(str(r_open["expected_expiry_utc"] or ""))
                if (is_v3 and r_open["status"] == "unknown") or fam_o != "risefall" or exp_o is None or now >= (exp_o - timedelta(seconds=10)):
                    due_rows.append(r_open)
            open_rows = due_rows
        if not open_rows and errors == 0:
            self._clear_reconcile_error_streak()
            return

        backlog_paced = bool(self.demo_ignore_risk_limits and len(open_rows) > 8)
        poc_sem = asyncio.Semaphore(min(4, max(1, int(RECONCILE_POC_CONCURRENCY))) if backlog_paced else max(1, int(RECONCILE_POC_CONCURRENCY)))

        async def _fetch_open_poc(w_cid: int | str) -> tuple[dict[str, Any] | None, Exception | None]:
            async with poc_sem:
                if backlog_paced:
                    await asyncio.sleep(0.25)
                try:
                    return (
                        await self._call_typed(
                            "account_read",
                            {"proposal_open_contract": 1, "contract_id": w_cid},
                            timeout=6.0,
                        ),
                        None,
                    )
                except Exception as exc_p:
                    return None, exc_p

        has_due_mult = False
        if not self.dry_run_proposal_only and len(open_rows) > 1:
            for r_chk in open_rows:
                if str(r_chk["contract_family"] or "risefall") == "multiplier" and r_chk["sell_ack_cents"] is None:
                    exp_chk = _parse_iso_utc(str(r_chk["expected_expiry_utc"]))
                    if exp_chk is not None and now >= exp_chk:
                        has_due_mult = True
                        break

        batched_pocs: list[tuple[dict[str, Any] | None, Exception | None]] | None = None
        if len(open_rows) > 1 and not has_due_mult:
            batched_pocs = list(
                await asyncio.gather(
                    *(_fetch_open_poc(_wire_contract_id(str(r["contract_id"]))) for r in open_rows)
                )
            )

        for idx_row, row in enumerate(open_rows):
            cid = str(row["contract_id"])
            wire_cid = _wire_contract_id(cid)
            family = str(row["contract_family"] or "risefall")
            sold_for_cents: int | None = int(row["sell_ack_cents"]) if row["sell_ack_cents"] is not None else None
            in_sell_mutation = False
            try:
                resp_opt, fetch_exc = (
                    batched_pocs[idx_row] if batched_pocs is not None else await _fetch_open_poc(wire_cid)
                )
                if fetch_exc is not None:
                    raise fetch_exc
                if not isinstance(resp_opt, dict):
                    raise ExecutorError(f"invalid proposal_open_contract response type: {type(resp_opt).__name__}")
                resp = resp_opt
                poc = resp.get("proposal_open_contract") or {}
                # BLOCKER #5: Require POC contract_id to match the requested contract_id (reject mismatched/empty v3 POC)!
                poc_cid = str(poc.get("contract_id") or "")
                if (is_v3 and poc_cid != cid) or (poc_cid and poc_cid != cid):
                    errors += 1
                    self._safe_log("poc_contract_id_mismatch", expected_contract_id=cid, got_contract_id=poc_cid)
                    continue
                status_raw = str(poc.get("status") or "open").lower()
                is_terminal = (poc.get("is_sold") in {1, True, "1"}) or (status_raw in TERMINAL_CONTRACT_STATUSES)
                exp_dt = _parse_iso_utc(str(row["expected_expiry_utc"]))
                if (
                    not is_terminal
                    and sold_for_cents is None
                    and not self.dry_run_proposal_only
                    and family == "multiplier"
                    and exp_dt is not None
                    and now >= exp_dt
                ):
                    if poc.get("is_valid_to_sell") in {1, True, "1"}:
                        in_sell_mutation = True
                        sell_resp = await self._call_typed("trade_mutation", {"sell": wire_cid, "price": 0}, timeout=6.0)
                        in_sell_mutation = False
                        sell_obj = sell_resp.get("sell") or {}
                        if "sold_for" in sell_obj and sell_obj["sold_for"] is not None:
                            sold_for_cents = int(round(float(sell_obj["sold_for"]) * 100))
                            conn.execute(
                                "UPDATE sota_contracts SET sell_ack_cents=?, sell_price_cents=? WHERE contract_id=? AND status='open'",
                                (sold_for_cents, sold_for_cents, cid),
                            )
                            self._safe_log("multiplier_timed_sell_sent", contract_id=cid, sold_for=sold_for_cents / 100.0)
                            resp = await self._call_typed("account_read", {"proposal_open_contract": 1, "contract_id": wire_cid}, timeout=6.0)
                            poc = resp.get("proposal_open_contract") or {}
                            poc_cid2 = str(poc.get("contract_id") or "")
                            if (is_v3 and poc_cid2 != cid) or (poc_cid2 and poc_cid2 != cid):
                                errors += 1
                                self._safe_log("poc_contract_id_mismatch", expected_contract_id=cid, got_contract_id=poc_cid2)
                                continue
                            status_raw = str(poc.get("status") or "open").lower()
                            is_terminal = (poc.get("is_sold") in {1, True, "1"}) or (status_raw in TERMINAL_CONTRACT_STATUSES)

                # BLOCKER #5: On v3, require explicit authoritative sell_price + profit from POC (never infer 0 or carry forward!)
                if is_v3:
                    has_authoritative_money = (poc.get("profit") is not None and poc.get("sell_price") is not None)
                else:
                    has_authoritative_money = (
                        poc.get("profit") is not None
                        or poc.get("sell_price") is not None
                        or (is_terminal and sold_for_cents is not None)
                    )
                if is_terminal and has_authoritative_money:
                    raw_sp = poc.get("sell_price")
                    if raw_sp is not None:
                        sell_cents = parse_exact_whole_cents(raw_sp, allow_zero=True, allow_negative=False) if is_v3 else int(round(float(raw_sp) * 100))
                    elif sold_for_cents is not None:
                        sell_cents = sold_for_cents
                    else:
                        sell_cents = 0
                    row_cost_unknown = int(row["cost_unknown"] or 0)
                    buy_cents_existing: int | None = int(row["buy_price_cents"]) if row["buy_price_cents"] is not None else None
                    resolved_buy_cents = buy_cents_existing
                    resolved_cost_unknown = row_cost_unknown
                    if is_v3 and (row_cost_unknown == 1 or buy_cents_existing is None):
                        raw_poc_bp = poc.get("buy_price")
                        if raw_poc_bp is not None:
                            resolved_buy_cents = parse_exact_whole_cents(raw_poc_bp, allow_zero=False, allow_negative=False)
                            resolved_cost_unknown = 0
                    buy_cents = resolved_buy_cents if resolved_buy_cents is not None else 0
                    raw_pf = poc.get("profit")
                    profit_cents = (
                        (parse_exact_whole_cents(raw_pf, allow_zero=True, allow_negative=True) if is_v3 else int(round(float(raw_pf) * 100)))
                        if raw_pf is not None
                        else (sell_cents - buy_cents)
                    )
                    if status_raw in {"expired", "cancelled"} and profit_cents == 0 and sell_cents == 0 and not is_v3:
                        final_st = status_raw
                    else:
                        final_st = "won" if profit_cents > 0 else ("lost" if profit_cents < 0 else "sold")

                    if is_v3:
                        v_start = _safe_int_epoch(poc.get("date_start"), 0) or None
                        fallback_end = 0 if family == "risefall" else _safe_int_epoch(poc.get("sell_time"), 0)
                        v_end = _safe_int_epoch(poc.get("date_expiry"), fallback_end) or None
                        existing_po_c = int(row["payout_cents"]) if row["payout_cents"] is not None else None
                        final_po_c = existing_po_c
                        poc_latch_reason: str | None = None
                        if family != "multiplier" and poc.get("payout") is not None:
                            try:
                                final_po_c = parse_exact_whole_cents(poc["payout"], allow_zero=False, allow_negative=False)
                                if existing_po_c is not None and final_po_c != existing_po_c:
                                    poc_latch_reason = f"venue_terminal_payout_differs:{final_po_c}!={existing_po_c}"
                            except ExecutorError:
                                final_po_c = None
                                poc_latch_reason = f"venue_terminal_payout_unparseable:{poc.get('payout')!r}"

                    if is_v3 and family == "risefall":
                        ack_start, ack_end = row["venue_start_epoch"], row["venue_end_epoch"]
                        start = v_start or ack_start
                        end = v_end or ack_end
                        # A start-only ACK already protects start + horizon in
                        # check_risk_and_exposure. Never store that inferred end.
                        if end is None and ack_start is not None:
                            end = ack_start + int(row["horizon_minutes"]) * 60
                        if (
                            not start or end != start + int(row["horizon_minutes"]) * 60
                            or (poc.get("date_start") is not None and v_start is None)
                            or (poc.get("date_expiry") is not None and v_end is None)
                            or (ack_start is not None and start != ack_start)
                            or (ack_end is not None and end != ack_end)
                            or _risefall_route_conflicts(
                                poc, SOTA_DERIV_SYMBOLS[row["pair"]], contract_type_for(row["side"], family=family),
                                require_route=True,
                            )
                            or status_raw != final_st or poc.get("is_sold") in {0, False, "0"}
                            or resolved_cost_unknown or buy_cents <= 0 or sell_cents - buy_cents != profit_cents
                            or (poc.get("buy_price") is not None and parse_exact_whole_cents(
                                poc["buy_price"], allow_zero=False, allow_negative=False) != buy_cents)
                            or (final_st == "lost" and sell_cents != 0)
                            or poc_latch_reason is not None
                            or (final_st == "won" and final_po_c is not None and sell_cents != final_po_c)
                        ):
                            commit_safety_latch(conn, poc_latch_reason or "unverified_terminal_terms",
                                                preserve_existing=True, contract_id=cid)
                            errors += 1
                            continue

                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        if is_v3:
                            v_sym = str(poc.get("underlying") or poc.get("underlying_symbol") or "") or None
                            v_ct = str(poc.get("contract_type") or "") or None
                            v_term = status_raw if status_raw in {"won", "lost", "sold"} else None
                            conn.execute(
                                """
                                UPDATE sota_contracts
                                SET status=?, buy_price_cents=?, payout_cents=?, cost_unknown=?, sell_price_cents=?, profit_cents=?, closed_utc=?, raw_hash=?,
                                    venue_start_epoch=COALESCE(?, venue_start_epoch),
                                    venue_end_epoch=COALESCE(?, venue_end_epoch),
                                    venue_terminal_status=?,
                                    venue_underlying_symbol=?,
                                    venue_contract_type=?,
                                    updated_utc=?
                                WHERE contract_id=?
                                """,
                                (final_st, resolved_buy_cents, final_po_c, resolved_cost_unknown, sell_cents, profit_cents, utc_iso(now), raw_hash(resp), v_start, v_end, v_term, v_sym, v_ct, utc_iso(now), cid),
                            )
                            if poc_latch_reason is not None:
                                now_pl = utc_iso(now)
                                conn.execute(
                                    """
                                    INSERT INTO sota_risk_state (key, value_json, updated_utc)
                                    VALUES ('phase1_safety_latch', ?, ?)
                                    ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc
                                    """,
                                    (json.dumps({"latched_utc": now_pl, "reason": poc_latch_reason, "contract_id": str(cid)}, sort_keys=True), now_pl),
                                )
                        else:
                            conn.execute(
                                """
                                UPDATE sota_contracts
                                SET status=?, sell_price_cents=?, profit_cents=?, closed_utc=?, raw_hash=?
                                WHERE contract_id=?
                                """,
                                (final_st, sell_cents, profit_cents, utc_iso(now), raw_hash(resp), cid),
                            )
                            conn.execute(
                                """
                                UPDATE sota_signals SET status='contract_closed', updated_utc=?
                                WHERE signal_id=(SELECT signal_id FROM sota_contracts WHERE contract_id=?)
                                """,
                                (utc_iso(now), cid),
                            )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
                    self._safe_log("contract_settled", contract_id=cid, status=final_st, profit_usd=profit_cents / 100.0)
                else:
                    if exp_dt is not None and (now - exp_dt).total_seconds() > OVERDUE_OPEN_GRACE_S:
                        errors += 1
                        self._safe_log("contract_overdue_open", contract_id=cid, expected_expiry_utc=str(row["expected_expiry_utc"]))
            except Exception as exc:
                errors += 1
                if not in_sell_mutation and self._is_transient_account_read_error(exc):
                    transient_errors += 1
                self._safe_log("reconcile_error", contract_id=cid, error=str(exc)[:240])

        if errors:
            self._record_reconcile_failure(
                auto_recover_demo=(self._demo_transient_auto_recover() and transient_errors == errors),
                pause_reason="poc_transient_transport_error",
                errors=errors,
            )
        else:
            self._clear_reconcile_error_streak()


def _check_no_legacy_buyers_proc() -> None:
    self_pid = os.getpid()
    for item in Path("/proc").iterdir():
        if item.name.isdigit() and int(item.name) != self_pid:
            parts = proc_cmdline(item)
            is_v1 = any("deriv_trade_executor.py" in tok for tok in parts) and ("--run" in parts or "--once" in parts)
            if proc_offender(parts) or is_v1:
                raise ExecutorError(f"legacy buy-capable process running (pid={item.name}): {' '.join(parts)}")


MARKET_CLOSED_FALLBACK_PROBE_S = 300.0
MARKET_CLOSED_LONG_PROBE_S = 1800.0
MARKET_CLOSED_REOPEN_RETRY_S = 30.0
RECONCILE_POLL_INTERVAL_S = 5.0
RECONCILE_POC_CONCURRENCY = 8
RECONCILE_PRE_BOUNDARY_YIELD_S = 2.5
APP_PING_INTERVAL_S = 30.0
PUBLIC_TICK_REDUNDANT_SLOTS = 2
PUBLIC_SLOT_MAX_LIFETIME_S = 2700.0
PUBLIC_SLOT_HARD_MAX_LIFETIME_MULT = 2.5
PUBLIC_SLOT_INITIAL_STAGGER_S = 1350.0
PUBLIC_SHADOW_REDIAL_BACKOFF_S = 5.0
PUBLIC_SHADOW_REDIAL_CAP_S = 60.0
HISTORY_REQUEST_SPACING_S = 2.6
WARM_BRIDGE_REQUEST_SPACING_S = 0.25
WARMUP_EMPTY_PROBE_TRIGGER = 2
WARMUP_EMPTY_PROBE_MAX_SPAN_S = 131_072  # 128 * 1024s (~36.4h); wide probes ONLY prove emptiness, never commit ticks
LOOP_SLEEP_S = 0.15


def _step_adaptive_history_scan(
    cursor: int,
    w_start: int,
    span_s: int,
    empty_streak: int,
    refining: bool,
    *,
    has_ticks: bool,
) -> tuple[bool, int, int, int, bool]:
    """Advance one backward ticks_history scan step committing ONLY canonical <=1000s windows.

    Returns (commit_ticks, next_cursor, next_span_s, next_empty_streak, next_refining).
    After >=2 consecutive empty ordinary windows, probes widen exponentially (4000 -> 16000 -> 64000 -> 131072s)
    to cross multi-day weekend/holiday closures in O(log N) calls instead of crawling empty hours past Deriv's
    60-minute WebSocket connection lifetime. Any wide probe (>1000s) that hits ticks is discarded and binary-
    refined back down to <=1000s so Deriv PAGE_CAP=1000 truncation can never drop a single tick.
    """
    actual_span = cursor - w_start + 1
    # Refinement can land on exactly 1000s. _request_history_paced still splits
    # saturated replies through that width, so only wider discoveries need a refetch.
    within_split_limit = actual_span <= 1000
    if not has_ticks:
        next_cursor = w_start - 1
        next_empty = empty_streak + 1
        if refining:
            if within_split_limit:
                next_refining = False
                next_span = 4000 if next_empty >= WARMUP_EMPTY_PROBE_TRIGGER else WARMUP_CANONICAL_PAGE_S
            else:
                next_refining = True
                next_span = max(WARMUP_CANONICAL_PAGE_S, actual_span // 2)
        elif next_empty >= WARMUP_EMPTY_PROBE_TRIGGER:
            next_refining = False
            next_span = (
                4000
                if span_s <= WARMUP_CANONICAL_PAGE_S
                else min(WARMUP_EMPTY_PROBE_MAX_SPAN_S, span_s * 4)
            )
        else:
            next_refining = False
            next_span = WARMUP_CANONICAL_PAGE_S
        return False, next_cursor, next_span, next_empty, next_refining
    if not within_split_limit:
        return False, cursor, max(WARMUP_CANONICAL_PAGE_S, actual_span // 2), empty_streak, True
    return True, w_start - 1, WARMUP_CANONICAL_PAGE_S, 0, False
MAX_VALID_TICK_EPOCH = 4_102_444_800  # 2100-01-01T00:00:00Z; strictly inside int64 & pandas nanosecond Timestamp bounds
MAX_FUTURE_TICK_SKEW_S = 5  # Reject future-dated ticks >5s ahead of receipt wall clock so one peer cannot poison watermark
MAX_PAIR_LIVE_TICK_AGE_S = 120  # Reject scoring or warmup if a required pair's live tick is >120s old
MAX_SAME_SECOND_QUOTES = 4096  # Hard fail-closed cap per integer second (never evict prefixes)
PUBLIC_SLOT_PAIR_STALE_GRACE_S = 15.0  # Grace before retiring a slot lagging behind live cur_max on one pair
_MARKET_OPEN_AT_RE = re.compile(r"Market will open at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


@dataclass
class _PublicTickSlot:
    slot_id: int
    reader_id: int
    client: SotaDerivAsyncClient
    subs: dict[str, Subscription]
    gen: int
    opened_mono: float
    rollover_at_mono: float
    subscribed_mono: dict[str, float] = field(default_factory=dict)
    pair_last_epoch: dict[str, int] = field(default_factory=dict)
    pair_max_seen_epoch: dict[str, int] = field(default_factory=dict)
    pair_lag_since_mono: dict[str, float] = field(default_factory=dict)


def is_market_closed_error(err: BaseException | str | None) -> bool:
    """Return True strictly when Deriv reports structured top-level wire code=='MarketIsClosed'."""
    if err is None:
        return False
    if isinstance(err, DerivAPIError):
        return type(err.code) is str and err.code == "MarketIsClosed"
    if type(err) is str:
        return err == "MarketIsClosed"
    return False


def parse_market_open_epoch(err: BaseException | str | None) -> int | None:
    """Parse advisory UTC epoch from Deriv's 'Market will open at YYYY-MM-DD HH:MM:SS' text."""
    if err is None:
        return None
    m = _MARKET_OPEN_AT_RE.search(str(err))
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def compute_market_closed_next_probe_epoch(
    now_wall: float,
    parsed_open_epoch: int | None,
    *,
    fallback_probe_s: float | None = None,
    long_standby_probe_s: float | None = None,
    reopen_retry_s: float | None = None,
) -> float:
    """Compute next public-WS market-open probe epoch without hammering Deriv during closed weekends."""
    fb_s = float(MARKET_CLOSED_FALLBACK_PROBE_S if fallback_probe_s is None else fallback_probe_s)
    long_s = float(MARKET_CLOSED_LONG_PROBE_S if long_standby_probe_s is None else long_standby_probe_s)
    retry_s = float(MARKET_CLOSED_REOPEN_RETRY_S if reopen_retry_s is None else reopen_retry_s)
    now_f = float(now_wall)
    if parsed_open_epoch is not None:
        open_f = float(parsed_open_epoch)
        delta = open_f - now_f
        if 120.0 < delta <= 7 * 86_400:
            return min(now_f + long_s, open_f - 60.0)
        if 0.0 < delta <= 120.0:
            return open_f + 5.0
        if -600.0 <= delta <= 0.0:
            return now_f + retry_s
    return now_f + fb_s


def _validate_option3a_demo_risk_bypass(
    cutover: str | None,
    *,
    demo_ignore_risk_limits: bool,
    demo_enforce_book_nonoverlap: bool,
    demo_max_open_per_book: int | None,
) -> None:
    cut_norm = str(cutover or "").strip().lower()
    if cut_norm not in {"option3a", "option4"} or not demo_ignore_risk_limits:
        return
    if not demo_enforce_book_nonoverlap:
        raise ExecutorError(
            f"--cutover {cut_norm} with --demo-ignore-risk-limits requires --demo-enforce-book-nonoverlap"
        )
    eff_max = 1 if demo_max_open_per_book is None else int(demo_max_open_per_book)
    if eff_max != 1:
        raise ExecutorError(
            f"--cutover {cut_norm} requires a limit of 1 open contract per book under --demo-ignore-risk-limits, got {eff_max}"
        )


async def run_integrated_vps_loop(args: argparse.Namespace) -> int:
    if getattr(args, "demo_ignore_payout_gate", False) and str(getattr(args, "account_mode", "")).strip().lower() != "demo":
        raise ExecutorError(
            f"--demo-ignore-payout-gate is strictly forbidden outside account_mode='demo', got {getattr(args, 'account_mode', None)!r}"
        )
    if getattr(args, "demo_ignore_risk_limits", False) and str(getattr(args, "account_mode", "")).strip().lower() != "demo":
        raise ExecutorError(
            f"--demo-ignore-risk-limits is strictly forbidden outside account_mode='demo', got {getattr(args, 'account_mode', None)!r}"
        )
    if getattr(args, "demo_enforce_book_nonoverlap", False):
        if str(getattr(args, "account_mode", "")).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-enforce-book-nonoverlap is strictly forbidden outside account_mode='demo', got {getattr(args, 'account_mode', None)!r}"
            )
        if not getattr(args, "demo_ignore_risk_limits", False):
            raise ExecutorError("--demo-enforce-book-nonoverlap requires --demo-ignore-risk-limits")
    raw_demo_book_max = getattr(args, "demo_max_open_per_book", None)
    if raw_demo_book_max is not None:
        if isinstance(raw_demo_book_max, bool) or not isinstance(raw_demo_book_max, int) or raw_demo_book_max < 1:
            raise ExecutorError(f"--demo-max-open-per-book must be an integer >= 1, got {raw_demo_book_max!r}")
        if str(getattr(args, "account_mode", "")).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-max-open-per-book is strictly forbidden outside account_mode='demo', got {getattr(args, 'account_mode', None)!r}"
            )
        if not (getattr(args, "demo_ignore_risk_limits", False) and getattr(args, "demo_enforce_book_nonoverlap", False)):
            raise ExecutorError(
                "--demo-max-open-per-book requires --demo-ignore-risk-limits and --demo-enforce-book-nonoverlap"
            )
    _validate_option3a_demo_risk_bypass(
        getattr(args, "cutover", None),
        demo_ignore_risk_limits=bool(getattr(args, "demo_ignore_risk_limits", False)),
        demo_enforce_book_nonoverlap=bool(getattr(args, "demo_enforce_book_nonoverlap", False)),
        demo_max_open_per_book=raw_demo_book_max,
    )
    demo_max_open_per_book = 1 if raw_demo_book_max is None else int(raw_demo_book_max)
    env = DerivEnv.from_env()
    if getattr(args, "fixture_home", None) or getattr(args, "fixture_repo_root", None):
        raise ExecutorError("--fixture-home/--fixture-repo-root are forbidden on deriv_sota_executor.py")

    # BLOCKER #1: Unconditional Phase 1 non-bypassable config validation (omitting --phase1-policy can NEVER bypass!)
    cfg = resolve_and_validate_sota_runtime_config(
        account_mode=args.account_mode,
        account_id=env.account_id,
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
        enforce_6book_cutover=bool(getattr(args, "enforce_6book_cutover", False)),
        cutover=getattr(args, "cutover", None),
        rolling_vintage_dir_raw=args.rolling_vintage_dir,
        require_explicit_book_ids=True,
        allow_fixture=False,
    )
    if cfg.lock_paths["hold"].exists():
        raise ExecutorError(f"activation hold present: {cfg.lock_paths['hold']}")
    _check_no_legacy_buyers_proc()
    if cfg.enforce_4book_cutover or cfg.enforce_5book_cutover or cfg.enforce_6book_cutover or cfg.cutover in {"option1", "option2", "option3", "option3a", "option4"}:
        books = load_enabled_sota_books_any(
            repo_root=cfg.repo_root,
            account_mode="demo",
            book_ids=list(cfg.book_ids),
            runtime_vintage_root=cfg.rolling_vintage_dir,
        )
    else:
        books = load_enabled_sota_books(
            repo_root=cfg.repo_root,
            account_mode="demo",
            book_ids=list(cfg.book_ids),
        )
    rolling_handles = {b.book_id: b for b in books if isinstance(b, RollingSotaBookHandle)}
    db_path = cfg.queue_db
    log_dir = cfg.log_dir
    lock_paths = cfg.lock_paths
    stake_usd = cfg.stake_usd
    risk_cfg = RiskBreakerConfig(
        max_stake_usd=cfg.max_stake_usd,
        max_daily_loss_usd=cfg.max_daily_loss_usd,
        max_drawdown_usd=cfg.max_drawdown_usd,
        max_open_contracts=cfg.max_open_contracts,
        max_usd_factor_open=cfg.max_usd_factor_open,
        max_jpy_factor_open=cfg.max_jpy_factor_open,
    )

    pairs_needed = sorted({p for b in books for p in required_pairs_for_features(b.pair, b.feature_cols)})
    tick_store_dir = Path(args.tick_store_dir)
    external_ticks = str(args.tick_feed_mode).lower() == "external"

    async def _async_refresh_auth_url() -> str:
        fresh_url, _ = await asyncio.to_thread(request_authenticated_ws_url, env, args.account_mode)
        return fresh_url

    async def _async_public_ws_url() -> str:
        assert_non_us_deriv_host()
        return PUBLIC_WS_URL

    # MAJOR #2: Acquire locks, open bound v3 queue & validate 4-book cutoff BEFORE requesting authenticated URL/logging!
    with acquire_ordered_locks([(lock_paths["acct"], True, True), (lock_paths["queue"], True, True)]):
        conn = connect_sota_queue_v3(db_path, expected_account_id=env.account_id, expected_account_mode=args.account_mode)
        try:
            if cfg.cutover == "option4":
                assert_option4_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_added_books=_build_option4_expected_added_books(books),
                    allow_demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                )
            elif cfg.cutover == "option3a":
                assert_option3a_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_added_books=_build_option3a_expected_added_books(books),
                    allow_demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                )
            elif cfg.cutover == "option3":
                assert_option3_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_added_books=_build_option3_expected_added_books(books),
                    allow_demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                )
            elif cfg.cutover == "option2":
                assert_option2_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_added_books=_build_option2_expected_added_books(books),
                    allow_demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                )
            elif cfg.cutover == "option1":
                assert_option1_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_added_books=_build_option1_expected_added_books(books),
                    allow_demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                )
            elif cfg.enforce_6book_cutover:
                an6_b = next((b for b in books if b.book_id == AUDNZD_6BOOK_ID), None)
                if an6_b is None:
                    raise ExecutorError(f"6book_cutover_missing_loaded_{AUDNZD_6BOOK_ID}")
                assert_6book_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_audnzd_content_id=an6_b.content_id,
                    expected_audnzd_effective_floor=float(an6_b.effective_floor("UP")),
                )
            elif cfg.enforce_5book_cutover:
                an_b = next((b for b in books if b.book_id == AUDNZD_5BOOK_ID), None)
                if an_b is None:
                    raise ExecutorError(f"5book_cutover_missing_loaded_{AUDNZD_5BOOK_ID}")
                assert_5book_cutover_activated(
                    conn,
                    expected_account_id=env.account_id,
                    expected_audnzd_content_id=an_b.content_id,
                    expected_audnzd_effective_floor=float(an_b.effective_floor("UP")),
                )
            elif cfg.enforce_4book_cutover:
                assert_4book_cutover_cutoff_sealed(conn, expected_account_id=env.account_id)
            ws_url, transport_kind = await asyncio.to_thread(request_authenticated_ws_url, env, args.account_mode)
            latched_recovery_only = is_safety_latch_set(conn) is not None or (log_dir / "KILL").exists()
            executor = SotaTradeExecutor(
                account_mode=args.account_mode,
                stake_usd=stake_usd,
                db_path=db_path,
                log_dir=log_dir,
                risk_cfg=risk_cfg,
                absolute_breakeven_ceiling=cfg.absolute_breakeven_ceiling,
                ev_margin=cfg.ev_margin,
                dry_run_proposal_only=args.dry_run_proposal_only,
                demo_ignore_payout_gate=bool(getattr(args, "demo_ignore_payout_gate", False)),
                demo_ignore_risk_limits=bool(getattr(args, "demo_ignore_risk_limits", False)),
                demo_enforce_book_nonoverlap=bool(getattr(args, "demo_enforce_book_nonoverlap", False)),
                demo_max_open_per_book=demo_max_open_per_book,
                max_buy_dispatch_delay_s=cfg.max_buy_dispatch_delay_s,
                env=env,
                rolling_handles=rolling_handles,
                portfolio_cohort_mode=(
                    cfg.cutover
                    if cfg.cutover in {"option1", "option2", "option3", "option3a", "option4"}
                    else (
                        "6book"
                        if cfg.enforce_6book_cutover
                        else (
                            "5book"
                            if cfg.enforce_5book_cutover
                            else ("4book" if cfg.enforce_4book_cutover else "3book")
                        )
                    )
                ),
            )
            executor.transport_kind = transport_kind

            # BLOCKER #2: Wire live pre_send_guard_fn inside sota_handoff lock on production auth_client!
            def _prod_handoff_guard(_primary: str, _payload: dict[str, Any]) -> None:
                if is_safety_latch_set(conn) is not None or executor.kill_path.exists():
                    raise ExecutorError("production send refused under handoff lock: latch or KILL active")

            async with AsyncExitStack() as stack:
                target_public_slots = int(getattr(args, "public_tick_slots", PUBLIC_TICK_REDUNDANT_SLOTS))
                if target_public_slots not in (1, 2):
                    raise ExecutorError(f"unsupported public_tick_slots={target_public_slots!r}; expected 1 or 2")
                tick_buf: LiveTickBuffer | None = None
                if not latched_recovery_only:
                    tick_buf = LiveTickBuffer(pairs=pairs_needed, store_dir=tick_store_dir)
                    tick_buf.load_persisted()
                auth_client = await stack.enter_async_context(
                    SotaDerivAsyncClient(
                        ws_url,
                        allow_buy=(not args.dry_run_proposal_only and not latched_recovery_only),
                        expected_account_id=env.account_id,
                        handoff_lock_path=lock_paths["handoff"],
                        pre_send_guard_fn=_prod_handoff_guard,
                        url_factory=_async_refresh_auth_url,
                        app_ping_interval_s=APP_PING_INTERVAL_S,
                    )
                )
                executor.client = auth_client
                await executor.ensure_authenticated()
                await executor.reconcile_open_contracts(conn)

                slots: dict[int, _PublicTickSlot] = {}
                probe_task: (
                    asyncio.Task[
                        tuple[
                            SotaDerivAsyncClient | None,
                            dict[str, Subscription],
                            int | None,
                            BaseException | str | None,
                            list[str],
                            dict[str, float],
                            dict[str, float],
                            dict[str, int],
                            dict[str, tuple[list[int], list[float]]],
                        ]
                    ]
                    | None
                ) = None
                shadow_task: (
                    asyncio.Task[
                        tuple[
                            str,
                            int,
                            SotaDerivAsyncClient | None,
                            dict[str, Subscription],
                            int | None,
                            BaseException | str | None,
                            list[str],
                            dict[str, float],
                            dict[str, int],
                            dict[str, float],
                        ]
                    ]
                    | None
                ) = None
                next_reader_id = 0

                def _alloc_reader_id() -> int:
                    nonlocal next_reader_id
                    next_reader_id += 1
                    return next_reader_id

                shadow_next_dial_mono = 0.0
                shadow_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                shadow_fail_streak = 0
                probe_next_dial_mono = 0.0
                probe_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                closing_tasks: set[asyncio.Task[Any]] = set()
                market_closed_standby = False
                market_closed_next_probe_wall = 0.0

                def _schedule_public_close(cli: SotaDerivAsyncClient) -> None:
                    t_cls = asyncio.create_task(cli.close())
                    closing_tasks.add(t_cls)
                    t_cls.add_done_callback(closing_tasks.discard)

                def _retire_probe_task_bg() -> None:
                    nonlocal probe_task
                    if probe_task is None:
                        return
                    old_t = probe_task
                    probe_task = None
                    if old_t.done():
                        if not old_t.cancelled() and old_t.exception() is None:
                            res_t = old_t.result()
                            if isinstance(res_t, tuple) and len(res_t) >= 1 and res_t[0] is not None:
                                _schedule_public_close(res_t[0])
                        return
                    old_t.cancel()

                    async def _reap_cancelled(t_ref: asyncio.Task[Any]) -> None:
                        try:
                            res_r = await t_ref
                            if isinstance(res_r, tuple) and len(res_r) >= 1 and res_r[0] is not None:
                                _schedule_public_close(res_r[0])
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass

                    reaper = asyncio.create_task(_reap_cancelled(old_t))
                    closing_tasks.add(reaper)
                    reaper.add_done_callback(closing_tasks.discard)

                def _retire_shadow_task_bg() -> None:
                    nonlocal shadow_task
                    if shadow_task is None:
                        return
                    old_s = shadow_task
                    shadow_task = None
                    if old_s.done():
                        if not old_s.cancelled() and old_s.exception() is None:
                            res_s = old_s.result()
                            if isinstance(res_s, tuple) and len(res_s) >= 3 and res_s[2] is not None:
                                _schedule_public_close(res_s[2])
                        return
                    old_s.cancel()

                    async def _reap_shadow(t_ref: asyncio.Task[Any]) -> None:
                        try:
                            res_r = await t_ref
                            if isinstance(res_r, tuple) and len(res_r) >= 3 and res_r[2] is not None:
                                _schedule_public_close(res_r[2])
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass

                    reaper_s = asyncio.create_task(_reap_shadow(old_s))
                    closing_tasks.add(reaper_s)
                    reaper_s.add_done_callback(closing_tasks.discard)

                def _compute_slot_rollover_mono(now_m: float, peer: _PublicTickSlot | None) -> float:
                    max_life = max(0.05, float(PUBLIC_SLOT_MAX_LIFETIME_S))
                    half_life = min(max_life, max(0.025, float(PUBLIC_SLOT_INITIAL_STAGGER_S)))
                    if peer is not None:
                        peer_rem = max(0.0, peer.rollover_at_mono - now_m)
                        if peer_rem > (max_life - half_life * 0.5):
                            return now_m + half_life
                    return now_m + max_life

                def _inspect_public_health(
                    cli: SotaDerivAsyncClient, cur_subs: dict[str, Subscription]
                ) -> tuple[str | None, list[str]]:
                    """Inspect terminal client death, stopped worker tasks, sticky/sub errors & background state."""
                    if cli._dead is not None:
                        raise ExecutorError(f"public tick WS dead: {cli._dead}")
                    if not cli._closing:
                        if cli._reader_task is not None and cli._reader_task.done():
                            raise ExecutorError("public tick WS reader task terminated unexpectedly")
                        if cli._watchdog_task is not None and cli._watchdog_task.done():
                            raise ExecutorError("public tick WS watchdog task terminated unexpectedly")
                    if cli._sticky_non_closed_error is not None:
                        raise ExecutorError(f"public tick stream non-closure error: {cli._sticky_non_closed_error}")
                    closed_pairs_h: list[str] = []
                    closed_reason_h: str | None = None
                    for p_h, sub_h in cur_subs.items():
                        if sub_h.overflow > 0:
                            raise ExecutorError(f"public tick queue overflow on {p_h}: overflow={sub_h.overflow}")
                        sticky_sub = getattr(sub_h, "non_closed_error", None)
                        if sticky_sub is not None:
                            raise ExecutorError(f"public tick subscription error on {p_h}: {sticky_sub}")
                        if sub_h.error is not None:
                            code_h = getattr(sub_h, "error_code", None)
                            if is_market_closed_error(code_h):
                                closed_pairs_h.append(p_h)
                                if closed_reason_h is None:
                                    closed_reason_h = str(sub_h.error)
                            else:
                                raise ExecutorError(f"public tick subscription error on {p_h}: {sub_h.error}")
                    if cli._background_failed.is_set():
                        if is_market_closed_error(cli._background_error_code):
                            if closed_reason_h is None:
                                closed_reason_h = str(cli._background_error)
                        else:
                            raise ExecutorError(f"public tick WS background failure: {cli._background_error}")
                    return closed_reason_h, closed_pairs_h

                recent_second_state: dict[tuple[str, int], tuple[int, list[float], list[float]]] = {}
                peer_second_pos: dict[tuple[int, str, int], int] = {}
                pair_max_adv_mono: dict[str, float] = {}
                pair_prev_max_before_adv: dict[str, int] = {}

                def _record_pair_max_advance(pair_m: str, prev_max_m: int | None, new_max_m: int | None) -> None:
                    if new_max_m is None:
                        return
                    if prev_max_m is None or new_max_m > prev_max_m:
                        if prev_max_m is not None:
                            pair_prev_max_before_adv[pair_m] = prev_max_m
                        pair_max_adv_mono[pair_m] = time.monotonic()
                        cutoff_ep = new_max_m - 65
                        for k_rs in [k for k in recent_second_state if k[0] == pair_m and k[1] < cutoff_ep]:
                            recent_second_state.pop(k_rs, None)
                        for k_pp in [k for k in peer_second_pos if k[1] == pair_m and k[2] < cutoff_ep]:
                            peer_second_pos.pop(k_pp, None)

                def _seed_recent_second_state_from_staged(
                    pair_s: str,
                    rid_s: int,
                    staged_le: list[int],
                    staged_lp: list[float],
                    now_m_s: float,
                ) -> None:
                    """Seed recent_second_state & peer_second_pos with exact staged live quotes (no prefix truncation)."""
                    assert tick_buf is not None
                    for k_rs in [k for k in recent_second_state if k[0] == pair_s]:
                        recent_second_state.pop(k_rs, None)
                    for k_pp in [k for k in peer_second_pos if k[1] == pair_s]:
                        peer_second_pos.pop(k_pp, None)
                    if not tick_buf._epochs[pair_s] or not tick_buf._prices[pair_s]:
                        return
                    new_max_s = int(tick_buf._epochs[pair_s][-1])
                    cutoff_s = new_max_s - 65
                    by_ep: dict[int, list[float]] = {}
                    for ep_s, px_s in zip(staged_le, staged_lp):
                        if cutoff_s <= ep_s <= new_max_s:
                            by_ep.setdefault(ep_s, []).append(px_s)
                    for ep_s, qs_s in by_ep.items():
                        recent_second_state[(pair_s, ep_s)] = (rid_s, qs_s, [now_m_s] * len(qs_s))
                        peer_second_pos[(rid_s, pair_s, ep_s)] = len(qs_s)

                def _validate_tick_values(
                    ep_i: int,
                    px_f: float,
                    pair_label: str,
                    *,
                    check_future: bool = True,
                    ref_wall_epoch: float | None = None,
                ) -> tuple[int, float]:
                    max_allowed_ep = MAX_VALID_TICK_EPOCH
                    if check_future:
                        now_ref_ep = int(ref_wall_epoch if ref_wall_epoch is not None else time.time())
                        max_allowed_ep = min(max_allowed_ep, now_ref_ep + int(MAX_FUTURE_TICK_SKEW_S))
                    if ep_i <= 0 or ep_i > max_allowed_ep or not math.isfinite(px_f) or px_f <= 0.0:
                        raise ExecutorError(f"invalid public tick values on {pair_label}: epoch={ep_i} quote={px_f!r}")
                    return ep_i, px_f

                def _validate_raw_history_response(resp: Any, pair_label: str) -> None:
                    if not isinstance(resp, dict) or not isinstance(resp.get("history"), dict):
                        raise ExecutorError(f"malformed ticks_history response on {pair_label}: {resp!r}")
                    hist = resp["history"]
                    raw_t = hist.get("times")
                    raw_p = hist.get("prices")
                    if not isinstance(raw_t, list) or not isinstance(raw_p, list) or len(raw_t) != len(raw_p):
                        raise ExecutorError(
                            f"malformed ticks_history arrays on {pair_label}: times={type(raw_t).__name__} prices={type(raw_p).__name__}"
                        )
                    for rt, rp in zip(raw_t, raw_p):
                        if isinstance(rt, bool) or isinstance(rp, bool) or rt is None or rp is None:
                            raise ExecutorError(f"malformed ticks_history element on {pair_label}: epoch={rt!r} price={rp!r}")
                        if isinstance(rt, float) and (not math.isfinite(rt) or not rt.is_integer()):
                            raise ExecutorError(f"non-integer ticks_history epoch on {pair_label}: {rt!r}")
                        try:
                            ep_h = int(rt)
                            px_h = float(rp)
                        except (TypeError, ValueError, OverflowError) as exc_h:
                            raise ExecutorError(f"malformed ticks_history element on {pair_label}: {exc_h}") from exc_h
                        _validate_tick_values(ep_h, px_h, pair_label, check_future=True)

                def _parse_valid_tick(
                    tk: Any,
                    pair_label: str,
                    *,
                    ref_wall_epoch: float | None = None,
                ) -> tuple[int, float]:
                    if not isinstance(tk, dict) or "epoch" not in tk or "quote" not in tk:
                        raise ExecutorError(f"malformed public tick payload on {pair_label}: {tk!r}")
                    expected_sym = SOTA_DERIV_SYMBOLS.get(pair_label)
                    if expected_sym is not None:
                        raw_sym = tk.get("symbol")
                        if type(raw_sym) is not str or raw_sym != expected_sym:
                            raise ExecutorError(
                                f"mismatched or missing public tick symbol on {pair_label}: got={raw_sym!r} expected={expected_sym!r}"
                            )
                    raw_ep = tk.get("epoch")
                    raw_px = tk.get("quote")
                    if isinstance(raw_ep, bool) or isinstance(raw_px, bool) or raw_ep is None or raw_px is None:
                        raise ExecutorError(f"malformed public tick payload on {pair_label}: epoch={raw_ep!r} quote={raw_px!r}")
                    if isinstance(raw_ep, float) and (not math.isfinite(raw_ep) or not raw_ep.is_integer()):
                        raise ExecutorError(f"non-integer public tick epoch on {pair_label}: {raw_ep!r}")
                    try:
                        ep_i = int(raw_ep)
                        px_f = float(raw_px)
                    except (TypeError, ValueError, OverflowError) as exc_t:
                        raise ExecutorError(f"malformed public tick payload on {pair_label}: {exc_t}") from exc_t
                    return _validate_tick_values(ep_i, px_f, pair_label, check_future=True, ref_wall_epoch=ref_wall_epoch)

                def _collect_valid_sub_ticks(
                    cur_subs: dict[str, Subscription],
                    *,
                    pairs: set[str] | None = None,
                ) -> dict[str, tuple[list[int], list[float], list[float], list[bool]]]:
                    """Drain and strictly validate queued ticks against receipt wall time BEFORE mutating tick_buf."""
                    parsed_by_pair: dict[str, tuple[list[int], list[float], list[float], list[bool]]] = {}
                    for p_d, sub_d in cur_subs.items():
                        if pairs is not None and p_d not in pairs:
                            continue
                        if sub_d.overflow > 0:
                            raise ExecutorError(f"public tick queue overflow on {p_d}: overflow={sub_d.overflow}")
                        es: list[int] = []
                        ps: list[float] = []
                        rms: list[float] = []
                        acks: list[bool] = []
                        recv_arr = getattr(sub_d, "_recv_monos", None)
                        wall_arr = getattr(sub_d, "_recv_walls", None)
                        ack_arr = getattr(sub_d, "_is_ack_flags", None)
                        while not sub_d.queue.empty():
                            fr = sub_d.queue.get_nowait()
                            rm = recv_arr.popleft() if (recv_arr is not None and recv_arr) else time.monotonic()
                            rw = wall_arr.popleft() if (wall_arr is not None and wall_arr) else time.time()
                            is_a = bool(ack_arr.popleft()) if (ack_arr is not None and ack_arr) else False
                            if "tick" in fr:
                                ep_i, px_f = _parse_valid_tick(fr.get("tick"), p_d, ref_wall_epoch=rw)
                                es.append(ep_i)
                                ps.append(px_f)
                                rms.append(rm)
                                acks.append(is_a)
                        if es:
                            parsed_by_pair[p_d] = (es, ps, rms, acks)
                    return parsed_by_pair

                def _append_seen_quote(
                    seen_qs: list[float],
                    commit_ms: list[float],
                    px_f: float,
                    rm_f: float,
                    pair_a: str,
                    ep_a: int,
                ) -> int:
                    if len(seen_qs) >= MAX_SAME_SECOND_QUOTES:
                        raise ExecutorError(f"excessive_same_second_ticks:{pair_a}:{ep_a}")
                    seen_qs.append(px_f)
                    commit_ms.append(rm_f)
                    return len(seen_qs)

                def _ingest_slot_ticks_ordered(
                    slot_obj: _PublicTickSlot | None,
                    pair: str,
                    es: list[int],
                    ps: list[float],
                    rms: list[float] | None = None,
                    *,
                    ack_flags: list[bool] | None = None,
                    ignore_initial_unmatched_ack: bool = False,
                    dry_run: bool = False,
                    sub_m_override: float | None = None,
                    allow_single_slot_tail_correction: bool = False,
                ) -> None:
                    """Ingest (or dry-run validate) ticks using one unified set of cursor, order, and 4,096-cap rules."""
                    assert tick_buf is not None
                    if not es:
                        return
                    rid = slot_obj.reader_id if slot_obj is not None else -1
                    sub_m = (
                        slot_obj.subscribed_mono.get(pair, slot_obj.opened_mono)
                        if slot_obj is not None
                        else float(sub_m_override or 0.0)
                    )
                    live_rids = {s_l.reader_id for s_l in slots.values()}
                    arr_rms = rms if (rms is not None and len(rms) == len(es)) else [time.monotonic()] * len(es)
                    arr_acks = ack_flags if (ack_flags is not None and len(ack_flags) == len(es)) else [False] * len(es)
                    pending_rescue: dict[int, float] = {}
                    de = tick_buf._epochs[pair]
                    cur_max: int | None = int(de[-1]) if de else None
                    tail_len_init = min(len(de), 65)
                    existing_tail_epochs: set[int] = {int(de[-1 - i]) for i in range(tail_len_init)}
                    wire_max: int | None = slot_obj.pair_max_seen_epoch.get(pair) if slot_obj is not None else None
                    local_rs: dict[int, tuple[int, list[float], list[float]]] = {}
                    local_pos: dict[int, int] = {}

                    def _get_rs(ep_k: int) -> tuple[int, list[float], list[float]] | None:
                        if dry_run:
                            if ep_k in local_rs:
                                return local_rs[ep_k]
                            base_rs = recent_second_state.get((pair, ep_k))
                            if base_rs is None:
                                return None
                            copied = (base_rs[0], list(base_rs[1]), list(base_rs[2]))
                            local_rs[ep_k] = copied
                            return copied
                        return recent_second_state.get((pair, ep_k))

                    def _set_rs(ep_k: int, val_k: tuple[int, list[float], list[float]]) -> None:
                        if dry_run:
                            local_rs[ep_k] = val_k
                        else:
                            recent_second_state[(pair, ep_k)] = val_k

                    def _get_pos(ep_k: int) -> int:
                        if dry_run:
                            if ep_k in local_pos:
                                return local_pos[ep_k]
                            return 0 if rid < 0 else peer_second_pos.get((rid, pair, ep_k), 0)
                        return peer_second_pos.get((rid, pair, ep_k), 0)

                    def _set_pos(ep_k: int, val_p: int) -> None:
                        if dry_run:
                            local_pos[ep_k] = val_p
                        else:
                            peer_second_pos[(rid, pair, ep_k)] = val_p

                    def _flush_pending_rescue() -> None:
                        nonlocal de, cur_max, existing_tail_epochs
                        if not pending_rescue:
                            return
                        if dry_run:
                            existing_tail_epochs.update(pending_rescue.keys())
                            pending_rescue.clear()
                            return
                        prev_m_r = int(de[-1]) if de else None
                        r_eps = list(pending_rescue.keys())
                        r_pxs = list(pending_rescue.values())
                        pending_rescue.clear()
                        tick_buf.merge_sorted_ticks(pair, r_eps, r_pxs)  # type: ignore[arg-type]
                        de = tick_buf._epochs[pair]
                        new_m_r = int(de[-1]) if de else None
                        cur_max = new_m_r
                        _record_pair_max_advance(pair, prev_m_r, new_m_r)
                        tail_len_f = min(len(de), 65)
                        existing_tail_epochs = {int(de[-1 - i]) for i in range(tail_len_f)}

                    for tick_idx, (ep_i, px_f, rm_f, is_ack_here) in enumerate(zip(es, ps, arr_rms, arr_acks)):
                        prev_wire_ep = wire_max
                        if wire_max is None or ep_i > wire_max:
                            wire_max = ep_i
                            if not dry_run and slot_obj is not None:
                                slot_obj.pair_max_seen_epoch[pair] = wire_max
                        if not dry_run:
                            de = tick_buf._epochs[pair]
                            cur_max = int(de[-1]) if de else None
                        anchored = False
                        if cur_max is not None and (cur_max - 60) <= ep_i < cur_max:
                            # Never allow a reader whose wire already observed any tick > ep_i (even unmatched) to rewind ep_i
                            # unless single-slot standby is applying an explicit closing-tail correction (still enforcing 4,096 cap)!
                            if prev_wire_ep is not None and ep_i < prev_wire_ep and not allow_single_slot_tail_correction:
                                continue
                            own_late = _get_rs(ep_i)
                            if (ep_i not in existing_tail_epochs or allow_single_slot_tail_correction) and own_late is None:
                                _set_rs(ep_i, (rid, [px_f], [rm_f]))
                                _set_pos(ep_i, 1)
                                pending_rescue[ep_i] = px_f
                                anchored = True
                            elif own_late is not None:
                                own_rid_l, seen_qs_l, commit_ms_l = own_late
                                tot_l = len(seen_qs_l)
                                if own_rid_l == rid:
                                    if is_ack_here and tick_idx > 0:
                                        if seen_qs_l and px_f == seen_qs_l[-1]:
                                            anchored = True
                                        else:
                                            raise ExecutorError(f"ambiguous_pre_ack_quote:{pair}:{ep_i}")
                                    else:
                                        new_tot_l = _append_seen_quote(seen_qs_l, commit_ms_l, px_f, rm_f, pair, ep_i)
                                        _set_rs(ep_i, (rid, seen_qs_l, commit_ms_l))
                                        _set_pos(ep_i, new_tot_l)
                                        pending_rescue[ep_i] = px_f
                                        anchored = True
                                else:
                                    pos_l = _get_pos(ep_i)
                                    if pos_l >= tot_l:
                                        if is_ack_here and tick_idx > 0:
                                            if seen_qs_l and px_f == seen_qs_l[-1]:
                                                anchored = True
                                            elif not dry_run and slot_obj is not None and slot_obj.pair_last_epoch.get(pair) == ep_i:
                                                slot_obj.pair_last_epoch.pop(pair, None)
                                        else:
                                            new_tot_l = _append_seen_quote(seen_qs_l, commit_ms_l, px_f, rm_f, pair, ep_i)
                                            _set_rs(ep_i, (rid, seen_qs_l, commit_ms_l))
                                            _set_pos(ep_i, new_tot_l)
                                            pending_rescue[ep_i] = px_f
                                            anchored = True
                                    else:
                                        start_local_l = pos_l
                                        if pos_l == 0:
                                            earliest_l = 0
                                            for k_cm, cm_val in enumerate(commit_ms_l):
                                                if cm_val <= sub_m:
                                                    earliest_l = k_cm
                                                else:
                                                    break
                                            start_local_l = earliest_l
                                        match_local_l: int | None = None
                                        for k_q in range(start_local_l, len(seen_qs_l)):
                                            if seen_qs_l[k_q] == px_f:
                                                match_local_l = k_q
                                                break
                                        if match_local_l is not None:
                                            new_pos_l = match_local_l + 1
                                            _set_pos(ep_i, new_pos_l)
                                            anchored = new_pos_l >= tot_l
                            if anchored and not dry_run and slot_obj is not None:
                                prev_slot_ep = slot_obj.pair_last_epoch.get(pair)
                                if prev_slot_ep is None or ep_i > prev_slot_ep:
                                    slot_obj.pair_last_epoch[pair] = ep_i
                            continue
                        if pending_rescue:
                            _flush_pending_rescue()
                            if not dry_run:
                                de = tick_buf._epochs[pair]
                                cur_max = int(de[-1]) if de else None
                        if cur_max is None or ep_i > cur_max:
                            if not dry_run:
                                tick_buf.ingest_ticks(pair, [ep_i], [px_f])
                                _record_pair_max_advance(pair, cur_max, ep_i)
                            cur_max = ep_i
                            existing_tail_epochs.add(ep_i)
                            _set_rs(ep_i, (rid, [px_f], [rm_f]))
                            _set_pos(ep_i, 1)
                            anchored = True
                        elif ep_i == cur_max:
                            own = _get_rs(ep_i)
                            if own is None:
                                if not dry_run:
                                    tick_buf.ingest_ticks(pair, [ep_i], [px_f])
                                _set_rs(ep_i, (rid, [px_f], [rm_f]))
                                _set_pos(ep_i, 1)
                                anchored = True
                            else:
                                own_rid, seen_qs, commit_ms = own
                                tot_c = len(seen_qs)
                                if own_rid == rid:
                                    if is_ack_here and tick_idx > 0:
                                        if seen_qs and px_f == seen_qs[-1]:
                                            anchored = True
                                        else:
                                            raise ExecutorError(f"ambiguous_pre_ack_quote:{pair}:{ep_i}")
                                    else:
                                        new_tot = _append_seen_quote(seen_qs, commit_ms, px_f, rm_f, pair, ep_i)
                                        if not dry_run:
                                            tick_buf.ingest_ticks(pair, [ep_i], [px_f])
                                        _set_rs(ep_i, (rid, seen_qs, commit_ms))
                                        _set_pos(ep_i, new_tot)
                                        anchored = True
                                else:
                                    pos = _get_pos(ep_i)
                                    if pos >= tot_c:
                                        if is_ack_here and tick_idx > 0:
                                            # Ambiguous late ACK snapshot arriving after pre-ACK streaming tick: never rewind close!
                                            if seen_qs and px_f == seen_qs[-1]:
                                                anchored = True
                                            elif not dry_run and slot_obj is not None and slot_obj.pair_last_epoch.get(pair) == ep_i:
                                                slot_obj.pair_last_epoch.pop(pair, None)
                                        else:
                                            new_tot = _append_seen_quote(seen_qs, commit_ms, px_f, rm_f, pair, ep_i)
                                            if not dry_run:
                                                tick_buf.ingest_ticks(pair, [ep_i], [px_f])
                                            _set_rs(ep_i, (rid, seen_qs, commit_ms))
                                            _set_pos(ep_i, new_tot)
                                            anchored = True
                                    else:
                                        start_local = pos
                                        if pos == 0:
                                            earliest_idx = 0
                                            for k_cm, cm_val in enumerate(commit_ms):
                                                if cm_val <= sub_m:
                                                    earliest_idx = k_cm
                                                else:
                                                    break
                                            start_local = earliest_idx
                                        match_local: int | None = None
                                        for k_q in range(start_local, len(seen_qs)):
                                            if seen_qs[k_q] == px_f:
                                                match_local = k_q
                                                break
                                        if match_local is not None:
                                            new_pos = match_local + 1
                                            _set_pos(ep_i, new_pos)
                                            anchored = new_pos >= tot_c
                                        elif (ignore_initial_unmatched_ack and is_ack_here and own_rid in live_rids) or (is_ack_here and tick_idx > 0):
                                            # Initial/late subscribe ACK snapshot MUST NOT overwrite live owner's committed quote!
                                            pass
                                        elif sub_m > commit_ms[-1]:
                                            # Strictly post-commit subscription provides positive ordering evidence!
                                            new_tot = _append_seen_quote(seen_qs, commit_ms, px_f, rm_f, pair, ep_i)
                                            if not dry_run:
                                                tick_buf.ingest_ticks(pair, [ep_i], [px_f])
                                            _set_rs(ep_i, (rid, seen_qs, commit_ms))
                                            _set_pos(ep_i, new_tot)
                                            anchored = True
                                        # Else: unmatched quote without positive overlap or post-commit proof -> never rewind, stay unverified!
                        if anchored and not dry_run and slot_obj is not None:
                            prev_slot_ep = slot_obj.pair_last_epoch.get(pair)
                            if prev_slot_ep is None or ep_i > prev_slot_ep:
                                slot_obj.pair_last_epoch[pair] = ep_i
                    if pending_rescue:
                        _flush_pending_rescue()

                def _validate_slot_batch_for_ingest(
                    slot_v: _PublicTickSlot | None,
                    parsed_v: dict[str, tuple[list[int], list[float], list[float], list[bool]]],
                    sub_monos_v: dict[str, float],
                    *,
                    ignore_initial_unmatched_ack: bool = False,
                    allow_single_slot_tail_correction: bool = False,
                ) -> None:
                    """Pre-commit dry-run using the exact same cursor, order, and 4,096-cap rules as _ingest_slot_ticks_ordered."""
                    for p_v, (es_v, ps_v, rms_v, acks_v) in parsed_v.items():
                        _ingest_slot_ticks_ordered(
                            slot_v,
                            p_v,
                            es_v,
                            ps_v,
                            rms_v,
                            ack_flags=acks_v,
                            ignore_initial_unmatched_ack=ignore_initial_unmatched_ack,
                            dry_run=True,
                            sub_m_override=float(sub_monos_v.get(p_v, 0.0)),
                            allow_single_slot_tail_correction=allow_single_slot_tail_correction,
                        )

                def _append_ordered_live_tick(
                    pair_l: str,
                    dst_e: list[int],
                    dst_p: list[float],
                    ep_l: int,
                    px_l: float,
                    is_ack_l: bool,
                ) -> None:
                    """Append staged live tick preserving monotonic wire order, failing closed on ambiguous ACKs or >4096 same-second ticks."""
                    if dst_e:
                        if ep_l < dst_e[-1]:
                            # Never allow retrograde ticks (pre-ACK or late ACK) to rewind an already-seen epoch!
                            return
                        if is_ack_l and ep_l == dst_e[-1]:
                            if px_l == dst_p[-1]:
                                return
                            raise ExecutorError(f"ambiguous_pre_ack_quote:{pair_l}:{ep_l}")
                        if len(dst_e) >= MAX_SAME_SECOND_QUOTES and dst_e[-MAX_SAME_SECOND_QUOTES] == ep_l:
                            raise ExecutorError(f"excessive_same_second_ticks:{pair_l}:{ep_l}")
                    dst_e.append(ep_l)
                    dst_p.append(px_l)

                def _drain_valid_sub_ticks(
                    cur_subs: dict[str, Subscription],
                    *,
                    target_lists: tuple[dict[str, list[int]], dict[str, list[float]]],
                ) -> None:
                    parsed_by_pair = _collect_valid_sub_ticks(cur_subs)
                    for p_d, (es, ps, _rms, acks) in parsed_by_pair.items():
                        for ep_d, px_d, is_a_d in zip(es, ps, acks):
                            _append_ordered_live_tick(p_d, target_lists[0][p_d], target_lists[1][p_d], ep_d, px_d, is_a_d)

                def _drain_live_slots() -> bool:
                    """Two-phase order-independent drain: validate ALL live slots before retiring or committing.
                    Returns True if retiring failing slot(s) made the feed unready before surviving slots' queued ticks were ingested."""
                    assert tick_buf is not None
                    if not slots:
                        return False
                    parsed_slots: dict[int, dict[str, tuple[list[int], list[float], list[float], list[bool]]]] = {}
                    drain_errs: list[tuple[int, ExecutorError]] = []
                    for sid_d in sorted(slots):
                        slot_d = slots[sid_d]
                        try:
                            p_batch = _collect_valid_sub_ticks(slot_d.subs)
                            _validate_slot_batch_for_ingest(slot_d, p_batch, slot_d.subscribed_mono)
                            parsed_slots[sid_d] = p_batch
                        except ExecutorError as exc_dr:
                            drain_errs.append((sid_d, exc_dr))
                    if drain_errs and not parsed_slots:
                        _retire_all_slots()
                        raise drain_errs[0][1]
                    if drain_errs:
                        _retire_slots([sid_bad for sid_bad, _ in drain_errs])
                        for sid_bad, exc_bad in drain_errs:
                            executor._safe_log(
                                "public_tick_slot_dropped",
                                slot_id=sid_bad,
                                reason=f"drain_error:{str(exc_bad)[:160]}",
                                remaining_slots=len(slots),
                            )
                    had_unready_transition = False
                    if drain_errs:
                        _ensure_per_pair_continuity(check_stale=False)
                        if slots and not _is_feed_ready_for_scoring():
                            had_unready_transition = True
                    for sid_ok in sorted(parsed_slots):
                        slot_ok = slots.get(sid_ok)
                        if slot_ok is None:
                            continue
                        if len(parsed_slots) > 1:
                            try:
                                _validate_slot_batch_for_ingest(slot_ok, parsed_slots[sid_ok], slot_ok.subscribed_mono)
                            except ExecutorError as exc_p2:
                                if len(slots) <= 1:
                                    _retire_all_slots()
                                    raise
                                _retire_slot(sid_ok)
                                executor._safe_log(
                                    "public_tick_slot_dropped",
                                    slot_id=sid_ok,
                                    reason=f"drain_error:{str(exc_p2)[:160]}",
                                    remaining_slots=len(slots),
                                )
                                _ensure_per_pair_continuity(check_stale=False)
                                if slots and not _is_feed_ready_for_scoring():
                                    had_unready_transition = True
                                drain_errs.append((sid_ok, exc_p2))
                                continue
                        for p_d, (es, ps, rms, acks) in parsed_slots[sid_ok].items():
                            _ingest_slot_ticks_ordered(slot_ok, p_d, es, ps, rms, ack_flags=acks)
                    if drain_errs and slots:
                        _ensure_per_pair_continuity(check_stale=True)
                    return had_unready_transition

                def _is_confirmed_transport_disconnect(exc: DerivAPIError) -> bool:
                    if exc.code is not None:
                        return False
                    txt = str(exc)
                    if txt.startswith("Deriv error for req_id="):
                        return False
                    if isinstance(exc.__cause__, (websockets.exceptions.ConnectionClosed, OSError)):
                        return True
                    return (
                        txt.startswith("connection lost")
                        or txt.startswith("websocket closed")
                    )

                def _is_retryable_optional_reprobe_error(exc: BaseException) -> bool:
                    return is_retryable_history_error(exc)[0]

                optional_pairs_set = {p for p in (tick_buf.pairs if tick_buf is not None else ()) if p not in MAJORS}
                optional_closed_next_probe: dict[str, float] = {}
                optional_pair_rev: dict[str, int] = {p: 0 for p in optional_pairs_set}
                pending_optional_subs: dict[str, Subscription] = {}
                pending_optional_owner: tuple[SotaDerivAsyncClient, int] | None = None
                optional_reprobe_slot_id: int | None = None
                optional_reprobe_task: asyncio.Task[
                    tuple[
                        str,
                        str,
                        SotaDerivAsyncClient,
                        int,
                        int,
                        Subscription | None,
                        list[int],
                        list[float],
                        list[int],
                        list[float],
                        float | None,
                        str | None,
                        float,
                    ]
                ] | None = None

                def _schedule_forget_sub(cli: SotaDerivAsyncClient, expected_gen: int, sub_id: str) -> None:
                    cli.schedule_retired_forget(expected_gen, sub_id)

                def _retire_optional_reprobe_task_bg() -> None:
                    nonlocal optional_reprobe_task, optional_reprobe_slot_id, pending_optional_owner
                    pending_optional_subs.clear()
                    pending_optional_owner = None
                    optional_reprobe_slot_id = None
                    if optional_reprobe_task is None:
                        return
                    old_opt = optional_reprobe_task
                    optional_reprobe_task = None
                    if old_opt.done():
                        if not old_opt.cancelled() and old_opt.exception() is None:
                            res_o = old_opt.result()
                            if isinstance(res_o, tuple) and len(res_o) >= 6 and res_o[5] is not None:
                                sub_ro = res_o[5]
                                fg_ro = str(sub_ro.sub_id) if sub_ro.sub_id else None
                                res_o[2].clear_optional_market_closed_subscription(sub_ro)
                                if fg_ro is not None:
                                    _schedule_forget_sub(res_o[2], res_o[3], fg_ro)
                        return
                    old_opt.cancel()

                    async def _reap_opt(t_ref: asyncio.Task[Any]) -> None:
                        try:
                            res_r = await t_ref
                            if isinstance(res_r, tuple) and len(res_r) >= 6 and res_r[5] is not None:
                                sub_rr = res_r[5]
                                fg_rr = str(sub_rr.sub_id) if sub_rr.sub_id else None
                                res_r[2].clear_optional_market_closed_subscription(sub_rr)
                                if fg_rr is not None:
                                    _schedule_forget_sub(res_r[2], res_r[3], fg_rr)
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass

                    reaper_o = asyncio.create_task(_reap_opt(old_opt))
                    closing_tasks.add(reaper_o)
                    reaper_o.add_done_callback(closing_tasks.discard)

                def _is_optional_only_closed(c_prs: list[str]) -> bool:
                    return bool(c_prs) and set(c_prs).issubset(optional_pairs_set)

                def _detach_optional_closed_pairs(
                    cli: SotaDerivAsyncClient,
                    cur_subs: dict[str, Subscription],
                    target_map: dict[str, float],
                    c_prs: list[str],
                    c_rsn: BaseException | str,
                    *,
                    clear_pending: bool = True,
                    send_forget_if_healthy: bool = False,
                    expected_gen: int | None = None,
                ) -> None:
                    now_det = time.time()
                    open_ep = parse_market_open_epoch(c_rsn)
                    owns_pending = (
                        clear_pending
                        and pending_optional_owner is not None
                        and pending_optional_owner[0] is cli
                        and (expected_gen is None or pending_optional_owner[1] == expected_gen)
                    )
                    for cp in c_prs:
                        sub_pop = cur_subs.pop(cp, None)
                        pend_pop = pending_optional_subs.pop(cp, None) if owns_pending else None
                        if sub_pop is not None:
                            forget_sub_id = (
                                str(sub_pop.sub_id)
                                if (send_forget_if_healthy and sub_pop.sub_id and expected_gen is not None)
                                else None
                            )
                            cli.clear_optional_market_closed_subscription(sub_pop)
                            if forget_sub_id is not None and expected_gen is not None:
                                _schedule_forget_sub(cli, expected_gen, forget_sub_id)
                        if pend_pop is not None and pend_pop is not sub_pop:
                            pend_fg_id = (
                                str(pend_pop.sub_id)
                                if (send_forget_if_healthy and pend_pop.sub_id and expected_gen is not None)
                                else None
                            )
                            cli.clear_optional_market_closed_subscription(pend_pop)
                            if pend_fg_id is not None and expected_gen is not None:
                                _schedule_forget_sub(cli, expected_gen, pend_fg_id)
                        if sub_pop is None and pend_pop is None:
                            cli.clear_optional_market_closed_subscription(None)
                        target_map[cp] = compute_market_closed_next_probe_epoch(now_det, open_ep)

                async def _reprobe_optional_pair_bg(
                    cli_rp: SotaDerivAsyncClient,
                    gen_rp: int,
                    p_rp: str,
                    ex_ep_rp: list[int],
                    launch_rev: int,
                ) -> tuple[
                    str,
                    str,
                    SotaDerivAsyncClient,
                    int,
                    int,
                    Subscription | None,
                    list[int],
                    list[float],
                    list[int],
                    list[float],
                    float | None,
                    str | None,
                    float,
                ]:
                    """Background in-place re-probe & paced 5-day-clamped repair of one optional pair without stalling MAJORS."""
                    nonlocal pending_optional_owner
                    assert tick_buf is not None
                    sym_rp = SOTA_DERIV_SYMBOLS[p_rp]
                    new_sub_rp: Subscription | None = None
                    transferred_rp = False
                    sub_mono_rp = time.monotonic()
                    try:
                        if cli_rp.generation != gen_rp or not cli_rp.is_connected():
                            return ("transport_lost", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], None, None, sub_mono_rp)
                        sub_mono_rp = time.monotonic()
                        try:
                            new_sub_rp = await cli_rp.subscribe(
                                {"ticks": sym_rp, "subscribe": 1}, expected_generation=gen_rp
                            )
                        except (DerivAPIError, asyncio.TimeoutError) as sub_exc_rp:
                            if is_market_closed_error(sub_exc_rp):
                                nxt_ep = compute_market_closed_next_probe_epoch(
                                    time.time(), parse_market_open_epoch(sub_exc_rp)
                                )
                                return ("still_closed", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_ep, None, sub_mono_rp)
                            if isinstance(sub_exc_rp, DerivAPIError) and _is_confirmed_transport_disconnect(sub_exc_rp):
                                return ("transport_lost", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], None, None, sub_mono_rp)
                            if _is_retryable_optional_reprobe_error(sub_exc_rp):
                                return (
                                    "retry_later",
                                    p_rp,
                                    cli_rp,
                                    gen_rp,
                                    launch_rev,
                                    None,
                                    [],
                                    [],
                                    [],
                                    [],
                                    time.time() + float(MARKET_CLOSED_REOPEN_RETRY_S),
                                    str(sub_exc_rp)[:180],
                                    sub_mono_rp,
                                )
                            return ("slot_error", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], None, str(sub_exc_rp)[:180], sub_mono_rp)
                        if cli_rp.generation != gen_rp or not cli_rp.is_connected():
                            return ("transport_lost", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], None, None, sub_mono_rp)
                        pending_optional_subs[p_rp] = new_sub_rp
                        pending_optional_owner = (cli_rp, gen_rp)
                        ex_max_rp = int(ex_ep_rp[-1]) if ex_ep_rp else None
                        ex_min_rp = int(ex_ep_rp[0]) if ex_ep_rp else None
                        seen_m_rp: set[int] = {e // 60 for e in ex_ep_rp}
                        anc_rp = int(time.time())
                        scan_floor_rp = anc_rp - 5 * 86_400
                        fwd_floor_rp = max(ex_max_rp, scan_floor_rp) if ex_max_rp is not None else scan_floor_rp
                        stg_e_rp: list[int] = []
                        stg_p_rp: list[float] = []
                        live_e_rp: list[int] = []
                        live_p_rp: list[float] = []

                        def _drain_rp_live() -> tuple[str | None, float | None, str | None]:
                            assert new_sub_rp is not None
                            if new_sub_rp.overflow > 0:
                                return ("slot_error", None, f"public tick queue overflow on {p_rp}: overflow={new_sub_rp.overflow}")
                            sticky_rp = getattr(new_sub_rp, "non_closed_error", None)
                            if sticky_rp is not None:
                                return ("slot_error", None, f"public tick subscription error on {p_rp}: {sticky_rp}")
                            if new_sub_rp.error is not None:
                                code_rp = getattr(new_sub_rp, "error_code", None)
                                if is_market_closed_error(code_rp):
                                    nxt_c = compute_market_closed_next_probe_epoch(
                                        time.time(), parse_market_open_epoch(new_sub_rp.error)
                                    )
                                    return ("still_closed", nxt_c, None)
                                return ("slot_error", None, f"public tick subscription error on {p_rp}: {new_sub_rp.error}")
                            try:
                                _drain_valid_sub_ticks({p_rp: new_sub_rp}, target_lists=({p_rp: live_e_rp}, {p_rp: live_p_rp}))
                            except ExecutorError as exc_tk:
                                return ("slot_error", None, str(exc_tk)[:180])
                            if cli_rp.generation != gen_rp or not cli_rp.is_connected():
                                return ("transport_lost", None, None)
                            return (None, None, None)

                        async def _validated_rp_hist_req(payload_h: dict[str, Any], timeout: float = 20.0) -> dict[str, Any]:
                            if cli_rp.generation != gen_rp or not cli_rp.is_connected():
                                raise DerivAPIError("connection lost during optional reprobe history")
                            try:
                                resp_h = await cli_rp.request_public_read(
                                    payload_h, timeout=timeout, expected_generation=gen_rp
                                )
                            except ExecutorError as gen_exc:
                                if str(gen_exc).startswith("stale transport generation "):
                                    raise DerivAPIError("connection lost: generation rotated during optional reprobe") from None
                                raise
                            _validate_raw_history_response(resp_h, p_rp)
                            return resp_h

                        async def _fetch_rp_hist_page(w_s_rp: int, w_e_rp: int) -> tuple[str | None, list[int], list[float], float | None, str | None]:
                            try:
                                tw_raw, pw_raw = await tick_buf._request_history_paced(
                                    cli_rp,
                                    sym_rp,
                                    w_s_rp,
                                    w_e_rp,
                                    request_spacing_s=HISTORY_REQUEST_SPACING_S,
                                    history_request_fn=_validated_rp_hist_req,
                                    retry_backoff_s=(0.0 if HISTORY_REQUEST_SPACING_S <= 0.0 else None),
                                )
                                tw_v: list[int] = []
                                pw_v: list[float] = []
                                for t_h, p_h in zip(tw_raw, pw_raw):
                                    et_h, px_h = _validate_tick_values(int(t_h), float(p_h), p_rp, check_future=True)
                                    tw_v.append(et_h)
                                    pw_v.append(px_h)
                                return (None, tw_v, pw_v, None, None)
                            except (DerivAPIError, asyncio.TimeoutError) as he_rp:
                                if is_market_closed_error(he_rp):
                                    nxt_h = compute_market_closed_next_probe_epoch(
                                        time.time(), parse_market_open_epoch(he_rp)
                                    )
                                    return ("still_closed", [], [], nxt_h, None)
                                if isinstance(he_rp, DerivAPIError) and _is_confirmed_transport_disconnect(he_rp):
                                    return ("transport_lost", [], [], None, None)
                                if _is_retryable_optional_reprobe_error(he_rp):
                                    return (
                                        "retry_later",
                                        [],
                                        [],
                                        time.time() + float(MARKET_CLOSED_REOPEN_RETRY_S),
                                        str(he_rp)[:180],
                                    )
                                return ("slot_error", [], [], None, str(he_rp)[:180])
                            except Exception as he_mal:
                                return ("slot_error", [], [], None, f"malformed_history:{he_mal!r}"[:180])

                        cur_rp = anc_rp
                        span_rp, emp_rp, ref_rp = WARMUP_CANONICAL_PAGE_S, 0, False
                        while cur_rp >= fwd_floor_rp:
                            if ex_max_rp is None and len(seen_m_rp) >= DEFAULT_WARMUP_MIN_BARS and cur_rp <= (anc_rp - 36 * 3600):
                                break
                            ws_rp = max(fwd_floor_rp, cur_rp - span_rp + 1)
                            st_h1, tw_rp, pw_rp, nxt_h1, err_h1 = await _fetch_rp_hist_page(ws_rp, cur_rp)
                            if st_h1 is not None:
                                return (st_h1, p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_h1, err_h1, sub_mono_rp)
                            st_chk, nxt_chk, err_chk = _drain_rp_live()
                            if st_chk is not None:
                                return (st_chk, p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_chk, err_chk, sub_mono_rp)
                            commit_rp, cur_rp, span_rp, emp_rp, ref_rp = _step_adaptive_history_scan(
                                cur_rp, ws_rp, span_rp, emp_rp, ref_rp, has_ticks=bool(tw_rp)
                            )
                            if commit_rp and tw_rp:
                                stg_e_rp.extend(tw_rp)
                                stg_p_rp.extend(pw_rp)
                                seen_m_rp.update(t // 60 for t in tw_rp)

                        if len(seen_m_rp) < DEFAULT_WARMUP_MIN_BARS and ex_min_rp is not None:
                            cur_old_rp = ex_min_rp - 1
                            span_rp2, emp_rp2, ref_rp2 = WARMUP_CANONICAL_PAGE_S, 0, False
                            while cur_old_rp >= scan_floor_rp and len(seen_m_rp) < DEFAULT_WARMUP_MIN_BARS:
                                ws_rp = max(scan_floor_rp, cur_old_rp - span_rp2 + 1)
                                st_h2, tw_rp, pw_rp, nxt_h2, err_h2 = await _fetch_rp_hist_page(ws_rp, cur_old_rp)
                                if st_h2 is not None:
                                    return (st_h2, p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_h2, err_h2, sub_mono_rp)
                                st_chk2, nxt_chk2, err_chk2 = _drain_rp_live()
                                if st_chk2 is not None:
                                    return (st_chk2, p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_chk2, err_chk2, sub_mono_rp)
                                commit_rp2, cur_old_rp, span_rp2, emp_rp2, ref_rp2 = _step_adaptive_history_scan(
                                    cur_old_rp, ws_rp, span_rp2, emp_rp2, ref_rp2, has_ticks=bool(tw_rp)
                                )
                                if commit_rp2 and tw_rp:
                                    stg_e_rp.extend(tw_rp)
                                    stg_p_rp.extend(pw_rp)
                                    seen_m_rp.update(t // 60 for t in tw_rp)

                        st_fin, nxt_fin, err_fin = _drain_rp_live()
                        if st_fin is not None:
                            return (st_fin, p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], nxt_fin, err_fin, sub_mono_rp)
                        if not live_e_rp:
                            return (
                                "slot_error",
                                p_rp,
                                cli_rp,
                                gen_rp,
                                launch_rev,
                                None,
                                [],
                                [],
                                [],
                                [],
                                None,
                                f"optional_reprobe_missing_initial_tick:{p_rp}",
                                sub_mono_rp,
                            )
                        max_live_rp = max(live_e_rp)
                        max_hist_rp = max(stg_e_rp) if stg_e_rp else None
                        if (ex_max_rp is not None and max_live_rp < ex_max_rp) or (
                            max_hist_rp is not None and max_live_rp < (max_hist_rp - int(MAX_FUTURE_TICK_SKEW_S))
                        ):
                            return (
                                "slot_error",
                                p_rp,
                                cli_rp,
                                gen_rp,
                                launch_rev,
                                None,
                                [],
                                [],
                                [],
                                [],
                                None,
                                f"optional_reprobe_stale_tick:{p_rp}:live={max_live_rp}<ref={max(x for x in (ex_max_rp, max_hist_rp) if x is not None)}",
                                sub_mono_rp,
                            )
                        transferred_rp = True
                        return ("reopened", p_rp, cli_rp, gen_rp, launch_rev, new_sub_rp, stg_e_rp, stg_p_rp, live_e_rp, live_p_rp, None, None, sub_mono_rp)
                    except Exception as exc_rp_unexp:
                        return ("slot_error", p_rp, cli_rp, gen_rp, launch_rev, None, [], [], [], [], None, f"optional_reprobe_exception:{exc_rp_unexp!r}"[:180], sub_mono_rp)
                    finally:
                        if not transferred_rp:
                            if pending_optional_owner == (cli_rp, gen_rp):
                                pending_optional_subs.pop(p_rp, None)
                                if not pending_optional_subs:
                                    pending_optional_owner = None
                            if new_sub_rp is not None:
                                fg_rp = str(new_sub_rp.sub_id) if new_sub_rp.sub_id else None
                                cli_rp.clear_optional_market_closed_subscription(new_sub_rp)
                                if fg_rp is not None:
                                    _schedule_forget_sub(cli_rp, gen_rp, fg_rp)

                async def _open_public_tick_session() -> tuple[
                    SotaDerivAsyncClient | None,
                    dict[str, Subscription],
                    int | None,
                    BaseException | str | None,
                    list[str],
                    dict[str, float],
                    dict[str, float],
                    dict[str, int],
                    dict[str, tuple[list[int], list[float]]],
                ]:
                    """Open a fresh single-generation public tick session and repair strictly from each pair's last committed tick."""
                    assert tick_buf is not None
                    assert_non_us_deriv_host()
                    # Preserve completed pairs' validated historical ticks across an attempt 0 -> attempt 1
                    # transport rotation (e.g. Deriv 60m 1001 lifetime reset) without mutating tick_buf early!
                    cached_hist_by_pair: dict[str, tuple[list[int], list[float], int]] = {}
                    for attempt in range(2):
                        cand = SotaDerivAsyncClient(
                            PUBLIC_WS_URL,
                            allow_buy=False,
                            silence_timeout_s=45.0,
                            url_factory=_async_public_ws_url,
                            app_ping_interval_s=APP_PING_INTERVAL_S,
                        )
                        transferred = False
                        retry_fresh_socket = False
                        try:
                            warm_start_wall = int(time.time())
                            await cand.connect()
                            sub_gen = cand.generation
                            cand_subs: dict[str, Subscription] = {}
                            cand_sub_monos: dict[str, float] = {}
                            closed_core_pairs: list[str] = []
                            closed_opt_next: dict[str, float] = {}
                            first_closed_exc: DerivAPIError | None = None
                            for p in tick_buf.pairs:
                                try:
                                    sub_m_p = time.monotonic()
                                    cand_subs[p] = await cand.subscribe(
                                        {"ticks": SOTA_DERIV_SYMBOLS[p], "subscribe": 1},
                                        expected_generation=sub_gen,
                                    )
                                    cand_sub_monos[p] = sub_m_p
                                except DerivAPIError as sub_exc:
                                    if is_market_closed_error(sub_exc):
                                        if p in optional_pairs_set:
                                            now_c = time.time()
                                            closed_opt_next[p] = compute_market_closed_next_probe_epoch(
                                                now_c, parse_market_open_epoch(sub_exc)
                                            )
                                        else:
                                            closed_core_pairs.append(p)
                                            if first_closed_exc is None:
                                                first_closed_exc = sub_exc
                                    elif _is_confirmed_transport_disconnect(sub_exc) and attempt == 0:
                                        retry_fresh_socket = True
                                        break
                                    else:
                                        raise
                            if retry_fresh_socket:
                                continue
                            if closed_core_pairs:
                                # Never allow MarketIsClosed on one lane to mask a non-closure error on another lane!
                                _inspect_public_health(cand, cand_subs)
                                return None, {}, None, first_closed_exc, closed_core_pairs + sorted(closed_opt_next), {}, {}, {}, {}

                            active_pairs = [p for p in tick_buf.pairs if p in cand_subs]
                            live_e: dict[str, list[int]] = {p: [] for p in active_pairs}
                            live_p: dict[str, list[float]] = {p: [] for p in active_pairs}
                            staged_hist_e: dict[str, list[int]] = {p: [] for p in active_pairs}
                            staged_hist_p: dict[str, list[float]] = {p: [] for p in active_pairs}

                            def _drain_and_check() -> tuple[str | None, list[str], bool]:
                                c_reason, c_pairs = _inspect_public_health(cand, cand_subs)
                                _drain_valid_sub_ticks(cand_subs, target_lists=(live_e, live_p))
                                return c_reason, c_pairs, (cand.generation != sub_gen or not cand.is_connected())

                            c_rsn, c_prs, rotated = _drain_and_check()
                            if c_rsn is not None:
                                if _is_optional_only_closed(c_prs):
                                    _detach_optional_closed_pairs(
                                        cand,
                                        cand_subs,
                                        closed_opt_next,
                                        c_prs,
                                        c_rsn,
                                        send_forget_if_healthy=True,
                                        expected_gen=sub_gen,
                                    )
                                else:
                                    return None, {}, None, c_rsn, c_prs, {}, {}, {}, {}
                            if rotated:
                                if attempt == 0:
                                    continue
                                raise ExecutorError("public tick transport rotated repeatedly during warmup")

                            anchor_s = int(time.time())
                            max_scan_floor = anchor_s - 5 * 86_400

                            async def _fetch_page(
                                pair_f: str,
                                sym_f: str,
                                w_s: int,
                                w_e: int,
                                *,
                                spacing_s: float | None = None,
                            ) -> tuple[list[int], list[float], DerivAPIError | None, list[str], bool]:
                                async def _validated_pub_hist_req(payload_h: dict[str, Any], timeout: float = 20.0) -> dict[str, Any]:
                                    if cand.generation != sub_gen or not cand.is_connected():
                                        raise DerivAPIError("connection lost during history warmup")
                                    try:
                                        resp_h = await cand.request_public_read(
                                            payload_h, timeout=timeout, expected_generation=sub_gen
                                        )
                                    except ExecutorError as gen_exc:
                                        if str(gen_exc).startswith("stale transport generation "):
                                            raise DerivAPIError("connection lost: generation rotated during history warmup") from None
                                        raise
                                    _validate_raw_history_response(resp_h, sym_f)
                                    return resp_h

                                try:
                                    eff_spacing = HISTORY_REQUEST_SPACING_S if spacing_s is None else spacing_s
                                    tw, pw = await tick_buf._request_history_paced(
                                        cand,
                                        sym_f,
                                        w_s,
                                        w_e,
                                        request_spacing_s=eff_spacing,
                                        history_request_fn=_validated_pub_hist_req,
                                        retry_backoff_s=(0.0 if HISTORY_REQUEST_SPACING_S <= 0.0 else None),
                                    )
                                    tw_v: list[int] = []
                                    pw_v: list[float] = []
                                    for t_h, p_h in zip(tw, pw):
                                        et_h, px_h = _validate_tick_values(int(t_h), float(p_h), sym_f, check_future=True)
                                        tw_v.append(et_h)
                                        pw_v.append(px_h)
                                    return tw_v, pw_v, None, [], False
                                except (DerivAPIError, asyncio.TimeoutError) as hist_exc:
                                    if isinstance(hist_exc, DerivAPIError) and is_market_closed_error(hist_exc):
                                        c_rsn_m, c_prs_m = _inspect_public_health(cand, cand_subs)
                                        closed_m = sorted(set(c_prs_m) | {pair_f}) if c_rsn_m is not None else [pair_f]
                                        return [], [], hist_exc, closed_m, False
                                    is_disc_h = isinstance(hist_exc, DerivAPIError) and _is_confirmed_transport_disconnect(hist_exc)
                                    is_retry_h = is_retryable_history_error(hist_exc)[0]
                                    if (is_disc_h or is_retry_h) and cand._dead is None:
                                        c_rsn_d, c_prs_d = _inspect_public_health(cand, cand_subs)
                                        if c_rsn_d is not None:
                                            if _is_optional_only_closed(c_prs_d):
                                                _detach_optional_closed_pairs(
                                                    cand,
                                                    cand_subs,
                                                    closed_opt_next,
                                                    c_prs_d,
                                                    c_rsn_d,
                                                    send_forget_if_healthy=True,
                                                    expected_gen=sub_gen,
                                                )
                                                if pair_f in c_prs_d:
                                                    return [], [], DerivAPIError(c_rsn_d, code="MarketIsClosed"), c_prs_d, False
                                            else:
                                                return [], [], DerivAPIError(c_rsn_d, code="MarketIsClosed"), c_prs_d, False
                                        if is_retry_h and not is_disc_h:
                                            if attempt == 0:
                                                executor._safe_log(
                                                    "public_warmup_history_transient_retry",
                                                    symbol=sym_f,
                                                    attempt=attempt + 1,
                                                    error=str(hist_exc)[:180],
                                                )
                                                return [], [], None, [], True
                                            raise
                                        return [], [], None, [], True
                                    raise

                            for p in list(active_pairs):
                                if p not in cand_subs:
                                    continue
                                sym = SOTA_DERIV_SYMBOLS[p]
                                ex_epochs = list(tick_buf._epochs[p])
                                ex_max = int(ex_epochs[-1]) if ex_epochs else None
                                ex_min = int(ex_epochs[0]) if ex_epochs else None
                                seen_mins: set[int] = {e // 60 for e in ex_epochs}
                                pair_end = max(anchor_s, max(live_e[p])) if live_e[p] else anchor_s

                                # Single unified staged history repair strictly clamped to max_scan_floor (5-day cap)!
                                forward_floor = max(ex_max, max_scan_floor) if ex_max is not None else max_scan_floor
                                # A validated live replacement already wins at this same epoch.
                                if ex_max is not None and ex_max == pair_end and ex_max in live_e[p]:
                                    forward_floor = max(ex_max + 1, max_scan_floor)
                                cached_p = cached_hist_by_pair.get(p)
                                if cached_p is not None:
                                    c_he, c_hp, c_cov_end = cached_p
                                    if c_he:
                                        staged_hist_e[p].extend(c_he)
                                        staged_hist_p[p].extend(c_hp)
                                        seen_mins.update(t // 60 for t in c_he)
                                    # Overlap the newest canonical page on retry so any tick that arrived
                                    # at or near c_cov_end AFTER attempt 0's history reply (only seen on attempt 0's
                                    # discarded live subscription) is always recovered on attempt 1!
                                    forward_floor = max(
                                        forward_floor,
                                        c_cov_end - (WARMUP_CANONICAL_PAGE_S - 1),
                                    )
                                is_single_page_warm = (
                                    attempt == 0
                                    and ex_max is not None
                                    and len(seen_mins) >= DEFAULT_WARMUP_MIN_BARS
                                    and 0 <= (pair_end - forward_floor) < WARMUP_CANONICAL_PAGE_S
                                )
                                fwd_spacing_s = (
                                    min(HISTORY_REQUEST_SPACING_S, WARM_BRIDGE_REQUEST_SPACING_S)
                                    if is_single_page_warm
                                    else None
                                )
                                cursor = pair_end
                                span_fwd, emp_fwd, ref_fwd = WARMUP_CANONICAL_PAGE_S, 0, False
                                opt_closed_here = False
                                while cursor >= forward_floor:
                                    if (
                                        ex_max is None
                                        and len(seen_mins) >= DEFAULT_WARMUP_MIN_BARS
                                        and cursor <= (pair_end - 36 * 3600)
                                    ):
                                        break
                                    w_start = max(forward_floor, cursor - span_fwd + 1)
                                    t_w, px_w, h_closed, h_closed_prs, h_rot = await _fetch_page(
                                        p, sym, w_start, cursor, spacing_s=fwd_spacing_s
                                    )
                                    if h_closed is not None:
                                        if _is_optional_only_closed(h_closed_prs):
                                            _detach_optional_closed_pairs(
                                                cand,
                                                cand_subs,
                                                closed_opt_next,
                                                h_closed_prs,
                                                h_closed,
                                                send_forget_if_healthy=True,
                                                expected_gen=sub_gen,
                                            )
                                            if p in h_closed_prs:
                                                opt_closed_here = True
                                                break
                                        else:
                                            return None, {}, None, h_closed, h_closed_prs, {}, {}, {}, {}
                                    if h_rot:
                                        retry_fresh_socket = True
                                        break
                                    commit_w, cursor, span_fwd, emp_fwd, ref_fwd = _step_adaptive_history_scan(
                                        cursor, w_start, span_fwd, emp_fwd, ref_fwd, has_ticks=bool(t_w)
                                    )
                                    if commit_w and t_w:
                                        staged_hist_e[p].extend(t_w)
                                        staged_hist_p[p].extend(px_w)
                                        seen_mins.update(t // 60 for t in t_w)
                                    c_rsn, c_prs, rotated = _drain_and_check()
                                    if c_rsn is not None:
                                        if _is_optional_only_closed(c_prs):
                                            _detach_optional_closed_pairs(
                                                cand,
                                                cand_subs,
                                                closed_opt_next,
                                                c_prs,
                                                c_rsn,
                                                send_forget_if_healthy=True,
                                                expected_gen=sub_gen,
                                            )
                                            if p in c_prs:
                                                opt_closed_here = True
                                                break
                                        else:
                                            return None, {}, None, c_rsn, c_prs, {}, {}, {}, {}
                                    if rotated:
                                        retry_fresh_socket = True
                                        break

                                if (
                                    cached_p is None
                                    and not opt_closed_here
                                    and not retry_fresh_socket
                                    and len(seen_mins) < DEFAULT_WARMUP_MIN_BARS
                                    and ex_min is not None
                                ):
                                    cursor_old = ex_min - 1
                                    span_old, emp_old, ref_old = WARMUP_CANONICAL_PAGE_S, 0, False
                                    while cursor_old >= max_scan_floor and len(seen_mins) < DEFAULT_WARMUP_MIN_BARS:
                                        w_start = max(max_scan_floor, cursor_old - span_old + 1)
                                        t_w, px_w, h_closed, h_closed_prs, h_rot = await _fetch_page(p, sym, w_start, cursor_old)
                                        if h_closed is not None:
                                            if _is_optional_only_closed(h_closed_prs):
                                                _detach_optional_closed_pairs(
                                                    cand,
                                                    cand_subs,
                                                    closed_opt_next,
                                                    h_closed_prs,
                                                    h_closed,
                                                    send_forget_if_healthy=True,
                                                    expected_gen=sub_gen,
                                                )
                                                if p in h_closed_prs:
                                                    opt_closed_here = True
                                                    break
                                            else:
                                                return None, {}, None, h_closed, h_closed_prs, {}, {}, {}, {}
                                        if h_rot:
                                            retry_fresh_socket = True
                                            break
                                        commit_old, cursor_old, span_old, emp_old, ref_old = _step_adaptive_history_scan(
                                            cursor_old, w_start, span_old, emp_old, ref_old, has_ticks=bool(t_w)
                                        )
                                        if commit_old and t_w:
                                            staged_hist_e[p].extend(t_w)
                                            staged_hist_p[p].extend(px_w)
                                            seen_mins.update(t // 60 for t in t_w)
                                        c_rsn, c_prs, rotated = _drain_and_check()
                                        if c_rsn is not None:
                                            if _is_optional_only_closed(c_prs):
                                                _detach_optional_closed_pairs(
                                                    cand,
                                                    cand_subs,
                                                    closed_opt_next,
                                                    c_prs,
                                                    c_rsn,
                                                    send_forget_if_healthy=True,
                                                    expected_gen=sub_gen,
                                                )
                                                if p in c_prs:
                                                    opt_closed_here = True
                                                    break
                                            else:
                                                return None, {}, None, c_rsn, c_prs, {}, {}, {}, {}
                                        if rotated:
                                            retry_fresh_socket = True
                                            break

                                if retry_fresh_socket:
                                    break
                                if not opt_closed_here:
                                    cached_hist_by_pair[p] = (
                                        list(staged_hist_e[p]),
                                        list(staged_hist_p[p]),
                                        int(pair_end),
                                    )

                            if retry_fresh_socket:
                                if attempt == 0:
                                    continue
                                raise ExecutorError("public tick transport disconnected repeatedly during warmup")

                            # Final pre-commit continuity & health check on unbroken generation `sub_gen`!
                            c_rsn, c_prs, rotated = _drain_and_check()
                            if c_rsn is not None:
                                if _is_optional_only_closed(c_prs):
                                    _detach_optional_closed_pairs(
                                        cand,
                                        cand_subs,
                                        closed_opt_next,
                                        c_prs,
                                        c_rsn,
                                        send_forget_if_healthy=True,
                                        expected_gen=sub_gen,
                                    )
                                else:
                                    return None, {}, None, c_rsn, c_prs, {}, {}, {}, {}
                            if rotated:
                                if attempt == 0:
                                    continue
                                raise ExecutorError("public tick transport rotated before warmup commit")

                            # Verify every active pair received at least one fresh live tick!
                            live_max_by_pair: dict[str, int] = {}
                            for p in list(cand_subs):
                                if not live_e.get(p):
                                    raise ExecutorError(f"warmup_missing_initial_live_tick:{p}")
                                p_live_max = max(live_e[p])
                                p_ex_max = int(tick_buf._epochs[p][-1]) if tick_buf._epochs[p] else None
                                p_hist_max = max(staged_hist_e[p]) if staged_hist_e.get(p) else None
                                if (
                                    (p_ex_max is not None and p_live_max < p_ex_max)
                                    or (p_hist_max is not None and p_live_max < (p_hist_max - int(MAX_FUTURE_TICK_SKEW_S)))
                                    or (p_live_max < (warm_start_wall - int(MAX_PAIR_LIVE_TICK_AGE_S)))
                                ):
                                    raise ExecutorError(
                                        f"warmup_stale_initial_live_tick:{p}:live={p_live_max}"
                                    )
                                live_max_by_pair[p] = p_live_max

                            # Transactional commit: only now mutate tick_buf — history FIRST, live SECOND!
                            staged_live_tail: dict[str, tuple[list[int], list[float]]] = {}
                            for p in list(cand_subs):
                                if staged_hist_e.get(p):
                                    tick_buf.merge_sorted_ticks(p, staged_hist_e[p], staged_hist_p[p])  # type: ignore[arg-type]
                                if live_e.get(p):
                                    tick_buf.merge_sorted_ticks(p, live_e[p], live_p[p])  # type: ignore[arg-type]
                                    new_p_max = int(tick_buf._epochs[p][-1]) if tick_buf._epochs[p] else live_max_by_pair[p]
                                    cut_tail = new_p_max - 65
                                    tail_pairs = [(ep_l, px_l) for ep_l, px_l in zip(live_e[p], live_p[p]) if ep_l >= cut_tail]
                                    if tail_pairs:
                                        te_l, tp_l = zip(*tail_pairs)
                                        staged_live_tail[p] = (list(te_l), list(tp_l))
                                    live_e[p].clear()
                                    live_p[p].clear()
                            tick_buf.persist_snapshot(minute_boundary_epoch=(int(time.time()) // 60) * 60)
                            transferred = True
                            return cand, cand_subs, sub_gen, None, [], closed_opt_next, cand_sub_monos, live_max_by_pair, staged_live_tail
                        finally:
                            if not transferred:
                                # Hand close to tracked teardown task so cancelling probe_task can NEVER cancel cand.close()!
                                _schedule_public_close(cand)

                    raise ExecutorError("public tick warmup failed to stabilize on a single transport generation")

                async def _open_shadow_public_tick_session(
                    slot_id: int,
                    target_pairs: list[str],
                    launch_opt_revs: dict[str, int],
                ) -> tuple[
                    str,
                    int,
                    SotaDerivAsyncClient | None,
                    dict[str, Subscription],
                    int | None,
                    BaseException | str | None,
                    list[str],
                    dict[str, float],
                    dict[str, int],
                    dict[str, float],
                ]:
                    """Open a lightweight hot redundant public tick reader (subscribe only, ZERO ticks_history)."""
                    assert tick_buf is not None
                    assert_non_us_deriv_host()
                    cand = SotaDerivAsyncClient(
                        PUBLIC_WS_URL,
                        allow_buy=False,
                        silence_timeout_s=45.0,
                        url_factory=_async_public_ws_url,
                        app_ping_interval_s=APP_PING_INTERVAL_S,
                    )
                    transferred = False
                    try:
                        await cand.connect()
                        sub_gen = cand.generation
                        cand_subs: dict[str, Subscription] = {}
                        cand_sub_monos: dict[str, float] = {}
                        closed_core_pairs: list[str] = []
                        closed_opt_next: dict[str, float] = {}
                        first_closed_exc: DerivAPIError | None = None
                        for p in target_pairs:
                            try:
                                sub_m_sh = time.monotonic()
                                cand_subs[p] = await cand.subscribe(
                                    {"ticks": SOTA_DERIV_SYMBOLS[p], "subscribe": 1},
                                    expected_generation=sub_gen,
                                )
                                cand_sub_monos[p] = sub_m_sh
                            except DerivAPIError as sub_exc:
                                if is_market_closed_error(sub_exc):
                                    if p in optional_pairs_set:
                                        now_c = time.time()
                                        closed_opt_next[p] = compute_market_closed_next_probe_epoch(
                                            now_c, parse_market_open_epoch(sub_exc)
                                        )
                                    else:
                                        closed_core_pairs.append(p)
                                        if first_closed_exc is None:
                                            first_closed_exc = sub_exc
                                else:
                                    return ("dial_failed", slot_id, None, {}, None, str(sub_exc)[:200], [], {}, launch_opt_revs, {})
                        if closed_core_pairs:
                            try:
                                _inspect_public_health(cand, cand_subs)
                            except ExecutorError as exc_h:
                                return ("dial_failed", slot_id, None, {}, None, str(exc_h)[:200], [], {}, launch_opt_revs, {})
                            return (
                                "market_closed",
                                slot_id,
                                None,
                                {},
                                None,
                                first_closed_exc,
                                closed_core_pairs + sorted(closed_opt_next),
                                {},
                                launch_opt_revs,
                                {},
                            )
                        c_rsn, c_prs = _inspect_public_health(cand, cand_subs)
                        if c_rsn is not None:
                            if _is_optional_only_closed(c_prs):
                                _detach_optional_closed_pairs(
                                    cand,
                                    cand_subs,
                                    closed_opt_next,
                                    c_prs,
                                    c_rsn,
                                    clear_pending=False,
                                    send_forget_if_healthy=True,
                                    expected_gen=sub_gen,
                                )
                            else:
                                return ("market_closed", slot_id, None, {}, None, c_rsn, c_prs, {}, launch_opt_revs, {})
                        if cand.generation != sub_gen or not cand.is_connected():
                            return ("dial_failed", slot_id, None, {}, None, "shadow_transport_rotated_during_dial", [], {}, launch_opt_revs, {})
                        transferred = True
                        return ("ready", slot_id, cand, cand_subs, sub_gen, None, [], closed_opt_next, launch_opt_revs, cand_sub_monos)
                    except Exception as exc:
                        return ("dial_failed", slot_id, None, {}, None, str(exc)[:200], [], {}, launch_opt_revs, {})
                    finally:
                        if not transferred:
                            _schedule_public_close(cand)

                def _expected_active_pairs() -> set[str]:
                    assert tick_buf is not None
                    return {p for p in tick_buf.pairs if p not in optional_closed_next_probe}

                def _is_slot_ready_for_scoring(slot: _PublicTickSlot) -> bool:
                    if not slot.client.is_connected() or slot.client.generation != slot.gen:
                        return False
                    exp_p = _expected_active_pairs()
                    if not (set(slot.subs) >= exp_p):
                        return False
                    return all(_is_slot_pair_fresh(slot, p_r, allow_grace_s=0.0) for p_r in exp_p)

                def _is_feed_ready_for_scoring() -> bool:
                    """Verify every active pair has at least one connected, unbroken, strictly fresh live reader."""
                    if not slots:
                        return False
                    conn_slots = [
                        s_r for s_r in slots.values() if s_r.client.is_connected() and s_r.client.generation == s_r.gen
                    ]
                    if not conn_slots:
                        return False
                    exp_p = _expected_active_pairs()
                    return all(
                        any(_is_slot_pair_fresh(s_r, p_r, allow_grace_s=0.0) for s_r in conn_slots) for p_r in exp_p
                    )

                def _is_slot_pair_fresh(
                    slot: _PublicTickSlot,
                    pair: str,
                    *,
                    allow_grace_s: float = 0.0,
                ) -> bool:
                    """Verify slot holds a live subscription AND verified cursor/epoch on `pair` relative to committed cur_max."""
                    assert tick_buf is not None
                    if pair not in slot.subs:
                        slot.pair_lag_since_mono.pop(pair, None)
                        return False
                    de_f = tick_buf._epochs[pair]
                    if not de_f:
                        slot.pair_lag_since_mono.pop(pair, None)
                        return True
                    cur_max_f = int(de_f[-1])
                    s_ep_f = slot.pair_last_epoch.get(pair)
                    if s_ep_f is not None and s_ep_f >= cur_max_f:
                        cursor_ok = True
                        if s_ep_f == cur_max_f and target_public_slots > 1:
                            own_f = recent_second_state.get((pair, cur_max_f))
                            if own_f is not None and own_f[0] != slot.reader_id:
                                cursor_ok = peer_second_pos.get((slot.reader_id, pair, cur_max_f), 0) >= len(own_f[1])
                        if cursor_ok:
                            slot.pair_lag_since_mono.pop(pair, None)
                            return True
                    now_m_f = time.monotonic()
                    lag_since = slot.pair_lag_since_mono.setdefault(pair, now_m_f)
                    if allow_grace_s > 0.0 and (now_m_f - lag_since) <= allow_grace_s:
                        return True
                    return False

                def _ensure_per_pair_continuity(*, check_stale: bool = True) -> None:
                    """Require paced gap-repair if no live reader covers (or, after draining, stays fresh on) an active pair."""
                    if not slots:
                        return
                    for p_opt in sorted(optional_pairs_set):
                        if p_opt in optional_closed_next_probe:
                            continue
                        has_sub = any(p_opt in s_c.subs for s_c in slots.values())
                        has_fresh = (
                            True
                            if not check_stale
                            else any(
                                _is_slot_pair_fresh(s_c, p_opt, allow_grace_s=PUBLIC_SLOT_PAIR_STALE_GRACE_S)
                                for s_c in slots.values()
                            )
                        )
                        if not has_sub or not has_fresh:
                            if has_sub:
                                _detach_optional_closed_all_slots([p_opt], "optional_pair_stale_gap_repair")
                            else:
                                optional_pair_rev[p_opt] = optional_pair_rev.get(p_opt, 0) + 1
                            optional_closed_next_probe[p_opt] = 0.0
                            executor._safe_log(
                                "optional_pair_gap_repair_required",
                                pair=p_opt,
                                live_slots=sorted(slots),
                            )
                    if not check_stale:
                        return
                    # Core continuity: if EVERY surviving reader lags past grace on any core pair, retire all slots for full history repair!
                    for p_core in sorted(MAJORS):
                        if p_core not in (tick_buf.pairs if tick_buf is not None else ()):
                            continue
                        if not any(
                            _is_slot_pair_fresh(s_c, p_core, allow_grace_s=PUBLIC_SLOT_PAIR_STALE_GRACE_S)
                            for s_c in slots.values()
                        ):
                            executor._safe_log(
                                "public_tick_core_gap_repair_required",
                                pair=p_core,
                                live_slots=sorted(slots),
                            )
                            _retire_all_slots()
                            return

                def _retire_slots(slot_ids: list[int]) -> None:
                    """Retire one or more live slots, clearing per-reader cursors and scheduling non-blocking close."""
                    for sid_r in [sid for sid in sorted(set(slot_ids)) if sid in slots]:
                        slot_old = slots.pop(sid_r, None)
                        if slot_old is None:
                            continue
                        for k_sc in [k for k in peer_second_pos if k[0] == slot_old.reader_id]:
                            peer_second_pos.pop(k_sc, None)
                        if optional_reprobe_slot_id == sid_r:
                            _retire_optional_reprobe_task_bg()
                        _schedule_public_close(slot_old.client)

                def _retire_slot(slot_id: int) -> None:
                    _retire_slots([slot_id])

                def _retire_all_slots() -> None:
                    _retire_shadow_task_bg()
                    _retire_optional_reprobe_task_bg()
                    _retire_slots(list(slots))

                def _detach_optional_closed_all_slots(
                    c_prs: list[str],
                    c_rsn: BaseException | str,
                ) -> None:
                    had_pending = any(cp in pending_optional_subs for cp in c_prs)
                    c_prs_set = set(c_prs)
                    for k_rs in [k for k in recent_second_state if k[0] in c_prs_set]:
                        recent_second_state.pop(k_rs, None)
                    for k_pp in [k for k in peer_second_pos if k[1] in c_prs_set]:
                        peer_second_pos.pop(k_pp, None)
                    for cp_r in c_prs:
                        optional_pair_rev[cp_r] = optional_pair_rev.get(cp_r, 0) + 1
                    for slot_d in slots.values():
                        for cp_e in c_prs:
                            slot_d.pair_last_epoch.pop(cp_e, None)
                            slot_d.pair_max_seen_epoch.pop(cp_e, None)
                            slot_d.pair_lag_since_mono.pop(cp_e, None)
                        _detach_optional_closed_pairs(
                            slot_d.client,
                            slot_d.subs,
                            optional_closed_next_probe,
                            c_prs,
                            c_rsn,
                            clear_pending=True,
                            send_forget_if_healthy=True,
                            expected_gen=slot_d.gen,
                        )
                    if had_pending:
                        _retire_optional_reprobe_task_bg()

                def _preserve_verified_tails_and_standby(
                    reason_err: BaseException | str,
                    *,
                    source: str,
                    closed_pairs: list[str] | None = None,
                    pair: str | None = None,
                    verified_tail_sids: set[int] | None = None,
                ) -> None:
                    assert tick_buf is not None
                    _retire_optional_reprobe_task_bg()
                    # Phase 1: Validate ALL connected verified candidate queues BEFORE retiring owners, promoting tails, or persisting!
                    valid_parsed: dict[int, dict[str, tuple[list[int], list[float], list[float], list[bool]]]] = {}
                    invalid_errs: list[ExecutorError] = []
                    for sid_c in sorted(slots):
                        slot_c = slots[sid_c]
                        if (
                            (verified_tail_sids is not None and sid_c not in verified_tail_sids)
                            or slot_c.client.generation != slot_c.gen
                            or not slot_c.client.is_connected()
                        ):
                            continue
                        try:
                            p_cand = _collect_valid_sub_ticks(slot_c.subs)
                            _validate_slot_batch_for_ingest(
                                slot_c,
                                p_cand,
                                slot_c.subscribed_mono,
                                allow_single_slot_tail_correction=(target_public_slots == 1),
                            )
                            valid_parsed[sid_c] = p_cand
                        except ExecutorError as exc_sv:
                            invalid_errs.append(exc_sv)
                    if invalid_errs and not valid_parsed:
                        _retire_all_slots()
                        raise invalid_errs[0]
                    # Phase 2: Retire ALL unverified, disconnected, rotated, AND validation-failed slots BEFORE ingesting!
                    _retire_slots([sid_x for sid_x in sorted(slots) if sid_x not in valid_parsed])
                    verified_any = False
                    # Phase 3: Commit validated queues from surviving connected verified slots!
                    for sid_t in sorted(valid_parsed):
                        slot_t = slots.get(sid_t)
                        if slot_t is None:
                            continue
                        if len(valid_parsed) > 1:
                            try:
                                _validate_slot_batch_for_ingest(
                                    slot_t,
                                    valid_parsed[sid_t],
                                    slot_t.subscribed_mono,
                                    allow_single_slot_tail_correction=(target_public_slots == 1),
                                )
                            except ExecutorError:
                                _retire_slot(sid_t)
                                continue
                        verified_any = True
                        for p_t, (es_t, ps_t, rms_t, acks_t) in valid_parsed[sid_t].items():
                            _ingest_slot_ticks_ordered(
                                slot_t,
                                p_t,
                                es_t,
                                ps_t,
                                rms_t,
                                ack_flags=acks_t,
                                allow_single_slot_tail_correction=(target_public_slots == 1),
                            )
                    optional_closed_next_probe.clear()
                    _enter_market_closed_standby(
                        reason_err,
                        source=source,
                        closed_pairs=closed_pairs,
                        pair=pair,
                        persist_verified=verified_any,
                    )

                def _enter_market_closed_standby(
                    reason_err: BaseException | str,
                    *,
                    source: str,
                    closed_pairs: list[str] | None = None,
                    pair: str | None = None,
                    persist_verified: bool = False,
                ) -> None:
                    nonlocal market_closed_standby, market_closed_next_probe_wall, shadow_next_dial_mono, shadow_backoff_s, shadow_fail_streak, probe_next_dial_mono, probe_backoff_s
                    _retire_all_slots()
                    if tick_buf is not None and persist_verified:
                        tick_buf.persist_snapshot(minute_boundary_epoch=(int(time.time()) // 60) * 60)
                    shadow_next_dial_mono = 0.0
                    shadow_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                    shadow_fail_streak = 0
                    probe_next_dial_mono = 0.0
                    probe_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                    now_f = time.time()
                    parsed_open = parse_market_open_epoch(reason_err)
                    next_probe = compute_market_closed_next_probe_epoch(now_f, parsed_open)
                    market_closed_standby = True
                    market_closed_next_probe_wall = next_probe
                    executor._safe_log(
                        "market_closed_standby",
                        source=source,
                        pair=pair,
                        closed_pairs=sorted(set(closed_pairs)) if closed_pairs else ([pair] if pair else []),
                        reason=str(reason_err)[:240],
                        parsed_open_utc=(
                            datetime.fromtimestamp(parsed_open, tz=timezone.utc).isoformat()
                            if parsed_open is not None
                            else None
                        ),
                        next_probe_utc=datetime.fromtimestamp(next_probe, tz=timezone.utc).isoformat(),
                        probe_delay_s=round(max(0.0, next_probe - now_f), 1),
                    )

                def _classify_live_slots() -> dict[int, tuple[Any, ...]]:
                    """Inspect EVERY live slot (including completed optional reprobe results) before mutating state."""
                    results: dict[int, tuple[Any, ...]] = {}
                    for sid_i in sorted(slots):
                        slot_i = slots[sid_i]
                        owns_pend = (
                            optional_reprobe_slot_id == sid_i
                            and pending_optional_owner == (slot_i.client, slot_i.gen)
                        )
                        all_i_subs = {**slot_i.subs, **pending_optional_subs} if owns_pend else dict(slot_i.subs)
                        try:
                            c_rsn_i, c_prs_i = _inspect_public_health(slot_i.client, all_i_subs)
                        except ExecutorError as exc_i:
                            results[sid_i] = ("fatal_err", exc_i)
                            continue
                        opt_transport_lost = False
                        if (
                            optional_reprobe_task is not None
                            and optional_reprobe_task.done()
                            and optional_reprobe_slot_id == sid_i
                        ):
                            if not optional_reprobe_task.cancelled():
                                opt_exc_p = optional_reprobe_task.exception()
                                if opt_exc_p is not None:
                                    results[sid_i] = (
                                        "fatal_err",
                                        ExecutorError(f"optional reprobe task failed: {opt_exc_p!r}"),
                                    )
                                    continue
                                res_peek = optional_reprobe_task.result()
                                opt_st_p, opt_pr_p, opt_cli_p, opt_gen_p = res_peek[0], res_peek[1], res_peek[2], res_peek[3]
                                opt_sub_p, opt_err_p = res_peek[5], res_peek[11]
                                if opt_cli_p is slot_i.client and opt_gen_p == slot_i.gen:
                                    if opt_st_p == "slot_error":
                                        results[sid_i] = (
                                            "fatal_err",
                                            ExecutorError(f"optional pair {opt_pr_p} reprobe failed: {opt_err_p}"),
                                        )
                                        continue
                                    if opt_st_p == "reopened" and opt_sub_p is not None and (
                                        opt_sub_p.overflow > 0
                                        or getattr(opt_sub_p, "non_closed_error", None) is not None
                                        or (
                                            opt_sub_p.error is not None
                                            and not is_market_closed_error(getattr(opt_sub_p, "error_code", None))
                                        )
                                    ):
                                        results[sid_i] = (
                                            "fatal_err",
                                            ExecutorError(f"optional pair {opt_pr_p} reopened with unhealthy sub"),
                                        )
                                        continue
                                    if opt_st_p == "transport_lost":
                                        opt_transport_lost = True
                        rot_i = slot_i.client.generation != slot_i.gen
                        lost_i = rot_i or not slot_i.client.is_connected() or opt_transport_lost
                        if c_rsn_i is not None and _is_optional_only_closed(c_prs_i):
                            if lost_i:
                                results[sid_i] = ("optional_closed_transport_lost", c_rsn_i, c_prs_i)
                            else:
                                results[sid_i] = ("optional_closed", c_rsn_i, c_prs_i)
                        elif c_rsn_i is not None:
                            results[sid_i] = ("core_closed", c_rsn_i, c_prs_i, rot_i, lost_i)
                        elif lost_i:
                            results[sid_i] = (
                                "transport_lost",
                                "optional_reprobe_transport_lost" if opt_transport_lost else "transport_rotated_or_disconnected",
                            )
                        else:
                            results[sid_i] = ("healthy",)
                    return results

                def _apply_slot_classifications(
                    cls_map: dict[int, tuple[Any, ...]],
                    *,
                    source_prefix: str,
                ) -> tuple[bool, bool]:
                    """Apply order-independent policy to classified slots. Returns (entered_standby, had_any_core_closed)."""
                    # 1. Core closure on ANY live slot -> preserve ONLY verified connected non-fatal tails & enter standby!
                    core_hits = [(sid, c) for sid, c in cls_map.items() if c[0] == "core_closed"]
                    if core_hits:
                        _, (_, c_rsn_0, c_prs_0, rot_0, _lost_0) = core_hits[0]
                        all_cprs: list[str] = []
                        for _, c_info in core_hits:
                            all_cprs.extend(c_info[2])
                        fatal_hits_core = [(sid, c[1]) for sid, c in cls_map.items() if c[0] == "fatal_err"]
                        verified_sids = {
                            sid
                            for sid, c_info in cls_map.items()
                            if c_info[0] in ("healthy", "optional_closed")
                            or (c_info[0] == "core_closed" and not c_info[4])
                        }
                        # Never let a disconnected/rotated reader's closure mask a peer's fatal non-closure error when zero verified connected peers remain!
                        if fatal_hits_core and not verified_sids:
                            _retire_all_slots()
                            raise fatal_hits_core[0][1]
                        _preserve_verified_tails_and_standby(
                            c_rsn_0,
                            source=(f"{source_prefix}_closed_rotated" if rot_0 else f"{source_prefix}_closed"),
                            closed_pairs=sorted(set(all_cprs)),
                            pair=sorted(set(all_cprs))[0] if all_cprs else None,
                            verified_tail_sids=verified_sids,
                        )
                        return True, True

                    # 2. Identify verified healthy survivors (healthy or optional-only closed on unbroken transport) BEFORE mutating slots!
                    healthy_sids = [sid for sid, c in cls_map.items() if c[0] in ("healthy", "optional_closed")]
                    fatal_hits = [(sid, c[1]) for sid, c in cls_map.items() if c[0] == "fatal_err"]
                    trans_hits = [
                        (sid, c[1] if c[0] == "transport_lost" else "transport_rotated_or_disconnected")
                        for sid, c in cls_map.items()
                        if c[0] in ("transport_lost", "optional_closed_transport_lost")
                    ]

                    # Order-independent fail-closed: NEVER suppress a fatal non-closure error if ZERO healthy peers survived!
                    if fatal_hits and not healthy_sids:
                        _retire_all_slots()
                        raise fatal_hits[0][1]

                    # 3. Retire ALL faulted / transport-lost slots as one order-independent batch!
                    drop_records: list[tuple[int, str]] = [
                        (
                            sid_f,
                            (f"{source_prefix}:{str(exc_f)[:140]}" if source_prefix != "public_tick" else str(exc_f)[:180]),
                        )
                        for sid_f, exc_f in fatal_hits
                    ] + [
                        (
                            sid_t,
                            (f"{source_prefix}_{rsn_t}" if source_prefix != "public_tick" else rsn_t),
                        )
                        for sid_t, rsn_t in trans_hits
                    ]
                    if drop_records:
                        _retire_slots([sid_d for sid_d, _ in drop_records])
                        for sid_d, rsn_d in drop_records:
                            executor._safe_log(
                                "public_tick_slot_dropped",
                                slot_id=sid_d,
                                reason=rsn_d,
                                remaining_slots=len(slots),
                            )

                    # 4. Detach optional-only closures coherently across remaining live slots, then verify per-pair continuity!
                    opt_hits = [
                        (sid, c[1], c[2])
                        for sid, c in cls_map.items()
                        if c[0] in ("optional_closed", "optional_closed_transport_lost")
                    ]
                    if opt_hits and slots:
                        seen_opt_prs: list[str] = []
                        first_opt_rsn = opt_hits[0][1]
                        for _, _, prs_o in opt_hits:
                            for p_o in prs_o:
                                if p_o not in seen_opt_prs:
                                    seen_opt_prs.append(p_o)
                        _detach_optional_closed_all_slots(seen_opt_prs, first_opt_rsn)
                        active_u = sorted({p for s_a in slots.values() for p in s_a.subs})
                        executor._safe_log(
                            "optional_pair_market_closed",
                            source=(f"{source_prefix}_closed" if source_prefix == "public_tick" else source_prefix),
                            closed_optional_pairs=sorted(seen_opt_prs),
                            active_pairs=active_u,
                        )
                    if fatal_hits or trans_hits:
                        _ensure_per_pair_continuity(check_stale=False)
                    return False, False

                def _consume_completed_optional_reprobe_task() -> None:
                    """Synchronously consume a finished optional_reprobe_task through peer-survival policy."""
                    nonlocal optional_reprobe_task, optional_reprobe_slot_id, pending_optional_owner
                    assert tick_buf is not None
                    if optional_reprobe_task is None or not optional_reprobe_task.done():
                        return
                    done_opt = optional_reprobe_task
                    opt_sid_done = optional_reprobe_slot_id
                    optional_reprobe_task = None
                    optional_reprobe_slot_id = None
                    if done_opt.cancelled():
                        return
                    opt_exc_d = done_opt.exception()
                    if opt_exc_d is not None:
                        if len(slots) > 1 and opt_sid_done is not None and opt_sid_done in slots:
                            _retire_slot(opt_sid_done)
                            _ensure_per_pair_continuity(check_stale=False)
                            executor._safe_log(
                                "public_tick_slot_dropped",
                                slot_id=opt_sid_done,
                                reason=f"optional_reprobe_exc:{str(opt_exc_d)[:140]}",
                                remaining_slots=len(slots),
                            )
                            return
                        raise ExecutorError(f"optional pair reprobe task failed: {opt_exc_d!r}") from opt_exc_d
                    (
                        opt_st,
                        opt_pair,
                        opt_cli,
                        opt_gen,
                        opt_launch_rev,
                        opt_sub,
                        opt_he,
                        opt_hp,
                        opt_le,
                        opt_lp,
                        opt_nxt,
                        opt_err_msg,
                        opt_sub_mono,
                    ) = done_opt.result()
                    if pending_optional_owner == (opt_cli, opt_gen):
                        pending_optional_subs.pop(opt_pair, None)
                        if not pending_optional_subs:
                            pending_optional_owner = None
                    slot_opt = slots.get(opt_sid_done) if opt_sid_done is not None else None
                    same_live = (
                        slot_opt is not None
                        and slot_opt.client is opt_cli
                        and slot_opt.gen == opt_gen
                        and opt_cli.is_connected()
                        and opt_cli.generation == slot_opt.gen
                    )
                    rev_current = optional_pair_rev.get(opt_pair, 0) == opt_launch_rev
                    if not same_live or not rev_current:
                        if opt_sub is not None:
                            fg_stale = str(opt_sub.sub_id) if opt_sub.sub_id else None
                            opt_cli.clear_optional_market_closed_subscription(opt_sub)
                            if fg_stale is not None and same_live:
                                _schedule_forget_sub(opt_cli, opt_gen, fg_stale)
                        return
                    if opt_st == "transport_lost":
                        assert opt_sid_done is not None
                        _retire_slot(opt_sid_done)
                        _ensure_per_pair_continuity(check_stale=False)
                        executor._safe_log(
                            "public_tick_slot_dropped",
                            slot_id=opt_sid_done,
                            reason="optional_reprobe_transport_lost",
                            remaining_slots=len(slots),
                        )
                        return
                    if opt_st == "retry_later":
                        if opt_sub is not None:
                            fg_rl = str(opt_sub.sub_id) if opt_sub.sub_id else None
                            opt_cli.clear_optional_market_closed_subscription(opt_sub)
                            if fg_rl is not None:
                                _schedule_forget_sub(opt_cli, opt_gen, fg_rl)
                        optional_closed_next_probe[opt_pair] = (
                            float(opt_nxt)
                            if opt_nxt is not None
                            else (time.time() + float(MARKET_CLOSED_REOPEN_RETRY_S))
                        )
                        executor._safe_log(
                            "optional_pair_reprobe_deferred",
                            pair=opt_pair,
                            reason=str(opt_err_msg or "retryable_error")[:180],
                        )
                        return
                    def _fail_optional_reprobe_slot(reason_log: str, fatal_exc: ExecutorError) -> None:
                        if opt_sub is not None:
                            fg_id_f = str(opt_sub.sub_id) if opt_sub.sub_id else None
                            opt_cli.clear_optional_market_closed_subscription(opt_sub)
                            if fg_id_f is not None:
                                _schedule_forget_sub(opt_cli, opt_gen, fg_id_f)
                        if len(slots) > 1 and opt_sid_done is not None:
                            _retire_slot(opt_sid_done)
                            _ensure_per_pair_continuity(check_stale=False)
                            executor._safe_log(
                                "public_tick_slot_dropped",
                                slot_id=opt_sid_done,
                                reason=reason_log,
                                remaining_slots=len(slots),
                            )
                        else:
                            _retire_all_slots()
                            raise fatal_exc

                    if opt_st == "slot_error":
                        _fail_optional_reprobe_slot(
                            f"optional_reprobe_error:{str(opt_err_msg or 'slot_error')[:140]}",
                            ExecutorError(f"optional pair {opt_pair} reprobe failed on sole live slot: {opt_err_msg}"),
                        )
                        return
                    if opt_st == "still_closed":
                        if opt_sub is not None:
                            fg_sc = str(opt_sub.sub_id) if opt_sub.sub_id else None
                            opt_cli.clear_optional_market_closed_subscription(opt_sub)
                            if fg_sc is not None:
                                _schedule_forget_sub(opt_cli, opt_gen, fg_sc)
                        optional_closed_next_probe[opt_pair] = (
                            float(opt_nxt)
                            if opt_nxt is not None
                            else compute_market_closed_next_probe_epoch(time.time(), None)
                        )
                        return
                    if opt_st == "reopened" and opt_sub is not None:
                        assert slot_opt is not None
                        if opt_sub.error is not None or opt_sub.overflow > 0 or getattr(opt_sub, "non_closed_error", None) is not None:
                            if (
                                opt_sub.error is not None
                                and is_market_closed_error(getattr(opt_sub, "error_code", None))
                                and opt_sub.overflow == 0
                                and getattr(opt_sub, "non_closed_error", None) is None
                            ):
                                _detach_optional_closed_pairs(
                                    opt_cli,
                                    {opt_pair: opt_sub},
                                    optional_closed_next_probe,
                                    [opt_pair],
                                    opt_sub.error,
                                    send_forget_if_healthy=True,
                                    expected_gen=opt_gen,
                                )
                            else:
                                _fail_optional_reprobe_slot(
                                    f"optional_reopened_unhealthy:{opt_pair}",
                                    ExecutorError(f"optional pair {opt_pair} reopened with unhealthy sub"),
                                )
                            return
                        try:
                            _drain_valid_sub_ticks({opt_pair: opt_sub}, target_lists=({opt_pair: opt_le}, {opt_pair: opt_lp}))
                        except ExecutorError as exc_opt_dr:
                            _fail_optional_reprobe_slot(
                                f"optional_reopen_drain:{str(exc_opt_dr)[:140]}",
                                exc_opt_dr,
                            )
                            return
                        prev_opt_ep = int(tick_buf._epochs[opt_pair][-1]) if tick_buf._epochs[opt_pair] else None
                        max_opt_le = max(opt_le) if opt_le else None
                        if max_opt_le is None or (prev_opt_ep is not None and max_opt_le < prev_opt_ep):
                            _fail_optional_reprobe_slot(
                                f"optional_reopen_stale_tick:{opt_pair}:{max_opt_le}<{prev_opt_ep}",
                                ExecutorError(
                                    f"optional pair {opt_pair} reopened with stale tick: {max_opt_le}<{prev_opt_ep}"
                                ),
                            )
                            return
                        if opt_he:
                            tick_buf.merge_sorted_ticks(opt_pair, opt_he, opt_hp)  # type: ignore[arg-type]
                        if opt_le:
                            tick_buf.merge_sorted_ticks(opt_pair, opt_le, opt_lp)  # type: ignore[arg-type]
                        new_opt_ep = int(tick_buf._epochs[opt_pair][-1]) if tick_buf._epochs[opt_pair] else None
                        _record_pair_max_advance(opt_pair, prev_opt_ep, new_opt_ep)
                        _seed_recent_second_state_from_staged(
                            opt_pair, slot_opt.reader_id, opt_le, opt_lp, time.monotonic()
                        )
                        slot_opt.subs[opt_pair] = opt_sub
                        slot_opt.subscribed_mono[opt_pair] = opt_sub_mono
                        slot_opt.pair_last_epoch[opt_pair] = max_opt_le
                        slot_opt.pair_max_seen_epoch[opt_pair] = max_opt_le
                        slot_opt.pair_lag_since_mono.pop(opt_pair, None)
                        optional_closed_next_probe.pop(opt_pair, None)
                        optional_pair_rev[opt_pair] = optional_pair_rev.get(opt_pair, 0) + 1
                        executor._safe_log(
                            "optional_pair_reopened",
                            pair=opt_pair,
                            distinct_minutes=tick_buf.distinct_minute_count(opt_pair),
                            active_pairs=sorted(slot_opt.subs),
                        )

                def _consume_completed_shadow_task(*, verified_tail_sids: set[int] | None = None) -> bool:
                    """Synchronously consume a finished shadow_task (validates candidate BEFORE mutating live slots)."""
                    nonlocal shadow_task, shadow_next_dial_mono, shadow_backoff_s, shadow_fail_streak
                    assert tick_buf is not None
                    if shadow_task is None or not shadow_task.done():
                        return False
                    done_sh = shadow_task
                    shadow_task = None
                    if done_sh.cancelled():
                        return False
                    sh_exc_raw = done_sh.exception()
                    if sh_exc_raw is not None:
                        if slots:
                            executor._safe_log(
                                "public_tick_shadow_dial_failed",
                                slot_id=-1,
                                error=str(sh_exc_raw)[:180],
                                backoff_s=round(shadow_backoff_s, 1),
                            )
                            shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                            shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                            shadow_fail_streak += 1
                        return False
                    sh_st, sh_sid, sh_cli, sh_subs, sh_gen, sh_err, sh_cprs, sh_opt, sh_launch_revs, sh_sub_monos = done_sh.result()
                    sh_adopted = False
                    try:
                        if sh_st == "market_closed":
                            _preserve_verified_tails_and_standby(
                                sh_err or "MarketIsClosed",
                                source="shadow_subscribe_closed",
                                closed_pairs=sh_cprs,
                                pair=sorted(sh_cprs)[0] if sh_cprs else None,
                                verified_tail_sids=verified_tail_sids,
                            )
                            return True
                        if sh_st == "dial_failed" or sh_cli is None or sh_gen is None:
                            if slots:
                                executor._safe_log(
                                    "public_tick_shadow_dial_failed",
                                    slot_id=sh_sid,
                                    error=str(sh_err or "dial_failed")[:180],
                                    backoff_s=round(shadow_backoff_s, 1),
                                )
                                shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                                shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                shadow_fail_streak += 1
                            return False
                        # Always check shadow health BEFORE discarding (even if slots==0, never miss a core MarketIsClosed!).
                        try:
                            sh_crsn, sh_cprs_ad = _inspect_public_health(sh_cli, sh_subs)
                        except ExecutorError as exc_sh_h:
                            if slots:
                                executor._safe_log(
                                    "public_tick_shadow_dial_failed",
                                    slot_id=sh_sid,
                                    error=str(exc_sh_h)[:180],
                                    backoff_s=round(shadow_backoff_s, 1),
                                )
                                shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                                shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                shadow_fail_streak += 1
                            return False
                        if sh_crsn is not None and not _is_optional_only_closed(sh_cprs_ad):
                            _preserve_verified_tails_and_standby(
                                sh_crsn,
                                source="shadow_adopt_closed",
                                closed_pairs=sh_cprs_ad,
                                pair=sorted(sh_cprs_ad)[0] if sh_cprs_ad else None,
                                verified_tail_sids=verified_tail_sids,
                            )
                            return True
                        # Never adopt an unrepaired shadow as sole reader if all live peers died mid-dial!
                        if not slots or sh_sid in slots or market_closed_standby or latched_recovery_only:
                            return False
                        _ensure_per_pair_continuity()
                        if not slots:
                            return False
                        if sh_cli.generation != sh_gen or not sh_cli.is_connected():
                            executor._safe_log(
                                "public_tick_shadow_dial_failed",
                                slot_id=sh_sid,
                                error="shadow_transport_rotated_before_adopt",
                                backoff_s=round(shadow_backoff_s, 1),
                            )
                            shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                            shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                            shadow_fail_streak += 1
                            return False
                        try:
                            # 1. Validate candidate COMPLETELY before mutating any live slot or optional_closed_next_probe!
                            if sh_crsn is not None:
                                _detach_optional_closed_pairs(
                                    sh_cli,
                                    sh_subs,
                                    sh_opt,
                                    sh_cprs_ad,
                                    sh_crsn,
                                    clear_pending=False,
                                    send_forget_if_healthy=True,
                                    expected_gen=sh_gen,
                                )
                            fresh_sh_opt = {
                                p_o: nxt_o
                                for p_o, nxt_o in sh_opt.items()
                                if optional_pair_rev.get(p_o, 0) == sh_launch_revs.get(p_o, 0)
                            }
                            effective_closed_opt = set(optional_closed_next_probe) | set(fresh_sh_opt)
                            expected_after = {p for p in tick_buf.pairs if p not in effective_closed_opt}
                            # Reject shadow if ANY expected active optional pair changed revision (closed/reopened/repaired) mid-dial!
                            stale_opt_pairs = [
                                p_opt
                                for p_opt in sorted(expected_after & optional_pairs_set)
                                if optional_pair_rev.get(p_opt, 0) != sh_launch_revs.get(p_opt, -1)
                            ]
                            if stale_opt_pairs:
                                shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                                shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                shadow_fail_streak += 1
                                return False
                            if not (set(sh_subs) >= expected_after):
                                shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                                shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                shadow_fail_streak += 1
                                return False
                            sh_parsed = _collect_valid_sub_ticks(sh_subs, pairs=expected_after)
                            _validate_slot_batch_for_ingest(
                                None,
                                sh_parsed,
                                sh_sub_monos,
                                ignore_initial_unmatched_ack=True,
                            )
                            missing_init_ticks = sorted(expected_after - set(sh_parsed))
                            if missing_init_ticks:
                                raise ExecutorError(f"shadow_missing_initial_ticks:{missing_init_ticks}")
                            sh_max_by_pair: dict[str, int] = {}
                            for p_sh in sorted(expected_after):
                                sh_max = max(sh_parsed[p_sh][0])
                                sh_max_by_pair[p_sh] = sh_max
                                de_cur_sh = tick_buf._epochs[p_sh]
                                cur_max_sh = int(de_cur_sh[-1]) if de_cur_sh else None
                                if cur_max_sh is not None and sh_max < cur_max_sh:
                                    sub_m_p = float(sh_sub_monos.get(p_sh, 0.0))
                                    adv_m_p = float(pair_max_adv_mono.get(p_sh, 0.0))
                                    prev_m_p = pair_prev_max_before_adv.get(p_sh)
                                    in_sub_rtt_race = (
                                        sub_m_p <= adv_m_p
                                        and prev_m_p is not None
                                        and sh_max >= prev_m_p
                                        and sh_max >= (cur_max_sh - int(MAX_FUTURE_TICK_SKEW_S))
                                    )
                                    if not in_sub_rtt_race:
                                        raise ExecutorError(f"shadow_stale_initial_tick:{p_sh}:{sh_max}<{cur_max_sh}")
                            if sh_cli.generation != sh_gen or not sh_cli.is_connected():
                                executor._safe_log(
                                    "public_tick_shadow_dial_failed",
                                    slot_id=sh_sid,
                                    error="shadow_transport_rotated_before_adopt",
                                    backoff_s=round(shadow_backoff_s, 1),
                                )
                                shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                                shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                shadow_fail_streak += 1
                                return False

                            # 2. Atomic commit: shadow passed all health, coverage, and tick validation checks!
                            if fresh_sh_opt:
                                _detach_optional_closed_all_slots(sorted(fresh_sh_opt), "MarketIsClosed")
                                optional_closed_next_probe.update(fresh_sh_opt)
                                executor._safe_log(
                                    "optional_pair_market_closed",
                                    source="shadow_subscribe_closed",
                                    closed_optional_pairs=sorted(fresh_sh_opt),
                                    active_pairs=sorted(expected_after),
                                )
                            for opt_closed_p in list(optional_closed_next_probe):
                                sub_drop = sh_subs.pop(opt_closed_p, None)
                                if sub_drop is not None:
                                    sub_drop_id = str(sub_drop.sub_id) if sub_drop.sub_id else None
                                    sh_cli.clear_optional_market_closed_subscription(sub_drop)
                                    if sub_drop_id is not None:
                                        _schedule_forget_sub(sh_cli, sh_gen, sub_drop_id)
                            now_m_sh = time.monotonic()
                            open_m_sh = min(now_m_sh, float(sh_cli.opened_mono))
                            peer_slot = next(iter(slots.values()))
                            new_slot = _PublicTickSlot(
                                slot_id=sh_sid,
                                reader_id=_alloc_reader_id(),
                                client=sh_cli,
                                subs=sh_subs,
                                gen=sh_gen,
                                opened_mono=open_m_sh,
                                rollover_at_mono=_compute_slot_rollover_mono(open_m_sh, peer_slot),
                                subscribed_mono=dict(sh_sub_monos),
                                pair_last_epoch={},
                            )
                            slots[sh_sid] = new_slot
                            sh_adopted = True
                            for p_sh, (es_sh, ps_sh, rms_sh, acks_sh) in sh_parsed.items():
                                _ingest_slot_ticks_ordered(
                                    new_slot,
                                    p_sh,
                                    es_sh,
                                    ps_sh,
                                    rms_sh,
                                    ack_flags=acks_sh,
                                    ignore_initial_unmatched_ack=True,
                                )
                            shadow_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                            shadow_next_dial_mono = 0.0
                            shadow_fail_streak = 0
                            executor._safe_log(
                                "public_tick_slot_ready",
                                slot_id=sh_sid,
                                live_slots=sorted(slots),
                                active_pairs=sorted(sh_subs),
                                rollover_in_s=round(max(0.0, new_slot.rollover_at_mono - now_m_sh), 1),
                            )
                        except ExecutorError as exc_sh_ad:
                            executor._safe_log(
                                "public_tick_shadow_dial_failed",
                                slot_id=sh_sid,
                                error=str(exc_sh_ad)[:180],
                                backoff_s=round(shadow_backoff_s, 1),
                            )
                            shadow_next_dial_mono = time.monotonic() + shadow_backoff_s
                            shadow_backoff_s = min(shadow_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                            shadow_fail_streak += 1
                        return False
                    finally:
                        if sh_cli is not None and not sh_adopted:
                            _schedule_public_close(sh_cli)

                try:
                    if not latched_recovery_only and not external_ticks:
                        probe_task = asyncio.create_task(_open_public_tick_session())

                    last_scored_minute = int(time.time() // 60) * 60
                    last_reconciled_minute = 0
                    deferred_catchup_minute = 0
                    last_reconcile = time.monotonic()
                    deadline = (time.monotonic() + args.duration_seconds) if args.duration_seconds else None
                    rolling_last_state: dict[str, tuple[str | None, str | None]] = {}

                    def _skip_minute(m_close: int, reason: str, **extra: Any) -> None:
                        nonlocal last_scored_minute
                        last_scored_minute = int(m_close)
                        if market_closed_standby or latched_recovery_only:
                            return
                        executor._safe_log(
                            "minute_scoring_skipped",
                            minute_close=int(m_close),
                            decision_utc=datetime.fromtimestamp(int(m_close), tz=timezone.utc).isoformat(),
                            reason=reason,
                            **extra,
                        )

                    while deadline is None or time.monotonic() < deadline:
                        if auth_client._background_failed.is_set():
                            raise ExecutorError(f"auth WS background failure: {auth_client._background_error}")
                        # Re-check latch/KILL dynamically: disable buys/scoring immediately, retire public WS off-loop!
                        if is_safety_latch_set(conn) is not None or executor.kill_path.exists():
                            auth_client.allow_buy = False
                            latched_recovery_only = True
                            market_closed_standby = False
                            _retire_probe_task_bg()
                            _retire_all_slots()

                        if not latched_recovery_only and not external_ticks and tick_buf is not None:
                            if probe_task is not None and probe_task.done():
                                done_t = probe_task
                                probe_task = None

                                def _maybe_retry_transient_probe(probe_exc: BaseException) -> bool:
                                    nonlocal probe_backoff_s, probe_next_dial_mono, market_closed_next_probe_wall
                                    probe_txt = str(probe_exc)
                                    is_transient_probe = _is_transient_transport_error(probe_exc) or (
                                        isinstance(probe_exc, ExecutorError)
                                        and (
                                            probe_txt.startswith(("public tick transport", "public tick warmup failed to stabilize"))
                                            or (
                                                probe_txt.startswith(("public tick stream non-closure error: ", "public tick subscription error on "))
                                                and "resubscribe incomplete:" in probe_txt
                                            )
                                        )
                                    )
                                    if not (executor._demo_transient_auto_recover() and is_transient_probe):
                                        return False
                                    executor._safe_log(
                                        "public_tick_probe_retry_demo",
                                        error=probe_txt[:180],
                                        backoff_s=round(probe_backoff_s, 1),
                                        in_standby=market_closed_standby,
                                    )
                                    if market_closed_standby:
                                        market_closed_next_probe_wall = time.time() + probe_backoff_s
                                    else:
                                        probe_next_dial_mono = time.monotonic() + probe_backoff_s
                                    probe_backoff_s = min(probe_backoff_s * 2.0, float(PUBLIC_SHADOW_REDIAL_CAP_S))
                                    return True

                                try:
                                    new_pub, new_subs, verified_gen, closed_err, closed_prs, closed_opt_map, new_sub_monos, new_live_max, new_staged_tail = await done_t
                                except Exception as probe_exc:
                                    if _maybe_retry_transient_probe(probe_exc):
                                        continue
                                    raise
                                if closed_err is not None:
                                    probe_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                                    probe_next_dial_mono = 0.0
                                    optional_closed_next_probe.clear()
                                    _enter_market_closed_standby(
                                        closed_err,
                                        source="standby_probe" if market_closed_standby else "startup_subscribe",
                                        closed_pairs=closed_prs,
                                    )
                                else:
                                    assert new_pub is not None and verified_gen is not None
                                    # Reject candidate if transport rotated or failed BEFORE adoption!
                                    try:
                                        c_rsn_adopt, c_prs_adopt = _inspect_public_health(new_pub, new_subs)
                                    except BaseException as adopt_exc:
                                        _schedule_public_close(new_pub)
                                        if isinstance(adopt_exc, Exception) and _maybe_retry_transient_probe(adopt_exc):
                                            continue
                                        raise
                                    probe_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                                    probe_next_dial_mono = 0.0
                                    if c_rsn_adopt is not None and not _is_optional_only_closed(c_prs_adopt):
                                        _schedule_public_close(new_pub)
                                        _enter_market_closed_standby(
                                            c_rsn_adopt, source="adopt_closed", closed_pairs=c_prs_adopt
                                        )
                                    elif new_pub.generation != verified_gen or not new_pub.is_connected():
                                        _schedule_public_close(new_pub)
                                        probe_task = asyncio.create_task(_open_public_tick_session())
                                    else:
                                        if c_rsn_adopt is not None:
                                            _detach_optional_closed_pairs(
                                                new_pub,
                                                new_subs,
                                                closed_opt_map,
                                                c_prs_adopt,
                                                c_rsn_adopt,
                                                clear_pending=False,
                                                send_forget_if_healthy=True,
                                                expected_gen=verified_gen,
                                            )
                                        was_standby = market_closed_standby
                                        now_m_ad = time.monotonic()
                                        open_m_ad = min(now_m_ad, float(new_pub.opened_mono))
                                        recent_second_state.clear()
                                        peer_second_pos.clear()
                                        # Seed reader epochs STRICTLY from verified live ticks (never history-only)!
                                        init_pair_epochs = {
                                            p_w: int(new_live_max[p_w])
                                            for p_w in new_subs
                                            if p_w in new_live_max
                                        }
                                        new_rid_0 = _alloc_reader_id()
                                        for p_w in new_subs:
                                            if tick_buf._epochs[p_w]:
                                                pair_max_adv_mono[p_w] = now_m_ad
                                                pair_prev_max_before_adv.pop(p_w, None)
                                                stg_e_w, stg_p_w = new_staged_tail.get(p_w, ([], []))
                                                _seed_recent_second_state_from_staged(
                                                    p_w, new_rid_0, stg_e_w, stg_p_w, now_m_ad
                                                )
                                        slots[0] = _PublicTickSlot(
                                            slot_id=0,
                                            reader_id=new_rid_0,
                                            client=new_pub,
                                            subs=new_subs,
                                            gen=verified_gen,
                                            opened_mono=open_m_ad,
                                            rollover_at_mono=_compute_slot_rollover_mono(open_m_ad, None),
                                            subscribed_mono=dict(new_sub_monos),
                                            pair_last_epoch=init_pair_epochs,
                                            pair_max_seen_epoch=dict(init_pair_epochs),
                                        )
                                        market_closed_standby = False
                                        optional_closed_next_probe = dict(closed_opt_map)
                                        for p_rev_k in optional_pairs_set:
                                            optional_pair_rev[p_rev_k] = optional_pair_rev.get(p_rev_k, 0) + 1
                                        shadow_next_dial_mono = 0.0
                                        shadow_backoff_s = float(PUBLIC_SHADOW_REDIAL_BACKOFF_S)
                                        shadow_fail_streak = 0
                                        adopt_now_w = time.time()
                                        adopt_min = (int(adopt_now_w) // 60) * 60
                                        if adopt_min > last_scored_minute and not was_standby:
                                            _skip_minute(
                                                adopt_min,
                                                "probe_adoption_minute_advanced",
                                                elapsed_s=round(adopt_now_w - adopt_min, 3),
                                            )
                                        else:
                                            last_scored_minute = adopt_min
                                        if closed_opt_map:
                                            executor._safe_log(
                                                "optional_pair_market_closed",
                                                closed_optional_pairs=sorted(closed_opt_map),
                                                active_pairs=sorted(new_subs),
                                            )
                                        if was_standby:
                                            executor._safe_log(
                                                "market_reopened_resumed",
                                                pairs=sorted(new_subs),
                                                distinct_minutes={p: tick_buf.distinct_minute_count(p) for p in sorted(new_subs)},
                                            )
                            elif market_closed_standby and probe_task is None:
                                if time.time() >= market_closed_next_probe_wall:
                                    probe_task = asyncio.create_task(_open_public_tick_session())
                            elif not slots and probe_task is None:
                                if time.monotonic() >= probe_next_dial_mono:
                                    probe_task = asyncio.create_task(_open_public_tick_session())
                            elif slots:
                                # 1. Two-phase order-independent inspection of EVERY live slot (incl. completed optional reprobe)!
                                cls_live = _classify_live_slots()
                                entered_standby_now, _ = _apply_slot_classifications(cls_live, source_prefix="public_tick")

                                # 2. Consume completed optional-pair reprobe through peer-survival policy!
                                if not entered_standby_now:
                                    _consume_completed_optional_reprobe_task()

                                # 3. Drain and validate ALL surviving live slots BEFORE shadow adoption!
                                if not entered_standby_now and slots:
                                    if not _is_feed_ready_for_scoring():
                                        mc_pre_dr = (int(time.time()) // 60) * 60
                                        if mc_pre_dr > last_scored_minute:
                                            deferred_catchup_minute = mc_pre_dr
                                    if _drain_live_slots():
                                        mc_dr = (int(time.time()) // 60) * 60
                                        if mc_dr > last_scored_minute:
                                            deferred_catchup_minute = mc_dr
                                    if slots:
                                        _ensure_per_pair_continuity()

                                # 4. Consume completed shadow AFTER live slots are validated/drained (catches shadow core closures even if slots==0)!
                                if not entered_standby_now and shadow_task is not None and shadow_task.done():
                                    healthy_tail_sids = {
                                        sid for sid, c in cls_live.items() if sid in slots and c[0] in ("healthy", "optional_closed")
                                    }
                                    entered_standby_now = _consume_completed_shadow_task(verified_tail_sids=healthy_tail_sids)

                                if not entered_standby_now and not slots:
                                    # All slots lost (and no shadow core closure) -> single-generation gap repair!
                                    _retire_shadow_task_bg()
                                    if probe_task is None:
                                        probe_task = asyncio.create_task(_open_public_tick_session())
                                elif not entered_standby_now and slots:
                                    # 5. Launch due optional-pair (e.g. AUDNZD) background reprobe if idle.
                                    if (
                                        optional_reprobe_task is None
                                        and optional_closed_next_probe
                                    ):
                                        now_rp = time.time()
                                        due_opt = [p_k for p_k, nxt_k in sorted(optional_closed_next_probe.items()) if now_rp >= nxt_k]
                                        if due_opt:
                                            now_m_opt_chk = time.monotonic()
                                            hard_max_opt_s = float(PUBLIC_SLOT_MAX_LIFETIME_S) * float(PUBLIC_SLOT_HARD_MAX_LIFETIME_MULT)
                                            eligible_anchors = [
                                                sid_a
                                                for sid_a in sorted(slots)
                                                if target_public_slots == 1
                                                or (now_m_opt_chk - slots[sid_a].opened_mono) < hard_max_opt_s
                                            ]
                                            if eligible_anchors:
                                                anchor_sid = eligible_anchors[0]
                                                anchor_slot = slots[anchor_sid]
                                                p_next = due_opt[0]
                                                optional_reprobe_slot_id = anchor_sid
                                                optional_reprobe_task = asyncio.create_task(
                                                    _reprobe_optional_pair_bg(
                                                        anchor_slot.client,
                                                        anchor_slot.gen,
                                                        p_next,
                                                        list(tick_buf._epochs[p_next]),
                                                        optional_pair_rev.get(p_next, 0),
                                                    )
                                                )

                                    # 6. Dual-slot pair-coverage sync, staggered proactive rollover, hard max-age recycle, and hot shadow dial.
                                    if not entered_standby_now and target_public_slots == 2 and slots and probe_task is None:
                                        now_m_rot = time.monotonic()
                                        exp_active_rot = _expected_active_pairs()
                                        hard_max_life_s = float(PUBLIC_SLOT_MAX_LIFETIME_S) * float(PUBLIC_SLOT_HARD_MAX_LIFETIME_MULT)
                                        rolled_over_this_tick = False
                                        if len(slots) == 2 and shadow_task is None:
                                            s0 = slots[0]
                                            s1 = slots[1]
                                            # Survivor qualification is STRICT (allow_grace_s=0.0 on EVERY active pair);
                                            # grace period applies ONLY to deciding when a lagging peer becomes eligible for retirement!
                                            s0_ready_strict = _is_slot_ready_for_scoring(s0)
                                            s1_ready_strict = _is_slot_ready_for_scoring(s1)
                                            s0_conn_cov = (
                                                s0.client.is_connected()
                                                and s0.client.generation == s0.gen
                                                and set(s0.subs) >= exp_active_rot
                                            )
                                            s1_conn_cov = (
                                                s1.client.is_connected()
                                                and s1.client.generation == s1.gen
                                                and set(s1.subs) >= exp_active_rot
                                            )
                                            s0_stale = not (
                                                s0_conn_cov
                                                and all(
                                                    _is_slot_pair_fresh(s0, p_f, allow_grace_s=PUBLIC_SLOT_PAIR_STALE_GRACE_S)
                                                    for p_f in exp_active_rot
                                                )
                                            )
                                            s1_stale = not (
                                                s1_conn_cov
                                                and all(
                                                    _is_slot_pair_fresh(s1, p_f, allow_grace_s=PUBLIC_SLOT_PAIR_STALE_GRACE_S)
                                                    for p_f in exp_active_rot
                                                )
                                            )
                                            if s0_ready_strict and s1_stale and optional_reprobe_slot_id != 1:
                                                _retire_slot(1)
                                                rolled_over_this_tick = True
                                                shadow_next_dial_mono = 0.0
                                                executor._safe_log(
                                                    "public_tick_slot_rolled_over",
                                                    slot_id=1,
                                                    reason="pair_coverage_sync",
                                                    surviving_slot_id=0,
                                                )
                                            elif s1_ready_strict and s0_stale and optional_reprobe_slot_id != 0:
                                                _retire_slot(0)
                                                rolled_over_this_tick = True
                                                shadow_next_dial_mono = 0.0
                                                executor._safe_log(
                                                    "public_tick_slot_rolled_over",
                                                    slot_id=0,
                                                    reason="pair_coverage_sync",
                                                    surviving_slot_id=1,
                                                )
                                            elif s0_ready_strict and s1_ready_strict:
                                                due_sids = [
                                                    sid_r
                                                    for sid_r in (0, 1)
                                                    if now_m_rot >= slots[sid_r].rollover_at_mono
                                                    and optional_reprobe_slot_id != sid_r
                                                ]
                                                if due_sids:
                                                    # Retire strictly ONE oldest due slot while its healthy peer stays live!
                                                    roll_sid = min(due_sids, key=lambda i: slots[i].opened_mono)
                                                    peer_sid = 1 - roll_sid
                                                    age_roll = round(max(0.0, now_m_rot - slots[roll_sid].opened_mono), 1)
                                                    _retire_slot(roll_sid)
                                                    rolled_over_this_tick = True
                                                    shadow_next_dial_mono = 0.0
                                                    executor._safe_log(
                                                        "public_tick_slot_rolled_over",
                                                        slot_id=roll_sid,
                                                        reason="proactive_staggered_rollover",
                                                        age_s=age_roll,
                                                        surviving_slot_id=peer_sid,
                                                    )
                                        abs_hard_max_life_s = hard_max_life_s + min(
                                            120.0,
                                            2.0 * float(PUBLIC_SLOT_MAX_LIFETIME_S),
                                        )
                                        sole_slot_hard_eligible = (
                                            len(slots) >= 2
                                            or shadow_fail_streak >= 2
                                            or not _is_slot_ready_for_scoring(next(iter(slots.values())))
                                        )
                                        if not rolled_over_this_tick and probe_task is None:
                                            over_hard_sids = [
                                                sid_h
                                                for sid_h in sorted(slots)
                                                if (
                                                    (
                                                        shadow_task is None
                                                        and sole_slot_hard_eligible
                                                        and (now_m_rot - slots[sid_h].opened_mono) >= hard_max_life_s
                                                    )
                                                    or (now_m_rot - slots[sid_h].opened_mono) >= abs_hard_max_life_s
                                                )
                                            ]
                                            if over_hard_sids:
                                                hard_sid = min(over_hard_sids, key=lambda i: slots[i].opened_mono)
                                                age_hard = round(max(0.0, now_m_rot - slots[hard_sid].opened_mono), 1)
                                                _retire_slot(hard_sid)
                                                rolled_over_this_tick = True
                                                shadow_next_dial_mono = 0.0
                                                executor._safe_log(
                                                    "public_tick_slot_rolled_over",
                                                    slot_id=hard_sid,
                                                    reason="hard_max_lifetime_exceeded",
                                                    age_s=age_hard,
                                                    surviving_slot_id=(next(iter(slots)) if slots else None),
                                                )
                                                if not slots:
                                                    _retire_shadow_task_bg()
                                                    probe_task = asyncio.create_task(_open_public_tick_session())
                                        if (
                                            len(slots) == 1
                                            and shadow_task is None
                                            and probe_task is None
                                            and now_m_rot >= shadow_next_dial_mono
                                            and _is_slot_ready_for_scoring(next(iter(slots.values())))
                                        ):
                                            missing_sid = 0 if 0 not in slots else 1
                                            shadow_task = asyncio.create_task(
                                                _open_shadow_public_tick_session(
                                                    missing_sid,
                                                    sorted(exp_active_rot),
                                                    dict(optional_pair_rev),
                                                )
                                            )

                        now_wall = time.time()
                        minute_close = (int(now_wall) // 60) * 60
                        public_feed_ready = external_ticks or (
                            _is_feed_ready_for_scoring()
                            and probe_task is None
                            and not market_closed_standby
                        )
                        awaiting_external_watermark = False
                        if not public_feed_ready and minute_close > last_scored_minute:
                            can_catch_up = (
                                not external_ticks
                                and bool(slots)
                                and probe_task is None
                                and not market_closed_standby
                                and (now_wall - minute_close) < 4.5
                            )
                            if can_catch_up:
                                deferred_catchup_minute = minute_close
                            else:
                                _skip_minute(
                                    minute_close,
                                    "public_feed_unready",
                                    elapsed_s=round(now_wall - minute_close, 3),
                                    probe_active=(probe_task is not None),
                                    live_slots=len(slots),
                                )
                        elif (
                            deferred_catchup_minute == minute_close
                            and minute_close > last_scored_minute
                            and (now_wall - minute_close) >= 4.5
                        ):
                            _skip_minute(
                                minute_close,
                                "catchup_deadline_exceeded",
                                elapsed_s=round(now_wall - minute_close, 3),
                                live_slots=len(slots),
                            )
                        if (
                            not latched_recovery_only
                            and public_feed_ready
                            and tick_buf is not None
                            and minute_close > last_scored_minute
                            and (now_wall - minute_close) >= 1.2
                        ):
                            ready_to_score = True
                            if external_ticks:
                                wm = read_tick_store_watermark(tick_store_dir)
                                wm_min = int(wm.get("minute_boundary_epoch") or 0)
                                if wm_min < minute_close:
                                    if (now_wall - minute_close) < 4.5:
                                        ready_to_score = False
                                        awaiting_external_watermark = True
                                    else:
                                        ready_to_score = False
                                        executor._safe_log("external_watermark_lag_skip", minute_close=minute_close, watermark_minute=wm_min)
                                        _skip_minute(
                                            minute_close,
                                            "external_watermark_lag_skip",
                                            elapsed_s=round(now_wall - minute_close, 3),
                                            watermark_minute=wm_min,
                                        )
                                else:
                                    tick_buf.load_persisted()

                            if ready_to_score:
                                pre_rec_wall = now_wall
                                if last_reconciled_minute < minute_close:
                                    last_reconciled_minute = minute_close
                                    await executor.reconcile_open_contracts(conn)
                                    last_reconcile = time.monotonic()
                                # R3 Finding #2: re-check halt, public connections, shadow closures, generations & health AFTER reconcile await!
                                if is_safety_latch_set(conn) is not None or executor.kill_path.exists():
                                    _skip_minute(
                                        minute_close,
                                        "safety_latch_or_kill_post_reconcile",
                                        elapsed_s=round(time.time() - minute_close, 3),
                                    )
                                    continue
                                if not external_ticks:
                                    cls_post = _classify_live_slots()
                                    entered_post, had_core_post = _apply_slot_classifications(
                                        cls_post, source_prefix="post_reconcile"
                                    )
                                    if entered_post or had_core_post:
                                        last_scored_minute = minute_close
                                        continue
                                    _consume_completed_optional_reprobe_task()
                                    if slots and not _is_feed_ready_for_scoring():
                                        deferred_catchup_minute = minute_close
                                    if slots:
                                        if _drain_live_slots():
                                            deferred_catchup_minute = minute_close
                                        if slots:
                                            _ensure_per_pair_continuity(check_stale=True)
                                    if shadow_task is not None and shadow_task.done():
                                        post_tail_sids = {
                                            sid for sid, c in cls_post.items() if sid in slots and c[0] in ("healthy", "optional_closed")
                                        }
                                        if _consume_completed_shadow_task(verified_tail_sids=post_tail_sids):
                                            last_scored_minute = minute_close
                                            continue
                                    if not slots:
                                        _retire_shadow_task_bg()
                                        if probe_task is None:
                                            probe_task = asyncio.create_task(_open_public_tick_session())
                                        _skip_minute(
                                            minute_close,
                                            "post_reconcile_no_live_slots",
                                            elapsed_s=round(time.time() - minute_close, 3),
                                        )
                                        continue
                                    if not _is_feed_ready_for_scoring():
                                        if (time.time() - minute_close) < 4.5:
                                            deferred_catchup_minute = minute_close
                                        else:
                                            _skip_minute(
                                                minute_close,
                                                "post_reconcile_feed_unready_deadline",
                                                elapsed_s=round(time.time() - minute_close, 3),
                                                live_slots=len(slots),
                                            )
                                        continue
                                    post_rec_wall = time.time()
                                    if (
                                        deferred_catchup_minute == minute_close
                                        or (pre_rec_wall - minute_close) < 4.5
                                    ) and (post_rec_wall - minute_close) >= 4.5:
                                        _skip_minute(
                                            minute_close,
                                            "post_reconcile_deadline_exceeded",
                                            pre_rec_elapsed_s=round(pre_rec_wall - minute_close, 3),
                                            post_rec_elapsed_s=round(post_rec_wall - minute_close, 3),
                                            deferred_catchup=(deferred_catchup_minute == minute_close),
                                        )
                                        continue
                                last_scored_minute = minute_close
                                snap = tick_buf.snapshot_ticks()
                                # Cache ONE causal snapshot-or-error per (pair, minute_close) across books in priority order!
                                pair_cache: dict[tuple[str, int], tuple[Any | None, Exception | None]] = {}
                                for book in books:
                                    if not external_ticks and book.pair in optional_closed_next_probe:
                                        executor._safe_log(
                                            "optional_pair_scoring_skipped",
                                            book_id=book.book_id,
                                            pair=book.pair,
                                            reason="optional_pair_market_closed",
                                        )
                                        continue
                                    cache_key = (book.pair, minute_close)
                                    if cache_key not in pair_cache:
                                        union_cols = sorted({c for b in books if b.pair == book.pair for c in b.feature_cols})
                                        try:
                                            # Enforce per-pair live tick freshness on EVERY required major, target & tribasis pair so a silently frozen cross-pair can never feed stale bars!
                                            req_pairs_sc = list(required_pairs_for_features(book.pair, union_cols))
                                            for p_req_sc in req_pairs_sc:
                                                ts_req_sc = snap.get(p_req_sc, (None, None))[0]
                                                cut_req_sc = (
                                                    int(ts_req_sc.searchsorted(minute_close, side="left"))
                                                    if (ts_req_sc is not None and len(ts_req_sc) > 0)
                                                    else 0
                                                )
                                                if cut_req_sc == 0:
                                                    raise SotaFeatureError(
                                                        f"{book.pair}: required pair {p_req_sc} has no ticks strictly before {minute_close}"
                                                    )
                                                req_age_sc = float(minute_close - int(ts_req_sc[cut_req_sc - 1]))
                                                if req_age_sc > float(MAX_PAIR_LIVE_TICK_AGE_S):
                                                    raise SotaFeatureError(
                                                        f"{book.pair}: required pair {p_req_sc} tick feed stale at decision {minute_close} (age={req_age_sc:.1f}s > {float(MAX_PAIR_LIVE_TICK_AGE_S):.1f}s)"
                                                    )
                                            frow_c = build_pair_decision_snapshot(
                                                book.pair,
                                                snap,
                                                minute_close,
                                                union_cols,
                                                min_active_bars=DEFAULT_WARMUP_MIN_BARS,
                                            )
                                            pair_cache[cache_key] = (frow_c, None)
                                        except Exception as exc:
                                            pair_cache[cache_key] = (None, exc)
                                    frow, f_err = pair_cache[cache_key]
                                    if f_err is not None or frow is None:
                                        executor._safe_log("feature_or_book_skip", book_id=book.book_id, pair=book.pair, reason=str(f_err))
                                        continue
                                    try:
                                        active_transition: dict[str, Any] | None = None
                                        scoring_book: Any = book
                                        if isinstance(book, RollingSotaBookHandle):
                                            try:
                                                with book.hold_transition_read_lock(nonblocking=True):
                                                    v_book, v_trans, v_reason = book.resolve_active_vintage(
                                                        minute_close, conn=conn, persist_watermark=True
                                                    )
                                            except RollingVintageError as exc:
                                                executor._safe_log("rolling_snapshot_skipped", book_id=book.book_id,
                                                                   minute_close=minute_close, reason=str(exc)[:180])
                                                continue
                                            cur_vid = str(v_trans["vintage_id"]) if (v_book is not None and v_trans is not None) else None
                                            prev_vid, prev_rsn = rolling_last_state.get(book.book_id, (None, None))
                                            if v_book is None or v_trans is None:
                                                if prev_vid is not None:
                                                    executor._safe_log(
                                                        "rolling_vintage_revoked",
                                                        book_id=book.book_id,
                                                        policy_content_id=book.content_id,
                                                        previous_vintage_id=prev_vid,
                                                        reason=str(v_reason or "inactive")[:180],
                                                    )
                                                elif prev_rsn != v_reason:
                                                    ev_name = (
                                                        "rolling_vintage_load_failed"
                                                        if str(v_reason or "").startswith(
                                                            ("rolling_journal_or_watermark_error", "rolling_vintage_corrupt")
                                                        )
                                                        else "rolling_vintage_inactive"
                                                    )
                                                    executor._safe_log(
                                                        ev_name,
                                                        book_id=book.book_id,
                                                        policy_content_id=book.content_id,
                                                        reason=str(v_reason or "inactive")[:180],
                                                    )
                                                rolling_last_state[book.book_id] = (None, v_reason)
                                                continue
                                            if prev_vid != cur_vid:
                                                executor._safe_log(
                                                    "rolling_vintage_loaded",
                                                    book_id=book.book_id,
                                                    policy_content_id=book.content_id,
                                                    vintage_id=cur_vid,
                                                    vintage_content_id=v_book.content_id,
                                                    transition_seq=int(v_trans["seq"]),
                                                    valid_from_utc=v_trans["valid_from_utc"],
                                                    valid_until_utc=v_trans["valid_until_utc"],
                                                )
                                            rolling_last_state[book.book_id] = (cur_vid, None)
                                            scoring_book = v_book
                                            active_transition = v_trans

                                        book_session_mode = getattr(book, "session_mode", "ny")
                                        if type(book_session_mode) is not str or book_session_mode not in VALID_SESSION_MODES:
                                            executor._safe_log(
                                                "feature_or_book_skip",
                                                book_id=book.book_id,
                                                pair=book.pair,
                                                reason=f"unsupported_session_mode:{book_session_mode!r}",
                                            )
                                            continue
                                        close_dt_utc = datetime.fromtimestamp(minute_close, tz=timezone.utc)
                                        book_strict_session = bool(getattr(book, "strict_whole_contract_session", False))
                                        if book_strict_session:
                                            if not is_idea5_session_decision_utc(
                                                close_dt_utc, book.horizon_minutes, book_session_mode, delay_s=0
                                            ):
                                                continue
                                        else:
                                            if book_session_mode == "ny_pm" and not _is_ny_pm_session_utc(close_dt_utc):
                                                continue
                                            if book_session_mode == "london_full" and not _is_london_full_session_utc(
                                                close_dt_utc, book.horizon_minutes
                                            ):
                                                continue
                                            if book_session_mode == "tokyo_asia" and not is_tokyo_asia_session_utc(
                                                close_dt_utc, book.horizon_minutes
                                            ):
                                                continue

                                        sc = scoring_book.score_row(frow.row, minute_close)
                                        log_extra: dict[str, Any] = {}
                                        if active_transition is not None:
                                            log_extra["vintage_id"] = str(active_transition["vintage_id"])
                                            log_extra["policy_content_id"] = book.content_id
                                        executor._safe_log(
                                            "book_scored",
                                            book_id=book.book_id,
                                            pair=book.pair,
                                            horizon_minutes=book.horizon_minutes,
                                            decision_utc=frow.decision_utc,
                                            proba_up=round(sc.proba_up_raw, 6),
                                            confidence=round(sc.confidence, 6),
                                            direction=sc.direction,
                                            calibrated_win_prob=sc.calibrated_win_prob,
                                            gate_passed=sc.gate_passed,
                                            gate_reasons=sc.gate_reasons,
                                            **log_extra,
                                        )
                                        if sc.gate_passed:
                                            sig: dict[str, Any] = {
                                                "book_id": book.book_id,
                                                "pair": book.pair,
                                                "horizon_minutes": book.horizon_minutes,
                                                "side": sc.direction,
                                                "lane": "wall",
                                                "offset_id": 0,
                                                "signal_close_utc": frow.decision_utc,
                                                "effective_floor": sc.effective_floor,
                                                "calibrated_win_prob": sc.calibrated_win_prob,
                                                "selection_mode": getattr(scoring_book, "selection_mode", "platt_ev"),
                                                "min_payout_ratio": scoring_book.min_payout_ratio,
                                                "drop_ny_16h": scoring_book.drop_ny_16h,
                                                "session_mode": book_session_mode,
                                                **(
                                                    {"strict_whole_contract_session": True}
                                                    if book_strict_session
                                                    else {}
                                                ),
                                                **(
                                                    {"cooldown_gap_s": int(getattr(book, "cooldown_gap_s", book.horizon_minutes * 60))}
                                                    if int(getattr(book, "cooldown_gap_s", book.horizon_minutes * 60)) > int(book.horizon_minutes) * 60
                                                    else {}
                                                ),
                                                "contract_family": scoring_book.contract_family,
                                                "multiplier": scoring_book.multiplier,
                                                "expected_ev": sc.expected_ev,
                                                "certified_commission_frac": scoring_book.certified_commission_frac,
                                                "max_commission_frac": scoring_book.max_commission_frac,
                                                "min_stop_out_rel_dist": scoring_book.min_stop_out_rel_dist,
                                                "barrier_contract_type": scoring_book.barrier_contract_type,
                                                "barrier_rel_half_width": scoring_book.barrier_rel_half_width,
                                                "spot_ref": frow.spot_ref,
                                                "book_content_id": scoring_book.content_id,
                                                "portfolio_mode": executor.portfolio_cohort_mode,
                                                **(
                                                    {"demo_risk_limits_ignored": True}
                                                    if executor.demo_ignore_risk_limits
                                                    else {}
                                                ),
                                                **(
                                                    {
                                                        "demo_book_nonoverlap_enforced": True,
                                                        "demo_max_open_per_book": executor.demo_max_open_per_book,
                                                    }
                                                    if executor.demo_enforce_book_nonoverlap
                                                    else {}
                                                ),
                                            }
                                            if active_transition is not None:
                                                sig["book_mode"] = ROLLING_BOOK_MODE
                                                sig["policy_content_id"] = book.content_id
                                                sig["vintage_id"] = str(active_transition["vintage_id"])
                                                sig["transition_seq"] = int(active_transition["seq"])
                                                sig["transition_sha256"] = str(active_transition["transition_sha256"])
                                                sig["vintage_valid_from_epoch"] = int(active_transition["valid_from_epoch"])
                                                sig["vintage_valid_until_epoch"] = int(active_transition["valid_until_epoch"])
                                            inserted, sid = enqueue_sota_signal(conn, sig)
                                            if inserted:
                                                await executor.process_one_signal(conn, sid, sig)
                                    except (SotaFeatureError, SotaBookError) as exc:
                                        executor._safe_log("feature_or_book_skip", book_id=book.book_id, pair=book.pair, reason=str(exc))

                                if not external_ticks:
                                    tick_buf.persist_snapshot(minute_boundary_epoch=minute_close)

                        sec_in_min_rec = now_wall - minute_close
                        defer_periodic_reconcile = (
                            not latched_recovery_only
                            and public_feed_ready
                            and tick_buf is not None
                            and not market_closed_standby
                            and RECONCILE_POLL_INTERVAL_S >= 2.0
                            and (
                                awaiting_external_watermark
                                or sec_in_min_rec >= (60.0 - RECONCILE_PRE_BOUNDARY_YIELD_S)
                                or (
                                    sec_in_min_rec < 1.2
                                    and minute_close > last_scored_minute
                                    and minute_close > last_reconciled_minute
                                )
                            )
                        )
                        if not defer_periodic_reconcile and (time.monotonic() - last_reconcile >= RECONCILE_POLL_INTERVAL_S):
                            await executor.reconcile_open_contracts(conn)
                            last_reconcile = time.monotonic()
                        await asyncio.sleep(LOOP_SLEEP_S)
                finally:
                    active_exc_fin = sys.exc_info()[1]
                    _retire_probe_task_bg()
                    _retire_all_slots()
                    pending_cancel: asyncio.CancelledError | None = None
                    while closing_tasks:
                        batch_cls = list(closing_tasks)
                        fut_cls = asyncio.gather(*batch_cls, return_exceptions=True)
                        while not fut_cls.done():
                            try:
                                await asyncio.shield(fut_cls)
                            except asyncio.CancelledError as c_exc:
                                pending_cancel = c_exc
                        closing_tasks.difference_update(batch_cls)
                    if pending_cancel is not None and (
                        active_exc_fin is None or isinstance(active_exc_fin, asyncio.CancelledError)
                    ):
                        raise pending_cancel
        finally:
            conn.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    # Mutually exclusive actions (spec §3.6 9-action matrix)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--init-queue", action="store_true")
    ap.add_argument("--export-legacy-ownership-preimage", action="store_true")
    ap.add_argument("--adopt-legacy-account", action="store_true")
    ap.add_argument("--register-cohort-anchor", action="store_true")
    ap.add_argument("--seal-3book-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-4book-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-5book-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-6book-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-option1-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-option2-cohort-cutoff", action="store_true")
    ap.add_argument("--seal-option3a-cohort-cutoff", action="store_true")
    ap.add_argument("--record-5book-activation", action="store_true")
    ap.add_argument("--record-6book-activation", action="store_true")
    ap.add_argument("--record-option1-activation", action="store_true")
    ap.add_argument("--record-option2-activation", action="store_true")
    ap.add_argument("--record-option3-activation", action="store_true")
    ap.add_argument("--record-option3a-activation", action="store_true")
    ap.add_argument("--record-option4-activation", action="store_true")
    ap.add_argument("--smoke-receipt", default="")
    ap.add_argument("--clear-stale-legacy-lock", action="store_true")
    ap.add_argument("--request-stop-latch", action="store_true")

    ap.add_argument("--phase1-policy", action="store_true")
    ap.add_argument("--require-explicit-book-ids", action="store_true")
    ap.add_argument("--enforce-3book-cutover", action="store_true")
    ap.add_argument("--enforce-4book-cutover", action="store_true")
    ap.add_argument("--enforce-5book-cutover", action="store_true")
    ap.add_argument("--enforce-6book-cutover", action="store_true")
    ap.add_argument("--cutover", choices=("option1", "option2", "option3", "option3a", "option4"), default=None)
    ap.add_argument("--account-mode", choices=("demo", "live"), default=os.environ.get("DERIV_ACCOUNT_MODE", "demo"))
    ap.add_argument("--book-ids", default=os.environ.get("DERIV_SOTA_BOOK_IDS", ""))
    ap.add_argument("--book-id", default="")
    ap.add_argument("--tick-feed-mode", choices=("integrated", "external"), default=os.environ.get("DERIV_SOTA_TICK_FEED_MODE", "integrated"))
    ap.add_argument(
        "--public-tick-slots",
        type=int,
        choices=(1, 2),
        default=int(os.environ.get("DERIV_SOTA_PUBLIC_TICK_SLOTS", str(PUBLIC_TICK_REDUNDANT_SLOTS))),
    )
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
    ap.add_argument("--dry-run-proposal-only", action="store_true")
    ap.add_argument("--demo-ignore-payout-gate", action="store_true")
    ap.add_argument("--demo-ignore-risk-limits", action="store_true")
    ap.add_argument("--demo-enforce-book-nonoverlap", action="store_true")
    ap.add_argument("--demo-max-open-per-book", type=int, default=None)
    ap.add_argument("--queue-db", default=os.environ.get("DERIV_SOTA_QUEUE_DB", ""))
    ap.add_argument("--rolling-vintage-dir", default=os.environ.get("DERIV_SOTA_ROLLING_VINTAGE_DIR", str(DEFAULT_ROLLING_VINTAGE_DIR_REL)))
    ap.add_argument("--tick-store-dir", default=os.environ.get("DERIV_SOTA_TICK_STORE_DIR", str(DEFAULT_SOTA_TICK_STORE)))
    ap.add_argument("--log-dir", default=os.environ.get("DERIV_SOTA_LOG_DIR", "logs/sota_runtime"))
    ap.add_argument("--lock-root", default=os.environ.get("DERIV_RUNTIME_LOCK_ROOT", ""))
    ap.add_argument("--credential-isolation-receipt", default=os.environ.get("DERIV_SOTA_CREDENTIAL_ISOLATION_RECEIPT", ""))
    ap.add_argument("--reason", default="")
    ap.add_argument("--first-use-record-json", default="")
    ap.add_argument("--maintenance-quarantine-dir", default="")
    ap.add_argument("--staged-v3-dir", default="")
    ap.add_argument("--ownership-proof-json", default="")
    ap.add_argument("--cohort-start-utc", default="")
    ap.add_argument("--cutoff-utc", default="")
    ap.add_argument("--duration-seconds", type=float, default=0.0)
    # Explicitly parse fixture flags solely to refuse them fail-closed on production CLI!
    ap.add_argument("--fixture-home", default=None)
    ap.add_argument("--fixture-repo-root", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.fixture_home is not None or args.fixture_repo_root is not None:
        raise ExecutorError("--fixture-home and --fixture-repo-root are strictly forbidden on deriv_sota_executor.py")

    actions = [
        name
        for name, on in (
            ("--run", args.run),
            ("--init-queue", args.init_queue),
            ("--export-legacy-ownership-preimage", args.export_legacy_ownership_preimage),
            ("--adopt-legacy-account", args.adopt_legacy_account),
            ("--register-cohort-anchor", args.register_cohort_anchor),
            ("--seal-3book-cohort-cutoff", args.seal_3book_cohort_cutoff),
            ("--seal-4book-cohort-cutoff", args.seal_4book_cohort_cutoff),
            ("--seal-5book-cohort-cutoff", args.seal_5book_cohort_cutoff),
            ("--seal-6book-cohort-cutoff", args.seal_6book_cohort_cutoff),
            ("--seal-option1-cohort-cutoff", args.seal_option1_cohort_cutoff),
            ("--seal-option2-cohort-cutoff", args.seal_option2_cohort_cutoff),
            ("--seal-option3a-cohort-cutoff", args.seal_option3a_cohort_cutoff),
            ("--record-5book-activation", args.record_5book_activation),
            ("--record-6book-activation", args.record_6book_activation),
            ("--record-option1-activation", args.record_option1_activation),
            ("--record-option2-activation", args.record_option2_activation),
            ("--record-option3-activation", args.record_option3_activation),
            ("--record-option3a-activation", args.record_option3a_activation),
            ("--record-option4-activation", args.record_option4_activation),
            ("--clear-stale-legacy-lock", args.clear_stale_legacy_lock),
            ("--request-stop-latch", args.request_stop_latch),
        )
        if on
    ]
    if len(actions) > 1:
        raise ExecutorError(f"mutually exclusive actions specified: {actions}")
    if args.demo_ignore_payout_gate:
        if not (args.run or args.record_option1_activation or args.record_option2_activation or args.record_option3_activation or args.record_option3a_activation or args.record_option4_activation):
            raise ExecutorError(
                "--demo-ignore-payout-gate is permitted only with --run, --record-option1-activation, --record-option2-activation, --record-option3-activation, --record-option3a-activation, or --record-option4-activation"
            )
        if str(args.account_mode).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-ignore-payout-gate is strictly forbidden outside --account-mode demo, got {args.account_mode!r}"
            )
    if args.demo_ignore_risk_limits:
        if not args.run:
            raise ExecutorError("--demo-ignore-risk-limits is permitted only with --run")
        if str(args.account_mode).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-ignore-risk-limits is strictly forbidden outside --account-mode demo, got {args.account_mode!r}"
            )
    if args.demo_enforce_book_nonoverlap:
        if not args.run or not args.demo_ignore_risk_limits:
            raise ExecutorError("--demo-enforce-book-nonoverlap is permitted only with --run and --demo-ignore-risk-limits")
        if str(args.account_mode).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-enforce-book-nonoverlap is strictly forbidden outside --account-mode demo, got {args.account_mode!r}"
            )
    if args.demo_max_open_per_book is not None:
        if args.demo_max_open_per_book < 1:
            raise ExecutorError(f"--demo-max-open-per-book must be >= 1, got {args.demo_max_open_per_book!r}")
        if not args.run or not args.demo_ignore_risk_limits or not args.demo_enforce_book_nonoverlap:
            raise ExecutorError(
                "--demo-max-open-per-book is permitted only with --run, --demo-ignore-risk-limits, and --demo-enforce-book-nonoverlap"
            )
        if str(args.account_mode).strip().lower() != "demo":
            raise ExecutorError(
                f"--demo-max-open-per-book is strictly forbidden outside --account-mode demo, got {args.account_mode!r}"
            )
    _validate_option3a_demo_risk_bypass(
        args.cutover,
        demo_ignore_risk_limits=bool(args.demo_ignore_risk_limits),
        demo_enforce_book_nonoverlap=bool(args.demo_enforce_book_nonoverlap),
        demo_max_open_per_book=args.demo_max_open_per_book,
    )
    if len(actions) == 0:
        build_parser().print_help()
        return 0

    acct_id = os.environ.get("DERIV_ACCOUNT_ID", "").strip()
    q_db = canonical_sota_queue_path(args.account_mode)

    if args.run:
        return asyncio.run(run_integrated_vps_loop(args))

    if args.export_legacy_ownership_preimage:
        if not acct_id:
            raise ExecutorError("missing DERIV_ACCOUNT_ID")
        if not args.maintenance_quarantine_dir:
            raise ExecutorError("--export-legacy-ownership-preimage requires --maintenance-quarantine-dir")
        _check_no_legacy_buyers_proc()
        locks_e = canonical_sota_lock_paths(q_db)
        with acquire_ordered_locks([(locks_e["acct"], True, True), (locks_e["queue"], True, True)]):
            out = export_legacy_ownership_preimage(Path(args.maintenance_quarantine_dir))
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.request_stop_latch:
        if not acct_id:
            raise ExecutorError("missing DERIV_ACCOUNT_ID")
        out = request_stop_latch(
            queue_db=q_db,
            account_id=acct_id,
            account_mode=args.account_mode,
            reason=args.reason,
            log_dir=Path(args.log_dir) if args.log_dir else None,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.clear_stale_legacy_lock:
        if not acct_id:
            raise ExecutorError("missing DERIV_ACCOUNT_ID")
        _check_no_legacy_buyers_proc()
        locks_c = canonical_sota_lock_paths(q_db)
        with acquire_ordered_locks([(locks_c["acct"], True, True), (locks_c["queue"], True, True)]):
            out = clear_stale_legacy_lock(account_id=acct_id, account_mode=args.account_mode)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.init_queue:
        if args.reason != "first_use" or not args.first_use_record_json or not args.credential_isolation_receipt:
            raise ExecutorError("--init-queue requires --reason first_use, --first-use-record-json, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        if args.account_mode != "demo" or not is_valid_demo_account_id(env.account_id):
            raise ExecutorError("Phase 1 --init-queue requires a concrete demo account")
        rcpt_pre = validate_credential_isolation_receipt(
            Path(args.credential_isolation_receipt),
            expected_account_id=env.account_id,
            expected_account_mode=args.account_mode,
        )
        _validate_first_use_record(
            Path(args.first_use_record_json),
            account_id=env.account_id,
            account_mode=args.account_mode,
            rcpt_obj=rcpt_pre,
        )
        async def _verify_venue() -> int:
            ws_url, tk = await asyncio.to_thread(request_authenticated_ws_url, env, args.account_mode)
            async with SotaDerivAsyncClient(ws_url, allow_buy=False, expected_account_id=env.account_id) as cli:
                return await cli.establish_identity(account_id=env.account_id, account_mode=args.account_mode, transport_kind=tk, pat=env.pat)
        asyncio.run(_verify_venue())
        out = init_v3_queue_first_use(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            first_use_record_path=Path(args.first_use_record_json),
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = {k: v for k, v in out.items() if k != "account_id"}
        if "account_id" in out:
            pub_out["account_id_sha256"] = redact_account_id(str(out["account_id"]))
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.adopt_legacy_account:
        if not all((args.maintenance_quarantine_dir, args.staged_v3_dir, args.ownership_proof_json, args.credential_isolation_receipt)):
            raise ExecutorError("--adopt-legacy-account requires quarantine dir, staged dir, proof JSON, and receipt")
        _check_no_legacy_buyers_proc()
        env = DerivEnv.from_env()
        if args.account_mode != "demo" or not is_valid_demo_account_id(env.account_id):
            raise ExecutorError("Phase 1 --adopt-legacy-account requires a concrete demo account")
        validate_credential_isolation_receipt(
            Path(args.credential_isolation_receipt),
            expected_account_id=env.account_id,
            expected_account_mode=args.account_mode,
        )
        async def _verify_venue_ad() -> int:
            ws_url, tk = await asyncio.to_thread(request_authenticated_ws_url, env, args.account_mode)
            async with SotaDerivAsyncClient(ws_url, allow_buy=False, expected_account_id=env.account_id) as cli:
                return await cli.establish_identity(account_id=env.account_id, account_mode=args.account_mode, transport_kind=tk, pat=env.pat)
        asyncio.run(_verify_venue_ad())
        out = adopt_legacy_account(
            canonical_db=q_db,
            quarantine_dir=Path(args.maintenance_quarantine_dir),
            staged_v3_dir=Path(args.staged_v3_dir),
            ownership_proof_path=Path(args.ownership_proof_json),
            receipt_path=Path(args.credential_isolation_receipt),
            account_id=env.account_id,
            account_mode=args.account_mode,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.register_cohort_anchor:
        if not all((args.book_id, args.cohort_start_utc, args.credential_isolation_receipt)):
            raise ExecutorError("--register-cohort-anchor requires --book-id, --cohort-start-utc, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        if args.account_mode != "demo" or not is_valid_demo_account_id(env.account_id):
            raise ExecutorError("Phase 1 --register-cohort-anchor requires a concrete demo account")
        validate_credential_isolation_receipt(
            Path(args.credential_isolation_receipt),
            expected_account_id=env.account_id,
            expected_account_mode=args.account_mode,
        )
        async def _get_vtime() -> int:
            ws_url, tk = await asyncio.to_thread(request_authenticated_ws_url, env, args.account_mode)
            async with SotaDerivAsyncClient(ws_url, allow_buy=False, expected_account_id=env.account_id) as cli:
                return await cli.establish_identity(account_id=env.account_id, account_mode=args.account_mode, transport_kind=tk, pat=env.pat)
        v_ep = asyncio.run(_get_vtime())
        out = register_cohort_anchor(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            book_id=args.book_id,
            cohort_start_utc=args.cohort_start_utc,
            venue_time_epoch=v_ep,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("anchor"), dict):
            anc = {k: v for k, v in pub_out["anchor"].items() if k != "account_id"}
            if "account_id" in pub_out["anchor"]:
                anc["account_id_sha256"] = redact_account_id(str(pub_out["anchor"]["account_id"]))
            pub_out["anchor"] = anc
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_3book_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-3book-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_3book_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_4book_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-4book-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_4book_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_5book_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-5book-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_5book_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_6book_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-6book-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_6book_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_option1_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-option1-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_option1_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_option2_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-option2-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_option2_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.seal_option3a_cohort_cutoff:
        if not all((args.cutoff_utc, args.reason, args.credential_isolation_receipt)):
            raise ExecutorError("--seal-option3a-cohort-cutoff requires --cutoff-utc, --reason, and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = seal_option3a_cohort_cutoff(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            cutoff_utc=args.cutoff_utc,
            reason=args.reason,
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("cutoff"), dict):
            co = {k: v for k, v in pub_out["cutoff"].items() if k != "account_id"}
            if "account_id" in pub_out["cutoff"]:
                co["account_id_sha256"] = redact_account_id(str(pub_out["cutoff"]["account_id"]))
            pub_out["cutoff"] = co
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_5book_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-5book-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_5book_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_6book_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-6book-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_6book_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_option1_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-option1-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_option1_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_option2_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-option2-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_option2_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_option3_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-option3-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_option3_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_option3a_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-option3a-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_option3a_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    if args.record_option4_activation:
        if not all((args.smoke_receipt, args.credential_isolation_receipt)):
            raise ExecutorError("--record-option4-activation requires --smoke-receipt and --credential-isolation-receipt")
        env = DerivEnv.from_env()
        out = record_option4_activation(
            queue_db=q_db,
            account_id=env.account_id,
            account_mode=args.account_mode,
            smoke_receipt_path=Path(args.smoke_receipt),
            receipt_path=Path(args.credential_isolation_receipt),
            demo_ignore_payout_gate=bool(args.demo_ignore_payout_gate),
        )
        pub_out = dict(out)
        if isinstance(pub_out.get("activation"), dict):
            ac = {k: v for k, v in pub_out["activation"].items() if k != "account_id"}
            if "account_id" in pub_out["activation"]:
                ac["account_id_sha256"] = redact_account_id(str(pub_out["activation"]["account_id"]))
            pub_out["activation"] = ac
        print(json.dumps(pub_out, indent=2, sort_keys=True))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
