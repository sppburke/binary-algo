> **SCOPE: GENERIC** (program protocol for the Deriv-feed state-of-the-art search; currency/timeframe-agnostic).
> Per-key numbers live only in `results/<PAIR>_RESULTS.md` (DERIV-FEED PROGRAM sections) and `sweeps/<PAIR>_15m.md`
> (DERIV-FEED PROGRAM LEDGER). See REPO_MAP.md.

# Deriv-feed state-of-the-art program (opened 2026-11-15)

**Goal (owner's /goal).** Build, certify and keep improving the best demonstrable out-of-sample predictor for every
Deriv FX instrument we hold data for (AUDUSD, EURUSD, GBPUSD, NZDUSD, USDCAD, USDCHF, USDJPY), UP and DOWN as separate
keys; magnitude (`|ret| >= Q`) only as a gate. A side is state of the art when it beats every incumbent combination in
`books/INDEX.json` on the binding held-out period with CI95-lower clear of breakeven, and is certified by full
per-fold-refit CPCV at its operating gate (15 purged paths, p10 >= 0.541, >= 80% of paths clear, America/New_York
08:00–17:00 with DST).

**Owner's constraints.** Deriv data only — no Dukascopy-derived data, not even auxiliary history. Horizons start at
15 minutes (Deriv's minimum for these contracts): 15m, 30m and longer. Every experiment is isolated, bounded, local,
recorded and cleaned, and runs under `/mnt/data/deriv-sota-lab/`.

## Data and windows

- Source: the Deriv tick archive `/mnt/data/deriv/ticks` (one mid price per second, true UTC), read-only.
- Completeness: from `deriv_dataset` 0.2 (2026-11-15) every builder reads only days whose downloader sidecar says
  `complete: true`. The DEV datasets were built before that and also read the tick files of the only two DEV days marked
  incomplete, identical for all 7 pairs: 2025-12-24 and 2025-12-31, holiday early closes whose gap is the last 80
  minutes of the UTC day (17:40-19:00 ET). Checked on the cached datasets: no decision falls inside either gap, and no
  valid 15m or 30m label of any tradeable decision (NY 08:00-16:35, nylate, nyeve, nyam, nypm, all hours) crosses one;
  features after a gap see a closure, as after a weekend. `DERIV_ALLOW_INCOMPLETE=1` reproduces the old selection.
- DEV window **2025-08-11 .. 2026-07-31**: all training, selection and CPCV.
- HOLDOUT **2026-08-01 .. 2026-11-14**: sealed; opened once per finalized candidate (and for the incumbents on the
  same window). Per-calendar-year held-out evaluation is not applicable to ~15 months of Deriv-only data.

## Labels (Deriv-faithful settlement)

Decision at the close of each one-minute bar (minute start + 60 s). Entry = first tick at or after decision + 1 s
(within 30 s at 15m, 60 s at 30m); exit = last tick at or before entry target + H (same tolerance); return = exit /
entry − 1; ties are valid and lose (`scripts/min1_production.wc_ret` semantics). Breakeven 0.541 (the goal's binding
rule; `docs/THEORY.md` §3 assumes payout R≈1.85).

**Payout sensitivity.** 0.541 is the breakeven of a payout of 1.85. Deriv's quoted payout is not a constant: it moves
with the price path and the clock (section "Venue payouts" below; in July 2026 the 15-minute quotes averaged about
1.80 from 08:00 to 16:00 New York, the breakeven of which is 0.556, and 1.79 over the whole 08:00–16:35 window). Every
Deriv-feed CPCV table therefore also reports the share of paths clearing 0.565 (the breakeven of the venue-recorded
trade in `evidence/objects/e2512a4a…json`: a 15m CALL on 2026-07-06, ask 1.00, payout 1.77), and a payout-aware reading
prices a candidate's trades one by one. Deriv also lists Rise/Fall **Equal** contracts (CALLE/PUTE) at 15m–1d
(`docs/deriv_frxEURUSD_contracts_for.json`); the list states neither their tie rule nor a payout, no quote for them is
in the archive, and they are not evaluated.

## Datasets (scripts are byte-identical copies of the lab tools; result JSONs record their SHA-256)

| Script | Builds |
|---|---|
| `scripts/deriv_dataset.py` | Deriv-native features v0.1: own-pair wall-clock returns, volatility, range position, EMA distance, activity (share of seconds with a price change), clock; other pairs' returns joined as-of (backward only) with a staleness column; labels at 15m and 30m |
| `scripts/deriv_features_b239.py` | the incumbent books' schemas rebuilt from Deriv ticks with the repository's own recipe code (`pipeline.build_features`, `live_features.build_cross_pair_features`); volume = ticks per minute (the live path's proxy); EURUSD order-flow columns cannot be built from mid ticks |
| `scripts/deriv_features_family.py` | 52 causal SWEEP_MATRIX family features in 8 prefixed blocks (tick-rule flow, Lévy areas, Kalman, RMT residual, fractional differencing, complexity/regime, tick-clock returns, price action); merged onto v0.1 as `dataset_dev_v0.3` |
| `scripts/deriv_features_ccm.py` | the C4 convergent cross-mapping block (`cm_`); merged onto v0.3 as `dataset_dev_v0.4` |
| `scripts/deriv_labels_resid.py` | the F4 residualized TRAINING label (own settled return minus beta × USD-basket return; training target only) |

## Certification harness

Harness builds: `cpcv_deriv/0.2` (SHA-256 prefix `6705cf9f49a0dcd8`) differs from `0.2.1` (`7a3032a6a3ad1011`, commit
a2f5ed8) only by a defensive copy of the feature matrix and the version string; results are unaffected. `0.3` added the
venue tradeability filter; `0.4` the review fixes below (each result JSON records its harness version and SHA-256).
Variant harnesses: `cpcv_deriv_x.py` (fit session, local NY windows `nylate` 13–22 / `nypm` 13–17 / `nyeve` 17–22 /
`nyam` 8–13, time-block validation, triple-barrier training label, magnitude gate, model knobs; 0.4 adds SWEEP_MATRIX
family blocks `--families`, the residualized training label, model classes `--model ens3|logit|nystroem`, side
specialists, a compression gate, |return| weights, an adaptive-conformal gate and `--dump-preds`; defaults reproduce the
base mirror), `cpcv_deriv_pool.py` (pooled training for the EURUSD/GBPUSD/USDCHF targets) and `cpcv_deriv_online.py`
(prequential online learner scored on the same groups and paths; forward-only by construction). `cpcv_deriv_x` 0.5
lets the logit, extra-trees and kernel models use training weights (before 0.5 they ignored `--weight`) and fits the
meta gate's half-pool primaries with the selected model; 0.6 / 0.6.1 add the literature options (shrunk stack, ordinal
bins, HAR size gate, bootstrap calibration-uncertainty gate, recency weights, multi-horizon training); 0.7 / 0.7.1
add the discovery options (drift fixed effects, entry-delay agreement label, play-operator and shock-curvature
blocks, monotone catch-up constraints); 0.8 adds discovery round 3 (`--signed-only` same-input controls, `--drift-fe`
for LightGBM with profiled stratum offsets, the `nysagree` agreement gate, the quote-update order block `qo_` and its
permuted control `qp_` from `scripts/deriv_features_qorder.py`); 0.9 adds discovery round 4 (`--model nystail
--tail-aux`: the kernel features fitted by full-batch L-BFGS with a fixed-mass soft loss of the operating confidence
tail; `--tail-aux 0` is its matched control); 0.10 adds discovery round 5 (`--blend-absret SIDE`: the unweighted
and the |return|-weighted LightGBM blended with a weight in {0, 0.5, 1} chosen on the worse chronological half of the
validation trades; `--rule-gate`: a zero-parameter fixing rule's offers ranked by a fitted model, restricted to the
audited rule columns). Each of 0.5 .. 0.10 reproduced path 1 of a stored 0.4 LightGBM result and a stored 0.4 kernel
result exactly before it was used (lab registry tests `x-regress-06` .. `x-regress-010`; 0.8 also reproduced the drift
fixed-effect runs `e67drfe` and `e67drfenys` and `c2nysabs`; 0.9 also `c6nyscomp`, `e76drfelgb` and `e78nysagree`, and
checked its new gradients against finite differences; 0.10 also the round-5 parents, both blend endpoints and the
rule offers against an independent computation). A label-based choice made on the default random validation rows
measures in-sample fit: they are minute neighbours of fit rows with overlapping labels. Such choices use
`--val-mode block`.

Round 6, stage 1 (installed 2026-11-19 11:21 UTC; the replaced files, with their SHA-256, are in
`tools_backups/e003_e020_20261119T112141Z/`): `cpcv_deriv` 0.5 and `cpcv_deriv_x` 0.11, with `cpcv_deriv_pool` 0.3.1,
`cpcv_deriv_online` 0.1.1, `cpcv_rule` 0.1.1 and `fork_jobs.py` (SHA-256 prefixes 45c6e4705320, 4cdb6f15f2c5,
a6230154fc19, 4032af0a08b3, e3eb129dc44b and 667ba85523cc). Test E-003 (thirteen review rounds with two independent
reviewers each, then three delta reviews of the evidence alone by one of them; the reviews, the dispositions, the
evidence and the build scripts, with SHA-256, are the record in
`/mnt/data/deriv-sota-lab/registry/round6_stage1/e003/`):

- Support: a path whose validation population is empty, holds a score that is not finite, or holds no row every
  gate kept gets no threshold and zero strategy trades, with the reason in `insufficient_support` (listed in
  `paths_insufficient_support`). A split without local support gets the same explicit row, for example an empty
  partition or out-of-fold half; fit labels the selected model class cannot fit; no signed feature column for a
  model that fits on the signed coordinates; no feature the Brier objective can split or CatBoost can use. A
  specialist side without fit or validation rows, or whose fit labels its estimator cannot fit, is skipped and its
  rows excluded, and the other side's specialist still trades; any other refusal of a specialist's fit (no feature
  the Brier objective can split, for example) refuses the whole split.
- Validity: a score's validity is read where the model produces it, before any transformation (a sigmoid, the
  agreement gate's sign comparisons, the specialists' clip, the meta gate's input, the drift-neutral booster's
  offsets). A score that is not finite never trades and no diagnostic reads it. In the CPCV harnesses one in a
  validation population gives the explicit row, and one in a test population makes only its own row ineligible; in
  the online harness it is also left out of the later threshold windows, which count valid confidences only (a
  window needs 2,000).
- Masks: a row any gate excluded trades on no side, COMBINED included, at any threshold. Before, a gate's rows at
  p = 0.5 could trade COMBINED where the threshold was 0; 5 of the 31,476 stored thresholds (paths and forward walks,
  one per coverage) are 0.
- Classes: each estimator's own requirement, so every supported case keeps its thresholds and trades. LightGBM needs
  two fit rows and fits one class, but refuses an early-stopping label its fit labels lack; the ordinal model refuses
  only an unseen validation bin and a layout whose sorted bins from the third on are not exactly the up bins; the
  scikit-learn, XGBoost and CatBoost models need two fit classes; validation labels need none.
- Reports: a model without tree gain reports no gain ranking; result files are standard JSON (a missing number is
  null) and carry `run_status`.
- Options: every numeric option is checked before anything is loaded, at the domain of the estimator that consumes
  it (each library's limits probed one per process); an option the run does not consume is not checked.
- Continuing policies (owner decision 13: forward diagnostics only): `--aci-gamma` is refused, since ACI moves its
  threshold with settled test outcomes, which E-003's stop rule excludes. The online harness and any stored result
  whose configuration sets ACI are never certified: aggregation, the result writer and the printed summary apply one
  veto (the writer and the printer to a copy), and its recorded reason keeps a reread result uncertified. None of
  the 7 stored online and 12 stored ACI results is certified, so no stored reading changes.

Owner decision 14 binds from this build on: in all five harnesses, decisions under five hours that start from 21:00:00
to 23:59:59 UTC are excluded from training, validation and test, with `--include-blackout` as well (section "Venue
tradeability"); with `--july-filter` the harnesses keep the July 2026 tradeability filter instead, for regression
against stored results only (`regression_only` true, never a candidate).

E-020: `--path-jobs N` fits the paths of one run in N forked workers (owner decision 7: 8 workers of 2 threads). In
every configuration its regression covers (listed in its log in the record: among them LightGBM and its variants,
logistic and kernel models, the base harness with three seeds, five gated configurations, the prediction dumps, all
hours and paths without support) the parallel run's results equal the sequential run's, floats bit for bit, except
the Brier-objective booster (within 1e-6 of its stored result; lab test `x-brier-threads` found two sequential runs
with the same arguments differing in their last bits) and gains summed over several boosters (within 1e-9). A
configuration the regression does not cover is not shown equal. A parallel run needs `--n-jobs` of at least 1; a
sequential run takes any `--n-jobs` the estimators accept.

Regression (lab tests in `registry/tests.jsonl`): `e003-regress13b`, 206 checks, none failed: the synthetic and
nested cases against the lab's harness; the online harness against an independent causal oracle; 107 mutants of the
evidence; the stored configurations reproduced with `--july-filter`, three in full and eleven at path 1, every
compared field equal (a missing number NaN in the stored file, null in the new one); the venue window as masks; the
arguments. `e020-regress13`, 44 checks, none failed: parallel runs against sequential and stored ones (for stored
results of older harness versions the measured fields are compared and descriptive differences listed). The
evidence the later delta reviews added (114 mutants with the final online test) ran on the same build; its outputs
are in the record above (`evidence_final/`).

F1 (installed 2026-11-19 17:39:11 UTC by `install_f1.py`, in the lab and in this repository's mirror in one step; the
replaced files, with their SHA-256, are in `tools_backups/f1_20261119T173911Z/`): `cpcv_deriv` 0.6 and `certificate`
0.5 (SHA-256 prefixes 4ef12e795e7e and 53d696fbc42c) complete the E-003 veto. The veto writes any recorded
noncertifying reason verbatim and keeps the forward-diagnostic wording of owner decision 13 only for the two
continuing policies (the online harness and ACI), whose reasons are shared harness constants; it also clears the
survival flags of the three payout-aware readings. The light reader honours a recorded noncertifying marker: such a
side reads "not certified" with the reason "never certified: <reason>" while its path statistics are still computed,
and both formatters print the policy reason beside any incomplete, invalid or unreadable flag. Apart from the reader's
own version field (`tool`, now `certificate/0.5`), rereading the stored results changes no certification: the 557
results with a strict field match it on all 1,114 sides, as with 0.4; of the 605 harness results only sides of marked
(continuing-policy) results read differently (32 stay "not certified" with the new reason, 6 read "not certified"
where 0.4 read "invalid"), and no unmarked result changes any field; the AUDUSD ledger rendered with each reader
differs only in the rows of its three continuing-policy results, whose "no" gains the reason. Evidence (record
`/mnt/data/deriv-sota-lab/registry/round6_stage1/f1/`): two review rounds of three lenses each, the second approve,
approve, and approve with one evidence-only revision (a percentile fixture), made and verified by the reviewer's own
mutant without a further round under the owner's stopping rule of 2026-11-19; `test_f1.py`, 57,669 assertions and 35
executed wrong implementations rejected; lab test `f1-regress-e10v02`: the stored `e10v02` AUDUSD configuration rerun
with `--july-filter --no-forward --path-jobs 8 --n-jobs 2` equals the stored 0.4.1 result in every field of all 15
paths (the forward walks were not run, so their summaries differ, and so does the gain ranking, which sums over every
fitted booster).

The neural adapter `cpcv_neural` 0.3 (stages 9 and 10; lab only, no repository mirror; installed 2026-11-19 20:08:23
UTC by `install_neural03e.py`, the replaced 0.2 in `tools_backups/neural03_20261119T200823Z/`; SHA-256 prefix
e4ec2824463a): for datasets of the lab's builder each row's dependency start follows the builder's semantics (own
windows in observed bars with the predecessor bar, both as-of endpoints of every peer return on the peer's own grid,
the USD aggregate from all six peers, capped ages, the temporal recipes' 129 minute buckets, the first day as the
start of short prefixes); S is the longest span on the complete dataset; purge P = 60H + LAG + 60 and embargo
E = 60H + LAG + 1 + S (LAG, the manifest's 1-second settlement lag), outside and inside the inner partition. On
`dataset_dev_v0.1` at H = 15: S = 363,840 s (AUDUSD 363,900 s), E = 364,742 s (AUDUSD 364,802 s), P = 961 s, against
H for the incumbent harness. The six recursive EMA inputs are refused (no finite memory), so the default input set
is 60 of the plan's 66, an amendment recorded before any run produced a result; the nine pandas rolling-moment
inputs are recomputed from `ret_1m` with each row a function of its own window (on the development data close to the
stored float32 columns, not equal: absolute differences at most 2.4e-10 for the volatilities, 4.8e-7 for the two
ratios, 1.02e-6 for the skew and 1.53e-5 for the kurtosis, with the same missing-value masks; record
`realdata_moments_compare.json`); the integer-count inputs need the raw `ticks_per_bar_15m` finite in [0, 2^40];
stale ages are validated before conversion; a refused load writes a failure record. Evidence (record `/mnt/data/deriv-sota-lab/registry/round6_stage9_10/
neural03/`): five review rounds (the last a delta review: causal safety approve with no finding, test evidence and
failure semantics approve with one Minor each, the first fixed in the tests, the second, a gap in failure records for
direct invocations, deferred because `run_batch.sh` records failures itself); 81 suite groups and 88 of 88 wrong
implementations rejected, rerun independently (90 of 90 after the tests' follow-up for the first Minor, the harness
unchanged); the 182 pilot and A-068 arms reached their first fit on the development data with the P, E and inputs
above.

**The payout-test build** (`cpcv_deriv_x` 0.12 with `build_price_table` 0.3; installed 2026-11-21 07:29:46 UTC by
`install_v012c.py` in the lab and in this repository's mirror in one step, the replaced 0.11 in
`tools_backups/v012_20261121T072945Z/`; SHA-256 prefixes 49a45aaf3095 and 2d9aefffdb41): V-04 to V-09 are options of
the extended harness that read the reconstructed quotes of the price table `cache/venue_prices_v1` (manifest SHA-256
prefix 28ac51ab23db; built by `build_price_table` 0.3 from the development datasets v0.1, v0.2 and v0.5 and the raw
ticks before 2026-08-01), through a loader that checks the table's hashes, schema, cent grid and decision-time bounds
and requires an exact one-to-one join with the dataset's decisions. Payout arithmetic is exact (integer cents and
exact rationals, one conversion for reporting): V-04's choice between sides abstains at an exact expected-value tie
(rule-gated arms keep their rule's side) and V-09's floor choice takes the lower floor at an exact tie. Campaign
addition 2 registers 180 arms: the 14 candidates' stored configurations on their own pairs (baseline and each runnable
test, 96) and, by the owner's decision of 2026-11-19, `e20sg` and `e30nystroem` on the six other pairs (84). Evidence
(record `/mnt/data/deriv-sota-lab/registry/ round6_stage1/v012/`): 13 review rounds (the last approve, and approve
with revisions twice: two Minor evidence-only findings, fixed in the tests and verified by the reviewers' own
counterfactuals without a further round under the owner's stopping rule of 2026-11-19); the final synthetic suite (114
tests, 6,547 named negative controls; the base unchanged, its first-come schedule's start at -1 s a deferred
follow-up), a 3,271-mutant sweep without an unexplained survivor, an independent oracle of every split's partitions,
support and refusal reason, and a configuration matrix running all 180 arms sequentially and in parallel, the suite
rerun independently; on the development data, without a V reading: every arm reaches its first fit; the 14 stored
configurations rerun in full on the default path at `--path-jobs 8 --n-jobs 2` by the installed 0.11 and the staged
0.12 give identical prediction dumps and matching results after the comparator's declared version, hash and timing
exclusions; their path and forward fields (except timing), strict certificates, input identities and compared
summaries match the stored results, with memory peaks of at most 7.03 GiB under the 14 GB cap and no out-of-memory
kill; the V options at production dimensions on a synthetic fixture (35 stress arms, 8 x 2) peak at 7.50 GiB with no
out-of-memory event; the production session and tradeability masks agree with an independent zoneinfo computation on
2,482,715 rows; every raw tick behind the table (147,353,151) lies before the cutoff; the table rebuilt by the
reviewed builder equals the installed one in every array; every payout lies on the cent grid.

Campaign addition 2 ran on 2026-11-21 from 07:47 to 11:59 UTC (110 queue lines, 180 arms, every one complete): no side
passed both the strict certificate and the payout reading (none passed the strict certificate), so V-04 to V-09 are
KILLED and E-009 and E-010 have no survivor to read. Each arm's readings are in the per-pair ledgers. A payout-test
result is 96 to 140 MB, almost all of it per-row `price_evidence`; the repository keeps each result with that field
replaced by its SHA-256 and a `full_result` field naming the full file, archived in the lab's
`results_full/addition2/`.

`scripts/cpcv_deriv.py` mirrors `scripts/audusd_15m_cpcv_session.py`: session gate on the decision time
(`sessions.session_mask`), 6 equal-count groups of in-session decisions, all 15 pairs of groups as test paths, purge
and embargo H around each test block, training on moved in-session unpurged rows, a random 15% validation subset
(early stopping, threshold source), fit pool <= 150,000 rows, LightGBM with the repository's `mk_lgb` parameters,
threshold = validation quantile of |p − 0.5| at the coverage, side filter then first-come de-overlap (gap H), wins
need the right sign and a move, a path counts with >= 25 trades; CERTIFIED iff p10 >= 0.541 and >= 80% of counted
paths >= 0.541. The falsifier is written to the result JSON before any path is fitted. Validity exactly as the
repository certifier applies it: dataset in-session moved up-rate in [0.47, 0.53] and every path in [0.45, 0.55].
Diagnostics (not part of the rule): per-path moved AUC; always-UP / always-DOWN baselines on the same de-overlapped
decisions; a **forward walk** (train only on groups before group g, test group g, g = 2..5) guarding against
flanked-fold memorization of slow features (leakage trap #9).

`scripts/score_frozen_books.py` forward-tests the frozen books as deployed: exact models, columns, deploy coverage and
threshold via `book_runtime`, DST-correct NY session, strategy compression gate, rows with all-finite book features
(the live path fails closed otherwise); SUPPORTED iff n >= 50 and CI95-lower >= 0.541 per side.

## Venue tradeability (binding from harness cpcv_deriv 0.3, 2026-11-15)

Deriv rejects an FX Rise/Fall purchase whose expiry lands in **16:50–18:00 New York** (daily close/rollover; for 15m
the last accepted start was 16:34:40 NY and the first rejection 16:35:10 NY — `docs/DERIV_DEMO_EXECUTOR.md` (g)).
Every Deriv-feed evaluation therefore excludes decisions with start in **[16:50 − H, 18:00) NY** from training,
validation and test (`cpcv_deriv.tradeable`; 15m: [16:35, 18:00); 30m: [16:20, 18:00)). Results produced before the
filter (`e1`, `r2`, `r1`, `r1b`) are superseded by their tradeable re-runs (`e1t`, `r2t`, `r1t`, `r1bt`).

**The venue window (binding from harness cpcv_deriv 0.5, owner decision 14 of 2026-11-18).** With New York on
standard time the venue also refused every contract under five hours from 21:00:00 UTC, which is 16:00 New York:
"Trading on forex contracts with duration less than 5 hours is not available from 21:00:00 to 23:59:59" (one day,
met by the commissioning of the quote survey; section "Venue payouts", "Quote survey"). From stage 1 on, every
evaluation also excludes, from training, validation and test, the decisions under five hours that start from
21:00:00 to 23:59:59 UTC (`cpcv_deriv.venue_open`, recorded as `venue_window_rule`), with `--include-blackout` as
well; only `--july-filter` (regression against stored results) leaves them in. With New York on daylight time the
window lies after the 17:00 New York end of the session. Stored results stay as they are; look 2 of the two USDJPY
finalists binds on the starts the venue sells, and both readings are reported.

## Venue payouts (2026-11-17)

What Deriv pays for a 15-minute Rise/Fall contract is quoted per purchase and varies. The evidence is a quote archive
written on the trading server by `scripts/deriv_quote_workers.py --audit` and copied to this machine on 2026-09-28
(`/mnt/data/binary-alpha-research/next-steps/binary-algo-study/dev-logs/quote_audit/`, outside this repository;
29 non-empty files, SHA-256 of their concatenation `a59fc6f6…8046a`). Its sampler logs one Rise and one Fall proposal
at stake 1.00 per pair every 30 s for six pairs (no EURUSD lane): 1,007,892 snapshots in July 2026, of which 362,990
are fresh (quote age under 5 s) and valid, 574,578 stale and 70,324 invalid; 19 New York dates have session quotes.
Everything below is development data. The tools read an archive directory only if every `.jsonl` file in it is a
regular file named `YYYY-MM-DD.jsonl[.N]` for a day up to 2026-07-31 (the archive's are named 2026-07-02 to
2026-07-20), skip and count any quote dated at or after 2026-08-01T00:00:00Z (the archive has none), open tick files
dated up to 2026-07-31 only, and count no contract that would expire at or after that instant as settled. A file name
does not show what a file holds: the archive is taken as a development export, and the row-level skip is the check
on that.

**The venue study** `[six pairs pooled·15m]` (`scripts/venue_quote_study.py`, lab test `v1-quotestudy-jul26`,
`results/json/deriv_venue_quote_study_2026-07_result.json`; rules fixed in the tool before it read an outcome - the
result records what had been seen before that: outcome-free payout tables of this archive and the owner's July test
T92; settlement by `deriv_dataset.settle` with the decision at the quote's sample time, ties lose). 171,148 moments
have a fresh quote on both sides; 81,301 of them fall in weekday New York 08:00–16:35 and 81,278 of those, on 19
dates, settle in development.

- *Level.* In that window the mean payout is 1.789 (Rise) and 1.788 (Fall) and the mean breakeven 0.560 per side, so
  the two implied probabilities sum to 1.12. By New York hour the mean payout is about 1.80 on each side from 08:00
  to 16:00 and 1.61 (Rise) / 1.65 (Fall) in the hour from 16:00 (`results/json/deriv_venue_quote_model_v1_result.json`,
  `date_blocked_out_of_fold_by_new_york_hour`). The quote model prices a weekday × five-minute clock cell only if the
  archive has at least 30 fresh matched quotes in it; no cell does between 16:35 and 20:00 New York (20:30 on
  Tuesdays, 21:15 on Wednesdays, none after 16:35 on Fridays; `not_offered_new_york_clock_by_weekday`). From 16:35 to
  18:00 that agrees with the venue's rejection of contracts expiring in 16:50–18:00 (section "Venue tradeability").
  From 18:00 to 20:00 the tradeability filter admits decisions that the archive cannot price, and it does not show
  whether a contract was on offer then: the frxEURUSD contract list of 2026-06-03 blacks out forward starts from
  20:00:00 to 23:59:59 UTC (16:00–20:00 New York in summer; `docs/deriv_frxEURUSD_contracts_for.json`,
  `forward_starting_options`), and whether that holds for a purchase at the current price, and how either window
  moves when New York leaves daylight saving, is not on disk; the quote survey below is to show it (owner
  decision 9). Its commissioning met the winter close once, on 2026-11-17 ("Quote survey" below; open decision
  14).
- *The skew between the two sides follows the price path and fails its forecast test.* Among session quotes with
  unequal payouts and a non-zero past move, the side Deriv pays less (the "favoured" side) has the sign of the past
  900 s move only 0.154 of the time (300 s: 0.206, 60 s: 0.363): in 0.846 of them the lower-paid side is the one that
  fades the last 15 minutes. The lower-paid side is paid 1.73 on average and the higher-paid side 1.85. As a forecast
  the skew fails its registered test: AUC of the implied probability of Rise for a rise, among outcomes that moved,
  0.5091, date-cluster CI95 [0.4874, 0.5343] (K1 KILLED; an interval that covers 0.50 does not show that the skew
  carries no information). The favoured side won 0.4985 against an implied 0.5161 (K3 NOT CALIBRATED).
- *None of the four registered quote-only policies pays* (K2 SUPPORTED): expected value per unit staked of always
  buying the favoured side −0.138 [−0.164, −0.114], the other side −0.108 [−0.137, −0.078], Rise −0.112, Fall −0.134.
  Where the two payouts differ most (0.18 or more) the better-paid side won 0.4881 at a mean payout of 1.90 (−0.072
  [−0.154, +0.007]) and the other 0.4927 at 1.69 (−0.170).
- *The quote can be rebuilt from the price path* (B RECONSTRUCTIBLE): out of fold on date blocks, a model of the
  pair's own ticks and the clock explains 0.99 of the variance of the skew and 0.95 of the overround, and lands within
  0.02 of the quoted payout for 0.91 of quotes; 0.90 of the skew model's gain comes from one feature, the position of
  the price in its trailing 900 s range.
- *The books run in July selected the lower-paid side.* Of the demo executor's 1,492 selected signals
  (`proposal_selected` events, not purchase confirmations), 821 have a quote within 30 s; the selected side was the
  lower-paid one in 0.949 of them (own payout 1.73, opposite 1.86; no outcomes used).

**The quote model** (`scripts/venue_quote_model.py`, lab test `v2-quotemodel-jul26`,
`results/json/deriv_venue_quote_model_v1_result.json`; model files in the lab at `cache/venue_quote_model_v1/`,
checksums in the result). Two LightGBM regressors, skew and overround, fitted on the 168,335 fresh matched weekday
quotes with no pair identity among the features, so that a pair without a quote lane can be priced. Date-blocked out
of fold on session quotes: R² of the skew 0.978, of the overround 0.939, payout within 0.02 for 0.89 of quotes and
within 0.05 for 0.986, mean payout within 0.001 of the quoted mean. Leaving one pair out: R² of the skew 0.967 to
0.990, favoured side named correctly 0.992 to 0.997, mean payout off by at most 0.0085. Its weakest cell is the hour
from 16:00 New York (R² of the skew 0.83 and of the overround −1.52, payout within 0.02 for about two thirds of
quotes, mean payout 0.003 to 0.004 too high).

**The payout-aware reading** (`scripts/analyze_payout_aware.py`, lab runner `tools/run_payout.sh`). A recorded
15-minute candidate is re-run with `--dump-preds`; its trades are selected with the harness's own rule (side,
confidence at or above the path's validation threshold, first-come de-overlap), and the tool checks that their count
and win rate equal the harness's and the recorded result's on every path - a necessary check, not a comparison of
trade identities. Each trade is priced with the payout the quote model reconstructs for its side at the decision; a
trade whose weekday × 5-minute clock cell the model does not price (fewer than 30 fresh matched quotes in the archive)
is left out and counted, which is not a record that no contract was on offer. Per path: expected value per unit
staked = mean(win × payout) − 1. Reading, fixed in the tool before a dump is opened: PAYOUT-CLEARED iff at least 12 of
the 15 paths have 25 or more priced trades, the expected value is above 0 on at least 12 of them and the 10th
percentile of their expected values is at least 0. It is an estimate, not a venue record and not a certificate, and
rests on three assumptions that nothing on disk can check: (1) July's pricing rule held on the other development
dates; (2) the daily pattern (lower payouts in the hour from 16:00 New York, no priced cell after 16:35) follows New
York time in winter — the tool also reports the reading with the pattern held at July's UTC times instead; (3) EURUSD,
which has no quotes in the archive, is priced by the other six pairs' rule. The 30-minute keys cannot be priced: the
archive holds 15-minute quotes only. A side whose trades do not reproduce on all 15 paths is reported as not readable.

Fourteen stored 15-minute candidates were read this way, both sides of each: first one candidate per pair and two
for USDJPY (lab tests `a16pay` to `a23pay`), then the leader of every key side those had not covered (`a24pay` to
`a29pay`). Two side leaders cannot be read: GBPUSD DOWN `r4fixldn` (a rule harness that writes no prediction dump)
and USDCAD DOWN `e36aci` (an adaptive threshold the tool does not replay). Of the 28 sides, 27 are NOT CLEARED AT THE
QUOTED PAYOUT and one is PAYOUT-CLEARED: `c2nysabs` `[USDJPY·15m·UP]` (`results/USDJPY_RESULTS.md`). That reading
is a development-data estimate of a candidate picked from the whole search and is not a certificate: `c2nysabs` is
not one of the registered holdout finalists and nothing here is scored on holdout data. Per-key readings are in
`results/<PAIR>_RESULTS.md` (DERIV-FEED notes, "Payout-aware reading"); their averages are unweighted means over the
counted paths, and their trade totals count a decision once for each path it sits in.

**Tool builds.** The study, the quote model and the fourteen readings above were produced by build 0.1 of the three
tools (commit `282718c`). Build 0.2 rewrites no stored result and changes none of the fourteen readings; it adds
refusals and one counting rule. The reading tool reports a side as NOT READABLE unless its frozen trades reproduce the
harness result and the recorded candidate on every path, each of which must hold the 15 CPCV paths, each once and no
other. It refuses a `--last` after 2026-07-31, a horizon other than 15 minutes, an adaptive-threshold run, a dump
without those 15 paths, any tick, decision or contract expiry at or after the cutoff, and an output file that exists
(it writes through the file it created and stops if the path no longer names that file). It counts a path on its
priced trades alone, as the registered reading is worded; 0.1 also required a priced always-side decision on the path,
which all 348 counted paths of the fourteen readings have. The study refuses an archive directory as described above,
runs its LightGBM fits with the deterministic setting and names the `corr_skew_with_returns` keys `z_*`; `payouts()`
of the quote model refuses a tick or decision time that is not a finite time before the cutoff.
`scripts/update_records.py` renders readings of both builds, prints no number of a NOT READABLE side and stops unless
each side holds the 15 CPCV paths, each once.

Regression before the swap (lab test `x-regress-venue-02e`, 3,120 s, 104 checks, none failed): on fresh harness runs
with the recorded arguments, the 0.2 reading tool gives `sides`, `quote_model` and `decisions_priced` equal to the
stored reading for 14 of 14; two runs of study 0.2 are equal to each other and to the stored 0.1 result outside its
part B, and inside part B one fitted number differs, by 3.99e-07; the model build gives both model files with the
stored checksums; every refusal and NOT READABLE case fires. Four independent read-only reviews preceded the swap: the
first two ended in reject, the last two in approve with revisions, with minor findings only.

Two facts about build 0.1 found on the way. Its study is not bit-reproducible: a re-run of its fit code differed from
the stored result in two fitted numbers of part B at the seventh decimal (lab test `x-regress-venue-02`), with no
verdict changed. Its reading tool imported `cpcv_deriv` first, which puts this repository's `scripts/` ahead of the
lab's tool directory on the import path, so its other modules came from `scripts/` whenever a file of that name
existed there. The lab copies were last modified before the first reading started; the `scripts/` copies of the three
tools were created while the readings ran, were byte-identical to the lab copies and stayed unmodified until build
0.2 replaced them; and build 0.2, which imports `cpcv_deriv` last, reproduces all fourteen readings.

**What follows for the program.** 0.541 is about the breakeven of the higher-paid side only (mean payout 1.846, the
breakeven of which is 0.542). The lower-paid side is paid 1.73 on average (breakeven 0.578), and in 0.85 of quotes it
is the side that fades the last 15 minutes; a trade from 16:00 to 16:35 New York is paid about 1.63 (0.613). A win
rate is therefore not comparable across candidates that buy different sides of the skew, and the quantity to
maximise is the expected value at the quoted payout. The 0.541 path rule stays the certificate of record (it is the
goal's). Since owner decision 5 (2026-11-17) a deploy recommendation also needs PAYOUT-CLEARED of the payout-aware
reading, and every run reports both.

**Venue-price tests** (candidates raised by this evidence after discovery round 6 was recorded; none is
pre-registered or run, each adds to the search-wide multiple-testing count, and none is in the round-6 matrix counts;
the last column is where each stands after the owner's answers of 2026-11-17):

| id | test | status |
|---|---|---|
| V-03 | The harness reports the payout-aware reading beside the 0.541 rule for every 15-minute run (no new fit) | owner decision 5: every run reports both |
| V-04 | Selection by expected value: calibrate the probability on the validation block, trade the side whose probability × reconstructed payout − 1 is highest, threshold = validation quantile at the coverage; compare with confidence-ranked selection at equal coverage | released by owner decision 8, after stage 1 |
| V-05 | The reconstructed skew, overround and own-side payouts as model inputs, so a model can learn where the price paid is wrong | released by owner decision 8, after stage 1 |
| V-06 | Profit-shaped training: weights or targets built from win × payout − 1 per side instead of the sign | released by owner decision 8, after stage 1 |
| V-07 | Better-paid-side specialist: the label is whether the better-paid side wins, on decisions where the two payouts differ by 0.05 or more | released by owner decision 8, after stage 1 |
| V-08 | The last New York hour (16:00–16:35) dropped from training and evaluation; re-read of stored candidates without it | released by owner decision 8, after stage 1 |
| V-09 | A payout floor chosen on validation (1.75, 1.80 or 1.85) as a gate on the trades of stored models | released by owner decision 8, after stage 1 |
| V-10 | Rise/Fall Equal contracts (if a tie wins, as the name says and the contract list does not state; tie share 0.019 in the study's window): needs their quotes and tie rule | quotes: the quote survey; the tie rule stays unverified without a contract record (open decision 9) |
| V-11 | 30-, 60- and 120-minute quotes, to price the 30-minute keys and longer horizons | the quote survey, which also takes 240 minutes |
| V-12 | A quote sample taken now on all seven pairs: tests whether July's rule still holds and which clock the daily pattern follows in winter | the quote survey; its reading needs a procedure pre-registered for it |
| V-13 | The server's quotes after 2026-07-31, to price holdout-window trades at a registered look only | not decided (open decision 9), and the holdout register |

Cluster `C-075` of the round-6 record ("reject variable-odds decorrelation losses for the fixed-payout target") rests
on a fixed payout; with a quoted payout that premise does not hold, and V-04 and V-06 take its place.

**Quote survey** (owner decisions 9 and 10 of 2026-11-17; `scripts/deriv_quote_survey.py`, build
`deriv_quote_survey/0.7`; its rows and README are in `/mnt/data/deriv/quote_survey_2026-11/`, outside this
repository). One public connection without a login. Every API request the process sends leaves through one gate at
the socket. The gate passes three kinds of request, each with a fixed set of fields (a price request for CALL, PUT,
CALLE or PUTE at a stake of 1, with or without a subscription; a contract list; the trading times), and stops the
process before anything else is sent. Requests leave one at a time and no sooner than 2.5 s after the one before: at
most 24 a minute, the pace of the tick backfill, with nothing saved up and no exemption for lane subscriptions or
metadata. The pace holds from one process to the next: a process sends its first request no sooner than 2.5 s after
it took the connection lock, and at its end it keeps the lock until its next request could have left. No request is
let through once the survey is over (a request let through before the end can still leave after it if the process is
held up before the socket sends it, or the connection holds it back). It has two ends, the same moment on two
clocks: the fixed end time by the wall clock, and a reading of the boot clock, which goes on through a suspension
and cannot be set. Both are in one record in the survey directory (`survey_record.json`), which is made once, before
the first process is started, and both are on the command line of every process, so neither a wall clock that is set
back, nor a process that replaces another, nor a later start by hand makes the survey run longer. A row that holds
what the venue said (a quote, a contract list, the trading times, or the refusal of one of them) gets its time at
the moment it is judged against both ends, and none has a time at or after the end; a diagnostic event row (a failed
resubscription, a stream error) is not held to the end and can carry the venue's error text after it. Nothing leaves
for 75 s after the venue rejected a request as too frequent: the rest begins as the rejection is read, whatever it
answers. For at most seven days (the record holds the first start and the end; an end more than seven days ahead is
refused) it records:

- `quote_snapshot`: the 15-minute Rise and Fall quote of all seven pairs at stake 1.00, as proposal subscriptions
  sampled every 30 s by the code that wrote the July archive, so the two samples compare row for row (V-12) and
  EURUSD gets the lane the archive lacks. The sampler reads memory only and keeps its schedule whatever the network
  does; a row repeats the lane's last quote, and `quote_age_ms` says how old that quote is;
- `quote_poll`: unsubscribed requests, the two sides of a contract one after the other, for Rise/Fall and Rise/Fall
  Equal at 15, 30, 60, 120 and 240 minutes on every pair at stake 1.00 (V-10, V-11 and the lengths of owner
  decision 10). A cycle is 70 such units and takes 350 s; the first cycle of a process takes about 385 s, because
  it also subscribes the 14 lanes, and the one after it 370 s, because the eight metadata requests come before it;
- `contracts_for` of each pair and `trading_times`, after the first cycle of a process and then every six hours.

A row is the record of an outcome: a request that was in flight when a process was killed has none. The count of
the requests that left, and the smallest time between two of them, are the gate's own figures in the state rows.

One connection, never repaired. A process connects once. It ends with exit code 1 when the connection cannot be
opened or is lost, when a subscription request ends without a clear answer (the venue may then hold a stream that
nothing reads), when three requests in a row get no answer, or when a lane is dead: it has had no update for 300 s
although the poll that has just priced its contract shows a later tick. A lane in a market without ticks is quiet,
not dead. The rule is a heuristic that rests on a live lane getting an update with every tick. In a ten-minute run
with the market open (2026-11-17, 20:48 to 20:58 UTC) each of the 14 lanes had one every second, 5,205 of 7,833 of
them without a change in spot, ask or payout; other hours were not measured. systemd starts a new process 90 s
after an exit with code 1, and that process subscribes every lane afresh. A lane is subscribed when a poll has
priced its contract, and not before. A cycle without one priced side (the market is closed) switches to one unit a
minute, going through the ten kinds of contract and the pairs in turn, until a side is priced again. The lanes are
not checked while their contract is not priced, so a reopening can cost one restart. The 15-minute quote at stakes
10 and 50 is not in the owner's option: the tool does not have it and refuses any stake other than 1 (decision 9
below).

One connection to Deriv at a time. The survey takes `/mnt/data/deriv/.connection.lock` itself, once it has checked
its arguments and that its end time has not passed, and holds it until its process ends. The tick backfill service
and the tick downloader take the same file: the downloader from version 1.5 also when it is started by hand, and
from version 1.6 whatever `--data-dir` it writes. No option of any of the three names another lock, and each ends
with exit code 75 while another holds it. The survey runs as a transient systemd unit that starts it again after
90 s on exit code 75 or 1 and not on 0 (the survey is over, a stop request) or 2 (a command line that cannot
work). Both ends are on the unit's command line, so no restart extends the survey. A second transient unit, a
timer on systemd's monotonic clock, stops the survey's unit 300 s after the earlier of the two ends, as a further
line. A script in the survey directory (`start/start_survey.sh`, with one helper) is the only way the survey is
started. It takes both ends from the record, and only when every start receipt and every start row in the
directory is of that record (a receipt of each boot's reading is written before the record holds it, and a
boot that a receipt has and the record lacks is taken back from that receipt); holds the
connection lock itself for 90 s before it starts anything, which is longer than the rest of 75 s that a killed
process may have left unfinished, and then looks at all its conditions again, the checkout and the launcher
among them; starts the limit, at a moment of the monotonic clock that it fixed before, and then the survey with
a nonce of this start in its note; and stops both again when the start row with that nonce, the checkout, the
launcher, the timer or the lock is not as intended. The tick backfill waits until the survey has ended, and
then for its own follow-up (below); the
archive's last tick day is 2026-11-13. The limits that remain are in the survey's README: a suspended machine
stops the survey for as long as it is suspended; a restart of the machine ends both units, and the survey is then
started again with the same script, which takes the end from the record and a reading of the new boot's clock for
it, and only from a wall clock that the system reports as synchronized, so that across a restart of the machine
the end is as good as the wall clock; a link that stalls, or a change of the machine's default route, ends a
process, and the next one starts 90 s later; a process that is killed cannot keep the lock through a rest, which
the restart delay of 90 s covers; and a rate-limit rejection that the venue sent and the process never read is
unknown to it.

The week lies after the development window. Its usage rule is the owner's: payout levels and availability only; no
candidate is scored on those dates and nothing is selected or tuned on them. A reading of the sample needs a
procedure pre-registered for it; until then only operational checks are made (row counts, error codes, latency).
`venue_quote_study.py` refuses the survey directory as it stands, its files being dated after 2026-07-31.

Reviews. Six builds, and then the start files of the last in ten more rounds, went to independent read-only
reviewers, each before any commit. Build 0.1 was rejected with
ten findings. The blocking one: polls, lane repairs, metadata and reconnects shared no request budget (46 requests
possible in the first minute, and 1,400 requests over 100 reconnects in the reviewer's in-memory probe). Build 0.2
put a budget and an allowlist at the socket and was rejected by both of its two reviewers, with sixteen findings
between them. The blocking one, found by both: the budget let two requests be saved up and sent the
resubscriptions of a new connection at once, charging them afterwards, so that 25 requests left in under a minute
of ordinary running and 36 in a minute around reconnects, and it knew no pause after a rate-limit rejection.
Build 0.3 was rejected by one of its two reviewers and approved with revisions by the other, with fifteen findings
between them, all of which held against the code. The two blocking ones: an option let a caller name another lock
file, so that two tools could each hold a lock; and the end of the run was read from the wall clock alone, so that
a clock set back extended it. The others of weight: neither the pace nor the rest after a rate-limit rejection
carried over from one process to the next; a rate-limit rejection that arrived after its request had timed out was
not seen; a quiet lane was taken for a dead one; an answer that arrived after the end could be stored as a quote;
and the README let a missing row be read as a request that was not made. Build 0.4 was rejected by both of its
two reviewers, with ten findings between them, all of which held against the code. The blocking one, found by
both: the limit on the boot clock began anew with every process, so that after the wall clock was set back a
process that replaced the first ran past the end. The others on the survey's side: a stop could erase a
rate-limit rejection that had already been received; a sample of 14 rows could cross the end; the two clock
readings behind the limit were not taken together; an answer in the instant of its timeout was kept without end;
the wait at the end of a run did not count the writing of the last row; and three statements of the README said
more than the code or the evidence did. Build 0.5 put both ends on the command line of every process and was
rejected by both of its two reviewers, with fourteen findings between them, all of which held against the code.
The blocking one, found by both: the start script took a new reading of the boot clock at every start, so that
after the wall clock was set back a later start by hand gave the survey that much more time. The others of
weight: a priced row could carry a time after the end, because the end was looked at before the row's time was
taken; a torn start row made the check after a start fail, which stopped a healthy survey; a start by hand a
minute after a killed process could break that process's rest; and the start script had no check of its own.
Build 0.6 is the rework: the record, a row's time from the gate, the 90 s under the lock, and a rehearsal of the
start script. The author's own reading of it found one kind of row that the rework had left out (a contract list
that the venue refused was written with the writer's time); build 0.7 is build 0.6 with that put right, and is
what is described above. One finding of the fifth review is declined: the test for a rate-limit rejection is the
tick downloader's and goes by the text of the error, so an error that only reads like one starts a rest of 75 s.
It errs toward resting, the row keeps the venue's code and text, and the test changes for all tools at once in
the follow-up below. One finding of the third review stays declined: importing the quote helpers imports
modelling code that makes a directory before the arguments are checked, and the shared modules are not changed
here. Build 0.7 was rejected by both of its two reviewers, with twelve findings between them, all of which held
against the code and none of which needed a change of the survey file: the blocking one, found by both, was that the
start helper took a record of another survey although the start rows in the directory named this one, which could
have given the survey more than seven days. Two of its findings are declined with their conditions written into the
README: a rest that a rate-limit rejection sets between a request's turn and its leaving, which cannot happen in the
survey's process while its interpreter (Python 3.12.3) and the shared client are unchanged, and a start row later
than 30 s, which undoes the start. The start files then went through ten more rounds. The seventh review (ten
findings) found that a boot whose start ended before its start row, a directory whose only start row was torn, and a
boot entry added by hand were bound by nothing but the record: start receipts written before the record, a nonce for
every start, and the limit's moment on the monotonic clock followed. The eighth (nine findings) found that a boot
taken back from its receipt lost the receipt's time, that a receipt cut before its newline could be followed by a
differing one, and that a row file cut and grown again hid the start row: receipts' times are kept and counted, a
receipt without its newline is completed, the start row is found by the start's nonce and the process's number in
whole reads within 30 s, and a rule for the week keeps the loaded code from being changed and put back. The ninth
(six findings) found that the clock check, the survey's reading of the end and the receipt's time were not one
reading of the clocks, so that a wall clock set back in between could, through a stopped start and a start on
another boot, end the survey late, and that a receipt could be relied on before it was synced: the three now share
one reading of the clocks, a new reading must match it, the receipts are synced before anything is chosen, and the
look at the start row is stopped after 40 s. The tenth (four findings, found by both reviewers) found that a reading
of the survey's up to 2 s later than that one reading of the clocks was still kept, that a retry could rely on a
record that was not synced, and that after a failed check the units were stopped only after other checks without a
bound: the stored reading is now never later than the end by the checked clocks, the record is synced before a start
relies on it, and the first failed check after the start stops both units at once. The eleventh (five findings)
found that the times of the clock checks were written to the second, so that a wall clock less than a second behind
a check could pass, that the cut-down end was computed in floats, and that not every look after the start was
bounded as a whole or had its status checked: the times are kept to the microsecond, the end is computed exactly,
every look after the start is bounded as a whole with a kill after its time, a failed look undoes the start, and the
record is written whole or not at all; a first start that stops between its receipt and its record stays a repair by
hand. The twelfth (four findings, found by both reviewers) found that a first start that stopped after it linked the
record left a second name through which a later write could empty it, that a survey reading earlier than the checked
end was kept, that the journal and the making of the units were not checked like the other looks, and that across a
restart the end rests on the synchronized wall clock: the record is written into a new file every time, the stored
end is always the end by the checked clocks, the making of the units is bounded and a doubtful one undone with the
limit's timer kept until the survey's unit is seen stopped, and the journal is a look like the others; the wall
clock across a restart stays the stated limit. The thirteenth (two findings, found by both reviewers, who both
approved with revisions) found that a later boot's end on its clock can be up to about 0.051 s later than an earlier
boot's, though no request is let through after the end, and that two comments still said that the stored end is
taken from the survey: the comments are corrected, and the difference between boots is declined and stated in the
README. The fourteenth (two findings, found by both reviewers, who both approved with revisions) found that the
precision of the end on a later boot was stated too tightly and that the output of the checks on the earlier helper
lacked that helper: both are corrected. The fifteenth and sixteenth, of one reviewer each and on words and evidence
only, found that a probe did not show all it was said to, that the README said nothing leaves once the survey is
over where a request let through before the end can leave after it, and that diagnostic event rows can carry the
venue's error text after the end: the probe is made decisive, and the README says what the gate guarantees and
states the rest as limits. One weakness stays open and is not the survey's to fix: the shared quote parser takes a
payout of infinity for a price (`docs/DERIV_DEMO_EXECUTOR.md`, under the parity re-check rule); the survey stores
such a quote as `non_finite_quote`.

Deferred, with a rule. Two findings of the fourth review are on the side of the tick downloader and the backfill
service (archive tools 1.6). The downloader's `time` request is outside its pace (25 to 26 requests in a rolling
minute when it takes over from a survey), it accepts a pace of up to 28 a minute, and it does not keep the lock
through its own pause after a rate-limit rejection; and two downloaders that inherit one lock descriptor from a
parent would both be admitted (no shipped path starts two). Neither can occur as long as neither tool is
started. That rule is what holds, not the lock: a survey process gives the lock back when it ends, and the next
one takes it 90 s later. From one survey process to the next 24 a minute holds. **Neither the tick downloader
nor the backfill service is started again before one owner of connection admission for the archive tools is
built and reviewed**: the time of the last request and the time before which nothing may leave kept under the
connection lock, every request of the downloader paced, 24 a minute for every tool, no borrowed lock descriptor,
and a rate-limit rejection told by the venue's code before its text. That follow-up comes before the next tick
top-up. Until then, by hand: another tool no sooner than 90 seconds after one has ended, and no sooner than 15
minutes after a downloader that was rate-limited.

Checks. `--smoke` runs whole surveys on a virtual clock against an in-memory venue, in a process that can reach
neither the network nor the archive's lock file: 92 checks. Each of 114 deliberate breaks of the script, one at a
time, fails the check it is paired with. The launcher's check has 27 checks; it runs the checkout's survey inside
a network namespace without a route and a mount namespace in which the archive directory is an empty stand-in,
and refuses to run it anywhere else. Twenty-three broken launchers, surveys and places each fail it. The backfill
service's suite has 296 checks; six broken variants of the tools' lock handling each fail it, and a copy of the
suite that forgets its fixture lock is stopped by the suite's guard on the archive's lock. Under systemd, with
stand-ins: the unit's four exit codes; the limit timer stopping a running unit and a unit between two starts; and
the start script itself in 61 cases (the conditions under which it starts nothing, also when the checkout, the
launcher or the commit changes during its wait; a first and a later start; a start after the wall clock was set
back and one after a restart of the machine; a torn start row, and start rows written around a wall clock that
was set back; a unit that does not start; records and ends that cannot be started, among them a record of
another directory, one of another survey, and records put right by hand after a start that ended before its
start row; and a start row, a survey file, a checkout that git cannot read, a timer or a lock that is not as
intended, a start row that comes late, a look at the start row, the checkout or the limit that hangs, a query
of the service manager that fails, a lock or a journal that cannot be looked at, or a survey unit whose making
fails or does not end, after which nothing of the survey runs; a survey unit that cannot be stopped, whose
stop does not end or whose state cannot be seen, which keeps its limit timer; and a wall clock set back before
the survey's reading of the end, which starts nothing).
Twenty-nine checks of the start helper run without a service manager, each check added after the ninth to
twelfth reviews failing on a helper that lacks what it checks; the same rehearsal on a script that takes the survey
file's checksum after the launch fails the one case that is to catch that.

An unplanned run. When the deliberate breaks of build 0.2 were first run, the break that removes the lock let the
smoke go on into the survey itself: 2026-11-17 16:38:18 to 16:40:39 UTC on the public endpoint, one connection
without a login, 58 requests in 141.6 s (the survey's pace) and 44 of 44 polled sides priced, while no tick
download was running. That broke the rule that checks use no network. Since then the smoke calls nothing that can
start the survey and its process refuses every name lookup, every connection and the archive's lock file, which a
check holds in place; every deliberate break and every broken variant runs with neither a network nor the archive
directory; and the launcher's check runs the survey only in such a place. The rows are kept with the commissioning
files.

Trials of builds 0.6 and 0.7 on the public endpoint and on the archive's lock file, 2026-11-17 23:36 to 2026-11-18
00:59 UTC: the survey as a transient unit with the properties of the real one, with a record, the limit unit and the
start helper's checks, and with a kill, a stop and a start by hand on the way (the driver, its output and
operational readings of the rows: `commissioning_2026-11-17/trial_0.6/`, `trial_0.7_stopped_early/` and `trial_0.7/`
in the survey directory). Build 0.6 ran as six processes that wrote 1,635 rows, build 0.7 as four that wrote 761. In
both, the last process ended by itself at the end with exit code 0, a process started after the end sent nothing,
and the limit found nothing left to stop. Every row of a quote, a contract list or the trading times has a time
before the end (1,552 and 705 rows). No request was rejected as too frequent, no two requests were less than 2.5 s
apart, and at most 24 polls left in any 60 s. A killed process was replaced 93.5 s and 91.2 s after the kill. The
trial of build 0.6 ran through the end of the venue's daily close (below). Not seen in any trial: a process that is
in closed mode when the venue reopens, and lanes that were subscribed before a close.

Two things went wrong in the trials, neither in the survey. The author's driver started a process by hand 2.8 s
after it had stopped one, against the rule of 90 s between tools (the stopped process had ended in order,
without a rejection and with under 0.05 s of its own wait left, and a new process waits 2.5 s before its first
request: the venue was not asked faster than the pace). A first trial of
build 0.7 with the same driver was stopped by hand after four and a half minutes; the driver was corrected and
the trial run again, with 92.3 s at that step. And from 23:53:43 UTC the machine was on a wireless link on which,
every two to twelve minutes, requests had no answer for 15 to 30 s: of the nine processes that ran on it, two
ended for a subscription request without an answer and one could not open its connection, and each was replaced
after 90 s. From 00:48:46 UTC a wired network was the machine's default route; in the one process that ran on
it none of the 68 polls timed out, and no answer took longer than 0.6 s. With fourteen lanes the connection
received about 10 kB a second: about 0.9 GB in 24 hours of open market.

Commissioning of build 0.4 on the public endpoint and on the archive's lock file, 2026-11-17 20:48:48 to 21:06:51
UTC: two processes one after the other, of ten and of eight minutes (readings and check outputs:
`commissioning_2026-11-17/` in the survey directory, with a README). Both ended with exit code 0 at their end
time, each on one connection, without a rate-limit rejection or a late answer. The gate counted 239 and 191
requests (217 and 169 polls, and in each 14 lane subscriptions and 8 metadata requests) and measured no two less
than 2.5 s apart. The first cycle took 385.5 s and 385.2 s. The second process wrote its start row 2.4 s after
the last row of the first and sent its first request 4.9 s after it. The largest resident memory was 206,040 kB.
A wrapper counted the stream updates of the first process (the figures above). The second ran through the
venue's daily close (below): its lanes were silent for the last seven minutes, no poll priced their contract,
and it ended at its end time.

Build 0.3 had been run the same way from 18:57:03 to 19:07:00 UTC (exit code 0 at the end time, 7,837 stream
updates over the 14 lanes, the first cycle of 70 units in 382.9 s with 140 of 140 sides priced, 239 requests),
and build 0.2 from 17:03:48 to 17:11:17 UTC; a second start of the survey and a start of the tick backfill
service, both tried during that run, ended with exit code 75, and the refused start wrote no row.

Build 0.1 had been run from 15:18:56 to 15:27:57 UTC: one cycle of 84 units in 454 s with 154 of 168 sides priced.
The 14 unpriced sides were a stake-100 rung, refused with "Minimum stake of 0.50 and maximum payout of 100.00".
What that run shows about the venue, with what the later runs add:

- with the market open, Deriv quoted both contract families at all five lengths on all seven pairs, EURUSD
  included, and every priced
  contract ran exactly its length from `date_start` (182 of 182 priced rows of the build 0.1 run; 158 of 158,
  217 of 217 and 154 of 154 of the three later ones);
- the venue sells no contract under five hours for three hours a day, and says so. On 2026-11-17, with New York
  on standard time, every polled contract was refused from 21:00:03 UTC until that run ended at 21:06:49 (all
  five lengths, both families, all seven pairs) with "Trading on forex contracts with duration less than 5 hours
  is not available from 21:00:00 to 23:59:59". From 20:51:46 the 60- and 120-minute contracts had been refused
  with "Trading is not available from 21:50:00 to 23:00:00.", their expiry falling in that window, while the
  15-, 30- and 240-minute ones were priced until 20:59:55. The second text is the rollover blackout of "Venue
  tradeability" one hour later by UTC: the same New York time, 16:50–18:00. The first begins at 16:00 New York
  on that day, inside the 08:00–17:00 session and 35 minutes before the first start that the tradeability
  filter excludes for a 15-minute contract. It does not follow New York time: the July archive has priced
  quotes from 16:00 to 16:35 New York. If it is fixed by UTC, it explains why that archive prices nothing from
  18:00 to 20:00 New York, the question left open above; the texts do not name their clock. The trial of build
  0.6 ran through the end of that window the same night: the last of 253 refusals at 23:59:57 UTC, the first
  priced poll at 00:00:00.377 UTC on 2026-11-18, and no refusal after it. This is one day. The week's refusal
  rows are to show when the window holds, and what follows for the filter is with the owner (open decision 14);
- `trading_times` is answered on this endpoint and gives the seven pairs one schedule: open 00:00:00 to 23:59:59
  from Monday to Friday, an event "Closes early (at 20:55)" on "Fridays", and the holidays 2026-12-25 and
  2027-01-01. The answer does not name its clock;
- `contracts_for` lists CALL, PUT, CALLE and PUTE for every pair as intraday contracts of 15 minutes to one day (and
  daily ones of 1 to 365 days). Its entries carry no forward-start field, unlike the 2026-06-03 list cited above, so
  the question of the 18:00–20:00 New York window stays with the week's quotes. NZDUSD is classed under minor pairs
  and lists these four contract types only (8 entries against 20 for each other pair);
- at stake 1.00 no ask or payout in the rows of the build 0.2, 0.3 and 0.4 runs has more than two decimals. That
  is the resolution that was seen, not a rounding rule. At a payout of 1.85 one cent is about 0.29 percentage
  points of breakeven: the breakeven of a single row is known to about ±0.15 points if the venue rounds to the
  nearest cent, which is an assumption, and to within 0.29 points if it rounds in one direction;
- nine minutes are not a payout finding. The reading of the build 0.1 run printed payout levels before any
  procedure for them was registered (15-minute Rise/Fall 1.69 to 1.92 with a median of 1.82; Rise/Fall at the four
  longer lengths 1.82 on both sides in all 56 rows; the Rise/Fall Equal means are in the same output). They are
  recorded as what the tool wrote, and nothing is concluded from them. The readings made since print no quote
  value.

## Where the incumbents' "NY" edges came from (2026-11-15)

The Dukascopy-derived stores were stamped true UTC − 5 h before 2025-08-22, so `session_mask(ts, 'ny')` on them
selected **true New York 13:00–22:00** (all year: the shift is constant in UTC, the gate converts with DST). Scoring the
frozen books on Deriv features built on that training clock (`deriv_features_b239.py --clock-shift-h=-5`; only clock
features and 4h bar boundaries move) in true 13:00–22:00 ET gives very high win rates — but a per-trade audit
(`audit_trades.py`) shows most of them come from decisions inside the untradeable rollover blackout, where the feed's
behavior is predictable but no contract can be bought. On tradeable decisions only, a smaller edge remains for some
books, concentrated in the NY afternoon (13:00–16:35). Per-key numbers: the DERIV-FEED PROGRAM sections of
`results/<PAIR>_RESULTS.md` (R1b, R1bt) and `results/json/deriv_audit001_r1b_tradeable_result.json`.
Generic lesson (a new mirage class): **an edge measured across the daily rollover is not tradeable on Deriv**; any
session-gated certification must exclude the venue's purchase blackout before it is believed.

## Independent foundation review (2026-11-15) and fixes

A read-only Codex review of the dataset, settlement, CPCV mirror and scorer found no feature look-ahead and confirmed
settlement matches `wc_ret`; it reproduced fidelity defects that were fixed in `cpcv_deriv 0.4` (with `cpcv_deriv_x
0.3`, `cpcv_deriv_pool 0.3`, `holdout_eval 0.2`, `score_frozen_books 0.4`): verdicts now aggregate unrounded path win
rates (rounding could have counted a 0.54098 path as clearing 0.541); the subsampled fit pool keeps the reference's
sampled order (no sort); an invalid run certifies nothing in any field; feature groups (`own`, `noclock`) understand
every schema; `settle` requires a finite return; the frozen-book scorer applies the runtime's `15m_bb_width`
compression column by default. A regression re-ran all 15 E1 USDJPY paths with 0.4 and reproduced every per-path value.
Documented, not changed: research features use the full history while the live builder keeps 14,000 minutes (EMA
state differs slightly — a deployment-parity item); the de-overlapped side streams are the repository's evaluation
discipline, not a replay of the live executor's concurrency; v0.1 cross-pair staleness measures bar age, not tick age.

## Deriv history depth (data ceiling)

Deriv serves tick history for about **365 days** (archive README `/mnt/data/deriv/README.md`: on 2026-11-14, Friday
2025-11-14 18:00 UTC was no longer served, Monday 2025-11-17 00:00 UTC was). The "retention >= 26.5 years" of
`scripts/deriv_api_probe.py` probe (d) is an artifact; the mechanism and the corrected reading are in
`docs/DERIV_DEMO_EXECUTOR.md` (d). The lab archive (from 2025-08-11) is therefore the maximum Deriv-only history; it
grows only forward: about 12 months of DEV and about 15 months across DEV and the holdout. Whether this short history
explains the null results in hours where 10-year frozen books still score on the Deriv feed (R1bt; per-key results
files) is a hypothesis that no experiment here has isolated.

## Holdout discipline (registered 2026-11-15, before any holdout data is opened)

Every DEV-window variant tried for a key belongs to that key's search family (all logged in the lab registry). At most
**two finalized candidates per key** are opened on the holdout, chosen on DEV evidence only (CPCV verdict, forward walk,
no-clock ablation) and named in the key's sweep ledger before the holdout is scored. Reading per candidate
(`holdout_eval.py`): PRIMARY = walk-forward monthly refit (train on everything before each holdout month, purged),
CONTEXT = one model frozen at the end of DEV. As registered before owner decision 6 (which now governs the opened keys,
below), a side was SOTA-eligible iff the PRIMARY reading had n >= 50, it passed the Holm step-down across the key's
finalists (one-sided family alpha 0.025 on `holdout_eval.py` `p_boot_le_breakeven`: the j-th smallest of k passes iff it
and every smaller one are <= 0.025 / (k - j + 1), so its CI95 lower bound is >= 0.541 too), its point win rate beats
every incumbent book of the key scored on the same window as deployed, and - for a key under owner decision 1 - its
drift-matched excess passes. Then the full per-fold-refit CPCV at the operating gate certifies it. (Holm replaced the
first registration's single-step Bonferroni interval at 2026-11-15 13:21 UTC, before any holdout data was read; lab
`holdout/REGISTER.md`. `holdout_eval.py` still reports the Bonferroni reading as `bonferroni_context_eligible`, context
only.)

**Two-look sequential holdout (owner decision 6, 2026-11-15; supersedes the single look and the Holm step-down for the
opened keys).** A DEV-only power estimate showed that one look at the 15-week window would pass a real DEV-sized edge
only about 26-29% of the time for the USDJPY 15m kernel and 15-53% for the 30m kernel (estimates: DEV trade rate and win
rate, normal approximation). The owner chose one finalist per key - USDJPY 15m UP `e30nystroem`, USDJPY 30m UP
`e49nys30` - and a two-look group-sequential test with one-sided alpha 0.025 per key, on the cumulative PRIMARY wins
from 2026-08-01: look 1 on the window to 2026-11-14, look 2 on the window to 2027-02-26 (Deriv ticks backfilled after
that date). The boundaries are exact binomial win counts at the null win rate 0.541 (look 1 spends 0.00258, look 2 the
rest given the realized trade counts), with the owner's quoted z >= 2.80 and z >= 1.98 as floors that are never relaxed;
the exact family-wise error is at most 0.025 by construction (0.018-0.0225 on a grid of trade counts from 50/100 to
400/800; e.g. 128 wins of 199 trades at look 1, 236 of 398 at look 2). Certification at a look also needs PRIMARY n >=
50, the drift-matched test and a win fraction above every incumbent book's on the same window; otherwise the test
continues to look 2. The null model - nonoverlapping trade outcomes independent given the past, the same assumption as
the single-look CI95 rule - was checked on the finalists' DEV trades (day- and week-clustered variance inflation
0.71-0.89, no overdispersion). Both looks run frozen, hash-registered copies of the evaluation code (their whole import
closure is checked), wins are counted from the evaluator's trade list, and at look 2 the trades inside the look-1 window
must equal the look-1 trades exactly. The exact rule, finalist commands and the decision tool
(`scripts/seq_decision.py`, lab `holdout/seq_decision.py`) are in lab `holdout/REGISTER.md`.

Look 1 ran on 2026-11-16 at 10:00 UTC (lab test `hold-look1`, frozen code). Neither finalist crossed its boundary, so
neither is certified, and both continue to look 2. The numbers are in `results/USDJPY_RESULTS.md` (Deriv-feed notes,
"Holdout look 1") and lab `holdout/REGISTER.md`.

**Data after the look-1 window.** Since 2026-11-17 the quote survey (section "Venue payouts") stores quotes of later
dates, each with the spot it was quoted at. Its usage rule covers them: no candidate is scored on them, nothing is
selected or tuned on them and no look opens them. One exposure is recorded: a check of the commissioning rows printed
the default barriers of the EURUSD and NZDUSD contract lists, which show the price level of those two pairs on
2026-11-17. No outcome, score or USDJPY value was shown, and checks of survey rows print field names and counts
only since then (lab `PROGRESS.md`).

## Experiment record

Lab registry `/mnt/data/deriv-sota-lab/registry/tests.jsonl` (append-only: start, run, finish, clean for every test;
snapshot committed as `results/json/deriv_lab_registry.jsonl`). Result JSONs: `results/json/deriv_<exp>_<PAIR>_<H>m_result.json`
and `results/json/deriv_r1_frozen_books_<window>_result.json`. Per-key tables are rendered from those JSONs. The
venue study is `results/json/deriv_venue_quote_study_2026-07_result.json`, the quote model
`results/json/deriv_venue_quote_model_v1_result.json`, and the estimated payout-aware readings
`results/json/deriv_a<nn>pay_<PAIR>_15m_result.json` (one per re-scored candidate; they hold no certificate, so the
leaderboards skip them and the DERIV-FEED notes carry one line each).

## SWEEP_MATRIX family coverage on the Deriv feed (2026-11-15)

Every SWEEP_MATRIX family is mapped once to a Deriv-feed experiment or to the reason it is not run. Family feature
blocks are built causally by `scripts/deriv_features_family.py` (truncation test: rebuilding on a longer window changes
no earlier value of any of the 52 features) and merged onto v0.1 as `dataset_dev_v0.3`; each block is evaluated as
"E1t + block" with `cpcv_deriv_x.py --families`. Model-class families use `cpcv_deriv_x.py --model / --specialist /
--comp-gate`; C5 uses the prequential `cpcv_deriv_online.py`. Results per key: the DERIV-FEED tables of
`results/<PAIR>_RESULTS.md`.

| Family | Deriv-feed experiment or disposition |
|---|---|
| A1 three-GBM ensemble | `e31ens3` (LightGBM + XGBoost + CatBoost; capped fast-KILL screen) |
| A2 compression × session × coverage gate | `e33comp33` (rv_60m <= fit-pool 33% quantile); sessions `e1t`, `e14`–`e17`; every run reports coverages 0.02/0.03/0.05 |
| A3 compression-release × reversion specialist | `e38release` (the A8 specialists trained and traded only after a volatility burst, volratio_15_240 >= fit-pool 75% quantile) |
| A4 meta-labeler | `e37meta` (out-of-fold primary from two purged chronological halves of each fit pool; meta gate keeps the top 50%) |
| A5 cross-horizon stack | the family's mechanism (a longer-trained parent book) needs the Dukascopy-trained frozen parents, excluded by the Deriv-only constraint (open owner decision 2); a Deriv-trained parent sees the child's rows and features; the 30m horizon itself is `e5h30` |
| A6 cross-pair residual / lead-lag | v0.1 cross-pair as-of block in every run; incumbent cross-pair blocks `e3union`; RMT residual `e22rm`; Lévy area vs the USD basket `e20sg` |
| A7 walk-forward retrain | forward walk in every CPCV run; holdout PRIMARY reading is a monthly walk-forward refit |
| A8 side filter vs specialist | filter: every run's UP/DOWN split; specialist `e32spec` |
| A9 DST-correct sessions | `e1t` (08:00–16:35), `e14nylate`, `e15nypm`, `e16nyeve`, `e17nyam` |
| B1 tick microstructure ensemble (seconds horizons) | out of scope: horizons below 15 minutes |
| B2 order-book imbalance, B3 CKS event-OFI, B4 cross-impact OFI | not computable: Deriv's feed is a 1-second mid (no book, sizes or trades) |
| B5 per-side signed flow | `e19tf` (tick-rule imbalance of mid changes) |
| B6 kernel SVM | `e30nystroem` |
| B7 path signature | `e20sg` |
| C1 HMM regime | `e24cx` (two-state volatility-regime forward filter, sign-invariant) |
| C2 Kalman | `e21kf` |
| C3 RMT eigen-residual | `e22rm` |
| C4 CCM coupling gate | `e39cm` (`scripts/deriv_features_ccm.py`: rolling CCM skill of each other pair onto the target from a 240-bar shadow manifold, every 15 bars, plus the coupled drivers' 15-minute push; truncation-tested; merged as `dataset_dev_v0.4`) |
| C5 online drift learner | `e34online` (river ARF + ADWIN, prequential) |
| C6 SSA / fractional differencing / particle filter | `e23fd` (fractional differencing); ESN closed |
| D1–D3, D6–D9 (CNN/GRU/NCDE/TabNet, TSFM/Kronos, bar-image CNN) | closed (AGENTS.md neural/spectral, image, GRU/ESN, TSFM nulls) |
| D4–D5 deep RL (DQN, IQN) | closed with the neural family (AGENTS.md); reopen only by owner decision |
| E1 magnitude classifier | a gate only (goal scope): `e13mag50` |
| E2 direction conditioned on magnitude | `e13mag50` |
| E3 complexity gates | `e24cx` |
| E4 information bars | `e25tk` (tick-clock returns); volume/dollar bars not computable (no volume) |
| F1 macro-release impulse | excluded: non-Deriv input (`macro_calendar.parquet`; open owner decision 4) |
| F2 structural / price action | `e26pa`; round-number and same-slot seasonality in `e10v02` |
| F3 external cross-asset lead-lag | excluded: needs data acquisition (no ES/NQ on Deriv) |
| F4 residualized target | `e28resid` |
| Low-capacity models (data-ceiling response) | `e18lowcap` (LightGBM), `e29logit` (L2 logistic) |

Tier-I improvers named by the goal: seed ensemble `e4seed3`; |return|-weighted loss `e35absret`; adaptive-conformal gate
`e36aci` (causal: the threshold moves only when a taken trade has settled; with step 0 it reproduces the plain scorer
exactly); pooling where not closed `e6pool`; capped tuning `e18lowcap`; calibration does not change which decisions clear
a symmetric confidence quantile, so it is folded into the ACI gate; the DL+GBM stack is closed with the neural family.
Harness regression for every option added to `cpcv_deriv_x` 0.4: with defaults, CPCV path 1 of `e1t` USDJPY is
reproduced exactly (trade counts and unrounded win rates at every coverage and side).

**Drift-neutral diagnostic.** Every CPCV result stores, per side, the excess of the path win rate over the always-side
baseline on the same path (`excess_vs_always`). `analyze_drift_placebo.py` (run by `run_placebo.sh`) re-runs a model with
`--dump-preds` and compares its trades with always-side baselines matched on New York hour and on hour × rv_60m tercile
within each path; its reading (skill beyond timing the drift iff the hour × volatility excess is positive on >= 12
counted paths with mean >= 0.02) is written into the output before the predictions are opened.

## Literature (phase 1, 2026-11-15)

All 13,846 corpus documents were read into structured records; 21,270 levers were synthesized into 4,059 candidates
and consolidated into 2,420 items mapped against this program's runs (`research/deriv_literature_2026-11-15/`: README
with dispositions, compressed records and backlog). The ranked testable direction levers enter as `e51fx`, `e52ck`,
`e53ckcompact`, `e54ckcompactlogit`, `e55rl` / `e56rs` (with a shifted-level placebo), `e40forest`, `e41pool` and the
zero-parameter rules `r4fixldn` / `r5fixecb` (`scripts/cpcv_rule.py`: a rule scored on the CPCV paths with nothing
fitted). The high-prior items are all validation upgrades; the sign-null replay (`scripts/run_nullreplay.sh`) is a
pre-registered label-shift diagnostic of the selected configuration only - it does not replay the search, as the
literature's "full-search null replay" would. Literature blocks: `scripts/deriv_features_lit.py`
(truncation-tested), merged as `dataset_dev_v0.5` (a superset of v0.3 and v0.4, which were removed).

Literature feature blocks, measured (2026-11-15; per key in `results/<PAIR>_RESULTS.md`; paired against `e1t`, same
rows and splits). Every key-side is KILLED by the goal rule. The fixing-window block `e51fx` is the only block with a
consistent gain: the median paired path moved-AUC gain is positive on all seven pairs but between +0.001 and +0.003,
below the pre-registered 0.005 line. The kernel blocks `e52ck` / `e53ckcompact` / `e54ckcompactlogit` give no gain.
The round-level block `e55rl` beats its shifted-grid placebo `e56rs` on paths clear and p10 on only 4 of 14
key-sides; where it lifts AUC (AUDUSD), the placebo lifts it as much, so there is no round-level effect.

## Discovery loop (2026-11-15 .. 2026-11-16)

Five lens-driven rounds proposed, vetted and pre-registered new candidates on development data only. They are in lab
`PROGRESS.md`, as SWEEP_MATRIX rows N60-N74, and their lessons are in `docs/IDEAS_LOG.md`; results per key are in
`results/<PAIR>_RESULTS.md`. Rounds 1-3 were not dry under their pre-registered readings. Rounds 4 and 5 were dry: no
candidate improved on its key-sides, and none passed the goal path test on a VALID key-side. Under the dryness rule
amended on 2026-11-16 at 06:07 UTC (two consecutive dry rounds, counted from round 3), discovery ended on 2026-11-16 at
13:39 UTC. The queue's remaining sweep rows still run, and the final report follows them.

## Discovery round 6: the comprehensive test matrix (2026-11-17)

The owner reopened discovery on 2026-11-17, asking for a comprehensive set of configurations and for the GPU and the
code's speed to be examined. Round 6 is a planning round. Its record is `research/deriv_round6_2026-11-17/`: the
README, a matrix of 292 tests in 14 stages with a kill rule and a cost each, the 353 lens proposals behind it, the
110 configurations already run, the scripts and logs of its checks, and the script and inputs that rebuild the
matrix. Nothing in it is pre-registered or run: each test is pre-registered in lab `PROGRESS.md` before its first run
and adds to the search-wide multiple-testing burden. Stages 1-6 (200 tests: the evaluation contract and a prediction
cache first, then tie and participation policies, compact models, price-path blocks, ensembles and losses,
magnitude) stay inside the existing research scope (no venue call, new key, closed family or new data source); four
stage-3 tests whose specifications name the configuration race of stage 10 run without it, on a short fixed list of
settings (the README's Ranking paragraph). Release state after the owner's answers of 2026-11-17 (section "Owner
decisions (resolved)"): stage 1, then the venue-price tests V-04 to V-09, then stages 2-4, each stage only if its
gate is met and with a report at each stage boundary. Stages 7, 8, 9 and 10 are released each only when the stages
it builds on are done and its own gate is met; stage 9 builds on stage 6 and stage 6 on stage 5, and stages 5 and 6
are not released: they are put to the owner at the stage-4 report. Stages 11-14 are not released, nor the parts of
four stage 5-6 tests that update on the evaluated path (`A-039`, `D-033`, `D-035`, `D-036`), which wait for the
rest of decision 13. Of the three tests that waited for decision 7, the answer covers `E-020` and the thread
budgets of `E-018`; the part of `E-019` that runs independent jobs side by side is held, because one run at a time
stays the rule. The matrix was built before those answers and gives, for each test, the decisions its own
specification needs (`program_decisions`) and those it needs through the stages it builds on
(`upstream_decisions`). All 19 high-prior items are validation, infrastructure or venue-reconciliation work; no
predictive candidate carries a high prior.

Two findings of the round shape the rest of the program (scripts and logs in
`research/deriv_round6_2026-11-17/checks/`; the README states their assumptions and limits):

- **At about 60 trades per path the goal rule needs a true win rate near 0.60 for an even chance of passing.** The
  rule's 10th percentile is taken over the counted paths; when all 15 are counted, 12 clear paths cannot pass.
  Assuming 15 counted paths with equal trade counts and one win probability, an even chance of passing needs a true
  win rate of 0.60 to 0.61 at 60 trades per path, 0.59 to 0.60 at 100 and 0.57 to 0.58 at 200
  (`pass_probability.py`; the range is two dependence scenarios, not proven bounds). The stored 15-minute runs
  outside USDJPY have a median of 59 trades per counted path at their operating coverage, and the frequency of raw
  passes among them is compatible with chance under those scenarios (`tail_distribution.py`). That is not a
  calibrated null and does not show that no side has an edge. Under the same assumptions a side with a true rate of
  0.56 to 0.58 would still fail the rule in most runs, so a kill at this support says little about such an edge, and
  the support a key offers is counted first (`E-010` and `E-009`, stage 1).
- **On the one benchmark fit, the measured speed-up for the models in use is to run the paths of a run side by
  side, not the GPU.** LightGBM and CatBoost were slower on the GPU than on the CPU; XGBoost was faster on CUDA, but
  as a different model; the two neural benchmarks ran much faster per row on CUDA, though both CPU fits completed; a
  GPU kernel transform is untested (`results/json/deriv_b1bench_compute_result.json`: one path of `e1t`
  `[USDJPY·15m]`, timed while other projects used most of the CPU). The staged harness (`cpcv_deriv_x` 0.11,
  `cpcv_deriv` 0.5, option `--path-jobs`) equalled stored results in 24 of 25 comparisons; the one difference, on the
  Brier-objective LightGBM, is below 1e-6 and of the kind that two runs of the live harness show between themselves
  (`harness_regression_011b.log`). Owner decision 7 (2026-11-17) allows it for the path workers of one run; it has
  not been swapped into the lab yet.

*Corrected after the record was committed (2026-11-17).* The round's dispositions were written without two sources
already on this machine: the July 2026 quote archive (section "Venue payouts") and the frxEURUSD contract list
(`docs/deriv_frxEURUSD_contracts_for.json`). The record's text was corrected where it said that contract durations
were not on record or relied on single quotes (the README's addendum lists each place); no stage, count, decision
list or disposition changed. The matrix's tests are scored against the fixed 0.541 breakeven; the venue-price
tests V-03 to V-13 above are outside it.

## Closures respected

The repository closures in AGENTS.md stand for this program unless the owner reopens them: no re-mining of the
neural/spectral, image, GRU/ESN, TSFM or Optuna nulls, and no cross-pair pooling for the USDJPY/USDCAD/AUDUSD/NZDUSD
own-pair family. The owner reopened them on 2026-11-17 for three bounded stages of round 6 on the Deriv feed only
(stages 8, 9 and 10, each behind its gate, fixed recipes, no open-ended architecture search; decisions 3 and 11
under "Owner decisions (resolved)"); on 2026-11-18 the owner released stages 9 and 10 to run now, ahead of their
parent stages ("All neural stages now"); everything else stays closed, and the Dukascopy-store results are not
re-mined. Note for the owner: those closures were measured on the Dukascopy-derived stores, whose timestamps
are not true UTC (verified 2026-11-14: stored = true UTC − 5 h for files labelled 2012-01-02..2025-08-22, + 7 h in US
summer / + 8 h in US winter from 2025-08-25; evidence and reference correction in
`/mnt/data/deriv/checks/clock_corrected_agreement.py`, outside this repository). Their session-gated numbers therefore
describe different true hours than the live Deriv feed. The closures are kept, not re-litigated, unless reopened.

## Owner decisions (resolved)

1. **Validity band vs genuine drift — drift amendment adopted by the owner on 2026-11-15.** The owner selected, verbatim
   (about 18:05 UTC): "Outside the band, certify only if the side also beats its New-York-hour × volatility matched
   always-side baseline: DEV placebo positive on >= 12/15 paths AND holdout drift-matched excess CI95-lower > 0, plus
   mirage checks (tie rate, no forward-fill)." Asked separately (between 18:15 and 18:30 UTC), the owner confirmed
   that the amendment also covers the per-path up-rate tripwire [0.45, 0.55] - the same drift seen path by path
   (USDJPY paths reach 0.5515). Operational definitions, recorded before the holdout is opened:
   - *Mirage check* (an observation, not a fitted threshold): the pair's NY in-session tradeable tie share at the
     configuration's horizon is compared with the other six pairs' range, and labels must be tick-settled with no
     forward fill. USDJPY 15m: 0.0119 (1,542 / 129,284) against 0.0109-0.0182 for the other six pairs; USDJPY 30m:
     0.0081 (1,016 / 125,528) against 0.0073-0.0131 (`dataset_dev_v0.1`); labels from `scripts/deriv_dataset.py`
     settle, no forward fill.
   - *DEV placebo*: `analyze_drift_placebo.py` on exactly that configuration (same pair, horizon and operating coverage;
     the lab registry records the command), baseline matched on New York hour × rv_60m tercile within each path. Its
     pre-registered verdict SKILL BEYOND DRIFT TIMING - excess > 0 on >= 12 counted paths AND mean excess >= 0.02 - is
     retained; the mean floor is a pre-registered program requirement, stricter than the owner's words.
   - *Holdout*: the drift-matched excess with the baseline matched on New York hour × rv_60m tercile over the holdout
     rows (`holdout_eval.py` `drift_matched`, from version 0.5) must have a CI95 lower bound > 0. Version 0.6 adds
     `--weight absret`, so a |return|-weighted configuration such as `c2nysabs` is scored as configured; the test is
     unavailable, and never passes, unless the rv_60m tercile cut points are finite and distinct.
   - *Staging*: "DEV-certified under the amendment" = the goal path test + mirage check + DEV placebo (generated in
     `results/<PAIR>_RESULTS.md` by `scripts/render_ledger.py` `amended_verdict`). Final certification additionally
     needs the holdout drift test and the holdout conditions (owner decision 6's two-look test, PRIMARY n >= 50,
     beating every incumbent book; Holdout discipline above) and then the full per-fold-refit CPCV. A configuration without its own
     placebo run stays INVALID. This is an owner exception for this program; strategy-eval §2 is unchanged elsewhere.

**Answers of 2026-11-17 (14:23 to 14:38 UTC).** After the owner's "if you need anything from me, ask me questions,
give me responses, and your recommendation", seven questions were put with options, and the owner chose the option
marked recommended in each. The labels are verbatim; the rest is what the option said. The numbers are those the
decisions had under "Open owner decisions".

- **Decision 5 (payout): "0.541 rule + payout gate (Recommended)".** The 0.541 path rule stays the certificate. A
  deploy recommendation also needs PAYOUT-CLEARED of the payout-aware reading: expected value above 0 at the quoted
  payout on at least 12 of the 15 paths, and a 10th percentile that is not negative. Every run reports both, which
  also settles the first item of decision 13.
- **Decision 7 (parallel fits): "8 path workers (Recommended)".** Still one run at a time; only the 15 paths of that
  run are fitted by 8 workers of 2 threads each, inside the same 14 GB memory cap (the staged harness peaked at
  7.15 GB with 8 kernel workers, lab test `x-pj-probe2`). This is an owner exception to the AGENTS.md rule that
  heavy fits run one at a time, for the path workers of a single run only.
- **Decision 8 (release policy): "Stage 1, payout tests, 2-4 (Recommended)".** Stage 1 first (15 tests, cap 5,200
  fits), then the six payout tests V-04 to V-09 on all seven pairs, then stages 2-4 in ranked order, each only if
  its gate is met. Cap for the stages: 20,700 fits and 6 GPU hours. A report at each stage boundary. Stages 5-14
  are not released by this answer.
- **Decision 9 (venue access), in part: "Sample quotes for a week (Recommended)".** One public connection (no login,
  cannot buy) records Rise/Fall and Rise/Fall Equal payout quotes at 15 and 30 minutes on all seven pairs for 7
  days, plus contract lists and trading hours; a background service that stops itself; stored on `/mnt/data` under
  the same Deriv API terms as the tick backfill; used only to check and extend the payout model: no candidate is
  scored on that week and nothing is selected or tuned on it. The answer to decision 10 added the 60-, 120- and
  240-minute quotes. Not in the option's words, and so not run: the 15-minute quote at stakes 10 and 50, which
  would show whether the payout per unit staked depends on the stake. The tool does not have it and refuses any
  stake other than 1; it was put to the owner on 2026-11-17 and waits for a yes (section "Venue payouts", "Quote
  survey").
- **Decision 10 (new keys), in part: "Add 60 min, longer if it holds (Recommended)".** 60-minute keys first, after a
  check that enough independent trades exist; 120 and 240 minutes only if that check passes (stage 7: 6 tests, cap
  1,200 fits). The quote week also records 60-, 120- and 240-minute payouts. London and Asian sessions are not
  added.
- **Decisions 3 and 11 (closed families), in part: "Bounded reopen, gated (Recommended)".** In the plan's order, each
  only when the stages it builds on are done and its own gate is met: stronger shrinkage and pooling (stage 8: 4
  tests, cap 2,000 fits), small neural controls on the GPU (stage 9: 26 tests, cap 2,500 fits and 120 GPU hours),
  representations and pretraining (stage 10: 15 tests, cap 1,200 fits and 100 GPU hours). Fixed recipes, no
  open-ended architecture search. Stage 9 builds on stage 6 and stage 6 on stage 5; stages 5 and 6 are inside the
  research scope but were not released by the answer to decision 8, so they are put to the owner at the stage-4
  report.
- **Decision 12 (additional observations), other Deriv instruments only: "Yes, after the quote week
  (Recommended)".** First a probe of which instruments Deriv serves and how far back; then gold, oil, the main stock
  indices and independently quoted crosses with the existing backfill tool, on one connection at its normal pace
  and under the same Deriv API terms as the tick archive. Collection only: tests on them stay behind stage 11's
  gate. Non-Deriv sources stay excluded.

In force as defaults until the owner rules otherwise (not asked; the ranking's recommendation and the stricter choice
in each case): continuing (adaptive) policies count as forward diagnostics only, and the complete search is not
replayed under a null without a raw survivor and adequate power. Under the first default the extended harness
refuses ACI from `cpcv_deriv_x` 0.11 on (Certification harness, above).

**Answers of 2026-11-18.** Put with options after the report of the quote survey's start (about 14:10 UTC) and later
in the day (about 17:00 UTC); the labels are verbatim.

- **Decision 14 (the tradeability filter in winter): "Exclude them from stage 1 on (Recommended)".** Starts from
  21:00:00 to 23:59:59 UTC are excluded from the harness build stage 1 uses onward; look 2 of the two USDJPY
  finalists binds on the starts the venue sells; both readings are reported; stored results stay as they are
  (section "Venue tradeability").
- **The order of the released work: "Core checks, then configs (Recommended)".** `E-004`, `E-002` and `E-003` first;
  then the configurations (`V-04` to `V-09`, then stages 2 to 4) while the rest of stage 1 is built alongside;
  nothing is promoted until `E-009` (the search-wide correction) and `E-010` (the power count) are recorded. This
  replaces the order of decision 8.
- **Sleep during the quote week: "Add a week-long block (Recommended)".** A user unit blocks sleep until the week
  ends; nothing else about the power settings changed.
- **Speed (the owner asked whether the work uses the GPU).** For the LightGBM and CatBoost models in use the GPU was
  slower (lab benchmark `b1bench`); the measured speed-up is the path-parallel harness (`E-020`, 10.8 times the
  single 16-thread fit), so its acceptance was moved into stage 1 and built with `E-003`.
- **Neural families: "All neural stages now".** Stages 9 and 10 (41 tests) are built and run as soon as possible,
  ahead of their parent stages, inside their caps (2,500 + 1,200 training fits, 120 + 100 GPU hours), fixed recipes
  as the plan states them, one GPU job at a time under its own memory cap (a GPU job may run beside a CPU job).
  Every arm is registered before it runs, each neural result is read against the plan's same-input controls, and
  nothing is promoted before `E-009` and `E-010`.

**Answers of 2026-11-19.** Put with options after the owner asked whether the work could be sped up (about 15:15
UTC); the labels are verbatim.

- **Review stopping rule: "Yes, adopt it (Recommended)".** Once the reviewers approve the code itself, a Minor
  finding that is evidence-only (a gap in the tests, not the code) is fixed and verified by the reviewer's own mutant
  or probe failing, without a further review round, and disclosed; a Major or Blocking finding still gets a fresh
  review.
- **Reviewers per round: "3–4 lenses per round (Recommended)".** Three or four independent reviewer lenses per round
  instead of two.
- **Cores: "10 × 2 when idle (Recommended)".** Heavy CPU runs may use `--path-jobs 10 --n-jobs 2` (all 20 cores) when
  nothing else runs on the machine; 8 × 2 (decision 7) otherwise; one heavy job at a time either way.
- **Coverage of the currencies: "Both families, all V tests".** Put with options after the owner asked whether every
  currency is tested (18:30 UTC; the question and the per-key reading given are in lab `PROGRESS.md`, "Owner
  decisions (2026-11-19)"). On DEV only two keys pass the path test: USDCHF 15m UP (`e20sg`, whose strict certificate
  passed and which then failed its survivor check, so it is not a finalist) and USDJPY 15m UP (invalid under the
  moved up-rate band); no DOWN key passes. The first answer, "Targeted transfer (Recommended)", was replaced when the
  owner asked to be asked again: the configurations of `e20sg` (USDCHF) and `e30nystroem` (USDJPY) also run on each
  of the six other pairs with the V baseline and V-04 to V-09, 84 arms for campaign addition 2, which is written
  before any of them runs.

**Answers of 2026-11-20.** Two recommendations put in the report of 03:20 UTC and answered at about 04:09 UTC: "sure,
go ahead with this" (verbatim; lab `PROGRESS.md`, "Owner decisions (2026-11-20)").

- **GPU jobs: up to three at once.** The registered neural recipes fix one CPU thread each, and the GPU sat about 80%
  idle; three workers share one locked GPU queue, and no result changes. A-023's `race3` pilot, whose recipe caps it
  at 45 GPU minutes per pair, runs alone.
- **One neural CPU job beside the heavy job.** One single-thread `cpcv_neural.py` CPU run may run beside the heavy
  8 × 2 job: a light lane holds the neural CPU full arms, shortest first, while the heavy queue keeps the identity
  regression and then the payout campaign once registered.

**Answer of 2026-11-26 (Owner Decision 15 — Bounded Demo-Only Rolling-OOS `G1_rolling_oos` & Rotating-Vintage `G6` Amendment).**
Put with two options after Workstreams A (`809f696`) and B (`1775472`) landed, and answered verbatim by the owner: `"a"`
(Option A: keep the live 3-book Demo cohort on `vultr` running uninterrupted toward MVT/SPRT validation, record an Owner
Protocol Amendment admitting rolling-OOS `G1_rolling_oos` & rotating-vintage `G6`, and engineer the production-grade
4th-book runtime with atomic executor vintage loading/revocation on `platt_coef <= 0` and Archive Downloader 1.7
integration for Demo paper trading alongside the 3 live books). Binding terms:

- **Bounded Demo-only scope (`lifecycle_status: "demo_rolling_refit_canary"`):** Applies strictly to
  `USDJPY.sota_roll14d_m60_up.v1` (`[USDJPY·60m·UP]`, `CALL` `risefall`, 5-seed `500`-comp RBF Nyström + SGD
  `nystroem-ens`, `core66` 1s-tick features, `cov = 0.04`, 14-day trailing-120-day causal rolling refit, registered
  separately in `books/SOTA_ROLLING_INDEX.json` so `books/SOTA_INDEX.json` and all 15 `PHASE1_SOURCE_CLOSURE_FILES` stay
  byte-identical). Static books remain governed by `G1_cpcv` (`scripts/certificate.py`) and single-`book_content_id` `G6`.
  Live real-money (`CR*`/`MF*`) trading remains unconditionally prohibited (`live_real_money_eligible: false`).
- **`G1_rolling_oos` DEV admission bar (`results/json/deriv_5gate_USDJPY_sota_roll14d_m60_up_v1_result.json`):** Strictly
  DEV `< 2026-08-01` decision-time-causal evaluation across all 4 calendar boundary shifts (`+0d, +3d, +7d, +10d`, each
  `n >= 100`, `wr >= 0.541`, `ev > 0`, `ev_ci95_lo > 0`), 15 overlapping `C(6,2)` chronological sub-block pair-paths
  (`>= 12/15` clear `0.541`, `>= 80%`, `p10_wr >= 0.541`, recorded explicitly as `rolling_oos_p10_floors` — never
  `refit_cpcv_p10_floors`), plus `G2_placebo`, `G3_entry_delay` (including `<= 2s` freshness), `G4_sign_null` (circular
  week-shift donor-interval-purged receiver-time causal blocks, real rank #1 on WR & excess, `0` null joint passes), and
  `G5_payout`. Runtime candidate selection applies `conf >= conf_thr` followed by live venue quote EV gating
  (`p_cal * R_live - 1 >= 0.005`, `R_live >= 1.78` exact rational, `effective_floor > 1 / R_live`) and per-fill 60m
  venue-clock + signal-gap cooldown (an intentional operational difference from DEV's fixed-`1.82` pre-settlement
  candidate spacing).
- **Operational live training data boundary (strictly separate from research holdout):** On Mexico VPS `vultr` ONLY,
  operational live 14-day trailing-120-day refits consume freshly downloaded public Deriv ticks stored under
  `<repo_root>/deriv_data/rolling_ticks_archive` (fetched exclusively from Mexico VPS via vendored Archive Downloader
  1.7 `scripts/deriv_ticks_download_vps.py`, refusing `/mnt/data/deriv` and `/mnt/data/deriv-sota-lab`). Although live
  trailing-120-day operational windows from `2026-11-26` overlap calendar dates `>= 2026-08-01`, `USDJPY.sota_roll14d_m60_up.v1`
  is not a Look-1/Look-2 holdout finalist, zero research-host holdout files (`holdout/`, `cache/dataset_full_*`,
  `/mnt/data/deriv/ticks/* >= 2026-08-01`) are ever opened, and live operational refits never produce or count as a
  holdout evaluation or look.
- **Decision 5 bounded Demo-only payout disposition:** Per-trade reconstructed 60m payout-aware path evidence is
  `"unavailable"` (`G5_payout` is fixed-ratio `R = 1.82` DEV sensitivity only); bounded Demo canary execution enforces
  live per-proposal exact rational `payout / ask >= 1.78` (`min_payout_ratio = 1.78`) and measures realized live 60m
  payouts under Pillar 2 (`ratio_ci99_lo >= 1.78`).
- **Atomic revocation & rotating-vintage `G6`:** Every 14-day refit commits to an append-only hash-chained journal
  (`transitions.jsonl`, fsynced before atomic `state.json`) under per-book `.transition.flock`. Any completed refit
  with block-purged validation Platt slope `<= 0` publishes `status: "abstained"` locked through the next scheduled
  14-day boundary (`next_refit_epoch`); the executor checks `.transition.flock` around rolling sends and drops revoked,
  expired, or replayed vintages immediately without affecting the 3 live static books. Rotating-vintage `G6` joins
  `sota_contracts`, `sota_signals.payload_json`, `sota_risk_state` watermarks, and canonical `transitions.jsonl` to prove
  every fill fell inside its vintage's effective live authorization interval `[eff_start, eff_end)`, reporting Demo-only
  `demo_rolling_g6_passed` (keeping `promotion_eligible: false` for the rolling book).
- **Separate VPS activation boundary:** Inactive code, policy manifests, and unit templates land on `main` first.
  Enabling `vultr` tick-archive backfill and cutting the sole Demo buyer over from 3-book (`3/3/3`) to 4-book (`4/4/4`,
  after sealing the original 3-book cohort cutoff in `sota_risk_state`) each require separate owner approval under
  `deriv-runtime-ops`.

**Answer of 2026-11-29 (Owner Decision 16 — Conditional Demo-Only 5-Book Multi-Pair Expansion `AUDNZD.sota_ens30_m15_up.v1`).**
Put to the owner on `2026-11-29` while the 4-book `USDJPY` Demo cohort held weekend standby on `vultr`, and answered by
selecting Option 1 (pre-authorizing autonomous **Demo-only** expansion to a 5th orthogonal book on `[AUDNZD·15m·UP]`,
contingent on full 5-gate DEV certification passing without loosening any gate AND live Monday NY-session `frxAUDNZD 15m CALL`
quotes on `vultr` clearing the book's payout floor). Binding terms:

- **Strict Demo-only & multi-pair scope (`lifecycle_status: "demo_venue_settled_canary"`):** Static frozen book
  `AUDNZD.sota_ens30_m15_up.v1` (`[AUDNZD·15m·UP]`, `CALL` `risefall`, 30-seed `500`-comp RBF Nyström + unweighted L2
  logistic SGD `nystroem-ens`, `core70` native 1s-tick features, `cov = 0.04`, `min_payout_ratio = 1.80`,
  `payout_edge_margin = 0.005`) is registered in `books/SOTA_INDEX.json` with zero edits to any of the 15
  `PHASE1_SOURCE_CLOSURE_FILES`, `MODEL_REGISTRY.md`, `books/INDEX.json`, `PARITY_TRACKED_PATHS`, or
  `books/SOTA_ROLLING_INDEX.json`. Real-money (`CR*`/`MF*`) trading remains unconditionally refused
  (`live_real_money_eligible: false`).
- **Unloosened DEV `< 2026-08-01` certification (`results/json/deriv_5gate_AUDNZD_sota_ens30_m15_up_v1_result.json`, `sha256 = 16df6f3e8c893745...`, `content_id = 29f87b6ac7062f25`):**
  Prior lower-seed arms remain permanently recorded as honest fail-closed negatives (`AUDNZD.sota_ens5_m15_up.v1` failed
  `G3`/`G5` on 5-seed landmark variance; `AUDNZD.sota_ens15_m15_up.v1` passed `G1–G5` at `R=1.80` but missed its extra
  pre-registered disjoint `seeds 15..29` bar by `8 bps` at `0.5548 < 0.5556`). `AUDNZD.sota_ens30_m15_up.v1` (`K=30`,
  within sealed `sota_book_runtime.py`'s `1..32` ceiling) cleared canonical `scripts/certificate.py` `strict_certificate`
  (`status = certified`) and every unloosened pre-registered gate under runtime-aligned `960s` non-touching cooldown at
  `R = 1.800` (`G1` `14/15` clear `0.541`, `p10 = 0.5575`, `mean = 0.5875`, strict `[0.47, 0.53]` moved band `0.51464`,
  per-path `[0.5045, 0.5245]`, `tie = 0.01804`, expanding forward `3/4` clear `0.5860`, frozen `2025->2026` `n = 150`
  `0.6000` `ev@1.80 = +0.0800`; sensitivity on disjoint random seeds `30..59` over the same DEV folds `15/15` clear
  `0.541`, `14/15` clear `R=1.80`, `p10 = 0.5634`, `mean = 0.5924`, `+4s = 0.5606`; `G2` `15/15` `+0.0863`; `G3` `+4s = 0.5627`
  `14/15`, `+29s = 0.5603` `15/15`, `100%` fresh `<=2s`; `G4` `16/16` per-group donor-purged shifts `n_fit = 60,547..61,039`
  replay rank `17/17`, `0/16` null passes, `null_max = 0.4915`; `G5` `R=1.800` `13/15` `p10_ev = +0.0034`, `R=1.818`
  `14/15` `p10_ev = +0.0135`, `g*_p10 = +0.0509/yr`, `832` tr/yr; `final_fit` `platt_coef = +0.7425`, `val_h1 = 0.6731`,
  `val_h2 = 0.6296`). Note that `R = 1.780` fails `G5` (`p10_ev = -0.0077`); while the pre-`960s` preregistration noted
  `>= 1.81`, the frozen `v3` `effective_floor = 0.552456` requires live `R_live > 1.8101` (whole-cent **`>= $1.82`** on a
  `$1.00` stake; fractional-cent payouts such as `$1.818` on `$1.00` are rejected fail-closed at both `--live-smoke` and
  pre-buy admission).
- **5-book runtime, factor caps, & quote-specific Ville supermartingale MVT (`--enforce-5book-cutover`, `5/4/4` caps):**
  Adds orthogonal `AUD/NZD` leg exposure (`{"AUD": +1, "NZD": -1}`) under `max_open_contracts = 5`, `max_usd_factor_open = 4`,
  `max_jpy_factor_open = 4` (`ops/deriv-sota-5book-cutover.conf`), requiring sealed `phase1_4book_cohort_cutoff`,
  prospective `AUDNZD` G6 anchor, and durable `phase1_5book_activation` (`--record-5book-activation`) bound to a locked
  prior-cohort drain and weekday NY whole-cent `--live-smoke` receipt before startup (while preserving restart recovery of
  legitimate open 5-book contracts). Non-major `AUDNZD` `MarketIsClosed` outages isolate `AUDNZD` scoring without halting
  the 7 `MAJORS` / 4 `USDJPY` books. Pillar 2 payout parity is split by `pair_horizon` (`AUDNZD_15m >= 1.80`,
  `USDJPY_15m >= 1.76`, `USDJPY_30m >= 1.78`, `USDJPY_60m >= 1.78`), per-book G6 enforces configured `min_payout_ratio`
  and `venue_start >= signal_close` on `AUDNZD` and all `5book` fills, prospective de-overlap runs across all settled
  fills before excluding early-`sold` rows, and Pillar 3 applies the exact quote-specific conditional-null
  (`p0_t = buy_price_cents / payout_cents = 1/R_t`) and per-book-`H1` (`0.625` for `USDJPY`, `0.590` for `AUDNZD`)
  likelihood-ratio supermartingale with Ville's exact anytime threshold `ln_a = log(1/alpha)`.
- **Live NY-session cutover gate:** Deployment on `vultr` (`ops/deriv-sota-5book-cutover.conf`) is authorized strictly
  after live weekday NY-session `frxAUDNZD 15m CALL` whole-cent quotes on `vultr` confirm `>= $1.82` on `$1.00`
  (`payout_whole_cents_ok = true`, clearing `effective_floor = 0.5525`) via `--live-smoke` (`0` buy/sell frames sent) and
  `--record-5book-activation` commits `phase1_5book_activation`.

**Answer of 2026-12-05 (Owner Decision 17 — Bounded Demo-Only Option 1 Expansion to 13 Live Paper Strategies + 14th Certified Reserve).**
Put to the owner on `2026-12-05` after the strictly DEV-only (`< 2026-08-01`) 5-gate certification sweep across untested
high-potential strategies (`45m`/`90m` horizons, `180d` trailing rolling windows, `|ret|`-weighted Nyström + LightGBM
stacks, `sidecal` thresholds, `raw_top_cov` top-coverage selection, and native 1s `frxAUDJPY` ticks) yielded 8 newly
certified strategies (`2` static `USDJPY` + `6` rolling policies across `USDJPY`, `AUDNZD`, and `AUDJPY`), and answered
by selecting **Option 1** (`"ok go with 1 but keep that strategy recorded for potential later use"`): deploy **13 live
paper strategies** concurrently on the Mexico VPS Demo account (`--cutover option1`, `13/8/9` open/USD/JPY caps) while
keeping the **14th certified strategy** (`[USDJPY·45m·UP]` 120d rolling stack) recorded in Tier-2 records as an inactive
`certified_reserve` (excluded from both executable book indexes and the live executor roster). Binding terms:

- **Strict Demo-only scope (`live_real_money_eligible: false`):** All 7 newly deployed books (`2` frozen static
  `demo_venue_settled_canary` books in `books/SOTA_INDEX.json`: `USDJPY.sota_absstack15_m45_up.v1`,
  `USDJPY.sota_absstack15_m90_up.v1`; plus `5` `demo_rolling_refit_canary` policies in `books/SOTA_ROLLING_INDEX.json`:
  `AUDJPY.sota_roll14d_w180d_absstack_m45_up.v1`, `USDJPY.sota_roll14d_m30_up.v1`,
  `AUDNZD.sota_roll14d_stack_m30_up.v1`, `USDJPY.sota_roll14d_w180d_absstack_m60_up.v1`,
  `AUDNZD.sota_roll14d_absret_m90_up.v1`) are strictly Demo-only. Live real-money (`CR*`/`MF*`) trading remains
  unconditionally refused. Byte-frozen `MODEL_REGISTRY.md`, `books/INDEX.json`, `scripts/deriv_runtime_core*.py`,
  `scripts/live_features.py`, `scripts/deriv_sota_tick_stream.py`, `scripts/deriv_ticks_download_vps.py`,
  `scripts/sota_book_freeze.py`, and all 6 incumbent book directories remain untouched.
- **Static admission (`USDJPY` `45m`/`90m`):** Governed by Owner Decision 1's drift amendment (`moved_up_rate = 0.5502`
  at `45m`, `0.5640` at `90m`, `tie_rate = 0.0066` / `0.0041`) with `15/15` primary CPCV paths clearing `0.541`
  (`p10 = 0.5900` / `0.6220`, `mean = 0.6446` / `0.6877`), disjoint-seed stability `15/15` (`p10 = 0.5908` / `0.6489`),
  `>= 3/4` forward folds clear, frozen `2025->2026` clear (`0.5828` `n=163` / `0.6216` `n=74`), `G2` `15/15` positive
  (`+0.0811` / `+0.1048`), `G3` `+4s/+29s` `p10 >= 0.5866` / `0.6307`, `G4` `16/16` readable rank `17/17` (`0` / `1` null
  pass), and `G5` fixed-ratio `R = 1.80` / `1.82` positive across `15/15` paths (`min_payout_ratio = 1.80`).
- **Rolling admission (`5` deployed policies + `1` inactive `certified_reserve` — extending Owner Decision 15 to Option 1 Demo-only cohort):**
  Primary `+0d` `sub15` `p10_wr >= 0.541` (`>= 80%` sub-paths clear, recorded as `rolling_oos_p10_floors`), primary `+0d`
  `ev_ci95_lo > 0`, all 4 calendar boundary shifts (`+0d/+3d/+7d/+10d`) `wr >= 0.58` & `n >= 95` (honestly noting
  `AUDJPY 45m` & `AUDNZD 90m` had shifted offsets whose 95% bootstrap CI crossed zero at `n = 108–151`, and
  `USDJPY 60m 180d` had `min_n = 96` and `1/16` joint null pass while ranking `17/17` with `s0 = 68.5%` / worst shift
  `65.6%`), `G2 > 0`, `G3 +4s/+29s >= 0.541`, and `G4` `16/16` readable rank `17/17` on WR & excess with `<= 1` joint
  null pass. All 5 new policies share incumbent `cadence_origin_utc_epoch = 1754870400`, `refit_cadence_days = 14`,
  `max_vintage_age_days = 14`, `warmup_days = 7`, `block_val_gap_s = horizon_minutes * 60`, `settle_tol_s = 60`, and
  `payout_edge_margin = 0.005` (`min_payout_ratio = 1.78` on `USDJPY 30m/60m`, `1.80` on `45m`, `90m`, `AUDNZD`, and
  `AUDJPY`).
- **Explicit `selection_mode` contract (`platt_ev` vs `raw_top_cov`) & Demo-only unrestricted collection overrides:**
  Rolling policies with `selection_mode = "platt_ev"` enforce `require_positive_platt_slope = true` (abstaining on
  `platt_coef <= 0`) and row-level Platt calibrated EV; policies certified under `selection_mode = "raw_top_cov"`
  (`AUDJPY 45m`, `AUDNZD 30m`, `AUDNZD 90m`) emit `calibrated_win_prob = None`, skip Platt abstention/row-EV checks,
  and under strict mode (`scripts/vps_preflight.py` and non-override executor runs) keep exact whole-cent stake/payout,
  `min_payout_ratio`, `effective_floor`, `absolute_breakeven_ceiling`, and `13/8/9` open/USD/JPY caps fail-closed.
  Matching the incumbent 6-book Demo unit (`ops/deriv-sota-6book-cutover.conf`, commit `aa77c4e`), the Option 1 Demo
  drop-in (`ops/deriv-sota-option1-cutover.conf`) pins `13/8/9` on both `ExecStartPre` and `ExecStart` and carries the
  owner-directed Demo-only `--demo-ignore-payout-gate` and `--demo-ignore-risk-limits` flags on `ExecStart` only
  (refused outside `account_mode = "demo"`) for unrestricted paper win-rate collection and venue open-trade-limit
  observation; any below-floor fill admitted under that Demo override remains classified as a strict-MVT payout-floor
  anomaly by `scripts/deriv_live_pnl_ledger.py` (while pre-cutover 6-book fills are scoped out of the Option 1 cohort
  at `phase1_6book_cohort_cutoff`).
- **Operational archive, activation, & separate VPS rollout gate:** Operational trailing tick archive on `vultr` expands
  from `145d × 7 majors` to `205d × 9 pairs` (`7` majors + `frxAUDNZD` + `frxAUDJPY`; zero holdout touches; zero US
  workstation Deriv traffic). Option 1 cutover (`--cutover option1`, `ops/deriv-sota-option1-cutover.conf`, `13/8/9` caps,
  `MemoryHigh=1280M` / `MemoryMax=1792M`) requires drained 6-book cohort, sealed `phase1_6book_cohort_cutoff`, strictly
  prospective G6 anchors for all 7 added books, shared weekday NY (`08:00–15:19` America/New_York, `< 15:20` so `90m` is
  live) 13-book `--live-smoke` receipt clearing each added book's floor, and durable `phase1_option1_activation`.
  Zero-fill uninitialized rolling books during the initial archive ramp remain cleanly pending in
  `scripts/deriv_live_pnl_ledger.py` (`n = 0`, `demo_rolling_g6_passed = false`) and auto-activate on the 6-hourly refit
  timer without restarting the buyer; any filled rolling contract or persisted watermark without a valid journal still
  fails closed.
- **Decision 18 (2026-12-06) — Standing Demo Auto-Promotion Authorization, Option A 4-Track Research Closure, & Pre-Cutover Option 1 Expansion to 14 Live Paper Strategies (`14/8/9`):**
  On 2026-12-05T22:00-06:00 the owner approved Option A local-disk-only DEV (`< 2026-08-01`, zero holdout touches, zero
  US workstation Deriv traffic) research across 4 tracks (`4,428` RTX 5050 GPU discovery arms + `21` exact-CPU full
  5-gate certifications, archived under `/mnt/data/deriv-sota-lab/archive/option_a_20261206/{screens,certs}/`) and
  granted standing authorization to automatically deploy newly certified, recommended strategies to Demo paper trading
  once all verification gates pass (strictly Demo-only, `live_real_money_eligible = false`, never real money).
  - **Exhaustive Option A negative closures (do not re-mine):**
    - **Gold (`frxXAUUSD`, Track 2):** Evaluated at Deriv's true quoted `1.737` payout (`57.57%` breakeven, per
      `step0_quotes_barriers_multipliers.json` `30m–120m PUT = 1.735–1.738`, not `1.82`): `1,224` GPU arms (`15m–120m`,
      both directions, static & `60d/120d/180d` rolling) + exact-CPU `45m DOWN` yielded **`0` certified survivors** (lone
      `gpu_xgb` `120m DOWN` screen blip at `worst_wr = 57.76%` is non-deployable noise at the `57.57%` breakeven line).
    - **5 Major Stock Indices (`OTC_NDX`, `OTC_SPC`, `OTC_GDAXI`, `OTC_DJI`, `OTC_FTSE`, Track 3):** `2,736` GPU arms
      (`15m–60m`, `1.80` payout) yielded `0/432` (`OTC_DJI`, `OTC_FTSE`), `0/624` (`OTC_GDAXI`, `OTC_NDX`), and `1/624`
      (`OTC_SPC 30m UP` `w180d`), which failed exact-CPU 5-gate (`worst_wr = 54.63%`, `min_n = 77`) -> **`0` certified
      survivors**.
    - **2-Hour FX (`USDJPY`, `AUDNZD`, `AUDJPY` `120m`, Track 4):** `468` GPU arms + `12` exact-CPU full 5-gate runs
      yielded **`0` promoted strategies**. `AUDNZD 120m` & `AUDJPY 120m` failed `G1`/`G2`/`G5`; static `USDJPY 120m`
      failed `G1` (`0/4` forward folds); `USDJPY 120m` rolling `ens5`/`stack`/`absstack` failed `G2` or `G4` (`16/17`
      `G2` rank or `2/16` null joint passes); and `USDJPY 120m w180d absret platt_ev` failed the strict Option 1 rolling
      packager recompute (`scripts/build_sota_option1_books.py`) on shift `+10d` aggregate `min_shift_g2` (`-0.0057`
      below the `61.86%` always-UP drift baseline) and `min_shift_n` (`93 < 95`), with shift `+10d` diagnostics also
      degrading (`sub15_p10 = 0.5395 < 0.541`, `fresh_midchg_le2s = 0.5306`) — fail closed with zero gate relaxation.
  - **Single Certified Option A Promotion (`AUDNZD.sota_roll14d_w180d_ens5_m60_up.v1`, `content_id = fef84cf189657e3d`):**
    Track 1 (`AUDNZD 45m/60m 180d`) certified `[AUDNZD·60m·UP]` 14d trailing-`180d` causal rolling 5-seed RBF Nyström
    (`nystroem-ens`, `core70`, `sidecal`, `uniform`, `raw_top_cov`, `cov = 0.06`, `min_payout_ratio = 1.80`,
    `results/json/deriv_5gate_AUDNZD_sota_roll14d_w180d_ens5_m60_up_v1_result.json`, `sha256 = d9dca5bc5e5af67c...`),
    passing all 5 DEV gates AND every strict packager recompute check with zero rule relaxation (`+0d` `n = 155`,
    `wr = 0.6323`, `ev@1.82 = +0.1507`, `ci95 = [+0.0215, +0.2799]`, `sub15` `14/15` clear `p10 = 0.5586`, `15/15`
    `G2 > 0`; all 4 calendar shifts `wr = 0.5944–0.6438`, `min_n = 143`, `min_g2 = +0.0629` over a drift-free
    `52.5%–53.1%` baseline; `G3 +4s = 0.6258 / +29s = 0.6065`; `G4` `16/16` readable `rank_wr = 17/17`, `rank_g2 = 17/17`,
    `0/16` joint nulls; vs 13-book Option 1 baseline on 90 common active days: `corr = 0.1706`, zero USD/JPY exposure,
    `+$65.41/yr`, Calmar `40.89 -> 44.60` with unchanged `$17.60` max drawdown). Sibling `sym cov = 0.06` also passed
    5-gate with slightly higher primary (`63.91%`) and worst-shift (`61.98%`) win rates, but `sidecal` was selected for
    stronger sample support (`n = 155` / `min_n = 143` vs `133` / `121`), `15/15` vs `14/15` positive `G2` sub-paths,
    lower 13-book correlation (`0.1706` vs `0.1877`), higher annualized profit (`+$65.41` vs `+$60.76/yr`), and higher
    portfolio Sharpe/Calmar; `sym` stays archived unshipped.
  - **Pre-Cutover Option 1 Amendment (`13 -> 14` Live Paper Strategies, `14/8/9` Caps):** Because `vultr` has not yet cut
    over from `6book` to `option1` (zero `phase1_6book_cohort_cutoff`, zero `phase1_option1_activation`, zero `option1`
    fills), `--cutover option1` (`scripts/deriv_sota_executor.py`, `scripts/deriv_live_pnl_ledger.py`,
    `ops/deriv-sota-option1-cutover.conf`, `ops/deriv-sota-rolling-refit.service`) is amended cleanly in place from 13 to
    **14 live paper strategies** (`7` static + `7` rolling, `14/8/9` open/USD/JPY caps, shared weekday NY `< 15:20`
    smoke window unchanged since max horizon stays `90m`, existing `205d × 9 pairs` tick archive unchanged; 14th certified
    reserve `USDJPY.sota_roll14d_stack_m45_up.v1` remains inactive and excluded from both indexes). Suite #34 explicitly
    verifies `scripts/deriv_live_pnl_ledger.py` enforces each rolling policy's `1.80` payout floor (`AUDNZD_60m`,
    `AUDJPY_45m`, `AUDNZD_90m`).
- **Decision 19 (2026-12-06) — Option B Wave 1 Local-Disk Research (`15m`/`90m` Rolling + `7d` Retrain Cadence) & Pre-Cutover Option 1 Expansion to 18 Live Paper Strategies (`18/10/11`) + 4 New Certified Reserves:**
  On 2026-12-06T08:26-06:00 the owner explicitly selected **Option B** (parallel local-disk DEV `< 2026-08-01` research across
  untested `15m`/`90m` rolling windows and the new `7`-day rolling retrain cadence on `USDJPY`, `AUDNZD`, `AUDJPY`, plus
  queued DEV-only historical tick downloads on `vultr` for `frxGBPJPY`, `frxAUDCAD`, `frxAUDCHF`, `frxGBPAUD` to run only
  after the operational `205d × 9-pair` archive finishes), under the standing Demo-only auto-promotion authorization of
  Decision 18 (`live_real_money_eligible = false`, zero real money, zero holdout touches, zero US workstation Deriv traffic).
  - **Exhaustive Wave 1 screening & exact-CPU certification (`/mnt/data/deriv-sota-lab/archive/option_b_20261206/{screens,certs}/`):**
    `34` RTX 5050 GPU discovery cells (`1,088` deployable model arms) yielded `81` strict 4-shift discovery passes; `22`
    top-ranked candidates entered exact-CPU full 5-gate certification (`certify_option_b_5gate.py`, enforcing the exact
    strict Option 1 packager pre-G4 bar and 16-shift circular week-shift sign-null `G4`), producing **`8` full 5-gate
    certified strategies** (every winner ranking `17/17` on both WR and drift excess with **`0/16` null joint passes**) and
    **`14` honest fail-closed rejections** (including `USDJPY 60m c7d w180d stack`, which hit `67.93%` primary WR but failed
    `G4` on `2/16` null joint passes, `AUDJPY 45m c7d w180d absstack`, which failed `G1`/`G3`, and all `USDJPY 15m` rolling
    variants, which failed `G1`/`G5` at the strict `1.80` 15-minute payout).
  - **Joint Portfolio Optimization (`2^8 = 256` Subsets on Shared `[2026-03-30..2026-07-27]` 86-Day Common Window Across All 14 Incumbents):**
    Exhaustive subset evaluation against **all 14 Option 1 incumbent books** (including legacy `USDJPY.sota_roll14d_m60_up.v1`
    via `boundary_shifts.plus_0d`: `$874.45/yr` flat-`$1`, Sharpe `10.73`, MaxDD `$18.78`, Calmar `46.57`) confirmed a
    **#1-Sharpe, strictly Pareto-undominated** 4-book addition (**2 `AUDNZD` + 2 `USDJPY`**, max pairwise correlation among
    the 4 additions `0.279`):
    1. `AUDNZD.sota_roll14d_w180d_absret_m15_up.v1` (`content_id = 22dd771b674afc0a`, `14d`/`180d`, `nystroem-ens`, `core70`,
       `absret`, `sidecal`, `platt_ev`, `cov=0.04`, `settle_tol_s=30`, `min_payout=1.80`, `R=1.80`): `+0d` `n=245` `wr=0.6286`
       `ev=+0.1314`, `worst=0.6059` (`min_n=203`), `sub15 15/15` `p10=0.5881` (`p10_ev=+0.0587`), `min_g2=+0.0910` (`15/15`),
       `G4 17/17` (`0/16`, `null_max=0.5399` — every null shift lost money), all-14-incumbent `corr=+0.2878` (`+$106.66/yr`,
       Sharpe `10.73 -> 10.83`, Calmar `46.57 -> 48.15`); `results/json/deriv_5gate_AUDNZD_sota_roll14d_w180d_absret_m15_up_v1_result.json`.
    2. `AUDNZD.sota_roll7d_w120d_absret_m90_up.v1` (`content_id = c81f42e64871101d`, **`7d` cadence**/`120d`, `nystroem-ens`,
       `core70`, `absret`, `sidecal`, `raw_top_cov`, `cov=0.04`, `min_payout=1.80`, `R=1.82`): `+0d` `n=131` `wr=0.6565`
       `ev=+0.1948`, `worst=0.5873` (`min_n=118`), `sub15 15/15` `p10=0.6298` (`p10_ev=+0.1462`), `min_g2=+0.0447` (`15/15`),
       `G4 17/17` (`0/16`, `null_max=0.6061`), all-14-incumbent `corr=+0.1212` (`+$53.04/yr`, Sharpe `10.73 -> 10.95`,
       Calmar `46.57 -> 51.65`); `results/json/deriv_5gate_AUDNZD_sota_roll7d_w120d_absret_m90_up_v1_result.json`.
    3. `USDJPY.sota_roll14d_w180d_absstack_m30_up.v1` (`content_id = 5afdeda419e014f1`, `14d`/`180d`, `nystroem-lgb-stack`,
       `core66`, `absret`, `sidecal`, `platt_ev`, `cov=0.06`, `min_payout=1.78` matching all 3 incumbent `USDJPY 30m` books
       for uniform Pillar 2 payout parity, `R=1.82`): `+0d` `n=235` `wr=0.6255` `ev=+0.1385`, `worst=0.6255` (`min_n=229`),
       `sub15 15/15` `p10=0.5919` (`p10_ev=+0.0773` @ `1.82`, `+0.0537` @ `1.78`), `min_g2=+0.0679` (`15/15`), `G4 17/17`
       (`0/16`, `null_max=0.5724`), all-14-incumbent `corr=+0.2176` (`+$56.03/yr`); `results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_absstack_m30_up_v1_result.json`.
    4. `USDJPY.sota_roll7d_w180d_stack_m90_up.v1` (`content_id = 7d3359ed03bc2a23`, **`7d` cadence**/`180d`,
       `nystroem-lgb-stack`, `core66`, `uniform`, `sidecal`, `raw_top_cov`, `cov=0.06`, `min_payout=1.80`, `R=1.82`): `+0d`
       `n=134` `wr=0.6567` `ev=+0.1952`, **`worst=0.6567`** across all 4 shifts (`min_n=132`), `sub15 15/15` `p10=0.5752`
       (`p10_ev=+0.0469`), `min_g2=+0.0625` (`13/15`), `+4s/+29s = 0.6567`, `G4 17/17` (`0/16`, `null_max=0.6286`),
       all-14-incumbent `corr=+0.3127` (`+$83.22/yr`, Sharpe `10.73 -> 10.92`, Calmar `46.57 -> 53.33`);
       `results/json/deriv_5gate_USDJPY_sota_roll7d_w180d_stack_m90_up_v1_result.json`.
    Together, these 4 additions lift simulated annual profit on the 86-day common window across all 14 incumbents by
    **`+34.2%` (`$874.45 -> $1,173.40/yr`)** while lifting **Sharpe `10.73 -> 11.29` (`+0.56`, #1 of all 256 subsets)** and
    **Calmar `46.57 -> 55.62` (`+19.4%`)** (MaxDD `$18.78 -> $21.10`, zero strictly dominating subsets).
  - **4 Certified Reserve Dossiers (Inactive — Strictly Excluded from Both Indexes & Executor Roster):**
    `AUDNZD.sota_roll7d_w120d_stack_m30_up.v1` (`corr=0.601` vs existing `AUDNZD 30m 14d` stack; lowers all-14 Sharpe
    `10.73 -> 10.63` & Calmar `46.57 -> 43.94`), `USDJPY.sota_roll14d_w180d_ens5_m45_up.v1` (`min_g2=+0.0161`; lowers all-14
    Sharpe `10.73 -> 10.50` & Calmar `46.57 -> 45.21`), `USDJPY.sota_roll7d_w180d_absstack_m45_up.v1` (lowers all-14 Sharpe
    `10.73 -> 10.53` & Calmar `46.57 -> 41.73`), and `USDJPY.sota_roll14d_w180d_absstack_m90_up.v1` (`corr=0.576` with and
    strictly dominated by promoted `7d` `USDJPY 90m` stack) are archived verbatim in `results/json/deriv_5gate_*_result.json`
    as inactive `certified_reserve` strategies alongside `USDJPY.sota_roll14d_stack_m45_up.v1` (`5` total reserves).
  - **Pre-Cutover Option 1 Amendment (`14 -> 18` Live Paper Strategies, `18/10/11` Caps, Native 7d & 14d Cadences):**
    Because `vultr` has not yet cut over from `6book` to `option1`, `--cutover option1` (`scripts/deriv_sota_executor.py`,
    `scripts/deriv_live_pnl_ledger.py`, `ops/deriv-sota-option1-cutover.conf`, `ops/deriv-sota-rolling-refit.service`) is
    amended cleanly in place from 14 to **18 live paper strategies** (`7` static + `11` rolling: `9` at `14d` cadence and
    `2` at `7d` cadence, all sharing Monday `00:00Z` `cadence_origin_utc_epoch = 1754870400` and served natively by the
    existing 6-hourly `deriv-sota-rolling-refit.timer` with zero core runtime changes; exact `18/10/11` open/USD/JPY caps,
    shared weekday NY `< 15:20` smoke window unchanged, `205d × 9 pairs` archive unchanged).
- **20. Parallel Research Campaign Phase 1 — Option 2 (`18 -> 20` Demo Books, `20/12/13` Caps, NY-Afternoon Session Specialist & 60-Day Recency Decay) (2026-12-08):**
  Under the standing Demo-only automatic promotion authority (Owner Decisions 17–19, `live_real_money_eligible = false`,
  strictly offline DEV `< 2026-08-01T00:00:00Z`, zero new broker feeds, zero new features), four exact-CPU
  production-trainer (`SGDClassifier` + `LGB_ROLLING_PARAMS_BASE`) 5-gate rolling strategies passed all 5 DEV gates
  (`p4t_prod_parity_cert_20261208` and `p4t_prod_parity_wave2_20261208`, archived with SHA-256 manifest at
  `/mnt/data/deriv-sota-lab/archive/p4t_phase1_20261208/MANIFEST_SHA256.txt`):
  - **2 New Promoted Demo Rolling Policies (`books/SOTA_ROLLING_INDEX.json`, `11 -> 13` rolling policies):**
    1. `USDJPY.sota_roll7d_w180d_nypm_absstack_m30_up.v1` (`content_id = b5aed709050cccf4`, `[USDJPY·30m·UP]`, `7d/180d`, `core66`, `ny_pm >= 12:30 America/New_York`, `absret`, `sidecal`, `raw_top_cov`, `cov=0.04`, `min_payout=1.78`): `+0d n=116`, `wr=0.7069`, `sub15 p10=0.6500` (program record), `worst=0.6277` (`min_n=94`), `G2 +0.1380` (`15/15`), `G4 17/17` (`0/16` joint), `corr=0.2608` vs 18-book (`+$72.21/yr`, lifts Sharpe `10.41 -> 10.73` and Calmar `47.65 -> 51.27`).
    2. `USDJPY.sota_roll7d_w180d_rec60_absstack_m90_up.v1` (`content_id = e24311d7639adce4`, `[USDJPY·90m·UP]`, `7d/180d`, `core66`, `ny`, `recency_half_life_days=60.0`, `absret`, `sidecal`, `raw_top_cov`, `cov=0.04`, `min_payout=1.80`): `+0d n=113`, `wr=0.6549`, `sub15 p10=0.5786`, `worst=0.6038` (`min_n=106`), `G2 +0.0629` (`13/15`), `G4 17/17` (`0/16` joint), `corr=0.3571` vs 18-book (`+$44.42/yr`, lifts Calmar `46.01 -> 47.81`).
    Joint 106-day DEV portfolio replay (`2026-02-23..2026-07-20`) on top of all 18 live Option 1 books lifts annualized flat-`$1` P&L from `$1,039.59/yr` to **`$1,156.22/yr (+11.2%)`**, Sharpe `11.594 -> 11.642`, and Calmar `52.20 -> 57.53` (`maxDD $19.92 -> $20.10`).
  - **2 New Certified Reserve Dossiers (Inactive — Strictly Excluded from Both Indexes & Executor Roster):**
    `USDJPY.sota_roll14d_w180d_rec60_stack_m45_platt_up.v1` and `USDJPY.sota_roll14d_w180d_rec60_stack_m45_raw_up.v1` (`results/json/deriv_5gate_USDJPY_sota_roll14d_w180d_rec60_stack_m45_{platt,raw}_up_v1_result.json`; exact production-trainer 5-gate passes kept in reserve because both lowered 18-book Sharpe & Calmar alongside existing `USDJPY 45m`).
  - **New `--cutover option2` Profile (`20/12/13` Caps; `--cutover option1` Preserved Immutable):**
    Because 18-book Option 1 is already activated on `vultr` (`phase1_option1_activation` immutable), `--cutover option1` (`18/10/11`, `ops/deriv-sota-option1-cutover.conf`) remains untouched for clean rollback, and `--cutover option2` (`20/12/13`, `phase1_option1_cohort_cutoff`, `phase1_option2_activation`, `ops/deriv-sota-option2-cutover.conf`) governs the 20-book cutover. Optional `session_mode` (`ny` | `ny_pm`) and `recency_half_life_days` (`0.0..365.0`) are validated fail-closed across `sota_rolling_runtime.py`, `deriv_sota_rolling_refit.py`, and `deriv_sota_executor.py` (`pre_proposal_gate` enforces `ny_pm` against `signal_close_utc` in `America/New_York` `>= 12:30` DST-correctly).
  - **Demo Per-Strategy Non-Overlap Cap (`--demo-enforce-book-nonoverlap`, Owner Option A, 2026-12-08; Amended to Staggered `--demo-max-open-per-book 2`, 2026-12-09):**
    On 2026-12-08 the owner approved **Option A** for Demo paper trading from Option 2 onward: pair `--demo-ignore-risk-limits` with Demo-only `--demo-enforce-book-nonoverlap` in `ops/deriv-sota-option2-cutover.conf` (strictly forbidden outside `--account-mode demo` and requiring `--run --demo-ignore-risk-limits`). On 2026-12-09 the owner amended this to **Option 2 (2 staggered open trades per strategy)** via Demo-only `--demo-max-open-per-book 2` (strictly forbidden outside `--account-mode demo` and requiring `--run --demo-ignore-risk-limits --demo-enforce-book-nonoverlap`; normal non-bypassed risk mode and live mode remain unconditionally capped at 1 open contract per strategy). This keeps daily loss caps, drawdown caps, total-open/currency-leg caps, and payout minimums off for Demo win-rate collection while bounding every strategy to at most `2` simultaneous open trades spaced at least half the contract duration apart across both broker-clock (`venue_clock_cooldown_active`) and bar-close (`same_pair_horizon_cooldown`) checks (`<= 40` simultaneous positions across 20 strategies, well below Deriv's 100-contract `OpenPositionLimit`).
- **21. Parallel Research Campaign Phase 2A — Option 3 (`20 -> 23` Demo Books, `23/12/14` Caps, Full London Session & Strictly Pre-Close 1-Second Microstructure Features, Zero New Broker Feeds) (2026-12-09):**
  Under the standing Demo-only automatic promotion authority (Owner Decisions 17–20, `live_real_money_eligible = false`, strictly offline DEV `< 2026-08-01T00:00:00Z`, zero holdout touches, zero US workstation Deriv traffic, zero new broker feeds), strict pre-close (`tick_ts < decision_ts`, `side="left"`) 18-feature 1-second microstructure verification (`p4t_phase2a_strict_left_20261209`, archived with SHA-256 manifest at `/mnt/data/deriv-sota-lab/archive/p4t_phase2a_20261209/MANIFEST_SHA256.txt`) passed exact production-trainer (`SGDClassifier` + `LGB_ROLLING_PARAMS_BASE`) 5-gate certification on 5 `min_payout = 1.80`-eligible `AUDJPY`/`AUDNZD` policies (`0/16` joint null passes each; a 6th `R=1.82`-only pass `left_audnzd_lf_m30_c14d.json` at `sub15 p10 = 0.550222` failed `build_sota_option1_books.py` recompute at `min_payout = 1.80` with `1.80 * 0.550222 - 1 = -0.0096 <= 0` and was fail-closed excluded with zero gate relaxation; `USDJPY ny_pm` & `ny 60m` strict-left runs failed `G4` and were rejected):
  - **3 New Promoted Demo Rolling Policies (`books/SOTA_ROLLING_INDEX.json`, `13 -> 16` rolling policies — #1-Sharpe subset among all `min_payout = 1.80`-eligible combinations across all 20 Option 2 incumbents on the full 90-day `2026-03-30..2026-07-31` DEV window, adding zero USD exposure):**
    1. `AUDJPY.sota_roll14d_w180d_lf_m1s_ens5_m30_up.v1` (`content_id = e7e261cae3724dcd`, `[AUDJPY·30m·UP]`, `14d/180d`, `core70 + 18 strict-left micro1s`, `london_full 08:00..15:30 Europe/London`, `nystroem-ens`, `sidecal`, `uniform`, `platt_ev`, `cov=0.04`, `min_payout=1.80`): `+0d n=130`, `wr=0.6385`, `worst=0.6385` (`min_n=111`), `sub15 12/13 p10=0.5818`, `G2 +0.0858`, `G4 17/17` (`0/16` joint), `corr=-0.011` vs 20-book.
    2. `AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1` (`content_id = d8cad357e1f62094`, `[AUDNZD·45m·UP]`, `14d/180d`, `core70 + 18 strict-left micro1s`, `london_full 08:00..15:15 Europe/London`, `recency_hl=60d`, `nystroem-lgb-stack`, `sidecal`, `uniform`, `raw_top_cov`, `cov=0.04`, `min_payout=1.80`): `+0d n=150`, `wr=0.6600`, `worst=0.6230` (`min_n=121`), `sub15 15/15 p10=0.6170`, `G2 +0.1300`, `G4 17/17` (`0/16` joint), `corr=+0.071` vs 20-book.
    3. `AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1` (`content_id = 9965d9912f27cebf`, `[AUDNZD·30m·UP]`, `7d/120d`, `core70 + 18 strict-left micro1s`, `ny`, `nystroem-lgb-stack`, `sidecal`, `uniform`, `raw_top_cov`, `cov=0.04`, `min_payout=1.80`): `+0d n=335`, `wr=0.6328`, `worst=0.5820` (`min_n=293`), `sub15 15/15 p10=0.6099`, `G2 +0.1195`, `G4 17/17` (`0/16` joint), `corr=+0.3135` vs 20-book.
    Joint 90-day DEV portfolio replay (`2026-03-30..2026-07-31`) on top of all 20 Option 2 incumbents lifts annualized flat-`$1` P&L from `$1,165.26/yr` to **`$1,416.87/yr (+21.6%)`**, Sharpe **`10.832 -> 11.798 (+0.966)`**, and Calmar **`57.98 -> 64.41 (+6.43)`** (`maxDD $20.10 -> $22.00`).
  - **2 New Certified Reserve Dossiers (Inactive — Strictly Excluded from Both Indexes & Executor Roster):**
    `AUDJPY.sota_roll7d_w180d_lf_m1s_ens5_m30_up.v1` (`corr=0.68` with promoted `14d` sibling) and `AUDNZD.sota_roll7d_w180d_lf_m1s_rec60_stack_m45_up.v1` (`corr=0.81` with and strictly dominated by promoted `14d` sibling), archived verbatim in `results/json/deriv_5gate_*_result.json`.
  - **New `--cutover option3` Profile (`23/12/14` Caps; `--cutover option1` & `--cutover option2` Preserved Immutable):**
    Adds shared strictly pre-close `build_micro1s_features_strict_left` (`MICRO1S_FEATURE_COLS`, 18 features) in `scripts/deriv_sota_tick_stream.py` (used by both live scoring and `scripts/deriv_sota_rolling_refit.py` for bit-exact `0.000e+00` live-vs-offline parity), fail-closed `feature_set` (`core` | `core_plus_micro1s`) and `session_mode` (`ny` | `ny_pm` | `london_full`) validation in `scripts/sota_rolling_runtime.py`, DST-correct `Europe/London` `08:00..16:00-H` gating in both the live scoring loop and `pre_proposal_gate` in `scripts/deriv_sota_executor.py`, `--seal-option2-cohort-cutoff` / `--record-option3-activation`, `DEMO_OPTION3` MVT support in `scripts/deriv_live_pnl_ledger.py`, `ops/deriv-sota-option3-cutover.conf` (retaining `--demo-max-open-per-book 2`, `<= 46` positions), and `ops/deriv-sota-rolling-refit.service` (`16` policies). `ops/deriv-sota-option1-cutover.conf` and `ops/deriv-sota-option2-cutover.conf` remain untouched for atomic rollback.

- **22. Hardened high-conviction Demo cutover — Option 3A (14 books, 14/7/8 caps) (2026-12-11):**
  The owner records completion of the hardened anti-bias re-verification of 25 strategies (lab report
  `/mnt/data/deriv-sota-lab/tests/p5_novel_research_20261209/reverify_certified_25/reverify_all_25_combined.json`):
  9 per-group passes (6 joint-25 passes), 7 calibrated-filter structural misses with strong underlying edge,
  and 9 genuine failures.
  The authorized roster retires all 8 genuine live failures, retains 12 strong/passing live incumbents, and promotes
  the 2 full hardened-pass AUDNZD Option 3 policies (`AUDNZD.sota_roll14d_w180d_lf_m1s_rec60_stack_m45_up.v1` and
  `AUDNZD.sota_roll7d_w120d_ny_m1s_stack_m30_up.v1`).
  Authorizes `--cutover option3a` (3 static + 11 rolling: 7 USDJPY, 6 AUDNZD, 1 AUDJPY; exact 14/7/8 open/USD/JPY caps),
  strictly Demo paper-only (`live_real_money_eligible = false`). Reuses the sealed Option 2 cutoff, requires a distinct
  `--record-option3a-activation` with prospective anchors for both additions and a weekday smoke from London open
  to before 15:20 New York (UTC < 21:00), and retains the Demo-only payout/risk bypass with at most 2 staggered
  open trades per book. The Option 1/2/3 profiles, books, and 16-policy rolling-refit service remain unchanged.

- **23. Option 3A live-vs-backtest parity fix & return to 1 non-overlapping trade per book — Option B (2026-12-11):**
  An empirical live-vs-backtest parity audit across all 14 active Option 3A strategies (`2026-12-07..2026-12-11`,
  `810,906` overlapping ticks, `12,771` bars, `561` settled live contracts) verified `0.0` raw-tick discrepancy,
  `787/787` (`100.00%`) signal-generation parity outside one planned restart minute, and `561/561` (`100.00%`)
  exact settlement match, while catching one real Demo-bypass defect: `--demo-ignore-payout-gate` bypassed
  `calibrated_ev_below_margin` unconditionally for `platt_ev` books, allowing
  `AUDNZD.sota_roll14d_w180d_absret_m15_up.v1` (`calibrated_win_prob = 0.5228..0.5380`) to fire `59` trades
  where the offline backtest abstained (`0` trades).
  The owner approves Option B:
  1. Keep ignoring low live broker payouts under `--demo-ignore-payout-gate`, while always enforcing each
     calibrated (`not is_raw_mode`) book's fixed backtest reference-payout calibrated EV gate
     (`calibrated_win_prob * ref_payout - 1 >= ev_margin`, with `ref_payout = 1.80` for `15m`, `1.82` for `30m+`,
     or higher if `min_payout_ratio` exceeds it; rejecting below-margin signals with
     `demo_reference_calibrated_ev_below_margin`). Raw-mode (`raw_top_cov`) and strict live paths are unchanged.
  2. Tighten `ops/deriv-sota-option3a-cutover.conf` from `--demo-max-open-per-book 2` back to
     `--demo-max-open-per-book 1` (strictly 1 non-overlapping open trade per book, `<= 14` total) to match the
     1-trade-at-a-time certification schedule, and update the paper-trading scorecard accordingly.

- **24. Option 4 Demo Expansion — 14 -> 17 Demo Books (`17/8/10` Caps, Full London & Tokyo Asia 120m Strict Whole-Contract + Triangular-Basis New York Afternoon 30m, Zero New Broker Feeds) (2026-12-12):**
  Following completion of the Astra 6.3 parallel research swarm's offline DEV (`< 2026-08-01T00:00:00Z`, zero holdout
  touches, zero US workstation Deriv traffic, zero new broker feeds) exact-CPU five-gate certifications, the owner
  selects **Option B** — expanding Demo paper trading from Option 3A (`14` books, `14/7/8` caps) to **Option 4
  (`--cutover option4`, `17` books: `3` static + `14` rolling, `17/8/10` caps, strictly Demo paper-only,
  `live_real_money_eligible = false`)**, retaining `--demo-ignore-payout-gate --demo-ignore-risk-limits
  --demo-enforce-book-nonoverlap --demo-max-open-per-book 1` (with reference-payout calibrated EV parity guard):
  - **3 New Promoted Demo Rolling Policies (`books/SOTA_ROLLING_INDEX.json`, `16 -> 19` rolling policies):**
    1. `AUDJPY.sota_roll7d_w120d_lf_rec60_stack_m120_up.v1` (`content_id = f3d02ed55e1b5c71`, `[AUDJPY·120m·UP]`, `7d/120d`, `core70`, `london_full` strict whole-contract `08:00..14:00 Europe/London`, `recency_hl=60d`, `nystroem-lgb-stack`, `sidecal`, `uniform`, `raw_top_cov`, `cov=0.04`, `block_val_gap_s=7260`, `cooldown_gap_s=7260`, `min_payout=1.80`): `+0d n=99`, `wr=0.6970`, `ev@1.82=+0.2685`, `sub15 12/12 p10=0.6472`, `worst=0.6168` (`min_n=99`), `G2 +0.1392` (`min +0.0603`), `G3 +4s 0.6970/+29s 0.6869`, `G4 17/17` (`1/16` joint).
    2. `USDJPY.sota_roll7d_w120d_tk_rec60_stack_m120_up.v1` (`content_id = 4918ea8494c8c44a`, `[USDJPY·120m·UP]`, `7d/120d`, `core66`, `tokyo_asia` strict whole-contract `09:00..16:00 Asia/Tokyo` / `00:00..07:00 UTC`, `recency_hl=60d`, `nystroem-lgb-stack`, `sidecal`, `uniform`, `raw_top_cov`, `cov=0.03`, `block_val_gap_s=7260`, `cooldown_gap_s=7260`, `min_payout=1.80`): `+0d n=107`, `wr=0.6636`, `ev@1.82=+0.2077`, `sub15 14/14 p10=0.6125`, `worst=0.6522` (`min_n=92`), `G2 +0.1241` (`min +0.1164`), `G3 +4s 0.6636/+29s 0.6449`, `G4 17/17` (`0/16` joint).
    3. `AUDNZD.sota_roll7d_w120d_nypm_tribasis_rec60_stack_m30_up.v1` (`content_id = c2f17d8c7958cb65`, `[AUDNZD·30m·UP]`, `7d/120d`, `core70 + 65 strict-left tribasis` `135` cols, `ny_pm >= 12:30 America/New_York`, `recency_hl=60d`, `nystroem-lgb-stack`, `sidecal`, `uniform`, `raw_top_cov`, `cov=0.04`, `cooldown_gap_s=1860`, `min_payout=1.80`): `+0d n=183`, `wr=0.6612`, `ev@1.82=+0.2034`, `sub15 15/15 p10=0.6134`, `worst=0.6010` (`min_n=183`), `G2 +0.1440` (`min +0.0860`), `G3 +4s 0.6612/+29s 0.6503`, `G4 17/17` (`0/16` joint).
  - **Runtime & Governance Surfaces (`--cutover option4`; All Protected Seals & Prior Cutover Profiles Preserved Byte-Identical):**
    Ports exact bit-for-bit 65-feature triangular-basis builder (`TRIANGULAR_BASKET_FEATURE_COLS`, `build_triangular_and_basket_1s_features`, single-row live fast path) into `scripts/deriv_sota_tick_stream.py`, adds `tokyo_asia`, `core_plus_tribasis`, `cooldown_gap_s`, and canonical `strict_whole_contract_session` helpers in `scripts/sota_rolling_runtime.py`, adds 7-day chunked memory-bounded streaming refit support in `scripts/deriv_sota_rolling_refit.py`, wires `--seal-option3a-cohort-cutoff` / `--record-option4-activation` / `--cutover option4` (`17/8/10` caps, `--demo-max-open-per-book 1` cap) into `scripts/deriv_sota_executor.py`, `scripts/vps_preflight.py`, and `scripts/deriv_live_pnl_ledger.py` (`DEMO_OPTION4`), creates `ops/deriv-sota-option4-cutover.conf`, and updates `ops/deriv-sota-rolling-refit.service` (`16 -> 19` policies). Live activation requires sealing `phase1_option3a_cohort_cutoff`, registering prospective G6 cohort anchors for all 3 added books, completing sequential offline rolling refits, and recording a weekday 17-book `--live-smoke` inside the Option 4 quote window (`UTC < 21:00` and before `14:50` New York).

## Open owner decisions

(Decision 1 is resolved above. Its background: strategy-eval §2 treats a moved up-rate outside [0.47, 0.53] as a
fake-flat mirage; on tick-settled Deriv labels the band also fires on genuine drift - USDJPY +6.8% over DEV,
`results/USDJPY_RESULTS.md` drift diagnosis. The USDJPY 15m UP kernel `e30nystroem` (15/15 paths, p10 0.5587) also
passed the pre-registered 16-shift sign-null diagnostic `a5null` for this one selected configuration (labels shifted
3..48 weeks, keeping drift and calendar structure; real p10 rank 17 of 17; none of the shifts met the goal path test;
`results/json/deriv_a5null_USDJPY_15m_result.json`); it does not replay the search, so it is not a search-adjusted
significance test. The sealed holdout remains the binding test.)

Decisions 5, 7, 8 and 14 are resolved above and decision 6 (the two-look sequential holdout) in Holdout discipline.
Decisions 3, 9, 10, 11, 12 and 13 are resolved in part; what stays open of each is listed here. Decisions 7 to 13
were raised by discovery round 6 on 2026-11-17, and the ranking agent's options and recommendations for them are in
`research/deriv_round6_2026-11-17/plan.json` (`owner_decisions`). Decision 14 was raised on the same day by the
commissioning of the quote survey and answered on 2026-11-18.

- **Decision 2 — Frozen books as an operational option.** Before owner decision 1, the only DEV-supported edges were
  frozen Dukascopy-trained USDJPY books scored on their training clock in true NY 13:00–16:35 / 18:00–22:00. They
  are benchmarks under the Deriv-only constraint, not deliverables, unless the owner decides otherwise.
- **Decision 3 — Repository closures** measured on mis-clocked data (neural/spectral/GRU/TSFM/Optuna nulls; pooling
  for the JPY/CAD/AUD/NZD family): reopened for stages 8, 9 and 10 on the Deriv feed (above); otherwise kept unless
  reopened.
- **Decision 4 — Non-Deriv inputs** (e.g. `macro_calendar.parquet`): excluded unless approved.
- **Decision 9 — Venue access, the rest.** The quote survey is to supply what the July archive lacks: the contract
  list of every pair; quotes for EURUSD, for 30 minutes and longer and for Rise/Fall Equal; and quotes outside
  July, which show whether the pricing rule still holds, which clock its daily pattern and the venue's daily close
  follow in winter (the 16:35 New York cut-off of the tradeability filter was measured in July only) and whether a
  contract is quoted between 18:00 and 20:00 New York. Its commissioning gave the first winter evidence
  (decision 14). Not decided: any contact with the trading server; the
  server's quotes after 2026-07-31, which belong to the holdout window (V-13); and one demo contract whose record
  keeps the venue's start and expiry times and its entry and exit ticks (the one retained receipt,
  `evidence/objects/e2512a4a…json`, keeps the proposal, purchase and terminal-record clocks only), which is what
  would check the label's settlement rule, and the tie rule of Rise/Fall Equal, against the venue. The demo
  contract is put to the owner when stage 7 is due.
- **Decision 10 — New keys, the rest.** Not asked: horizons of eight hours and one day, and contract types that pay
  on the size of a move. London and Asian decision sessions as separate keys are not added (the answer above).
- **Decision 11 — Closed families, the rest.** Not asked: frozen external checkpoints (stage 12) and a continuation
  model for admission (stage 13). The record treats a choice among a few listed settings inside each fold (`E-014`,
  and four stage-3 tests in that form) as outside the closed hyperparameter search; the owner can rule otherwise
  here.
- **Decision 12 — Additional observations, the rest.** The tests on other Deriv instruments (stage 11) are not
  released; only their collection is. For the seven pairs Deriv served about 365 days of ticks on 2026-11-14 (Deriv
  history depth above; the probe's longer retention reading is an artifact, `docs/DERIV_DEMO_EXECUTOR.md` probe
  (d)). Whether other instruments have the same limit is not verified; the probe that precedes the collection is to
  show it, and if they do, every day of delay shortens their overlap with the development window by one day.
  Everything from outside Deriv stays excluded: a repaired macro calendar, rates, options, signed executions, order
  books, news and the legacy-vendor history as a prior. The external checkpoints of stage 12 were pretrained
  outside the Deriv archive, so that stage waits for this decision as well as for decision 11.
- **Decision 13 — Evidence claims, the rest.** Reporting at quoted payouts beside the 0.541 certificate is settled
  by decision 5. Two items rest on the defaults above until the owner rules: continuing (adaptive) policies count
  only as forward diagnostics, so the parts of four stage 5-6 tests that update on the evaluated path with matured
  outcomes (`A-039`, `D-033`, `D-035`, `D-036`) stay held; and the complete search is not replayed under a null
  without a raw survivor and adequate power. Not asked yet: one registered forward look, at the whole basket and at
  `c2nysabs`, on data collected after the development window. It is put to the owner with numbers after the power
  count `E-010`; no candidate has been scored on any date after 2026-11-14, so nothing is lost by waiting.
- **Release of stages 5 and 6.** Inside the research scope and not released; stages 9 and 10 run ahead of them
  (answer of 2026-11-18, "All neural stages now"). Put to the owner at the stage-4 report.
