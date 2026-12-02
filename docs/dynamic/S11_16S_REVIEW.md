# S11 r4-b (16s probe) — внешнее ревью прогона (disk-only)

**Object:** `experiments/_audit_checks/s11_v3_probe_16s.py` (machine `s11-v3-probe-16s`, subrevision 1),
artifact `results/local_probe/s11_v3_probe_16s.json`, log `logs/S11/s11_v3_probe_16s.log`,
report `docs/dynamic/S11_V3_PROBE_16S_REPORT.md`, TZ rev3 (`docs/TZ_S11_R4_B_16S.md`).
Mode: disk-only (tokenizer loaded locally only to re-tokenize `pool.texts`; **model not run**,
no forward calls, nothing modified except this file).

## VERDICT: **PASS**

All 9 checklist items reproduce numerically. 3 MINOR findings (none verdict-affecting).
`PASS` here means the instrument/artifact/report are internally consistent and the published
branch is the one the executable rule selects from these numbers. It does **not** mean "S11 is
executed": `DETECTED_STABLE` is a probe signal for the next design step (as the report and
`next_step` already state).

---

## 1. Provenance (sha256 disk == claim)

| object | disk | claim | match |
|---|---|---|---|
| script | `8342f791ab45a524` | `8342f791ab45a524` | yes |
| TZ rev3 | `843753fdee22107f` | `843753fdee22107f` | yes |
| zoo r2 | `d99e2c1645ace89b` | `d99e2c1645ace89b` | yes |
| enum r3 | `980876e2e5fba30b` | `980876e2e5fba30b` | yes |
| pool (n16 min384/max512) | `251ea70a8c6925a2` | `251ea70a8c6925a2` | yes |

- `pool_fp`: stored field in the pool file = `36f68b77ea1c6707` == claim (not a derived value).
- run config: `gpt2` / `cpu` / `fp32` / threads 4 / batch 1 / `eager` / seed 20261202 — all match claim.
- `md5_log`: recomputed over log lines 1..492 = `88b2840ecaa297db55ba7c298278e118` == claim.
  Line 492 is the `verdict(inf)=…` line, i.e. it **is inside** the cut; lines 493–495
  (`verdict=…`, `ARTIFACT …`, `S11_V3_PROBE_16S_DONE`) are exactly the 3 excluded final lines.
- `md5_snapshot_len` = 46449 = **character** count of that prefix (prefix is 46803 **bytes**).
  Consistent with the in-run invariant (`len(text) == md5_snapshot_len`, script lines 1024–1026) —
  see MINOR-1 about the ambiguous name.
- `--out`/`--log` copies are byte-identical to canon (artifact sha `ca6719818e5e2128` both,
  log sha `e673ace30b05ade5` both).

## 2. Gates by value (not by flag)

- **G-plan16**: 96/96 pilot rows match zoo r2 plan on `j,w,tok,n_cand,resid,bucket,jp` (0 mismatches).
  Independent re-tokenization of `pool.texts` + zoo `bucket()/candidates()` for 6 rows:
  `(0,1,6) tok=257 → 8 cands`, `(0,1,12) tok=345 → 8`, `(0,1,21) tok=4632 → 109`,
  `(0,1,23) tok=5562 → 109`, `(0,1,25) tok=3708 → 8`, `(0,1,28) tok=4866 → 25` — all equal
  to plan `n_cand`, planned `jp ∈ candidates`, `bucket(cnt[tok])` matches. Recomputed `n_cand`
  for **all 384** rows: 0 mismatches.
- **G-zoo16**: 96 matched rows, `max|stage1.inf − zoo.inf| = 0.0` (tol 1e-6), `n_missing=0`.
- **G2**: 384/384 rows: `jp != tok`, `bucket(cnt[jp]) == bucket(cnt[tok])` — 0 violations.
- **G3-identity**: recomputed `max|ce0 − ce0_repeat| = 0.0` from `doc_info` (== claim; rows
  `identity_dev` max 0.0).
- **G3-coverage**: stage1 rows with `n_fwd_mc != 1`: 0/384. Stage2: all 26 events (20 new + 6 pilot)
  satisfy `n_fwd_mc == n_cand == len(jps)` — 0 violations.
- **g_stage2_budget**: `n_fwd_stage2_total = 650` (559 new + 89 pilot + 2 null) ≤ 12000 — ok.

## 3. Forwards

- `n_forwards 1000 = n_base_calls 32 + n_fwd_new 968`; `n_base_calls = 2*16 = 32`.
- `n_fwd_new 968 = stage1_new 318 + s2_new 559 + s2_pilot 89 + null 2` (exact).
- `Σ doc_info.n_fwd_new = 318` == `n_fwd_stage1_new`; 16 log lines `stage1 doc=N new_fwd=…`
  agree with `doc_info` (0 mismatches).
- `n_fwd_reused 112 = n_measurements 1080 − n_fwd_new 968`; and
  `1080 = 384 rows + Σ n_fwd_mc 674 + null 22`. `n_fwd_reused ≥ 0` asserted in-run.
- stage2 counters: 650 = 559 + 89 + 2; `Σ n_fwd_new` over the 26 events = 648 exactly.

## 4. Events — independent recompute from `rows`

- Screen criterion `|inf| ≥ K·floor_d`, `K=100`, `floor_d` from claim: **new docs 22**, **pilot 6** —
  equal to `n_events_screened` / `events.pilot.screened`.
- Truncation: 22 > 20 → recomputed top-20 by `(-|inf|, doc, d, i, arm)` is **set-identical** to
  `events.new.list` (extra = ∅, missing = ∅). Dropped (rank 21/22):
  `(13,16,28,low) inf=-0.1904902` and `(9,16,0,low) inf=+0.1836433` — exactly `events.new.truncated`.
- Stability: for all 26 enumerated events, recomputed
  `sign(mean_inf)==sign(inf_screen) AND |mean_inf| ≥ 0.5·K·floor_d` == stored `stable`, 0 mismatches.
  Stable: **new 16**, **pilot 4** (== claim). `unstable_new` = 4 entries, same 4 rows.
- Null: 22 records, recomputed `|inf_null| ≥ thr` gives **11** extremes == `count_null` (**every**
  record's `extreme` flag agrees with its own arithmetic). All null docs ⊂ new docs.
- Descriptive sweeps (recomputed from rows): K=50 → 47/10, K=100 → 22/6, K=200 → 8/2 (exact match);
  enum-floor count (K·enum `floor_d`) → 13 new / 1 pilot (exact match).

## 5. Verdict branch replay

Branch order reproduced: gates `{g_plan16, g_zoo16.ok, g2, g3_identity, g3_coverage, g_stage2_budget}`
all `ok` → branch 1 not taken; `stable_new = 16 ≥ 1` → **DETECTED_STABLE**. Replay == claim;
`truncated=True` is irrelevant here because branch 2 precedes branch 3.
`verdict_rule` in the artifact is executable prose with the actual numbers
(`K=100.0`, `S=0.5`, `n_events_screened>20`, `top-20`, tie-break `(-|inf|, doc, d, i, arm)`,
`12000`, pilot outside all counters, branch order 1→2→3→4, explicit ban on
"DETECTED_STABLE ⇒ S11 is executable"). Status map: `DETECTED_STABLE→ANSWER_YES`,
`NO_STABLE_EXTREME→ANSWER_NO`, `INSTRUMENT_DEFECT`/`INSUFFICIENT_STAGE2` → non-answers carrying
`next_step` (Q-CLOSURE shape present).

## 6. Pilot control

- Expected screened (zoo r2 `rows.inf`, same K/floor) = 6; expected stable (enum r3 `rows.val.inf`,
  same sign/`S·K·floor_d`) = 4. Observed 6/4 → `control.match=True`.
- Per-event `mean_inf` (this run, stage 2) vs enum r3 `val.inf`: `max|dev| = 0.0` (6/6, tol 1e-6).
- Control is labelled descriptive and is excluded from branches 2–4 — correct.

## 7. Report == artifact

Parsed all 30 numeric table rows of the report against `events.new.list` + `events.pilot.list`
(doc,d,i,arm,j,jp,n_cand,inf_screen,mean_inf,sign_same,|mean|≥S·K·floor,stable): **0 mismatches**
(inf/mean tol 5e-5). Also equal to artifact: screened/enumerated/truncated/stable = 22/20/2/16,
pilot 6/6/4, K-sweep 47/22/8 & 10/6/2, enum-floor 13/1, null 11, budget 650, plan/actual 7548/1000,
32/968/112, 559/89/2, wall 811.4 s, start `2026-12-02T04:11:41`, finish `2026-12-02T04:25:12`,
per-doc density table (e.g. doc 13: 7/24 = 0.292). `**Status:**` line carries the scope
(channel `inf`, pool n16, docs 4..15, K/S, floor panel). Markers present in report and log;
CJK absent in report, script and log.

## 8. Trackio (`.trackio/prism.db`)

Exactly one run `expS11_probe_16s_r1` (no duplicates), 12 metric points:
`start (t=0, {stage, t0}, no md5_log)` → `init, pool, selection, model, stage1 (298.4 s),
stage2 (809.7 s), stats`; final point `{finished_at, status: "ok", duration_s: 811.5}`;
`md5_log = 88b2840ecaa297db55ba7c298278e118` == claim, appears once (final stats point).

## 9. Honesty / limitations

- Report does **not** claim S11 executed: the only occurrence of «S11 исполнен» is inside the
  explicit prohibition quote; `next_step` names the detector-machine design as future work.
- Descriptive counts (K-sweep, enum-floor, null) are in a separate section headed
  "в вердикт НЕ входят"; pilot stability is marked control-only. Verdict section cites only
  `event_rule` numbers.

---

## New findings

**MINOR-1 (field semantics).** `md5_snapshot_len = 46449` is a **character** count, while
`md5_log` is over **bytes**: the same prefix is 46803 bytes (Δ = 354, the Cyrillic 2-byte chars).
The in-run assert uses the same measure, so nothing breaks, but a checker comparing this field to
`wc -c` of the log prefix sees a 354 mismatch. Suggest recording byte length as well (or renaming
to `md5_snapshot_chars`) — semantics change ⇒ machine subrevision bump, so this is a carry-over
for the next revision, not a re-run.

**MINOR-2 (canon/copy inverted in prose).** Report line cites the log as `/tmp/s11_16s.log` and the
`logs/S11/…` file as "копия лога"; artifact fields are correct (`canon_log = logs/S11/…`,
`log_path = /tmp/…`). Canon should be cited first so the /tmp copy expiring does not orphan the
reference.

**MINOR-3 (trackio config completeness).** Run config has `device, model, log, revision, script_sha,
seed` but no `md5` key (AGENTS trackio rule 5) and `log` points at the `/tmp` copy. The log md5 is
present in the final metric point and matches the claim, so provenance is not lost — only the
config-level convention is short.

**Observation (not a defect, for the next design step).** `count_null = 11/22` (50%) vs the
"one extreme j′ per bucket" anticipation 0.673: same-bucket random draws clear `K·floor_d` about as
often as screen events do, so the *screen* counter is not a rarity statistic. The report publishes
this as descriptive and the verdict does not use rarity. Stability distribution of the 16 stable
events: `|mean_inf|/thr` from 0.59 to 21.25 — 5 events in [0.59, 0.70] (marginal), 11 in ≥1.0·thr,
2 in ≥5·thr (docs 5 and 10). The verdict therefore does not hinge on knife-edge events, but the
next (detecting) machine should carry the null rate and the marginal band explicitly in its power
calculation.

S11_16S_REVIEW_DONE
