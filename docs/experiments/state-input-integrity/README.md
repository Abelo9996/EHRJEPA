# Prediction-time state inputs (S04)

2026-12-10. Run during development; **not preregistered**. Structural audit of the
state model's predictor inputs on **MIMIC demo training crops**, plus a timing
audit of the action source tables. No model training (only unit-test smoke
steps), no held-out data. Counts below are pairs or tokens from sampled crops,
not independent patients.

## What the code does (read, then pinned by tests)

`src/ehrjepa/models/state.py`, legacy path (`build_pairs`, the `prefix[r, u] -
prefix[r, t]` sums):

1. **Plan echo: confirmed.** The plan is every action of windows `t .. t+k-1`.
   `s_t` pools encoder rows at window `t`'s observation positions; the encoder is
   causal, so the last of them (the *baseline position*) has attended to every
   action of window `t` sorted before it. Those actions enter twice: in `s_t` and
   in the plan. Same-minute ties are ordered by code string
   (`canonical.py` sorts by subject, time, code), so whether a simultaneous action
   lands before or after the baseline depends on the code's spelling.
2. **Post-baseline actions and count: confirmed for windows after `t`.** For a
   target beyond window `t+1`, the plan and its `log1p(count)` include actions
   recorded after post-baseline observations. In window `t` itself no action can
   follow a post-baseline observation (the baseline is its last observation).
   `Δt` in `occupied` mode is `first[u] - last[t]`: it reads the first event time
   of the target window, which is post-baseline. `calendar` mode already replaces
   it with the nominal offset. Pair selection depends on whether the target
   window has an observation, which is inherent to the objective.
3. **Source timestamps: confirmed, and broader than stated.** See the timing
   table: procedure codes are date-only, prescriptions are order starts, and ICU
   actions are stamped at `storetime` (documentation), not `starttime`.

`tests/test_state.py` pins each point: the legacy plan changes, and `s_t` changes,
when window-`t` actions before the baseline are perturbed; the legacy plan
changes when actions after window `t` are perturbed.

## New switches (all opt-in; defaults reproduce legacy outputs bit for bit)

```yaml
objective:
  kind: state
  state_plan_window: first_window   # legacy: windows; also after_state
  state_action_count: false         # legacy: true
  state_plan_sources: exclude_date_only  # legacy: all
```

| Switch | Value | Plan / predictor input |
| --- | --- | --- |
| `state_plan_window` | `windows` | Legacy: all actions of windows `t .. t+k-1` |
| | `after_state` | Actions strictly after the baseline position, before the target window |
| | `first_window` | Actions strictly after the baseline position, in window `t` only; one plan for all `k` |
| `state_action_count` | `false` | Drops the `log1p(count)` term (module still built, so shapes/init match) |
| `state_plan_sources` | `exclude_date_only` | Drops `ICD9Proc/`, `ICD10PCS/`, `HCPCS/` from the plan; they stay in the encoder input |

Each is validated at config load (strings no longer coerce to `true` for bool
fields), recorded in the checkpoint's `model_config`, and resuming a checkpoint
trained under another value is refused. `exclude_date_only` stores a
`plan_table` buffer only when selected, so legacy `state_dict`s load unchanged.
Legacy equivalence was checked against the HEAD model code on 24 config
combinations (pool × target view × horizon mode × target mode): identical
predictions, targets and pair indices.

What `first_window` + `calendar` close: no token visible to `s_t` is in the plan;
no action after window `t`, and no future event time, reaches the predictor.
What they do not close: with `occupied` horizons `Δt` still reads the target's
first event time; under `admission` anchors a post-baseline admission can end
window `t` early; plan order is **record order**, and ICU records are
documentation-timed (below).

## Plan composition on training crops

Same crops as S01/S02: seeds 0–2 × 8 batches × 4 crops of ≤512 events (96 crops,
49,152 tokens; 3,698 action tokens under the trainer's taxonomy, 34 of them
date-only), 4 h calendar windows. "Echo" = legacy plan tokens at or before the
baseline position. Pair sets are identical across plan modes; the audit's
independent token split matched the model's own plan counts on every pair (0
mismatches).

| Horizon mode | k | Pairs | Echo | First window | After first window | After a post-baseline observation | Empty plan, legacy | Empty, `after_state` | Empty, `first_window` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| occupied | 1 | 320 | 1052/1186 (88.7%) | 134/1186 (11.3%) | 0/1186 | 0/1186 | 172/320 (53.8%) | 285/320 (89.1%) | 285/320 (89.1%) |
| occupied | 2 | 251 | 490/1291 (38.0%) | 112/1291 (8.7%) | 689/1291 (53.4%) | 472/1291 (36.6%) | 101/251 (40.2%) | 116/251 (46.2%) | 220/251 (87.6%) |
| occupied | 4 | 197 | 249/1284 (19.4%) | 92/1284 (7.2%) | 943/1284 (73.4%) | 672/1284 (52.3%) | 66/197 (33.5%) | 71/197 (36.0%) | 172/197 (87.3%) |
| calendar | 1 | 210 | 968/1092 (88.6%) | 124/1092 (11.4%) | 0/1092 | 0/1092 | 82/210 (39.0%) | 179/210 (85.2%) | 179/210 (85.2%) |
| calendar | 2 | 127 | 409/1025 (39.9%) | 77/1025 (7.5%) | 539/1025 (52.6%) | 450/1025 (43.9%) | 32/127 (25.2%) | 44/127 (34.6%) | 106/127 (83.5%) |
| calendar | 4 | 75 | 200/701 (28.5%) | 47/701 (6.7%) | 454/701 (64.8%) | 338/701 (48.2%) | 18/75 (24.0%) | 24/75 (32.0%) | 62/75 (82.7%) |

Of the echo tokens, 21 (k=1, both modes) share the baseline's exact minute.
Date-only tokens in legacy plans: occupied 8/17/28 and calendar 5/12/13 for
k=1/2/4; at k=1 all of them are echo. The corrected `first_window` plan is empty
for 83–89% of pairs; any training comparison must report this coverage.

### Correction to the S01/S02 audit setup

`ehrjepa.eval.state_integrity.main` builds its action table with
`code_flags(vocab.codes, codes_file=...)`, whose prefixes and patterns default to
empty: only the codes-file ICU items (53 vocabulary codes) were actions, versus
807 under the trainer's default taxonomy. On the same crops, the codes-file-only
table reproduces S02's pair counts exactly (occupied 523/444/372, calendar
318/240/179); the trainer's taxonomy gives 320/251/197 and 210/127/75. S01's
action perturbations therefore covered procedure/ingredient items only. S05a
(2026-12-10) fixed the audit and reran S01/S02 under the trainer's table; see
[the rerun](../state-target-integrity/README.md#rerun-under-the-trainers-action-table).

## Action source timestamps (MEDS train split, 80 subjects)

Raw column = share of MEDS events whose (subject, code, time) equals a raw row's
value in that column. "Not action in cache" = events whose cache token is not
flagged as an action (rare codes mapped to ancestors such as a bare `HCPCS`,
which no action prefix matches): 483 of 55,458 source action events in total.

| Source | Raw table | Tokens | 00:00 | On the hour | = admit time | = discharge time | Raw column match | Not action in cache | Class |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `NDC/` | prescriptions | 11,814 | 2.3% | 100.0% | 0.1% | 0.02% | starttime 100% (stoptime 3.8%) | 285 | order_timed |
| `MIMIC_IV_Drug/` | prescriptions | 2,195 | 3.1% | 100.0% | 0.1% | 0% | starttime 100% (stoptime 3.4%) | 21 | order_timed |
| `ICD9Proc/` | procedures_icd | 349 | 100% | 100% | 0.9% | 0% | chartdate 100% | 7 | date_only_billing_timed |
| `ICD10PCS/` | procedures_icd | 278 | 100% | 100% | 2.9% | 0% | chartdate 100% | 6 | date_only_billing_timed |
| `HCPCS/` | hcpcsevents | 49 | 100% | 100% | 0% | 0% | chartdate 100% | 18 | date_only_billing_timed |
| inputevents | inputevents | 17,550 | 0.0% | 1.2% | 0% | 0% | storetime 100% (starttime 40.2%, endtime 11.5%) | 73 | documentation_timed |
| procedureevents | procedureevents | 1,226 | 0% | 1.1% | 0% | 0% | storetime 100% (starttime 26.3%, endtime 3.8%) | 70 | documentation_timed |
| ingredientevents | ingredientevents | 21,997 | 0.0% | 1.0% | 0% | 0% | storetime 100% (starttime 43.6%, endtime 16.3%) | 3 | documentation_timed |

`storetime − starttime` (minutes; rows of the same tables): inputevents p10/p50/p90
0/4/254, ≥240 min 10.7%, negative 5.5%, stored at/after `endtime` 36.4%;
procedureevents 0/148/4721, ≥240 min 46.3%, at/after `endtime` 70.8%;
ingredientevents 0/7/323, ≥240 min 13.0%. Prescriptions: 4,614 of 14,009 orders
link to an eMAR "Administered"/"Started" row by `pharmacy_id`; first
administration − `starttime` p10/p50/p90 −38/60/1161 min, equal for 1.2%,
administered before `starttime` for 25.2%.

Classes are assigned only from this evidence: `date_only_billing_timed` = 100%
match to a date column and 100% at 00:00; `order_timed` = 100% match to
`prescriptions.starttime` (an order field; administration is in eMAR, which the
ETL does not load); `documentation_timed` = 100% match to `storetime`. The last
is a fourth label: the evidence fits none of administration-, order- or
date-timed. **No source is administration-timed** in this MEDS build, so an
"administration-timed only" plan would be empty; `exclude_date_only` is the
restriction the evidence supports. No source was left `undetermined`.

Whole train split (not crops): 643 of 645 date-only action tokens are followed
by an observation of the same patient on the same day, and 351 of 645 by one in
the same 4 h window, i.e. they sit before that window's baseline. For all other
action tokens the same-window figure is 48,276 of 54,330.

## Not verified

- Full MIMIC-IV: every number here is the 100-patient demo.
- Trained checkpoints: whether a trained predictor uses the echo or the count is
  unmeasured; these are input-structure counts, not effects.
- ICU actions are documentation-timed, so "after the baseline" means after it in
  the record; an infusion started before the baseline but stored after it is in
  the plan. An ETL variant using `starttime`/eMAR was not built.
- Observation timestamps (chartevents `storetime`, labs) were not audited.

## Reproduce

```bash
.venv/bin/python -m ehrjepa.eval.state_inputs \
  --cache data/cache/mimic-demo \
  --meds data/meds/mimic-demo \
  --raw data/mimic-iv-demo/mimic-iv-clinical-database-demo-2.2 \
  --codes-file configs/actions/mimic_icu_action_items.txt \
  --out docs/experiments/state-input-integrity/mimic-demo.json
```

The [JSON](mimic-demo.json) holds per-seed and aggregate counts, the timing
evidence, and SHA-256 hashes of the cache, vocabulary, MEDS split, raw tables,
codes file, the installed `meds_etl` MIMIC mapping, and the audit/model code. It
contains aggregates only. The command exits nonzero if the independent plan
split and the model's counts disagree on any pair.
