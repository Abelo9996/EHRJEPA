# State target and horizon integrity

> **Correction, 2026-12-10 (S05a).** The 2026-11-06 run below used an action
> table of **53** vocabulary codes (codes-file ICU items only), because the audit
> called `code_flags` without the trainer's prefixes and pattern. The trainer
> flags **807** of 2,851 codes. Its numbers describe that 53-code table, not the
> model as trained. The rerun under the trainer's table is in
> [Rerun under the trainer's action table](#rerun-under-the-trainers-action-table);
> the original text and [JSON](mimic-demo.json) are kept unchanged as the record.

2026-11-06. Two structural audits on **MIMIC demo training crops**, with no model
training or held-out evaluation. Three seeds independently initialize a tiny
2-layer, 32-dimensional EMA model and sample 8 batches of 4 crops, up to 512
events each. Within each seed the comparison uses identical weights and inputs.

## Target content

Perturb action code/value content while preserving observations, token roles,
positions and times. Repeat with observation perturbations as a positive control.
The metric is mean `||changed_target - target|| / ||target||` over windows with
observations. These are sampled windows, not independent patients.

| Seed | Windows | Legacy action change | Observation-only action change | Observation-only observation change |
| --- | ---: | ---: | ---: | ---: |
| 0 | 264 | 0.000174 | 0 | 0.499634 |
| 1 | 194 | 0.000379 | 0 | 0.605061 |
| 2 | 257 | 0.000574 | 0 | 0.693804 |

Legacy targets contain a direct action-content path even when only observation
outputs are pooled. The effect is **small at random initialization**; this says
nothing yet about the size of the effect after training or on downstream scores.
Observation-only targets eliminate this direct dependence without being constant.
Additional regression tests remove action tokens entirely and alter cached time
gaps, verifying that token positions and action-derived gaps do not reintroduce it.

## Time horizon

The old model indexes nonempty windows. Its `k` therefore need not be a calendar
offset. On the same crops, aggregated across seeds:

| k | Legacy pairs | Wrong calendar offset | Exact-calendar pairs | Wrong offset after fix |
| --- | ---: | ---: | ---: | ---: |
| 1 | 523 | 205 (39.2%) | 318 | 0 |
| 2 | 444 | 282 (63.5%) | 240 | 0 |
| 4 | 372 | 329 (88.4%) | 179 | 0 |

New mode matches an observation-bearing bin exactly `k × 4h` later **by bin
start**, skips absent target bins and preserves crop-completeness checks. It does
not claim that every source-to-target event gap is exactly `k × 4h`. It uses
sparse lookup, so a multi-year record gap cannot allocate years of empty states.
The time input is the nominal bin offset rather than the time of a future event.
Different pair counts are part of the result and must be accounted for in training
comparisons. At k>1, a source's exact target may differ from its legacy target;
the exact-calendar arm is not just a subset of the old pairs.

## Rerun under the trainer's action table

2026-12-10 (S05a), run during development, not preregistered. Same cache, seeds,
8 batches × 4 crops of ≤512 events, 4 h windows and random weights as above; the
only change is the action table, now built by the same helper as `Trainer`
(`ehrjepa.data.actions.state_code_tables`): 807 action codes, table SHA-256
`61c7bc90…2b67184` (full hash in the [JSON](mimic-demo-trainer-taxonomy.json)).
Rerunning with `--action-table codes_file_only` reproduces the original
`results` block exactly, so the action table is the only source of difference.

Target content (old = 53-code table, new = 807-code table):

| Seed | Windows old → new | Action tokens old → new | Legacy action change old → new | Obs-only action change (max abs) | Obs-only observation change old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 264 → 228 | 424 → 1,169 | 0.000174 → 0.000725 | 0 → 0 | 0.499634 → 0.516926 |
| 1 | 194 → 155 | 403 → 1,060 | 0.000379 → 0.001128 | 0 → 0 | 0.605061 → 0.624448 |
| 2 | 257 → 203 | 593 → 1,469 | 0.000574 → 0.001557 | 0 → 0 | 0.693804 → 0.718000 |

Time horizon, aggregated across seeds:

| k | Legacy pairs old → new | Wrong calendar offset old → new | Exact-calendar pairs old → new | Wrong offset after fix | Exact pairs with no legacy pair or another target, old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 523 → 320 | 205/523 (39.2%) → 110/320 (34.4%) | 318 → 210 | 0 → 0 | 0/318 → 0/210 |
| 2 | 444 → 251 | 282/444 (63.5%) → 152/251 (60.6%) | 240 → 127 | 0 → 0 | 78/240 → 28/127 |
| 4 | 372 → 197 | 329/372 (88.4%) → 177/197 (89.8%) | 179 → 75 | 0 → 0 | 136/179 → 55/75 |

Fewer windows and pairs follow because medications, ICD/HCPCS procedures and
input events no longer count as observations, so fewer windows have a state.

Each statement of the original report, checked against the rerun:

| Original statement | Under the trainer's table |
| --- | --- |
| Legacy targets contain a direct action-content path | Holds: nonzero in 3/3 seeds |
| The effect is small at random initialization | Holds relative to the observation control (0.0007–0.0016 vs 0.52–0.72), but it is 2.7–4.2× the original values; those values understate it |
| Observation-only targets remove this direct dependence without being constant | Holds: max absolute change 0 in 3/3 seeds; observation control 0.52–0.72 |
| Regression tests on removed actions and cached gaps | Holds: synthetic tests, independent of the table; still pass |
| Occupied `k` need not be a calendar offset | Holds: 110/320, 152/251, 177/197 pairs wrong |
| Exact-calendar lookup has zero wrong offsets | Holds at k=1/2/4 |
| Fewer pairs must be accounted for | Holds; counts are now 210/127/75 (not 318/240/179) |
| At k>1 exact targets can differ from legacy targets (not a subset) | Holds: 28/127 (k=2), 55/75 (k=4) |
| The "observation" set is the complement of the configured action table | True as a definition, but the original run's observation set included medications, procedures and input events, so its observation perturbations and observation-only targets covered those too |
| The per-seed and per-k numbers in the two tables above | Superseded for the trainer's taxonomy by the rerun tables |

These remain structural controls with random weights, not trained effects.

## Reproduce

```bash
.venv/bin/python -m ehrjepa.eval.state_integrity \
  --cache data/cache/mimic-demo \
  --codes-file configs/actions/mimic_icu_action_items.txt \
  --out docs/experiments/state-target-integrity/mimic-demo-trainer-taxonomy.json
```

Add `--action-table codes_file_only` (non-default) to reproduce the original
[mimic-demo.json](mimic-demo.json) results. Reports record `action_table`,
`action_codes_flagged` and `action_table_sha256`.

The [JSON](mimic-demo.json) contains per-seed counters and input/code hashes.
`--checkpoint /path/to/final.pt` evaluates fixed trained weights instead; seeds
then resample crops only. That experiment has **not** run: the trained checkpoints
are on the unreachable PC. The audit supports calendar-anchored models and returns
nonzero on failed or inconclusive corrected-arm controls.

The independent config switches are:

```yaml
objective:
  kind: state
  state_target_view: observations  # legacy default: all
  state_horizon_mode: calendar    # legacy default: occupied
```

Changing either switch requires a separate training run; resuming a checkpoint
under changed semantics is rejected. Old checkpoints still load with their old
defaults. Observation-only targets compact the retained tokens before encoding
and recompute time gaps between observations; simply masking attention keys would
leave position/count and cached-gap paths.

These changes do **not** establish causal dynamics. Online states still contain
actions; the predictor still receives intervening post-baseline actions and an
action count; action/observation definitions and source timestamps need further
validation. This “observation” set is the complement of the configured action
table, not an adjudicated set of physiological measurements. Prior methods have
not been audited. The historical GPU grid remains paused.
