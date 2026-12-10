"""The action-conditioned state model, the MLM baseline, and their plumbing.

Pinned here:

1. Windowing: calendar and admission windows, ties grouped by time, padding -1.
2. The action/observation split by MEDS code prefix, pattern and codes file.
3. No future leakage across windows: ``s_t`` (online) and the target state of
   window ``t`` do not move when anything after window ``t`` changes, and the
   prediction for ``(t, t+k)`` does not move when observations after ``t`` or
   actions at or after ``t+k`` change -- while it *does* move with the actions
   in ``t..t+k-1``, unless the model is ``action_blind``.
4. The EMA target: no gradient, and the attention pooler moves with the encoder.
5. The loss is finite (including a batch with no scorable pair), backward runs.
6. The trainer runs both kinds end to end, and the probe reloads the checkpoint
   with its action table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ehrjepa.data.actions import (
    DEFAULT_ACTION_PATTERNS,
    DEFAULT_ACTION_PREFIXES,
    DEFAULT_ADMISSION_PREFIXES,
    assign_windows,
    code_flags,
    window_stats,
)
from ehrjepa.data.dataset import EventSequenceDataset, collate_events
from ehrjepa.data.tokenize import MASK_ID
from ehrjepa.eval import probe
from ehrjepa.eval.finetune import build_model
from ehrjepa.eval.state_integrity import calendar_horizons, perturb_content, target_integrity
from ehrjepa.eval.state_sensitivity import action_sensitivity
from ehrjepa.models.jepa import EHRJEPAConfig
from ehrjepa.models.mlm import EHRMLM, mlm_inputs
from ehrjepa.models.state import EHRStateModel
from ehrjepa.objectives.ar import ar_loss_chunked
from ehrjepa.objectives.latent import LatentObjective
from ehrjepa.objectives.loss import ObjectiveConfig
from ehrjepa.train.config import load_config
from ehrjepa.train.pretrain import LOG_COLUMNS, Trainer

REPO = Path(__file__).resolve().parents[1]
DEBUG_CONFIG = REPO / "configs" / "pretrain_debug.yaml"
DEMO_CACHE = REPO / "data" / "cache" / "mimic-demo"
ITEMS = REPO / "configs" / "actions" / "mimic_icu_action_items.txt"

requires_cache = pytest.mark.skipif(
    not (DEMO_CACHE / "meta.json").exists(), reason="mimic-demo cache is not built"
)

VOCAB = 64
ACTION_LO = 40  # codes 40..63 are actions in the synthetic vocabulary
DAY = 1440
#: Within-window offsets (minutes) of the five events of each window; two ties.
OFFSETS = (0, 60, 60, 120, 600)
#: Which of the five slots are actions.
ACTION_SLOTS = (1, 3)
N_WINDOWS = 6


def _config(**overrides) -> EHRJEPAConfig:
    values = dict(
        vocab_size=VOCAB,
        dim=32,
        depth=2,
        heads=4,
        mlp="gelu",
        mlp_ratio=2.0,
        dropout=0.0,
        n_freq=8,
        causal=True,
        build_predictor=False,
        target_mode="shared",
        recon_head=True,
        state_horizons=[1, 2, 4],
        state_window_minutes=DAY,
    )
    values.update(overrides)
    return EHRJEPAConfig(**values)


def _model(**overrides) -> EHRStateModel:
    torch.manual_seed(0)
    model = EHRStateModel(_config(**overrides))
    table = torch.zeros(VOCAB, dtype=torch.bool)
    table[ACTION_LO:] = True
    model.set_code_tables(table)
    return model.eval()


def _batch(batch: int = 2) -> dict[str, torch.Tensor]:
    """``N_WINDOWS`` calendar days of five events each; slots 1 and 3 are actions."""
    g = torch.Generator().manual_seed(3)
    times, codes = [], []
    for w in range(N_WINDOWS):
        for slot, off in enumerate(OFFSETS):
            times.append(w * DAY + off)
            lo, hi = (ACTION_LO, VOCAB) if slot in ACTION_SLOTS else (4, ACTION_LO)
            codes.append(int(torch.randint(lo, hi, (1,), generator=g)))
    length = len(times)
    return {
        "code_id": torch.tensor(codes).repeat(batch, 1),
        "value_bin": torch.randint(0, 11, (batch, length), generator=g),
        "value_z": torch.randn(batch, length, generator=g),
        "age": torch.rand(batch, length, generator=g) * 90,
        "log_delta": torch.rand(batch, length, generator=g) * 3,
        "attention_mask": torch.ones(batch, length, dtype=torch.long),
        "time_min": torch.tensor(times).repeat(batch, 1),
        "at_end": torch.ones(batch, dtype=torch.bool),
    }


def _positions(window: int, kind: str) -> list[int]:
    """Token positions of ``kind`` (``obs``/``act``/``all``) in ``window``."""
    base = window * len(OFFSETS)
    out = []
    for slot in range(len(OFFSETS)):
        is_act = slot in ACTION_SLOTS
        if kind == "all" or (kind == "act") == is_act:
            out.append(base + slot)
    return out


def _tamper(batch: dict, positions: list[int], action: bool, seed: int = 11) -> dict:
    out = {k: v.clone() for k, v in batch.items()}
    g = torch.Generator().manual_seed(seed)
    lo, hi = (ACTION_LO, VOCAB) if action else (4, ACTION_LO)
    idx = torch.tensor(positions)
    out["code_id"][:, idx] = torch.randint(
        lo, hi, (out["code_id"].shape[0], len(positions)), generator=g
    )
    out["value_bin"][:, idx] = torch.randint(
        0, 11, (out["code_id"].shape[0], len(positions)), generator=g
    )
    out["value_z"][:, idx] = torch.randn(out["code_id"].shape[0], len(positions), generator=g)
    return out


def _prediction(model: EHRStateModel, batch: dict, t: int, k: int) -> torch.Tensor:
    """Row 0's prediction for the pair ``(t, t + k)``."""
    with torch.no_grad():
        out = model(batch)
    sizes = out.extras["horizon_sizes"].tolist()
    slot = model.config.state_horizons.index(k)
    start = sum(sizes[:slot])
    rows, cols = out.target_index
    rows, cols = rows[start : start + sizes[slot]], cols[start : start + sizes[slot]]
    hit = ((rows == 0) & (cols == t + k)).nonzero(as_tuple=True)[0]
    assert hit.numel() == 1, (t, k)
    return out.predictions[start + int(hit)]


# --------------------------------------------------------------------------- #
# Windowing and the action split
# --------------------------------------------------------------------------- #


def test_calendar_windows_group_by_day_keep_ties_together_and_mark_padding() -> None:
    times = torch.tensor([[0, 10, 10, DAY - 1, DAY, DAY, 5 * DAY + 3, 0, 0]])
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    window, n = assign_windows(times, valid, DAY)
    assert window.tolist() == [[0, 0, 0, 0, 1, 1, 2, -1, -1]]
    assert n.tolist() == [3]
    # A crop that starts mid-history lands every event in the same day bucket,
    # so the windows are a function of time, not of where the crop began.
    shifted, _ = assign_windows(times[:, 3:7], valid[:, 3:7], DAY)
    assert shifted.tolist() == [[0, 1, 1, 2]]
    hours, n4 = assign_windows(times, valid, 4 * 60)
    assert n4.tolist() == [4]
    assert hours[0, :3].tolist() == [0, 0, 0]


def test_admission_windows_count_from_the_admission_including_simultaneous_events() -> None:
    # Day 0 outpatient; admission at 20:00 on day 2, with a lab sorted *before*
    # the admission code at the same minute; the stay then crosses midnight.
    t_adm = 2 * DAY + 1200
    times = torch.tensor([[0, 5, t_adm, t_adm, t_adm + 60, t_adm + 300, t_adm + 1800]])
    admission = torch.tensor([[0, 0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.ones_like(admission)
    window, n = assign_windows(times, valid, DAY, admission)
    assert window.tolist() == [[0, 0, 1, 1, 1, 1, 2]]
    assert n.tolist() == [3]
    # Calendar windows split the first admission day at midnight instead.
    calendar, _ = assign_windows(times, valid, DAY)
    assert calendar.tolist() == [[0, 0, 1, 1, 1, 2, 3]]


def test_mimic_action_split_by_prefix_pattern_and_codes_file(tmp_path: Path) -> None:
    codes = [
        "[PAD]",
        "NDC/00338004904",
        "MIMIC_IV_Drug/Heparin",
        "ICD10PCS/0BH17EZ",
        "ICD9Proc/96.04",
        "HCPCS/99223",
        "MIMIC_IV_ITEM/225158/Continuous Med",  # inputevents
        "MIMIC_IV_ITEM/225792",  # procedureevents (ventilation) -- only via the file
        "MIMIC_IV_ITEM/220045",  # chartevents heart rate
        "MIMIC_IV_LABITEM/50912",
        "MIMIC_IV_OMR/BMI (kg/m2)",  # two slashes, not inputevents
        "ICD10CM/I50.9",
        "MIMIC_IV_Admission/EW EMER.",
        "MIMIC_IV_Admission_Location/TRANSFER FROM HOSPITAL",
    ]
    flags = code_flags(codes, DEFAULT_ACTION_PREFIXES, DEFAULT_ACTION_PATTERNS)
    assert flags.tolist() == [False] + [True] * 6 + [False] * 7
    listed = tmp_path / "items.txt"
    listed.write_text("# comment\nMIMIC_IV_ITEM/225792\n\n")
    with_file = code_flags(codes, DEFAULT_ACTION_PREFIXES, DEFAULT_ACTION_PATTERNS, listed)
    assert with_file[7] and int(with_file.sum()) == 7
    admission = code_flags(codes, DEFAULT_ADMISSION_PREFIXES)
    assert admission.nonzero()[0].tolist() == [12]
    shipped = ITEMS.read_text().splitlines()
    assert "MIMIC_IV_ITEM/225792" in shipped  # invasive ventilation
    assert "MIMIC_IV_ITEM/220045" not in shipped  # heart rate stays an observation


# --------------------------------------------------------------------------- #
# Leakage
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("pool", ["last", "mean", "attn"])
def test_states_and_targets_at_t_do_not_see_tokens_after_window_t(pool: str) -> None:
    model = _model(state_pool=pool, target_mode="ema")
    batch = _batch()
    t = 2
    later = [p for w in range(t + 1, N_WINDOWS) for p in _positions(w, "all")]
    tampered = _tamper(_tamper(batch, later, action=False), _positions(t + 1, "act"), True)
    with torch.no_grad():
        before = model.build_pairs(batch)
        after = model.build_pairs(tampered)
    assert torch.equal(before.states[:, : t + 1], after.states[:, : t + 1])
    assert before.targets is not None and after.targets is not None
    assert torch.equal(before.targets[:, : t + 1], after.targets[:, : t + 1])
    # Control: the tampering did reach the later windows.
    assert not torch.equal(before.states[:, t + 1 :], after.states[:, t + 1 :])


@pytest.mark.parametrize("pool", ["last", "attn"])
def test_prediction_sees_actions_in_between_but_no_future_observation(pool: str) -> None:
    model = _model(state_pool=pool)
    batch = _batch()
    t, k = 1, 2
    base = _prediction(model, batch, t, k)
    # Every observation after window t, and every action at or after t + k.
    future_obs = [p for w in range(t + 1, N_WINDOWS) for p in _positions(w, "obs")]
    future_act = [p for w in range(t + k, N_WINDOWS) for p in _positions(w, "act")]
    tampered = _tamper(_tamper(batch, future_obs, action=False), future_act, action=True, seed=5)
    assert torch.equal(base, _prediction(model, tampered, t, k))
    # The actions of windows t .. t+k-1 are the conditioning input: they move it.
    between = [p for w in range(t, t + k) for p in _positions(w, "act")]
    moved = _prediction(model, _tamper(batch, between, action=True, seed=6), t, k)
    assert not torch.allclose(base, moved)


def test_action_blind_predictions_ignore_the_actions_in_between() -> None:
    model = _model(state_actions=False)
    batch = _batch()
    t, k = 1, 2
    base = _prediction(model, batch, t, k)
    # Only actions in windows t+1 .. t+k-1 (those in t also feed s_t through the
    # encoder, which the blind variant keeps): the predictor input is zeroed.
    between = [p for w in range(t + 1, t + k) for p in _positions(w, "act")]
    assert torch.equal(base, _prediction(model, _tamper(batch, between, action=True), t, k))


def test_the_last_window_of_a_cut_crop_is_never_a_target() -> None:
    model = _model()
    batch = _batch()
    with torch.no_grad():
        full = model(batch)
        batch["at_end"] = torch.zeros(2, dtype=torch.bool)
        cut = model(batch)
    assert int((full.target_index[1] == N_WINDOWS - 1).sum()) > 0
    assert int((cut.target_index[1] == N_WINDOWS - 1).sum()) == 0
    # Horizon arithmetic: with all six windows usable, k pairs per row = 6 - k.
    assert full.extras["horizon_sizes"].tolist() == [2 * 5, 2 * 4, 2 * 2]


# --------------------------------------------------------------------------- #
# EMA, loss
# --------------------------------------------------------------------------- #


def test_ema_targets_carry_no_gradient_and_the_attention_pool_follows_the_online_one() -> None:
    model = _model(state_pool="attn", target_mode="ema").train()
    assert model.target_pool is not None
    assert not any(p.requires_grad for p in model.target_encoder.parameters())
    assert not any(p.requires_grad for p in model.target_pool.parameters())
    out = model(_batch())
    assert not out.targets.requires_grad
    assert out.predictions.requires_grad
    before = model.target_pool.query.detach().clone()
    with torch.no_grad():
        model.state_pool.query.add_(1.0)
    model.update_ema(0.75)
    expected = 0.75 * before + 0.25 * model.state_pool.query.detach()
    assert torch.allclose(model.target_pool.query, expected)


@pytest.mark.parametrize("actions", [True, False])
@pytest.mark.parametrize("view", ["all", "observations"])
def test_state_loss_is_finite_with_ar_and_sigreg_and_backward_runs(
    actions: bool, view: str
) -> None:
    model = _model(target_mode="ema", state_actions=actions, state_target_view=view).train()
    objective = LatentObjective(
        ObjectiveConfig(kind="state", lambda_recon=0.1, lambda_sigreg=0.05, sigreg_directions=16),
        recon_head=model.recon_head,
    )
    out = model(_batch())
    losses = objective(out)
    assert all(torch.isfinite(losses[k]) for k in ("loss", "pred_loss", "recon_loss", "ce"))
    assert float(losses["state_pairs"]) == 2 * (5 + 4 + 2)
    assert 0.35 < float(losses["action_frac"]) < 0.45
    assert torch.isfinite(losses["act_gain"]) == actions
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # AR term is the AR loss, verbatim (same head, same next-code targets).
    ar = ar_loss_chunked(model.recon_head, out.extras["recon_hidden"], out.extras["recon_code_id"])
    assert torch.allclose(losses["recon_loss"], ar["loss"].detach())


def test_a_crop_with_a_single_window_scores_no_pair_and_stays_finite() -> None:
    model = _model().train()
    batch = _batch()
    batch["time_min"] = torch.zeros_like(batch["time_min"]) + 7  # one window
    objective = LatentObjective(ObjectiveConfig(kind="state", lambda_recon=0.1), model.recon_head)
    losses = objective(model(batch))
    assert float(losses["state_pairs"]) == 0
    assert torch.isfinite(losses["loss"]) and float(losses["pred_loss"]) == 0.0
    losses["loss"].backward()


def test_sensitivity_diagnostic_is_zero_for_the_blind_model() -> None:
    batches = [_batch(4)]
    blind = action_sensitivity(_model(state_actions=False), batches)
    assert blind["pooled"]["rel_delta"] == 0.0 and blind["pooled"]["gain"] == 0.0
    assert blind["pooled"]["win_rate"] == 0.5
    seeing = action_sensitivity(_model(), batches)
    assert seeing["pooled"]["pairs"] == blind["pooled"]["pairs"] > 0


# --------------------------------------------------------------------------- #
# MLM
# --------------------------------------------------------------------------- #


def test_mlm_inputs_mask_at_the_rate_blank_values_and_cover_every_row() -> None:
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(4, VOCAB, (64, 200), generator=g)
    valid = torch.ones_like(codes, dtype=torch.bool)
    valid[0, 1:] = False  # a one-event row still gets its selection
    inputs, selected, blank = mlm_inputs(codes, valid, 0.15, VOCAB, generator=g)
    assert bool(selected[0, 0]) and int(selected[0].sum()) == 1
    rate = float(selected[1:].float().mean())
    assert 0.13 < rate < 0.17
    assert not bool((selected & ~valid).any())
    masked = inputs == MASK_ID
    assert 0.75 < float(masked[selected].float().mean()) < 0.85
    assert torch.equal(inputs[~selected], codes[~selected])
    assert bool((blank <= selected).all()) and bool(masked[selected].le(blank[selected]).all())


def test_mlm_is_bidirectional_and_scores_only_the_selected_codes() -> None:
    torch.manual_seed(0)
    model = EHRMLM(_config(causal=False, recon_head=False)).eval()
    batch = _batch()
    inputs = mlm_inputs(
        batch["code_id"], batch["attention_mask"], 0.3, VOCAB, torch.Generator().manual_seed(1)
    )
    out = model(batch, *inputs)
    assert torch.equal(out.targets, batch["code_id"][inputs[1]])
    tampered = _tamper(batch, [len(OFFSETS) * N_WINDOWS - 1], action=False)
    first = model(tampered, *inputs).tokens[:, 0]
    assert not torch.allclose(first, out.tokens[:, 0]), "position 0 sees the future"
    loss = ar_loss_chunked(model.head, out.hidden, out.targets)["loss"]
    assert torch.isfinite(loss)
    with pytest.raises(ValueError, match="causal=false"):
        EHRMLM(_config(causal=True))


# --------------------------------------------------------------------------- #
# End to end on the demo cache
# --------------------------------------------------------------------------- #


def test_dataset_items_say_whether_they_reach_the_subjects_last_event() -> None:
    if not (DEMO_CACHE / "meta.json").exists():
        pytest.skip("mimic-demo cache is not built")
    full = EventSequenceDataset(DEMO_CACHE, "train", max_len=10**6, sampling="full")
    assert bool(full[0]["at_end"])
    # Half the subjects fit whole (always at the end), half are cropped.
    median = int(np.median(full._length))
    crops = EventSequenceDataset(DEMO_CACHE, "train", max_len=median, sampling="random_window")
    seen = set()
    for i in range(len(crops)):
        for _ in range(3):
            item = crops[i]
            end = int(crops._offset[i] + crops._length[i])
            assert bool(item["at_end"]) == (int(item["start"] + item["length"]) == end)
            seen.add(bool(item["at_end"]))
    assert seen == {True, False}
    assert "at_end" in collate_events([crops[0], crops[1]])


@requires_cache
@pytest.mark.parametrize("kind", ["state", "state_observations", "mlm"])
def test_trainer_runs_and_the_probe_reloads_the_checkpoint(tmp_path: Path, kind: str) -> None:
    objective_kind = "state" if kind.startswith("state") else kind
    overrides = [
        f"objective.kind={objective_kind}",
        "run.steps=4",
        "run.log_every=2",
        f"run.out_dir={tmp_path / kind}",
        "data.max_len=128",
    ]
    if objective_kind == "state":
        overrides += [
            "model.causal=true",
            "model.target_mode=ema",
            "objective.lambda_recon=0.1",
            "objective.state_pool=attn",
            "objective.state_window_hours=4",
            f"objective.action_codes_file={ITEMS}",
        ]
        if kind == "state_observations":
            overrides += [
                "objective.state_target_view=observations",
                "objective.state_horizon_mode=calendar",
            ]
    else:
        overrides += ["model.causal=false"]
    trainer = Trainer(load_config(DEBUG_CONFIG, overrides))
    final = trainer.train()
    assert np.isfinite(final["loss"])
    header = (tmp_path / kind / "metrics.csv").read_text().splitlines()[0].split(",")
    assert header == list(LOG_COLUMNS)
    model, _ = probe.load_encoder(tmp_path / kind / "final.pt")
    if objective_kind == "state":
        assert isinstance(model, EHRStateModel)
        expected_view = "observations" if kind == "state_observations" else "all"
        assert model.config.state_target_view == expected_view
        assert model.config.state_horizon_mode == (
            "calendar" if kind == "state_observations" else "occupied"
        )
        assert torch.equal(model.action_table, trainer.model.action_table.cpu())
        assert int(model.action_table.sum()) > 100
        rows = (tmp_path / kind / "metrics.csv").read_text().splitlines()[1:]
        column = list(LOG_COLUMNS).index("state_pairs")
        assert all(row.split(",")[column] != "" for row in rows)
    else:
        assert isinstance(model, EHRMLM) and not model.config.causal
    tuned, _ = build_model(tmp_path / kind / "final.pt", features="last")
    batch = collate_events([trainer.dataset[0], trainer.dataset[1]])
    assert tuned(batch).shape == (2,)


@pytest.mark.parametrize("target_mode", ["shared", "ema"])
@pytest.mark.parametrize("pool", ["last", "mean", "attn"])
def test_observation_targets_remove_action_content_echo(target_mode: str, pool: str) -> None:
    batch = _batch()
    positions = [p for w in range(N_WINDOWS) for p in _positions(w, "act")]
    changed = _tamper(batch, positions, action=True)
    for view in ("all", "observations"):
        model = _model(
            target_mode=target_mode, state_pool=pool, state_target_view=view, state_actions=False
        )
        with torch.no_grad():
            before = model.build_pairs(batch).targets
            after = model.build_pairs(changed).targets
        assert before is not None and after is not None
        if view == "observations":
            torch.testing.assert_close(before, after, atol=0, rtol=0)
        else:
            assert not torch.allclose(before, after)


@pytest.mark.parametrize("time_features", [False, True])
def test_observation_target_ignores_action_count_positions_and_cached_deltas(time_features):
    model = _model(state_target_view="observations", target_time_features=time_features)
    batch = _batch()
    obs = ~model.action_table[batch["code_id"]]
    keep = obs[0].nonzero(as_tuple=True)[0]
    removed = {k: v[:, keep] if v.ndim == 2 else v for k, v in batch.items()}
    # These gaps originally included action events. The target must recompute
    # them, not trust either cache's arbitrary supplied values.
    removed["log_delta"] = torch.full_like(removed["log_delta"], 100.0)
    full = model.state_target_tokens(batch, model.embed_batch(batch), obs)
    compact = model.state_target_tokens(
        removed, model.embed_batch(removed), removed["attention_mask"].bool()
    )
    torch.testing.assert_close(full[:, keep], compact, atol=0, rtol=0)
    assert not full.requires_grad and not compact.requires_grad
    # Positive control: retaining observation content must still matter.
    changed = _tamper(batch, _positions(1, "obs"), action=False)
    different = model.state_target_tokens(changed, model.embed_batch(changed), obs)
    assert not torch.allclose(full[:, keep], different[:, keep])


def test_observation_target_handles_all_action_and_all_padding_rows():
    model = _model(state_target_view="observations", target_mode="ema")
    batch = _batch()
    batch["code_id"][:] = ACTION_LO
    batch["attention_mask"][1] = 0
    pairs = model.build_pairs(batch)
    assert pairs.targets is not None
    assert torch.isfinite(pairs.targets).all()
    assert torch.count_nonzero(pairs.targets) == 0
    assert all(r.numel() == 0 for r in pairs.rows)


def test_target_view_must_be_explicitly_valid():
    with pytest.raises(ValueError, match="state_target_view"):
        _model(state_target_view="observation_typo")
    with pytest.raises(ValueError, match="state_target_view"):
        load_config(DEBUG_CONFIG, ["objective.state_target_view=observation_typo"])


def test_integrity_audit_uses_paired_roles_and_detects_legacy_echo():
    model = _model()
    batch = _batch()
    changed = perturb_content(batch, model, actions=True)
    obs = ~model.action_table[batch["code_id"]]
    for key in ("code_id", "value_bin", "value_z"):
        torch.testing.assert_close(batch[key][obs], changed[key][obs], atol=0, rtol=0)
    torch.testing.assert_close(batch["time_min"], changed["time_min"], atol=0, rtol=0)
    assert torch.equal(model.action_table[batch["code_id"]], model.action_table[changed["code_id"]])
    result = target_integrity(model, [batch])
    assert result["status"] == "passed"
    assert result["views"]["all"]["mean_relative_target_change_actions"] > 0
    assert result["views"]["observations"]["max_absolute_target_change_actions"] == 0
    assert model.config.state_target_view == "all"  # the audit must not mutate its model


def test_integrity_audit_without_actions_is_inconclusive():
    model = _model()
    batch = _batch()
    batch["code_id"][:] = 5
    assert target_integrity(model, [batch])["status"] == "inconclusive"


def test_calendar_audit_finds_compressed_gaps_without_large_empty_window_allocation():
    model = _model(state_horizons=[1])
    batch = _batch()
    base = calendar_horizons(model, [batch])["per_horizon"]["1"]
    assert base["pairs"] == 2 * (N_WINDOWS - 1)
    assert base["calendar_gap_not_k"] == 0
    batch["time_min"][:, len(OFFSETS) :] += 10000 * DAY
    gap = calendar_horizons(model, [batch])["per_horizon"]["1"]
    assert gap["pairs"] == base["pairs"]
    assert gap["calendar_gap_not_k"] == 2
    assert gap["max_calendar_gap"] == 10001
    model.config.state_horizon_mode = "calendar"
    exact = calendar_horizons(model, [batch])["per_horizon"]["1"]
    assert exact["pairs"] == base["pairs"] - 2
    assert exact["calendar_gap_not_k"] == 0
    assert exact["max_calendar_gap"] == 1


def test_calendar_mode_finds_exact_target_even_when_k_exceeds_occupied_window_count():
    model = _model(state_horizons=[1, 4], state_horizon_mode="calendar")
    full = _batch()
    # Only calendar days 0 and 4 remain; compact target index is 1, not 4.
    keep = _positions(0, "all") + _positions(4, "all")
    batch = {key: value[:, keep] if value.ndim == 2 else value for key, value in full.items()}
    pairs = model.build_pairs(batch)
    assert pairs.rows[0].numel() == 0
    assert pairs.cols[1].tolist() == [0, 0]
    assert pairs.target_cols[1].tolist() == [1, 1]
    torch.testing.assert_close(pairs.log_dt[1], torch.full((2,), np.log1p(4 * 24)))
    out = model(batch)
    assert out.target_index[1].tolist() == [1, 1]
    torch.testing.assert_close(out.targets, pairs.targets[:, 1])
    assert action_sensitivity(model, [batch])["per_horizon"]["k4"]["pairs"] == 2
    batch["at_end"][:] = False
    assert all(r.numel() == 0 for r in model.build_pairs(batch).rows)


def test_calendar_prediction_does_not_read_the_future_observation_time_within_bin():
    model = _model(state_horizon_mode="calendar", state_horizons=[1])
    batch = _batch()
    changed = {k: v.clone() for k, v in batch.items()}
    changed["time_min"][:, _positions(1, "all")] += 10
    torch.testing.assert_close(
        _prediction(model, batch, t=0, k=1), _prediction(model, changed, t=0, k=1), atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="requires calendar"):
        _model(state_horizon_mode="calendar", state_anchor="admission")


@requires_cache
@pytest.mark.parametrize(
    ("setting", "value"),
    [("state_target_view", "observations"), ("state_horizon_mode", "calendar")],
)
def test_resume_rejects_changing_target_semantics_before_loading_weights(tmp_path, setting, value):
    config = load_config(
        DEBUG_CONFIG,
        [
            "objective.kind=state",
            f"objective.{setting}={value}",
            f"run.out_dir={tmp_path / 'observations'}",
        ],
    )
    trainer = Trainer(config)
    # Legacy checkpoint configs have no view field. Reusing that run with the
    # new objective must fail before any model/optimizer mutation.
    old = trainer.state_dict()
    old["model_config"] = dict(old["model_config"])
    old["model_config"].pop(setting)
    path = tmp_path / "legacy.pt"
    torch.save(old, path)
    with pytest.raises(ValueError, match="start a separate ablation run"):
        trainer.load_checkpoint(path)


@requires_cache
def test_window_stats_report_the_action_share_on_the_demo_cache() -> None:
    stats = window_stats(DEMO_CACHE, window_hours=[24.0], samples=50, codes_file=ITEMS)
    assert 0.05 < stats["action_token_share"] < 0.10
    assert stats["windows"]["24h"]["windows_per_crop_mean"] >= 1.0


def test_the_gate_grid_plans_every_cell_at_one_budget() -> None:
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import ablate

    grid = ablate.load_grid(REPO / "configs" / "grids" / "mimic_state_gate.yaml")
    assert grid.eval_modes == ("probe", "finetune") and grid.source == "mimic-iv"
    entries = {e["run"]: e for e in ablate.plan(grid)}
    assert list(entries) == [
        "hybrid_s0",
        "ar_s0",
        "state_ac_s0",
        "state_blind_s0",
        "mlm_s0",
        "state_ac_s1",
        "state_blind_s1",
        "mlm_s1",
        "hybrid_s1",
        "ar_s1",
    ]
    assert entries["hybrid_s0"]["reuse"] and entries["ar_s0"]["reuse"]
    trained = [e for e in entries.values() if not e["reuse"]]
    assert {e["tokens"] for e in trained} == {30_518 * 64 * 512}
    kinds = {name: e["objective"] for name, e in entries.items() if not e["reuse"]}
    assert kinds["state_ac_s0"] == kinds["state_blind_s1"] == "state"
    assert kinds["mlm_s0"] == "mlm" and kinds["hybrid_s1"] == "nextlatent"
    blind = load_config(REPO / grid.base, grid.runs[3].override_strings())
    seeing = load_config(REPO / grid.base, grid.runs[2].override_strings())
    assert blind.objective.state_actions is False and seeing.objective.state_actions is True
    # The pair differs in that one switch and nothing else.
    a, b = blind.to_dict(), seeing.to_dict()
    a["objective"].pop("state_actions"), b["objective"].pop("state_actions")
    assert a == b
    assert Path(REPO / seeing.objective.action_codes_file).exists()


# --------------------------------------------------------------------------- #
# Prediction-time inputs: plan window, action count, plan sources (S04)
# --------------------------------------------------------------------------- #

#: Seven events per day: observations at slots 0, 2, 4; actions at slots 1 and 3
#: precede the last observation (slot 4, the pooled baseline position), slot 5
#: ties with it in time but sorts after it, slot 6 is later in the same day.
PLAN_OFFSETS = (0, 60, 60, 120, 600, 600, 900)
PLAN_OBS = (0, 2, 4)
PLAN_ECHO = (1, 3)
PLAN_LATE = (5, 6)
PLAN_DATE_ONLY = 63  # synthetic code treated as a date-only action source


def _plan_batch(batch: int = 2) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    times, codes = [], []
    for w in range(N_WINDOWS):
        for slot, off in enumerate(PLAN_OFFSETS):
            times.append(w * DAY + off)
            lo, hi = (4, ACTION_LO) if slot in PLAN_OBS else (ACTION_LO, PLAN_DATE_ONLY)
            codes.append(int(torch.randint(lo, hi, (1,), generator=g)))
    length = len(times)
    return {
        "code_id": torch.tensor(codes).repeat(batch, 1),
        "value_bin": torch.randint(0, 11, (batch, length), generator=g),
        "value_z": torch.randn(batch, length, generator=g),
        "age": torch.rand(batch, length, generator=g) * 90,
        "log_delta": torch.rand(batch, length, generator=g) * 3,
        "attention_mask": torch.ones(batch, length, dtype=torch.long),
        "time_min": torch.tensor(times).repeat(batch, 1),
        "at_end": torch.ones(batch, dtype=torch.bool),
    }


def _slots(window: int, slots: tuple[int, ...]) -> list[int]:
    return [window * len(PLAN_OFFSETS) + s for s in slots]


def _plan_model(**overrides) -> EHRStateModel:
    torch.manual_seed(0)
    model = EHRStateModel(_config(**overrides))
    table = torch.zeros(VOCAB, dtype=torch.bool)
    table[ACTION_LO:] = True
    plan = None
    if model.config.state_plan_sources != "all":
        plan = table.clone()
        plan[PLAN_DATE_ONLY] = False
    model.set_code_tables(table, plan=plan)
    return model.eval()


def _plan_inputs(model: EHRStateModel, batch: dict, t: int, k: int) -> dict[str, torch.Tensor]:
    """Row 0's predictor inputs and prediction for the pair ``(t, t + k)``."""
    with torch.no_grad():
        pairs = model.build_pairs(batch, compute_targets=False)
        slot = model.config.state_horizons.index(k)
        hit = ((pairs.rows[slot] == 0) & (pairs.cols[slot] == t)).nonzero(as_tuple=True)[0]
        assert hit.numel() == 1, (t, k)
        i = int(hit)
        state = pairs.states[0, t]
        mean, count = pairs.act_mean[slot][i], pairs.act_count[slot][i]
        action = model.action_vector(mean[None], count[None])[0]
        log_dt = pairs.log_dt[slot][i]
        predicted = model.predict(state[None], action[None], slot, log_dt[None])[0]
    return {
        "states": pairs.states[0, : t + 1],
        "act_mean": mean,
        "act_count": count,
        "action": action,
        "log_dt": log_dt,
        "prediction": predicted,
    }


def _same(a: dict, b: dict, *keys: str) -> bool:
    return all(torch.equal(a[key], b[key]) for key in keys)


def test_plan_switches_are_validated_at_model_and_config_load() -> None:
    for name, bad in (
        ("state_plan_window", "after"),
        ("state_plan_sources", "admin_only"),
        ("state_action_count", "maybe"),
    ):
        with pytest.raises(ValueError, match=name):
            _model(**{name: bad})
        with pytest.raises(ValueError, match=name):
            load_config(DEBUG_CONFIG, [f"objective.{name}={bad}"])
    with pytest.raises(ValueError, match="plan table"):
        _model(state_plan_sources="exclude_date_only")  # no plan table installed
    with pytest.raises(ValueError, match="plan table"):
        EHRStateModel(_config()).set_code_tables(
            torch.zeros(VOCAB, dtype=torch.bool), plan=torch.zeros(VOCAB, dtype=torch.bool)
        )


def test_plan_windows_partition_the_legacy_plan_into_echo_first_window_and_later() -> None:
    """Pins where each mode draws its plan, with counts from the fixture."""
    batch = _plan_batch()
    t, k = 1, 2  # windows t and t+1 each hold 2 echo + 2 late actions
    counts = {
        mode: float(_plan_inputs(_plan_model(state_plan_window=mode), batch, t, k)["act_count"])
        for mode in ("windows", "after_state", "first_window")
    }
    assert counts == {"windows": 8.0, "after_state": 6.0, "first_window": 2.0}
    # first_window gives one plan for every horizon; legacy grows with k.
    first = _plan_model(state_plan_window="first_window")
    assert float(_plan_inputs(first, batch, t, 4)["act_count"]) == 2.0
    assert float(_plan_inputs(_plan_model(), batch, t, 4)["act_count"]) == 16.0


@pytest.mark.parametrize("pool", ["last", "mean", "attn"])
@pytest.mark.parametrize("mode", ["after_state", "first_window"])
def test_new_plan_tokens_are_invisible_to_the_baseline_state(pool: str, mode: str) -> None:
    """(a) and (c): plan content cannot move s_t; it does move the action input."""
    model = _plan_model(state_pool=pool, state_plan_window=mode)
    batch = _plan_batch()
    t, k = 1, 2
    base = _plan_inputs(model, batch, t, k)
    changed = _plan_inputs(model, _tamper(batch, _slots(t, PLAN_LATE), action=True), t, k)
    assert _same(base, changed, "states")
    assert not torch.allclose(base["act_mean"], changed["act_mean"])
    assert not torch.allclose(base["prediction"], changed["prediction"])
    # Positive control: a pre-baseline observation of window t moves s_t.
    observed = _plan_inputs(model, _tamper(batch, _slots(t, (2,)), action=False), t, k)
    assert not torch.allclose(base["states"][t], observed["states"][t])
    # Echo actions (before the baseline) move s_t but are not in the plan.
    echoed = _plan_inputs(model, _tamper(batch, _slots(t, PLAN_ECHO), action=True), t, k)
    assert not torch.allclose(base["states"][t], echoed["states"][t])
    assert _same(base, echoed, "act_mean", "act_count", "action")


@pytest.mark.parametrize("pool", ["last", "mean", "attn"])
def test_legacy_plan_echoes_actions_already_inside_the_baseline_state(pool: str) -> None:
    """(e) for (a): the legacy plan contains tokens that s_t has attended to."""
    model = _plan_model(state_pool=pool)
    batch = _plan_batch()
    t, k = 1, 2
    base = _plan_inputs(model, batch, t, k)
    echoed = _plan_inputs(model, _tamper(batch, _slots(t, PLAN_ECHO), action=True), t, k)
    assert not torch.allclose(base["states"][t], echoed["states"][t])
    assert not torch.allclose(base["act_mean"], echoed["act_mean"])


@pytest.mark.parametrize("horizon_mode", ["occupied", "calendar"])
def test_first_window_plan_ignores_actions_after_the_first_decision_window(horizon_mode) -> None:
    """(b) and its legacy violation (e): later actions reach only the legacy plan."""
    batch = _plan_batch()
    t, k = 1, 2
    later = [p for w in range(t + 1, N_WINDOWS) for p in _slots(w, PLAN_ECHO + PLAN_LATE)]
    changed = _tamper(batch, later, action=True, seed=5)
    first = _plan_model(state_plan_window="first_window", state_horizon_mode=horizon_mode)
    a, b = _plan_inputs(first, batch, t, k), _plan_inputs(first, changed, t, k)
    assert _same(a, b, "states", "act_mean", "act_count", "action", "log_dt", "prediction")
    legacy = _plan_model(state_horizon_mode=horizon_mode)
    a, b = _plan_inputs(legacy, batch, t, k), _plan_inputs(legacy, changed, t, k)
    assert _same(a, b, "states")
    assert not torch.allclose(a["act_mean"], b["act_mean"])
    # after_state keeps actions up to the target window: also moved, by design.
    after = _plan_model(state_plan_window="after_state", state_horizon_mode=horizon_mode)
    a, b = _plan_inputs(after, batch, t, k), _plan_inputs(after, changed, t, k)
    assert _same(a, b, "states") and not torch.allclose(a["act_mean"], b["act_mean"])
    # ... but not actions at or after the target window.
    target_on = [p for w in range(t + k, N_WINDOWS) for p in _slots(w, PLAN_ECHO + PLAN_LATE)]
    beyond = _plan_inputs(after, _tamper(batch, target_on, action=True, seed=9), t, k)
    assert _same(a, beyond, "states", "act_mean", "act_count", "action", "prediction")


def test_without_the_count_term_plan_size_alone_does_not_reach_the_predictor() -> None:
    """(d): duplicating a plan action keeps its mean; only the count term sees it."""
    batch = _plan_batch()
    t, k = 1, 1
    first, second = _slots(t, PLAN_LATE)
    for key in ("code_id", "value_bin", "value_z"):
        batch[key][:, second] = batch[key][:, first]
    # Drop the duplicate and pad at the end: the same length keeps the encoder's
    # arithmetic identical, so any change would be information, not rounding.
    length = batch["code_id"].shape[1]
    keep = [p for p in range(length) if p != second] + [length - 1]
    single = {key: v[:, keep].clone() if v.ndim == 2 else v for key, v in batch.items()}
    single["attention_mask"][:, -1] = 0
    for counted in (False, True):
        model = _plan_model(
            state_plan_window="first_window",
            state_horizon_mode="calendar",
            state_action_count=counted,
        )
        two, one = _plan_inputs(model, batch, t, k), _plan_inputs(model, single, t, k)
        assert (float(two["act_count"]), float(one["act_count"])) == (2.0, 1.0)
        assert _same(two, one, "states", "act_mean", "log_dt")
        if counted:  # positive control: the legacy count term separates them
            assert not torch.allclose(two["action"], one["action"])
        else:
            assert _same(two, one, "action", "prediction")


def test_date_only_sources_can_be_kept_out_of_the_plan() -> None:
    batch = _plan_batch()
    t, k = 1, 1
    late = _slots(t, PLAN_LATE)
    batch["code_id"][:, late[0]] = PLAN_DATE_ONLY
    changed = {key: v.clone() for key, v in batch.items()}
    changed["value_bin"][:, late[0]] = (changed["value_bin"][:, late[0]] + 3) % 11
    changed["value_z"][:, late[0]] += 1.0
    model = _plan_model(state_plan_window="first_window", state_plan_sources="exclude_date_only")
    assert model.plan_table is not None and not bool(model.plan_table[PLAN_DATE_ONLY])
    a, b = _plan_inputs(model, batch, t, k), _plan_inputs(model, changed, t, k)
    assert float(a["act_count"]) == 1.0
    assert _same(a, b, "states", "act_mean", "act_count", "action")
    every = _plan_model(state_plan_window="first_window")
    a, b = _plan_inputs(every, batch, t, k), _plan_inputs(every, changed, t, k)
    assert float(a["act_count"]) == 2.0 and not torch.allclose(a["act_mean"], b["act_mean"])
    # The buffer exists only when selected, so legacy state_dicts keep their keys.
    assert "plan_table" in model.state_dict() and "plan_table" not in every.state_dict()


def test_corrected_inputs_train_step_save_and_reload(tmp_path: Path) -> None:
    """(g): all corrected switches together: finite loss, gradients, exact reload."""
    overrides = dict(
        target_mode="ema",
        state_target_view="observations",
        state_horizon_mode="calendar",
        state_plan_window="first_window",
        state_action_count=False,
        state_plan_sources="exclude_date_only",
    )
    model = _plan_model(**overrides).train()
    objective = LatentObjective(
        ObjectiveConfig(
            kind="state",
            lambda_recon=0.1,
            state_horizon_mode="calendar",
            state_plan_window="first_window",
            state_action_count=False,
            state_plan_sources="exclude_date_only",
        ),
        recon_head=model.recon_head,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = objective(model(_plan_batch()))
    assert torch.isfinite(losses["loss"]) and float(losses["state_pairs"]) > 0
    losses["loss"].backward()
    assert model.act_proj.weight.grad is not None
    assert model.act_count_enc.parameters().__next__().grad is None  # count term unused
    optimizer.step()
    model.update_ema(0.9)
    path = tmp_path / "state.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(model.config)}, path)
    saved = torch.load(path, weights_only=False)
    reloaded = EHRStateModel(EHRJEPAConfig.from_mapping(saved["model_config"]))
    reloaded.load_state_dict(saved["model"])
    model.eval(), reloaded.eval()
    assert torch.equal(reloaded.plan_table, model.plan_table)
    with torch.no_grad():
        before, after = model(_plan_batch()), reloaded(_plan_batch())
    torch.testing.assert_close(before.predictions, after.predictions, atol=0, rtol=0)
    torch.testing.assert_close(before.targets, after.targets, atol=0, rtol=0)


@requires_cache
def test_trainer_runs_corrected_inputs_and_records_them_in_the_checkpoint(tmp_path) -> None:
    from ehrjepa.data.actions import DATE_ONLY_ACTION_PREFIXES

    out = tmp_path / "corrected"
    overrides = [
        "objective.kind=state",
        "model.causal=true",
        "model.target_mode=ema",
        "objective.lambda_recon=0.1",
        "objective.state_window_hours=4",
        f"objective.action_codes_file={ITEMS}",
        "objective.state_target_view=observations",
        "objective.state_horizon_mode=calendar",
        "objective.state_plan_window=first_window",
        "objective.state_action_count=false",
        "objective.state_plan_sources=exclude_date_only",
        "run.steps=4",
        "run.log_every=2",
        f"run.out_dir={out}",
        "data.max_len=128",
    ]
    trainer = Trainer(load_config(DEBUG_CONFIG, overrides))
    assert np.isfinite(trainer.train()["loss"])
    model, _ = probe.load_encoder(out / "final.pt")
    assert isinstance(model, EHRStateModel)
    assert model.config.state_plan_window == "first_window"
    assert model.config.state_action_count is False
    assert model.config.state_plan_sources == "exclude_date_only"
    assert model.plan_table is not None
    codes = trainer.dataset.vocab.codes
    date_only = torch.from_numpy(code_flags(codes, DATE_ONLY_ACTION_PREFIXES))
    assert int(date_only.sum()) > 0
    assert not bool((model.plan_table & date_only).any())
    assert torch.equal(model.plan_table, model.action_table & ~date_only)
    # Same semantics: resuming is allowed.
    Trainer(load_config(DEBUG_CONFIG, overrides)).load_checkpoint(out / "final.pt")


@requires_cache
@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("state_plan_window", "after_state"),
        ("state_plan_window", "first_window"),
        ("state_action_count", "false"),
        ("state_plan_sources", "exclude_date_only"),
    ],
)
def test_resume_rejects_changing_plan_semantics(tmp_path, setting, value) -> None:
    """(f): either direction, including legacy checkpoints without the field."""
    base = ["objective.kind=state", f"run.out_dir={tmp_path / 'run'}"]
    changed = Trainer(load_config(DEBUG_CONFIG, [*base, f"objective.{setting}={value}"]))
    old = changed.state_dict()
    old["model_config"] = dict(old["model_config"])
    old["model_config"].pop(setting)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(old, legacy_path)
    with pytest.raises(ValueError, match="start a separate ablation run"):
        changed.load_checkpoint(legacy_path)
    new_path = tmp_path / "new.pt"
    torch.save(changed.state_dict(), new_path)
    legacy = Trainer(load_config(DEBUG_CONFIG, base))
    with pytest.raises(ValueError, match="start a separate ablation run"):
        legacy.load_checkpoint(new_path)
    changed.load_checkpoint(new_path)  # same value: accepted


def test_plan_audit_splits_the_legacy_plan_and_agrees_with_the_model() -> None:
    from ehrjepa.eval.state_inputs import plan_composition

    counts = plan_composition(_plan_model(), [_plan_batch()])
    # Two identical rows; per pair: 2 echo + 2 first-window + 4 per later window.
    expected = {"1": (10, 20, 20, 0), "2": (8, 16, 16, 32), "4": (4, 8, 8, 48)}
    for k, (pairs, echo, first, later) in expected.items():
        row = counts[k]
        assert (row["pairs"], row["echo_tokens"]) == (pairs, echo)
        assert (row["first_window_tokens"], row["after_first_window_tokens"]) == (first, later)
        assert row["legacy_plan_tokens"] == echo + first + later
        assert row["after_a_post_baseline_observation_tokens"] == later
        assert row["echo_tokens_tied_with_baseline_time"] == 0
        assert row["model_count_mismatches"] == 0
        assert row["empty_plans_first_window"] == 0
    # Original fixture: every action precedes its window's last observation.
    plain = plan_composition(_model(), [_batch()])
    for k, row in plain.items():
        assert row["empty_plans_first_window"] == row["pairs"] > 0
        assert row["first_window_tokens"] == 0 and row["model_count_mismatches"] == 0
        assert row["empty_plans_after_state"] == (row["pairs"] if k == "1" else 0)
    with pytest.raises(ValueError, match="state_plan_sources"):
        plan_composition(_plan_model(state_plan_sources="exclude_date_only"), [_plan_batch()])


def test_date_only_placement_stays_within_each_patient(tmp_path: Path) -> None:
    import polars as pl

    from ehrjepa.eval.state_inputs import date_only_placement

    obs, other, dated = 10, ACTION_LO + 1, PLAN_DATE_ONLY
    # Patient A ends on an action; patient B's first observation is in the same
    # 4 h window and must not count as following it.
    codes = [dated, obs, obs, other] + [obs, dated, obs, other, obs]
    times = [0, 60, 600, 700] + [710, DAY, DAY + 300, DAY + 360, DAY + 420]
    np.save(tmp_path / "code_id.npy", np.asarray(codes, dtype=np.int32))
    np.save(tmp_path / "time_min.npy", np.asarray(times, dtype=np.int64))
    pl.DataFrame({"offset": [0, 4], "length": [4, 5]}).write_parquet(tmp_path / "subjects.parquet")
    action = np.zeros(VOCAB, dtype=bool)
    action[ACTION_LO:] = True
    date_only = np.zeros(VOCAB, dtype=bool)
    date_only[dated] = True
    out = date_only_placement(tmp_path, action, date_only, 240)
    window = "followed_by_an_observation_in_the_same_240min_window"
    assert out["date_only_action_tokens"] == {
        "tokens": 2,
        "followed_by_a_same_day_observation": 2,
        window: 1,
    }
    assert out["other_action_tokens"] == {
        "tokens": 2,
        "followed_by_a_same_day_observation": 1,
        window: 1,
    }


def test_timestamp_classes_need_matching_evidence() -> None:
    from ehrjepa.eval.state_inputs import classify, source_of

    base = {"raw_table": "hosp/procedures_icd", "share_at_midnight": 1.0}
    assert classify({**base, "measured_raw_column_match_share": {"chartdate": 1.0}}) == (
        "date_only_billing_timed"
    )
    assert (
        classify(
            {
                **base,
                "share_at_midnight": 0.9,
                "measured_raw_column_match_share": {"chartdate": 1.0},
            }
        )
        == "undetermined"
    )
    assert classify({**base, "measured_raw_column_match_share": {"chartdate": 0.8}}) == (
        "undetermined"
    )
    icu = {"raw_table": "icu/inputevents", "share_at_midnight": 0.0}
    match = {"starttime": 0.4, "storetime": 1.0}
    assert classify({**icu, "measured_raw_column_match_share": match}) == "documentation_timed"
    starts = {"starttime": 1.0, "storetime": 0.4}
    assert classify({**icu, "measured_raw_column_match_share": starts}) == "undetermined"
    rx = {"raw_table": "hosp/prescriptions", "share_at_midnight": 0.0}
    assert classify({**rx, "measured_raw_column_match_share": {"starttime": 1.0}}) == (
        "order_timed"
    )
    links = {"225792": "procedureevents", "220490": "ingredientevents"}
    assert source_of("NDC/0001", links) == "NDC/"
    assert source_of("MIMIC_IV_ITEM/225158/Continuous Med", links) == "inputevents"
    assert source_of("MIMIC_IV_ITEM/225792", links) == "procedureevents"
    assert source_of("MIMIC_IV_ITEM/220490", links) == "ingredientevents"


RAW_DEMO = REPO / "data" / "mimic-iv-demo" / "mimic-iv-clinical-database-demo-2.2"


@requires_cache
@pytest.mark.skipif(not (RAW_DEMO / "hosp").is_dir(), reason="raw MIMIC-IV demo is absent")
def test_state_input_audit_cli_runs_on_the_demo(tmp_path: Path) -> None:
    import json

    from ehrjepa.data.actions import DATE_ONLY_ACTION_PREFIXES
    from ehrjepa.eval.state_inputs import main

    out = tmp_path / "audit.json"
    argv = ["--cache", str(DEMO_CACHE), "--meds", str(REPO / "data" / "meds" / "mimic-demo")]
    argv += ["--raw", str(RAW_DEMO), "--codes-file", str(ITEMS), "--out", str(out)]
    threads = torch.get_num_threads()
    try:  # main() pins one thread; later tests' recorded checksums need the default
        assert main([*argv, "--seeds", "0", "--batches", "2"]) == 0
    finally:
        torch.set_num_threads(threads)
    report = json.loads(out.read_text())
    assert report["split"] == "train" and report["model_count_mismatches"] == 0
    text = out.read_text()
    assert 'subject_id":' not in text and 'hadm_id":' not in text
    sources = report["timestamps"]["sources"]
    for prefix in DATE_ONLY_ACTION_PREFIXES:
        assert sources[prefix]["classification"] == "date_only_billing_timed"
    # The S01/S02 action table (codes file only) is reported as a cross-check.
    assert (
        report["cross_check_codes_file_only_table"]["action_vocab_codes"]
        < (report["action_vocab_codes"])
    )


# --------------------------------------------------------------------------- #
# S05a: the integrity audit builds the trainer's action table
# --------------------------------------------------------------------------- #


def test_integrity_audit_tables_follow_the_trainer_rule(tmp_path: Path) -> None:
    from ehrjepa.data.actions import state_code_tables
    from ehrjepa.eval.state_integrity import audit_code_tables, table_sha256

    codes = [
        "[PAD]",
        "NDC/00338004904",
        "ICD10PCS/0BH17EZ",
        "MIMIC_IV_ITEM/225158/Continuous Med",
        "MIMIC_IV_ITEM/225792",
        "MIMIC_IV_ITEM/220045",
        "MIMIC_IV_Admission/EW EMER.",
    ]
    listed = tmp_path / "items.txt"
    listed.write_text("MIMIC_IV_ITEM/225792\n")
    action, admission = audit_code_tables(codes, listed)
    expected = state_code_tables(codes, codes_file=listed)
    assert np.array_equal(action, expected[0]) and np.array_equal(admission, expected[1])
    assert action.tolist() == [False, True, True, True, True, False, False]
    narrow, _ = audit_code_tables(codes, listed, "codes_file_only")
    assert narrow.tolist() == [False, False, False, False, True, False, False]
    assert table_sha256(action) != table_sha256(narrow)
    assert table_sha256(torch.from_numpy(action)) == table_sha256(action)
    with pytest.raises(ValueError, match="action_table"):
        audit_code_tables(codes, listed, "narrow")


@requires_cache
def test_integrity_audit_table_equals_the_trainers_on_the_demo_vocabulary(tmp_path) -> None:
    from ehrjepa.eval.state_integrity import audit_code_tables

    overrides = [
        "objective.kind=state",
        f"objective.action_codes_file={ITEMS}",
        f"run.out_dir={tmp_path / 'run'}",
    ]
    trainer = Trainer(load_config(DEBUG_CONFIG, overrides))
    action, admission = audit_code_tables(trainer.dataset.vocab.codes, ITEMS)
    assert torch.equal(trainer.model.action_table.cpu(), torch.from_numpy(action))
    assert torch.equal(trainer.model.admission_table.cpu(), torch.from_numpy(admission))
    narrow, _ = audit_code_tables(trainer.dataset.vocab.codes, ITEMS, "codes_file_only")
    assert int(narrow.sum()) < int(action.sum())


def test_exact_calendar_pairs_are_not_a_subset_of_legacy_pairs() -> None:
    from ehrjepa.eval.state_integrity import exact_vs_legacy_pairs

    full = _batch()
    # Calendar days 0, 1, 3, 4: from day 1, legacy k=2 reaches day 4, exact k=2 day 3.
    keep = [p for w in (0, 1, 3, 4) for p in _positions(w, "all")]
    batch = {key: value[:, keep] if value.ndim == 2 else value for key, value in full.items()}
    occupied = _model(state_horizons=[1, 2])
    calendar = _model(state_horizons=[1, 2], state_horizon_mode="calendar")
    counts = exact_vs_legacy_pairs(occupied, calendar, [batch])
    # k=1 exact: 0->1, 3->4 (both also legacy). k=2 exact: 1->3 (legacy 1->4).
    assert counts["1"] == {"exact_pairs": 4, "source_without_legacy_pair": 0, "different_target": 0}
    assert counts["2"] == {"exact_pairs": 2, "source_without_legacy_pair": 0, "different_target": 2}
