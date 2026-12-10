"""Action-conditioned patient-state prediction (``objective.kind: state``).

The token stream is cut into time windows (:func:`ehrjepa.data.actions.assign_windows`)
and every token is an *action* (medication, infusion, procedure) or an
*observation* (everything else), by a per-code table built from the vocabulary.
Then, with the same causal encoder the ``ar`` and ``nextlatent`` runs use:

``s_t``
    The patient state of window ``t``: the causal encoder's outputs over the
    *observation* tokens of window ``t``, pooled (``last`` observation token,
    ``mean``, or learned single-query ``attn``). Every pooled row has attended to
    tokens at or before itself, so ``s_t`` is a function of windows ``<= t`` only.
    Because the encoder is causal, ``s_t`` already summarises the whole history
    ``s_{<=t}``; the predictor reads ``s_t`` alone rather than re-attending over
    earlier states (a deliberate simplification -- the history is in it).
``a_{t..t+k-1}``
    The actions of windows ``t .. t+k-1``: mean of their *content* embeddings
    (code + value, no time terms) plus an encoding of ``log1p`` of their count.
    Content embeddings, not encoder outputs: an encoder output at an action in
    window ``t+1`` has attended to that window's observations, which are the
    future being predicted. Actions in window ``t+k`` itself are not given.
``ŝ_{t+k} = f(s_t, a_{t..t+k-1}, k, Δt)``
    An MLP over ``[s_t ; act ; horizon embedding (+ time-to-target encoding)]``,
    for ``k`` in ``objective.state_horizons`` (counted in non-empty windows).
    ``Δt`` -- hours from the last event of window ``t`` to the first of window
    ``t+k`` -- is given when ``predictor.mask_token_time`` is on, exactly as the
    hybrid's heads are given the time of the event they predict.
target
    The same pooling of the *target* stack (EMA copy under ``model.target_mode:
    ema``) over window ``t+k``'s observation tokens, under stop-gradient, scored
    by smooth L1 against its layer norm (the repository's ``jepa_loss``).
    By default (``state_target_view: all``), those outputs have attended to
    action tokens too: pooling only observations does not remove action content.
    ``state_target_view: observations`` compacts observations before the target
    pass and recomputes time gaps between observations. It removes this direct
    action echo, but does not change the online state, horizon rule, action input
    or observational confounding. It is a target ablation, not a causal model.

``objective.state_actions: false`` is the ``action_blind`` ablation: the action
vector is replaced by zeros, everything else -- parameters, pairs, targets --
identical. A pair ``(t, t+k)`` is scored when both windows have a state; the
last window of a crop is never a target unless the crop ends at the subject's
last event (``at_end`` in the batch), because the crop may have cut it short.

``state_horizon_mode: calendar`` replaces the legacy occupied-window offsets
with exact calendar-bin offsets. Missing target bins are skipped, never filled
with a later observation. Sparse lookup avoids allocating years of empty bins.
The predictor receives the nominal bin offset, not time to a future event.
This mode requires calendar anchors; it does not fix the action-plan semantics.

Prediction-time inputs (``state_plan_window``, ``state_action_count``,
``state_plan_sources``). The legacy plan (``windows``) is every action of
windows ``t .. t+k-1``. Two consequences follow from the code above: (1) actions
of window ``t`` that sit before its last observation token were already attended
to by every pooled row of ``s_t``, so they enter twice (state and plan); (2) for
``t+k > t+1`` the plan, and its count, include actions recorded after
post-baseline observations. ``after_state`` keeps only plan actions strictly
after the last observation token of window ``t`` (the latest position any pooled
row of ``s_t`` can see), up to the target window. ``first_window`` keeps only
those in the remainder of window ``t``: no action recorded after a post-baseline
observation, and one plan for every horizon. ``state_action_count: false`` drops
the ``log1p(count)`` term. ``state_plan_sources: exclude_date_only`` drops
codes with date-only source timestamps (installed as ``plan_table`` by the
trainer) from the plan; those tokens remain in the encoder input. None of these
change pairs or targets. With ``state_horizon_mode: occupied`` the time input
``Δt`` still reads the first event time of the target window (post-baseline);
``calendar`` replaces it with the nominal offset. Under ``admission`` anchors a
post-baseline admission event can end window ``t`` early and so shorten a
``first_window`` plan.

The next-code AR loss rides along exactly as in :class:`EHRNextLatent`
(``lambda_recon``), so ``loss = lambda_pred * state + lambda_recon * AR`` --
the same two weights, in the same places, as the hybrid.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ehrjepa.data.actions import WINDOW_ANCHORS, assign_windows
from ehrjepa.data.tokenize import PAD_ID
from ehrjepa.models.encoder import _init_linear
from ehrjepa.models.jepa import EHRJEPAConfig, JEPAOutput, effective_valid
from ehrjepa.models.latent import _cat, _cat_index, _CausalLatent
from ehrjepa.models.layers import ScalarEncoder
from ehrjepa.objectives.ar import next_code_targets

__all__ = [
    "STATE_PLAN_SOURCES",
    "STATE_PLAN_WINDOWS",
    "STATE_POOLS",
    "EHRStateModel",
    "StatePairs",
    "StatePool",
]

STATE_POOLS = ("last", "mean", "attn")
#: ``windows`` is the legacy plan; the other two start after the pooled state.
STATE_PLAN_WINDOWS = ("windows", "after_state", "first_window")
STATE_PLAN_SOURCES = ("all", "exclude_date_only")


class StatePool(nn.Module):
    """Pool token rows into one row per window, over a selected subset of tokens.

    ``attn`` is a single learned query over layer-normed rows, softmaxed within
    each window; ``last`` and ``mean`` have no parameters.
    """

    def __init__(self, dim: int, kind: str) -> None:
        super().__init__()
        if kind not in STATE_POOLS:
            raise ValueError(f"state_pool must be one of {STATE_POOLS}, got {kind!r}")
        self.kind = kind
        if kind == "attn":
            self.norm = nn.LayerNorm(dim)
            self.query = nn.Parameter(torch.zeros(dim))
            nn.init.normal_(self.query, std=0.02)

    def forward(self, hidden: Tensor, window: Tensor, select: Tensor, n_windows: int) -> Tensor:
        """``(B, W, D)`` from ``hidden (B, L, D)``; empty windows pool to zero."""
        b, length, dim = hidden.shape
        width = max(1, n_windows)
        rows, cols = select.nonzero(as_tuple=True)
        slot = rows * width + window[rows, cols]
        out = hidden.new_zeros(b * width, dim)
        if rows.numel() == 0:
            return out.view(b, width, dim)
        if self.kind == "last":
            last = torch.full((b * width,), -1, dtype=torch.long, device=hidden.device)
            last = last.scatter_reduce(0, slot, cols, reduce="amax", include_self=True)
            filled = last >= 0
            owner = torch.arange(b * width, device=hidden.device) // width
            out[filled] = hidden[owner[filled], last[filled]]
            return out.view(b, width, dim)
        picked = hidden[rows, cols]
        if self.kind == "mean":
            out = out.index_add(0, slot, picked)
            count = torch.zeros(b * width, device=hidden.device)
            count = count.index_add(0, slot, torch.ones(slot.shape[0], device=hidden.device))
            return (out / count.clamp(min=1)[:, None].to(out.dtype)).view(b, width, dim)
        score = (self.norm(picked).float() @ self.query.float()) / math.sqrt(dim)
        peak = torch.full((b * width,), -float("inf"), device=hidden.device)
        peak = peak.scatter_reduce(0, slot, score.detach(), reduce="amax", include_self=True)
        weight = torch.exp(score - peak[slot])
        denom = torch.zeros(b * width, device=hidden.device).index_add(0, slot, weight)
        weight = (weight / denom[slot]).to(hidden.dtype)
        out = out.index_add(0, slot, picked * weight[:, None])
        return out.view(b, width, dim)


@dataclass
class StatePairs:
    """Everything one batch's state prediction needs, before the predictor runs."""

    hidden: Tensor  # (B, L, D) online encoder outputs
    cls: Tensor  # (B, D) online CLS row (SIGReg reads it, as for the hybrid)
    valid: Tensor  # (B, L) bool
    targets: Tensor | None  # (B, W, D) pooled target states, stop-gradient
    states: Tensor  # (B, W, D) pooled online states
    rows: list[Tensor]  # per horizon: batch index of each pair
    cols: list[Tensor]  # per horizon: window index t of each pair
    target_cols: list[Tensor]  # per horizon: compact index of the target window
    act_mean: list[Tensor]  # per horizon: (N, D) mean plan-action content embedding
    act_count: list[Tensor]  # per horizon: (N,) plan actions (see ``state_plan_window``)
    log_dt: list[Tensor]  # per horizon: (N,) log1p hours from window t to t+k
    action_frac: Tensor  # scalar: share of valid tokens that are actions


class EHRStateModel(_CausalLatent):
    """Causal encoder + window-state pooling + action-conditioned state predictor."""

    def __init__(self, config: EHRJEPAConfig) -> None:
        if config.encoder != "scratch":
            raise ValueError("objective.kind=state needs model.encoder=scratch")
        if config.state_anchor not in WINDOW_ANCHORS:
            raise ValueError(
                f"state_anchor must be one of {WINDOW_ANCHORS}, got {config.state_anchor!r}"
            )
        if not config.state_horizons or any(k < 1 for k in config.state_horizons):
            raise ValueError(f"state_horizons must be positive, got {config.state_horizons}")
        if config.state_window_minutes < 1:
            raise ValueError("state_window_minutes must be >= 1")
        if config.state_target_view not in ("all", "observations"):
            raise ValueError("state_target_view must be 'all' or 'observations'")
        if config.state_horizon_mode not in ("occupied", "calendar"):
            raise ValueError("state_horizon_mode must be 'occupied' or 'calendar'")
        if config.state_horizon_mode == "calendar" and config.state_anchor != "calendar":
            raise ValueError("calendar state_horizon_mode requires calendar state_anchor")
        if config.state_plan_window not in STATE_PLAN_WINDOWS:
            raise ValueError(f"state_plan_window must be one of {STATE_PLAN_WINDOWS}")
        if not isinstance(config.state_action_count, bool):
            raise ValueError("state_action_count must be a bool")
        if config.state_plan_sources not in STATE_PLAN_SOURCES:
            raise ValueError(f"state_plan_sources must be one of {STATE_PLAN_SOURCES}")
        super().__init__(config)
        dim = config.dim
        self.state_pool = StatePool(dim, config.state_pool)
        self.target_pool: StatePool | None = None
        if self.uses_target_copy:
            self.target_pool = copy.deepcopy(self.state_pool).requires_grad_(False)
        self.act_proj = nn.Linear(dim, dim)
        self.act_count_enc = ScalarEncoder(dim, config.n_freq)
        self.horizon_emb = nn.Embedding(len(config.state_horizons), dim)
        nn.init.normal_(self.horizon_emb.weight, std=0.02)
        self.dt_enc = ScalarEncoder(dim, config.n_freq)
        self.state_head = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.state_head.apply(_init_linear)
        _init_linear(self.act_proj)
        # Per-code tables, filled from the vocabulary by the trainer
        # (:meth:`set_code_tables`) and saved in the ``state_dict``, so an eval
        # machine rebuilds them from the checkpoint without the action config.
        self.register_buffer("action_table", torch.zeros(config.vocab_size, dtype=torch.bool))
        self.register_buffer("admission_table", torch.zeros(config.vocab_size, dtype=torch.bool))
        # Only when selected: an unconditional buffer would break strict loading
        # of every existing checkpoint's ``state_dict``.
        plan_table = None
        if config.state_plan_sources != "all":
            plan_table = torch.zeros(config.vocab_size, dtype=torch.bool)
        self.register_buffer("plan_table", plan_table)

    @property
    def heads(self) -> nn.ModuleList:
        return nn.ModuleList(
            [
                self.state_pool,
                self.act_proj,
                self.act_count_enc,
                self.horizon_emb,
                self.dt_enc,
                self.state_head,
            ]
        )

    def set_code_tables(
        self, action: Tensor, admission: Tensor | None = None, plan: Tensor | None = None
    ) -> None:
        """Install the per-code action (and admission) flags, ``(vocab_size,)`` bool.

        ``plan`` (codes allowed in the action plan) is required exactly when
        ``state_plan_sources`` is not ``all``; it is intersected with ``action``.
        """
        if (plan is None) != (self.plan_table is None):
            raise ValueError(
                "a plan table is required iff state_plan_sources != 'all' "
                f"(state_plan_sources={self.config.state_plan_sources!r})"
            )
        with torch.no_grad():
            self.action_table.copy_(torch.as_tensor(action, dtype=torch.bool))
            if admission is not None:
                self.admission_table.copy_(torch.as_tensor(admission, dtype=torch.bool))
            if plan is not None and self.plan_table is not None:
                self.plan_table.copy_(torch.as_tensor(plan, dtype=torch.bool) & self.action_table)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        super().update_ema(momentum)
        if self.uses_ema and self.target_pool is not None:
            pairs = zip(self.state_pool.parameters(), self.target_pool.parameters(), strict=True)
            for p_online, p_target in pairs:
                p_target.mul_(momentum).add_(p_online.detach(), alpha=1.0 - momentum)

    # ------------------------------------------------------------------ #

    def windows(self, batch: Mapping[str, Tensor], valid: Tensor) -> tuple[Tensor, Tensor]:
        """``(window, n_windows)`` for the batch under this model's window rule."""
        admission = None
        if self.config.state_anchor == "admission":
            admission = self.admission_table[batch["code_id"]]
        return assign_windows(batch["time_min"], valid, self.config.state_window_minutes, admission)

    @torch.no_grad()
    def state_target_tokens(
        self, batch: Mapping[str, Tensor], tokens: Tensor, is_obs: Tensor
    ) -> Tensor:
        """Target token outputs, with action-independent positions/gaps if requested.

        A key mask alone still exposes action count via RoPE position and action
        timing via cached ``log_delta``. Compact before encoding, recompute gaps
        between retained observations, then scatter back for the existing pool.
        The first retained observation has gap zero (earlier crop history is
        unknown). All-action/padded rows are safe and yield no target state.
        """
        if self.config.state_target_view == "all":
            return self.window_targets(batch, tokens)
        times = batch["time_min"].to(torch.int64)
        sentinel = torch.iinfo(torch.int64).min
        previous = torch.where(is_obs, times, sentinel).cummax(dim=1).values.roll(1, dims=1)
        previous[:, 0] = sentinel
        # Avoid int64 overflow before subtracting the sentinel.
        previous = torch.where(previous == sentinel, times, previous)
        gap_hours = (times - previous).clamp(min=0).float() / 60.0
        target_batch = dict(batch)
        target_batch["log_delta"] = torch.log1p(gap_hours).to(batch["log_delta"].dtype)
        return self._span_targets(target_batch, is_obs).detach()

    def build_pairs(self, batch: Mapping[str, Tensor], compute_targets: bool = True) -> StatePairs:
        if "time_min" not in batch:
            raise KeyError("the state objective needs `time_min`; collate the full feature set")
        tokens = self.embed_batch(batch)
        valid = effective_valid(tokens, batch["attention_mask"])
        encoded = self.encoder(tokens, valid)
        hidden = encoded.tokens
        window, n_windows = self.windows(batch, valid)
        width = max(1, int(n_windows.max()))
        is_action = self.action_table[batch["code_id"]] & valid
        is_obs = valid & ~is_action
        targets_tok = self.state_target_tokens(batch, tokens, is_obs) if compute_targets else None
        states = self.state_pool(hidden, window, is_obs, width)
        targets = None
        if targets_tok is not None:
            pool = self.target_pool if self.target_pool is not None else self.state_pool
            with torch.no_grad():
                targets = pool(targets_tok, window, is_obs, width).detach()

        b, length = valid.shape
        device = hidden.device
        flat = torch.arange(b, device=device)[:, None] * width + window.clamp(min=0)
        obs_count = torch.zeros(b * width, device=device).index_add(
            0, flat[is_obs], torch.ones(int(is_obs.sum()), device=device)
        )
        has_state = (obs_count > 0).view(b, width)
        times = batch["time_min"].to(torch.int64)
        big = torch.iinfo(torch.int64).max
        first = torch.full((b * width,), big, dtype=torch.int64, device=device)
        first = first.scatter_reduce(0, flat[valid], times[valid], reduce="amin").view(b, width)
        last = torch.full((b * width,), -big, dtype=torch.int64, device=device)
        last = last.scatter_reduce(0, flat[valid], times[valid], reduce="amax").view(b, width)

        # Action content embeddings: code + value, no time terms, summed per window.
        content = self.embed(
            batch["code_id"],
            batch["value_bin"],
            batch["value_z"],
            batch["age"],
            batch["log_delta"],
            use_time=False,
        )
        dim = content.shape[-1]
        # ``is_plan`` is ``is_action`` itself under the legacy source rule, so the
        # legacy arithmetic below is unchanged operation for operation.
        is_plan = is_action
        if self.plan_table is not None:
            is_plan = is_action & self.plan_table[batch["code_id"]]
        act_sum = content.new_zeros(b * width, dim).index_add(0, flat[is_plan], content[is_plan])
        act_n = torch.zeros(b * width, device=device).index_add(
            0, flat[is_plan], torch.ones(int(is_plan.sum()), device=device)
        )
        zero_row = content.new_zeros(b, 1, dim, dtype=torch.float32)
        prefix = torch.cat((zero_row, act_sum.view(b, width, dim).float().cumsum(dim=1)), dim=1)
        prefix_n = torch.cat((act_n.new_zeros(b, 1), act_n.view(b, width).cumsum(dim=1)), dim=1)
        plan_window = self.config.state_plan_window
        if plan_window != "windows":
            # The pooled baseline position of each window: its last observation.
            # Every pooled row of ``s_t`` is at or before it, and the encoder is
            # causal, so nothing after it can reach ``s_t``. Windows without an
            # observation have no state and are never a baseline (-1 keeps all).
            position = torch.arange(length, device=device).expand(b, length)
            baseline = torch.full((b * width,), -1, dtype=torch.long, device=device)
            baseline = baseline.scatter_reduce(
                0, flat[is_obs], position[is_obs], reduce="amax", include_self=True
            )
            late = is_plan & (position > baseline[flat])
            late_sum = content.new_zeros(b * width, dim).index_add(0, flat[late], content[late])
            late_sum = late_sum.view(b, width, dim).float()
            late_n = torch.zeros(b * width, device=device).index_add(
                0, flat[late], torch.ones(int(late.sum()), device=device)
            )
            late_n = late_n.view(b, width)

        index = torch.arange(width, device=device)[None, :]
        at_end = batch.get("at_end")
        at_end = (
            torch.zeros(b, dtype=torch.bool, device=device) if at_end is None else at_end.bool()
        )
        target_ok = has_state & ((index < (n_windows[:, None] - 1)) | at_end[:, None])

        rows: list[Tensor] = []
        cols: list[Tensor] = []
        target_cols: list[Tensor] = []
        act_mean: list[Tensor] = []
        act_count: list[Tensor] = []
        log_dt: list[Tensor] = []
        calendar = torch.div(first, self.config.state_window_minutes, rounding_mode="floor")
        for k in self.config.state_horizons:
            if self.config.state_horizon_mode == "calendar":
                wanted = calendar + k
                found = torch.searchsorted(calendar.contiguous(), wanted.contiguous())
                candidate = found.clamp(max=width - 1)
                keep = (
                    has_state
                    & (found < n_windows[:, None])
                    & (calendar.gather(1, candidate) == wanted)
                    & target_ok.gather(1, candidate)
                )
                r, t = keep.nonzero(as_tuple=True)
                u = found[r, t]
            else:
                keep = has_state[:, :-k] & target_ok[:, k:] if k < width else has_state[:, :0]
                r, t = keep.nonzero(as_tuple=True)
                u = t + k
            if plan_window == "windows":
                total = prefix[r, u] - prefix[r, t]
                count = prefix_n[r, u] - prefix_n[r, t]
            elif plan_window == "first_window":
                # Indexed directly, not differenced, so tokens outside the
                # remainder of window t cannot perturb it even by rounding.
                total = late_sum[r, t]
                count = late_n[r, t]
            else:
                # Late actions of window t plus every plan action of the windows
                # strictly between t and the target. ``u - t <= k`` in both
                # horizon modes, so k-1 masked adds cover it exactly.
                total, count = late_sum[r, t], late_n[r, t]
                window_sum = act_sum.view(b, width, dim).float()
                window_n = act_n.view(b, width)
                for j in range(1, k):
                    inside = (t + j) < u
                    col = (t + j).clamp(max=width - 1)
                    total = total + torch.where(inside[:, None], window_sum[r, col], 0.0)
                    count = count + torch.where(inside, window_n[r, col], 0.0)
            rows.append(r)
            cols.append(t)
            target_cols.append(u)
            act_mean.append((total / count.clamp(min=1)[:, None]).to(content.dtype))
            act_count.append(count)
            if self.config.state_horizon_mode == "calendar":
                gap = torch.full_like(count, k * self.config.state_window_minutes / 60.0)
            else:
                gap = (first[r, u] - last[r, t]).clamp(min=0).float() / 60.0
            log_dt.append(torch.log1p(gap))
        frac = is_action.sum().float() / valid.sum().clamp(min=1).float()
        return StatePairs(
            hidden=hidden,
            cls=encoded.cls,
            valid=valid,
            targets=targets,
            states=states,
            rows=rows,
            cols=cols,
            target_cols=target_cols,
            act_mean=act_mean,
            act_count=act_count,
            log_dt=log_dt,
            action_frac=frac.detach(),
        )

    def action_vector(self, act_mean: Tensor, act_count: Tensor) -> Tensor:
        """The predictor's action input; zeros under ``state_actions: false``.

        ``state_action_count: false`` omits the count term (its encoder is still
        built, so parameter shapes and initialization match the legacy model).
        """
        vec = self.act_proj(act_mean)
        if self.config.state_action_count:
            vec = vec + self.act_count_enc(torch.log1p(act_count))
        if not self.config.state_actions:
            return torch.zeros_like(vec)
        return vec

    def predict(self, state: Tensor, action: Tensor, slot: int, log_dt: Tensor) -> Tensor:
        """``ŝ_{t+k}`` from ``s_t``, the action vector, horizon slot and time gap."""
        cond = self.horizon_emb.weight[slot].expand_as(state)
        if self.config.mask_token_time:
            cond = cond + self.dt_enc(log_dt)
        return self.state_head(torch.cat((state, action, cond.to(state.dtype)), dim=-1))

    def forward(  # type: ignore[override]
        self, batch: Mapping[str, Tensor], compute_targets: bool = True
    ) -> JEPAOutput:
        pairs = self.build_pairs(batch, compute_targets=compute_targets)
        hidden, valid = pairs.hidden, pairs.valid
        predictions: list[Tensor] = []
        target_rows: list[Tensor] = []
        sizes: list[int] = []
        gains: list[Tensor] = []
        deltas: list[Tensor] = []
        for slot, _ in enumerate(self.config.state_horizons):
            r, t = pairs.rows[slot], pairs.cols[slot]
            state = pairs.states[r, t]
            action = self.action_vector(pairs.act_mean[slot], pairs.act_count[slot])
            predicted = self.predict(state, action, slot, pairs.log_dt[slot])
            target = (
                pairs.targets[r, pairs.target_cols[slot]]
                if pairs.targets is not None
                else torch.zeros_like(predicted)
            )
            predictions.append(predicted)
            target_rows.append(target)
            sizes.append(int(predicted.shape[0]))
            n = int(predicted.shape[0])
            if self.config.state_actions and n >= 2 and pairs.targets is not None:
                with torch.no_grad():
                    # Actions rolled half the batch away -- a different patient's
                    # (or a far window's) actions, deterministically, so logging
                    # never draws from the training RNG.
                    rolled = self.predict(
                        state, action.roll(max(1, n // 2), dims=0), slot, pairs.log_dt[slot]
                    )
                    normed = F.layer_norm(target.float(), (target.shape[-1],))
                    true_loss = F.smooth_l1_loss(predicted.float(), normed)
                    gains.append(F.smooth_l1_loss(rolled.float(), normed) - true_loss)
                    deltas.append(
                        (predicted.float() - rolled.float()).norm(dim=-1).mean()
                        / predicted.float().norm(dim=-1).mean().clamp(min=1e-8)
                    )

        nan = torch.tensor(float("nan"), device=hidden.device)
        extras: dict[str, Tensor] = {
            "horizon_sizes": torch.tensor(sizes, dtype=torch.long, device=hidden.device),
            "diag_state_pairs": torch.tensor(float(sum(sizes)), device=hidden.device),
            "diag_action_frac": pairs.action_frac,
            "diag_act_gain": torch.stack(gains).mean() if gains else nan,
            "diag_act_delta": torch.stack(deltas).mean() if deltas else nan,
        }
        if self.recon_head is not None:
            code_targets = next_code_targets(batch["code_id"], valid)
            scored = code_targets != PAD_ID
            extras["recon_hidden"] = hidden[scored]
            extras["recon_code_id"] = code_targets[scored]
            if self.recon_value_head is not None:
                shifted = torch.zeros_like(batch["value_bin"])
                shifted[:, :-1] = batch["value_bin"][:, 1:]
                extras["recon_value_bin"] = shifted[scored]
        rows = list(pairs.rows)
        cols = pairs.target_cols
        return JEPAOutput(
            predictions=_cat(predictions, hidden),
            targets=_cat(target_rows, hidden),
            target_index=(_cat_index(rows, hidden), _cat_index(cols, hidden)),
            context_tokens=hidden,
            context_mask=valid,
            cls=pairs.cls,
            extras=extras,
        )
