"""Prediction-time input audit for the state model; counts only, no training.

Two parts, both on TRAIN data by default:

``plan``
    On sampled training crops, split every legacy plan (actions of windows
    ``t .. t+k-1``) into tokens at or before the pooled baseline position of
    ``s_t`` (echo), in the remainder of window ``t`` (first decision window), and
    in later windows, with how many of the latter follow a post-baseline
    observation. The split is computed here from roles and positions alone and
    checked pair by pair against the counts :class:`EHRStateModel` produces under
    each ``state_plan_window``. Pair counts do not depend on weights. Actions
    follow the trainer's default taxonomy (prefixes, pattern and codes file);
    pairs under the codes-file-only table that the S01/S02 audit
    (:mod:`ehrjepa.eval.state_integrity`) built are reported as a cross-check.
    The whole split is also scanned for where date-only actions sit relative to
    later observations of the same patient.
``timestamps``
    Per action source on the MEDS split: token count, share stamped exactly at
    midnight / on the hour, share equal to an admission or discharge time of the
    same patient, and which raw column the MEDS time equals (exact
    subject/code/time match against the raw demo tables). A source is
    classified only when that evidence supports it, otherwise ``undetermined``.

The report holds aggregates only: no identifiers, no rows, no raw values.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ehrjepa.data.actions import (
    DATE_ONLY_ACTION_PREFIXES,
    DEFAULT_ACTION_PATTERNS,
    DEFAULT_ACTION_PREFIXES,
    DEFAULT_ADMISSION_PREFIXES,
    code_flags,
    read_codes_file,
)
from ehrjepa.data.dataset import EventSequenceDataset, collate_events
from ehrjepa.data.tokenize import Vocabulary
from ehrjepa.models.jepa import EHRJEPAConfig
from ehrjepa.models.state import STATE_PLAN_WINDOWS, EHRStateModel

LEGACY_SPLIT = ("echo", "first_window", "after_first_window")


# --------------------------------------------------------------------------- #
# Plan composition on training crops
# --------------------------------------------------------------------------- #


def _empty_counts() -> dict[str, int]:
    return {
        "pairs": 0,
        "legacy_plan_tokens": 0,
        "echo_tokens": 0,
        "echo_tokens_tied_with_baseline_time": 0,
        "first_window_tokens": 0,
        "after_first_window_tokens": 0,
        "after_a_post_baseline_observation_tokens": 0,
        "legacy_plan_date_only_tokens": 0,
        "echo_date_only_tokens": 0,
        **{f"empty_plans_{mode}": 0 for mode in STATE_PLAN_WINDOWS},
        "model_count_mismatches": 0,
    }


@torch.no_grad()
def plan_composition(
    model: EHRStateModel, batches: list[dict], date_only: torch.Tensor | None = None
) -> dict[str, dict[str, int]]:
    """Per horizon ``k``: pair count and where the legacy plan's tokens sit.

    ``date_only`` is an optional ``(vocab,)`` bool table of date-stamped codes.
    ``model_count_mismatches`` counts pairs where this independent split and the
    model's own ``act_count`` disagree under any ``state_plan_window``.
    """
    if model.plan_table is not None:
        raise ValueError("audit the plan window with state_plan_sources='all'")
    variants = {}
    for mode in STATE_PLAN_WINDOWS:
        variant = copy.deepcopy(model).eval()
        variant.config.state_plan_window = mode
        variants[mode] = variant
    counts = {str(k): _empty_counts() for k in model.config.state_horizons}
    for batch in batches:
        pairs = {mode: m.build_pairs(batch, compute_targets=False) for mode, m in variants.items()}
        legacy = pairs["windows"]
        valid = legacy.valid
        window, _ = model.windows(batch, valid)
        is_action = model.action_table[batch["code_id"]] & valid
        is_obs = valid & ~is_action
        dated = (
            date_only[batch["code_id"]] & is_action
            if date_only is not None
            else torch.zeros_like(is_action)
        )
        times = batch["time_min"].to(torch.int64)
        length = valid.shape[1]
        position = torch.arange(length)
        # Next observation at or after each position (length if none).
        obs_pos = torch.where(is_obs, position[None, :], torch.full_like(window, length))
        next_obs = obs_pos.flip(1).cummin(dim=1).values.flip(1)
        next_obs = torch.cat((next_obs, torch.full_like(next_obs[:, :1], length)), dim=1)
        for slot, k in enumerate(model.config.state_horizons):
            r, t, u = legacy.rows[slot], legacy.cols[slot], legacy.target_cols[slot]
            row = counts[str(k)]
            row["pairs"] += int(r.numel())
            if r.numel() == 0:
                continue
            w = window[r]
            obs_r = is_obs[r]
            in_t = (w == t[:, None]) & obs_r
            baseline = torch.where(in_t, position[None, :], -1).amax(dim=1)
            plan = is_action[r] & (w >= t[:, None]) & (w < u[:, None])
            pos = position[None, :]
            echo = plan & (w == t[:, None]) & (pos < baseline[:, None])
            tied = echo & (times[r] == times[r, baseline][:, None])
            first = plan & (w == t[:, None]) & (pos > baseline[:, None])
            later = plan & (w > t[:, None])
            responded = later & (pos > next_obs[r, baseline + 1][:, None])
            row["legacy_plan_tokens"] += int(plan.sum())
            row["echo_tokens"] += int(echo.sum())
            row["echo_tokens_tied_with_baseline_time"] += int(tied.sum())
            row["first_window_tokens"] += int(first.sum())
            row["after_first_window_tokens"] += int(later.sum())
            row["after_a_post_baseline_observation_tokens"] += int(responded.sum())
            row["legacy_plan_date_only_tokens"] += int((plan & dated[r]).sum())
            row["echo_date_only_tokens"] += int((echo & dated[r]).sum())
            expected = {
                "windows": plan.sum(1),
                "after_state": (first | later).sum(1),
                "first_window": first.sum(1),
            }
            mismatch = torch.zeros_like(r, dtype=torch.bool)
            for mode, value in expected.items():
                p = pairs[mode]
                row[f"empty_plans_{mode}"] += int((value == 0).sum())
                if not (torch.equal(p.rows[slot], r) and torch.equal(p.cols[slot], t)):
                    mismatch[:] = True  # pair sets must not depend on the plan window
                    continue
                mismatch |= p.act_count[slot].round().long() != value
            row["model_count_mismatches"] += int(mismatch.sum())
    return counts


def _shares(row: dict[str, int]) -> dict[str, float | None]:
    plan, pairs = row["legacy_plan_tokens"], row["pairs"]

    def frac(n: int, d: int) -> float | None:
        return n / d if d else None

    out = {
        f"share_of_legacy_plan_tokens_{name}": frac(row[f"{name}_tokens"], plan)
        for name in LEGACY_SPLIT
    }
    out["share_of_legacy_plan_tokens_after_a_post_baseline_observation"] = frac(
        row["after_a_post_baseline_observation_tokens"], plan
    )
    out.update(
        {
            f"share_of_pairs_empty_{m}": frac(row[f"empty_plans_{m}"], pairs)
            for m in STATE_PLAN_WINDOWS
        }
    )
    return out


# --------------------------------------------------------------------------- #
# Action source timestamps on MEDS + raw demo tables
# --------------------------------------------------------------------------- #

#: Read from ``meds_etl`` 0.3.2 ``meds_etl/mimic/__init__.py`` (hashed in the
#: report); the ``measured_*`` fields check it against the raw tables.
SOURCES: dict[str, dict[str, object]] = {
    "NDC/": {"table": "hosp/prescriptions", "etl_time": "starttime"},
    "MIMIC_IV_Drug/": {"table": "hosp/prescriptions", "etl_time": "starttime"},
    "ICD9Proc/": {"table": "hosp/procedures_icd", "etl_time": "chartdate"},
    "ICD10PCS/": {"table": "hosp/procedures_icd", "etl_time": "chartdate"},
    "HCPCS/": {"table": "hosp/hcpcsevents", "etl_time": "chartdate"},
    "inputevents": {"table": "icu/inputevents", "etl_time": "storetime"},
    "procedureevents": {"table": "icu/procedureevents", "etl_time": "storetime"},
    "ingredientevents": {"table": "icu/ingredientevents", "etl_time": "storetime"},
}
CANDIDATE_COLUMNS = {
    "hosp/prescriptions": ("starttime", "stoptime"),
    "hosp/procedures_icd": ("chartdate",),
    "hosp/hcpcsevents": ("chartdate",),
    "icu/inputevents": ("starttime", "endtime", "storetime"),
    "icu/procedureevents": ("starttime", "endtime", "storetime"),
    "icu/ingredientevents": ("starttime", "endtime", "storetime"),
}
DATE_COLUMNS = ("chartdate",)
_INPUTEVENTS = re.compile(DEFAULT_ACTION_PATTERNS[0])


def source_of(code: str, linksto: dict[str, str]) -> str | None:
    """The source group of an action code string (see :data:`SOURCES`)."""
    for prefix in DEFAULT_ACTION_PREFIXES:
        if code.startswith(prefix):
            return prefix
    if _INPUTEVENTS.match(code):
        return "inputevents"
    if code.startswith("MIMIC_IV_ITEM/"):
        return linksto.get(code.split("/", 2)[1], "codes_file_other")
    return "codes_file_other"


#: ``meds_etl.mimic.MIMIC_TIME_FORMATS``, tried in order (fractional seconds occur).
TIME_FORMATS = ("%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%d")


def _parse_time(column: str):
    import polars as pl

    text = pl.col(column)
    return pl.coalesce(
        [text.str.to_datetime(f, strict=False, time_unit="us") for f in TIME_FORMATS]
    ).alias(column)


def _raw_codes(table: str):
    """The MEDS code ``meds_etl`` builds for a raw row of ``table``."""
    import polars as pl

    item = "MIMIC_IV_ITEM/" + pl.col("itemid")
    if table == "hosp/prescriptions":
        ndc = "NDC/" + pl.when(pl.col("ndc") != "0").then(pl.col("ndc"))
        return pl.coalesce(ndc, "MIMIC_IV_Drug/" + pl.col("drug"))
    if table == "hosp/procedures_icd":
        from meds_etl.mimic import normalize_icd_procedure  # the ETL's own mapping

        return normalize_icd_procedure(pl.col("icd_version"), pl.col("icd_code"))
    if table == "hosp/hcpcsevents":
        return "HCPCS/" + pl.col("hcpcs_cd")
    if table == "icu/inputevents":
        return item + "/" + pl.col("ordercategorydescription")
    return item


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"p10": None, "p50": None, "p90": None}
    q = np.quantile(values, [0.1, 0.5, 0.9])
    return {"p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2])}


def classify(row: dict[str, object]) -> str:
    """Timing class supported by the measured column match, else ``undetermined``."""
    matches = row.get("measured_raw_column_match_share") or {}
    if not matches:
        return "undetermined"
    column, share = max(matches.items(), key=lambda item: item[1])
    if share < 0.99:
        return "undetermined"
    if column in DATE_COLUMNS and row["share_at_midnight"] == 1.0:
        return "date_only_billing_timed"
    if column == "storetime":
        return "documentation_timed"
    if column == "starttime" and row["raw_table"] == "hosp/prescriptions":
        return "order_timed"
    return "undetermined"


def timestamp_audit(
    meds_split: Path,
    raw_dir: Path,
    codes_file: Path | None,
    window_minutes: int,
    cache_split: Path | None = None,
    vocab_codes: Sequence[str] | None = None,
) -> dict[str, object]:
    """Per action source timing evidence. Aggregates only."""
    import polars as pl

    events = pl.read_parquet(meds_split)
    subjects = events.select("subject_id").unique()
    codes = events["code"].unique().to_list()
    flags = code_flags(codes, DEFAULT_ACTION_PREFIXES, DEFAULT_ACTION_PATTERNS, codes_file)
    action_codes = [c for c, f in zip(codes, flags, strict=True) if f]
    d_items = pl.read_csv(raw_dir / "icu" / "d_items.csv.gz", infer_schema_length=0)
    linksto = dict(zip(d_items["itemid"], d_items["linksto"], strict=True))
    groups = {c: source_of(c, linksto) for c in action_codes}

    def raw(table: str, columns: Sequence[str]) -> pl.DataFrame:
        frame = pl.read_csv(raw_dir / f"{table}.csv.gz", infer_schema_length=0)
        frame = frame.with_columns(pl.col("subject_id").cast(pl.Int64))
        return frame.join(subjects, on="subject_id", how="semi").select(columns)

    admissions = raw("hosp/admissions", ["subject_id", "admittime", "dischtime"])
    admissions = admissions.with_columns(_parse_time("admittime"), _parse_time("dischtime"))
    admit = admissions.select("subject_id", pl.col("admittime").alias("time")).unique()
    disch = admissions.select("subject_id", pl.col("dischtime").alias("time")).unique()

    indexed = events.with_row_index("_row")
    actions = indexed.filter(pl.col("code").is_in(action_codes)).with_columns(
        pl.col("code").replace_strict(groups, return_dtype=pl.String).alias("source")
    )
    cache_role = None
    aligned = False
    if cache_split is not None and vocab_codes is not None:
        code_id = np.load(cache_split / "code_id.npy", mmap_mode="r")
        time_min = np.load(cache_split / "time_min.npy", mmap_mode="r")
        meds_min = (events["time"].dt.epoch("us") // 60_000_000).to_numpy()
        aligned = len(code_id) == len(events) and bool(np.array_equal(time_min, meds_min))
        if aligned:
            table = code_flags(
                vocab_codes, DEFAULT_ACTION_PREFIXES, DEFAULT_ACTION_PATTERNS, codes_file
            )
            cache_role = table[np.asarray(code_id)]

    out: dict[str, object] = {}
    raw_cache: dict[str, pl.DataFrame] = {}
    for source, spec in SOURCES.items():
        table = str(spec["table"])
        group = actions.filter(pl.col("source") == source)
        n = group.height
        row: dict[str, object] = {
            "raw_table": table,
            "meds_etl_declared_time_column": spec["etl_time"],
            "tokens": n,
        }
        if n == 0:
            row["classification"] = "undetermined"
            out[source] = row
            continue
        clock = group["time"]
        midnight = (clock.dt.hour() == 0) & (clock.dt.minute() == 0) & (clock.dt.second() == 0)
        on_hour = (clock.dt.minute() == 0) & (clock.dt.second() == 0)
        keyed = group.select("_row", "subject_id", "time", "code")
        at_admit = keyed.join(admit, on=["subject_id", "time"], how="semi").height
        at_disch = keyed.join(disch, on=["subject_id", "time"], how="semi").height
        row.update(
            {
                "share_at_midnight": float(midnight.mean()),
                "share_on_the_hour": float(on_hour.mean()),
                "share_at_an_admission_time_same_patient": at_admit / n,
                "share_at_a_discharge_time_same_patient": at_disch / n,
            }
        )
        if cache_role is not None:
            role = cache_role[group["_row"].to_numpy()]
            row["cache_tokens_flagged_action"] = int(role.sum())
            row["cache_tokens_not_flagged_action"] = int((~role).sum())
        candidates = CANDIDATE_COLUMNS[table]
        if table not in raw_cache:
            frame = pl.read_csv(raw_dir / f"{table}.csv.gz", infer_schema_length=0)
            frame = frame.with_columns(pl.col("subject_id").cast(pl.Int64))
            frame = frame.join(subjects, on="subject_id", how="semi")
            frame = frame.with_columns(_raw_codes(table).alias("code"))
            raw_cache[table] = frame.with_columns([_parse_time(c) for c in candidates])
        frame = raw_cache[table]
        matches = {}
        for column in candidates:
            right = frame.select("subject_id", "code", pl.col(column).alias("time")).unique()
            hit = keyed.join(right, on=["subject_id", "code", "time"], how="semi").height
            matches[column] = hit / n
        row["measured_raw_column_match_share"] = matches
        out[source] = row

    # Lags between the MEDS time column and the administration columns (ICU),
    # and between the prescription order start and first eMAR administration.
    for source in ("inputevents", "procedureevents", "ingredientevents"):
        table = str(SOURCES[source]["table"])
        if table not in raw_cache:
            continue
        frame = raw_cache[table]
        lag = (pl.col("storetime") - pl.col("starttime")).dt.total_minutes()
        values = frame.select(lag.alias("lag")).drop_nulls()["lag"].to_numpy()
        after_end = frame.select(
            (pl.col("storetime") >= pl.col("endtime")).alias("x")
        ).drop_nulls()["x"]
        out[source]["storetime_minus_starttime_minutes"] = {
            "rows": int(values.size),
            **_quantiles(values),
            "share_negative": float((values < 0).mean()) if values.size else None,
            "share_positive": float((values > 0).mean()) if values.size else None,
            f"share_at_least_{window_minutes}": (
                float((values >= window_minutes).mean()) if values.size else None
            ),
            "share_storetime_at_or_after_endtime": (
                float(after_end.mean()) if after_end.len() else None
            ),
        }
    if "hosp/prescriptions" in raw_cache:
        orders = raw_cache["hosp/prescriptions"].select("pharmacy_id", "starttime")
        emar = raw("hosp/emar", ["pharmacy_id", "charttime", "event_txt"])
        given = emar.filter(pl.col("event_txt").is_in(["Administered", "Started"]))
        given = given.with_columns(_parse_time("charttime"))
        first = given.group_by("pharmacy_id").agg(pl.col("charttime").min().alias("first_given"))
        joined = orders.join(first, on="pharmacy_id", how="left")
        lag = (pl.col("first_given") - pl.col("starttime")).dt.total_minutes()
        values = joined.select(lag.alias("lag")).drop_nulls()["lag"].to_numpy()
        summary = {
            "orders": joined.height,
            "orders_with_an_emar_administration": int(values.size),
            **_quantiles(values),
            "share_equal": float((values == 0).mean()) if values.size else None,
            "share_administered_before_starttime": (
                float((values < 0).mean()) if values.size else None
            ),
        }
        for source in ("NDC/", "MIMIC_IV_Drug/"):
            out[source]["first_emar_administration_minus_starttime_minutes"] = summary
    for row in out.values():
        if row["tokens"]:
            row["classification"] = classify(row)
    return {
        "split_events": events.height,
        "action_tokens": actions.height,
        "cache_rows_aligned_with_meds": aligned,
        "sources": out,
        "other_action_tokens": actions.filter(~pl.col("source").is_in(list(SOURCES))).height,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sampled_tokens(
    batches: list[dict], action: torch.Tensor, date_only: torch.Tensor
) -> dict[str, int]:
    """Denominators for the crop sample: valid, action and date-only action tokens."""
    out = {"crops": 0, "valid_tokens": 0, "action_tokens": 0, "date_only_action_tokens": 0}
    for batch in batches:
        valid = batch["attention_mask"].bool()
        acts = action[batch["code_id"]] & valid
        out["crops"] += int(valid.shape[0])
        out["valid_tokens"] += int(valid.sum())
        out["action_tokens"] += int(acts.sum())
        out["date_only_action_tokens"] += int((acts & date_only[batch["code_id"]]).sum())
    return out


def date_only_placement(
    cache_split: Path, action: np.ndarray, date_only: np.ndarray, window_minutes: int
) -> dict[str, object]:
    """Whole split: does a later observation of the same patient share the day/window?

    An action followed, in the cache's order, by an observation in the same
    window sits before that window's pooled baseline position, i.e. in the
    history of ``s_t`` rather than in a post-baseline plan. Date-only actions are
    stamped 00:00, so any observation recorded later that day follows them.
    """
    import polars as pl

    code_id = np.asarray(np.load(cache_split / "code_id.npy", mmap_mode="r"))
    time_min = np.asarray(np.load(cache_split / "time_min.npy", mmap_mode="r"))
    index = pl.read_parquet(cache_split / "subjects.parquet")
    is_action = action[code_id]
    is_dated = date_only[code_id] & is_action
    big = np.iinfo(np.int64).max
    next_obs = np.full(len(code_id), big, dtype=np.int64)
    for offset, length in zip(index["offset"], index["length"], strict=True):
        span = slice(int(offset), int(offset + length))
        obs_time = np.where(is_action[span], big, time_min[span])
        # Time of the first observation strictly after each position.
        after = np.minimum.accumulate(obs_time[::-1])[::-1]
        next_obs[span] = np.append(after[1:], big)
    has_next = next_obs != big
    same_day = has_next & (next_obs // 1440 == time_min // 1440)
    same_window = has_next & (next_obs // window_minutes == time_min // window_minutes)

    def block(mask: np.ndarray) -> dict[str, object]:
        n = int(mask.sum())
        return {
            "tokens": n,
            "followed_by_a_same_day_observation": int((mask & same_day).sum()),
            f"followed_by_an_observation_in_the_same_{window_minutes}min_window": int(
                (mask & same_window).sum()
            ),
        }

    return {
        "date_only_action_tokens": block(is_dated),
        "other_action_tokens": block(is_action & ~is_dated),
    }


def _total(rows: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for k in rows[0]:
        summed = {key: sum(r[k][key] for r in rows) for key in rows[0][k]}
        out[k] = {**summed, **_shares(summed)}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--meds", type=Path, required=True, help="MEDS root (data/<split>/)")
    parser.add_argument("--raw", type=Path, required=True, help="unpacked MIMIC-IV demo root")
    parser.add_argument("--codes-file", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "tuning"], default="train")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--window-minutes", type=int, default=240)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.batches, args.batch_size, args.max_len, args.window_minutes) < 1:
        parser.error("batches, batch-size, max-len and window-minutes must be positive")
    torch.set_num_threads(1)
    vocab = Vocabulary.read(args.cache / "vocab.parquet")
    # The trainer's default taxonomy (prefixes + pattern + codes file).
    action_np = code_flags(
        vocab.codes, DEFAULT_ACTION_PREFIXES, DEFAULT_ACTION_PATTERNS, args.codes_file
    )
    action = torch.from_numpy(action_np)
    # The table S01/S02's audit built (codes file only), kept as a cross-check.
    listed_only = torch.from_numpy(code_flags(vocab.codes, codes_file=args.codes_file))
    admission = torch.from_numpy(code_flags(vocab.codes, DEFAULT_ADMISSION_PREFIXES))
    date_only_np = code_flags(vocab.codes, DATE_ONLY_ACTION_PREFIXES)
    date_only = torch.from_numpy(date_only_np)
    per_seed: dict[str, list] = {"occupied": [], "calendar": []}
    cross_check: dict[str, list] = {"occupied": [], "calendar": []}
    sampled = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = EHRStateModel(
            EHRJEPAConfig(
                vocab_size=len(vocab),
                dim=32,
                depth=2,
                heads=4,
                mlp="gelu",
                mlp_ratio=2.0,
                dropout=0.0,
                n_freq=8,
                causal=True,
                build_predictor=False,
                target_mode="ema",
                state_window_minutes=args.window_minutes,
                state_horizons=list(args.horizons),
            )
        )
        model.set_code_tables(action, admission)
        model = model.eval()
        dataset = EventSequenceDataset(
            args.cache, args.split, max_len=args.max_len, sampling="random_window", seed=seed
        )
        generator = torch.Generator().manual_seed(seed)
        batches = []
        for _ in range(args.batches):
            indices = torch.randint(
                0, len(dataset), (args.batch_size,), generator=generator
            ).tolist()
            batches.append(collate_events([dataset[i] for i in indices]))
        sampled.append({"seed": seed, **sampled_tokens(batches, action, date_only)})
        for mode in per_seed:
            variant = copy.deepcopy(model)
            variant.config.state_horizon_mode = mode
            per_seed[mode].append(plan_composition(variant, batches, date_only))
            narrow = copy.deepcopy(variant)
            narrow.set_code_tables(listed_only, admission)
            cross_check[mode].append(plan_composition(narrow, batches, date_only))
    plan = {
        mode: {
            "per_seed": [
                {"seed": s, "per_horizon": r} for s, r in zip(args.seeds, rows, strict=True)
            ],
            "aggregate": _total(rows),
        }
        for mode, rows in per_seed.items()
    }
    narrow_pairs = {
        mode: {k: row["pairs"] for k, row in _total(rows).items()}
        for mode, rows in cross_check.items()
    }
    mismatches = sum(
        int(row["model_count_mismatches"])
        for mode in plan.values()
        for row in mode["aggregate"].values()
    ) + sum(
        int(row["model_count_mismatches"])
        for rows in cross_check.values()
        for row in _total(rows).values()
    )
    placement = date_only_placement(
        args.cache / args.split, action_np, date_only_np, args.window_minutes
    )
    stamps = timestamp_audit(
        args.meds / "data" / args.split / "0.parquet",
        args.raw,
        args.codes_file,
        args.window_minutes,
        cache_split=args.cache / args.split,
        vocab_codes=vocab.codes,
    )
    import meds_etl.mimic as etl_mimic

    raw_files = sorted(
        {f"{SOURCES[s]['table']}.csv.gz" for s in SOURCES}
        | {"hosp/admissions.csv.gz", "hosp/emar.csv.gz", "icu/d_items.csv.gz"}
    )
    meds_file = args.meds / "data" / args.split / "0.parquet"
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "state_input_integrity_v1",
        "weights": "random_initialization_not_trained (pair and plan counts do not use weights)",
        "cache": str(args.cache),
        "meds": str(args.meds),
        "raw": str(args.raw),
        "split": args.split,
        "cache_meta_sha256": _hash(args.cache / "meta.json"),
        "vocab_sha256": _hash(args.cache / "vocab.parquet"),
        "meds_split_sha256": _hash(meds_file),
        "raw_table_sha256": {name: _hash(args.raw / name) for name in raw_files},
        "codes_file_sha256": _hash(args.codes_file) if args.codes_file else None,
        "codes_file_entries": len(read_codes_file(args.codes_file)) if args.codes_file else 0,
        "meds_etl_mimic_source_sha256": _hash(Path(etl_mimic.__file__)),
        "audit_code_sha256": _hash(Path(__file__)),
        "model_code_sha256": _hash(Path(__file__).parents[1] / "models" / "state.py"),
        "actions_code_sha256": _hash(Path(__file__).parents[1] / "data" / "actions.py"),
        "seeds": args.seeds,
        "batches_per_seed": args.batches,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "window_minutes": args.window_minutes,
        "horizons": args.horizons,
        "action_table": "trainer default: DEFAULT_ACTION_PREFIXES + DEFAULT_ACTION_PATTERNS "
        "+ codes file",
        "action_vocab_codes": int(action_np.sum()),
        "date_only_vocab_codes": int(date_only_np.sum()),
        "sampled_crops": {
            "per_seed": sampled,
            "total": {key: sum(s[key] for s in sampled) for key in sampled[0] if key != "seed"},
        },
        "plan": plan,
        "cross_check_codes_file_only_table": {
            "note": "S01/S02 state_integrity built its action table from the codes file "
            "only (code_flags without prefixes/patterns). Same crops, pairs per k:",
            "action_vocab_codes": int(listed_only.sum()),
            "pairs": narrow_pairs,
        },
        "model_count_mismatches": mismatches,
        "date_only_placement_whole_split": placement,
        "timestamps": stamps,
        "interpretation": "Structural counts on training crops and source tables only. "
        "Not trained performance, not an intervention effect, not a cross-paper finding. "
        "Classifications are limited to what the column match and clock evidence support.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode, block in plan.items():
        for k, row in block["aggregate"].items():
            print(
                json.dumps(
                    {
                        "horizon_mode": mode,
                        "k": k,
                        "pairs": row["pairs"],
                        "echo": row["share_of_legacy_plan_tokens_echo"],
                        "after_first_window": row["share_of_legacy_plan_tokens_after_first_window"],
                    }
                )
            )
    for source, row in stamps["sources"].items():
        print(
            json.dumps({"source": source, "tokens": row["tokens"], "class": row["classification"]})
        )
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
