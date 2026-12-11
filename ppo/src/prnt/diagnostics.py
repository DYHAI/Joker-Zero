"""Structured rollout diagnostics for reward, advantage, value, and episode breakdowns.

The helpers are deliberately independent of PPO losses. They only observe tensors already
produced by the trainer, so enabling them cannot alter the policy objective.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "play",
    "round_eval",
    "shop",
    "pack",
    "game_over",
    "target_select",
    "unknown",
)
STAKE_NAMES: tuple[str, ...] = (
    "white",
    "red",
    "green",
    "black",
    "blue",
    "purple",
    "orange",
    "gold",
)
DECK_NAMES: tuple[str, ...] = (
    "red",
    "blue",
    "yellow",
    "green",
    "black",
    "magic",
    "nebula",
    "ghost",
    "abandoned",
    "checkered",
    "zodiac",
    "painted",
    "anaglyph",
    "plasma",
    "erratic",
    "fallback",
)
ANTE_NAMES: tuple[str, ...] = ("early_1_2", "mid_3_5", "late_6_8", "post_8")
BLIND_NAMES: tuple[str, ...] = ("small", "big", "boss", "unknown")
BOSS_NAMES: tuple[str, ...] = ("non_boss", "boss")


def _finite_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def distribution_metrics(
    values: Any,
    prefix: str,
    *,
    mask: Any | None = None,
) -> dict[str, float]:
    """Summarize a distribution with mean, spread, quantiles, and positive fraction."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if mask is not None:
        array = array[np.asarray(mask, dtype=bool).reshape(-1)]
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_q10": 0.0,
            f"{prefix}_q50": 0.0,
            f"{prefix}_q90": 0.0,
            f"{prefix}_positive_frac": 0.0,
        }
    q10, q50, q90 = np.quantile(array, [0.1, 0.5, 0.9])
    return {
        f"{prefix}_count": float(array.size),
        f"{prefix}_mean": float(array.mean()),
        f"{prefix}_std": float(array.std()),
        f"{prefix}_min": float(array.min()),
        f"{prefix}_max": float(array.max()),
        f"{prefix}_q10": float(q10),
        f"{prefix}_q50": float(q50),
        f"{prefix}_q90": float(q90),
        f"{prefix}_positive_frac": float((array > 0.0).mean()),
    }


def value_calibration_metrics(
    predictions: Any,
    targets: Any,
    *,
    bins: int = 10,
    prefix: str = "value",
) -> dict[str, float]:
    """Measure point-critic calibration against GAE returns."""
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target = np.asarray(targets, dtype=np.float64).reshape(-1)
    if pred.shape != target.shape:
        raise ValueError("predictions and targets must have the same shape")
    valid = np.isfinite(pred) & np.isfinite(target)
    pred = pred[valid]
    target = target[valid]
    if pred.size == 0:
        return {
            f"{prefix}_rmse": 0.0,
            f"{prefix}_mae": 0.0,
            f"{prefix}_bias": 0.0,
            f"{prefix}_corr": 0.0,
            f"{prefix}_explained_var": 0.0,
            f"{prefix}_ece": 0.0,
        }

    error = pred - target
    pred_std = pred.std()
    target_std = target.std()
    corr = (
        float(np.corrcoef(pred, target)[0, 1])
        if pred.size > 1 and pred_std > 1e-8 and target_std > 1e-8
        else 0.0
    )
    var_target = float(target.var())
    explained = 1.0 - float(error.var()) / var_target if var_target > 1e-8 else 0.0

    # Quantile bins ensure useful calibration diagnostics even when return values are clustered.
    bin_count = max(1, min(int(bins), pred.size))
    order = np.argsort(pred, kind="stable")
    chunks = np.array_split(order, bin_count)
    weighted_gap = 0.0
    for chunk in chunks:
        if chunk.size:
            weighted_gap += chunk.size * abs(float(pred[chunk].mean() - target[chunk].mean()))
    ece = weighted_gap / pred.size
    return {
        f"{prefix}_rmse": float(np.sqrt(np.square(error).mean())),
        f"{prefix}_mae": float(np.abs(error).mean()),
        f"{prefix}_bias": float(error.mean()),
        f"{prefix}_corr": corr,
        f"{prefix}_explained_var": float(explained),
        f"{prefix}_ece": float(ece),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _episode_failed(record: dict[str, Any]) -> bool:
    """Return terminal failure, distinguishing endless GameOver from Ante-8 success."""
    if "game_over" in record:
        return bool(record["game_over"])
    return not bool(record["won"])


def _episode_group(
    records: Sequence[dict[str, Any]],
    key: str,
    names: Sequence[str],
    *,
    index_base: int = 0,
    default_index: int | None = None,
) -> dict[str, dict[str, float]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if key in record:
            index = int(record[key])
        elif default_index is not None:
            index = default_index
        else:
            raise KeyError(key)
        grouped[index].append(record)
    result: dict[str, dict[str, float]] = {}
    for index in sorted(grouped):
        rows = grouped[index]
        name_index = index - index_base
        name = names[name_index] if 0 <= name_index < len(names) else str(index)
        result[name] = {
            "count": float(len(rows)),
            "win_rate": _safe_divide(sum(float(row["won"]) for row in rows), len(rows)),
            "mean_ante": _safe_divide(sum(float(row["ante"]) for row in rows), len(rows)),
            "mean_rounds": _safe_divide(sum(float(row["rounds"]) for row in rows), len(rows)),
            "mean_raw_return": _safe_divide(
                sum(float(row["raw_return"]) for row in rows), len(rows)
            ),
            "mean_tactical_return": _safe_divide(
                sum(float(row["tactical_return"]) for row in rows), len(rows)
            ),
            "mean_macro_return": _safe_divide(
                sum(float(row["macro_return"]) for row in rows), len(rows)
            ),
        }
    return result


def _failure_group(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if _episode_failed(record):
            grouped[str(record["failure_reason"])].append(record)
    total_losses = sum(len(rows) for rows in grouped.values())
    result: dict[str, dict[str, float]] = {}
    for reason in sorted(grouped):
        rows = grouped[reason]
        result[reason] = {
            "count": float(len(rows)),
            "loss_share": _safe_divide(len(rows), total_losses),
            "mean_ante": _safe_divide(sum(float(row["ante"]) for row in rows), len(rows)),
            "mean_rounds": _safe_divide(sum(float(row["rounds"]) for row in rows), len(rows)),
            "mean_raw_return": _safe_divide(
                sum(float(row["raw_return"]) for row in rows), len(rows)
            ),
        }
    return result


def _failure_groups(
    records: Sequence[dict[str, Any]],
    key: str,
    names: Sequence[str],
    *,
    index_base: int = 0,
    default_index: int | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Group failure reasons by an episode slice such as deck, stake, ante, or blind."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if key in record:
            index = int(record[key])
        elif default_index is not None:
            index = default_index
        else:
            raise KeyError(key)
        grouped[index].append(record)
    result: dict[str, dict[str, dict[str, float]]] = {}
    for index in sorted(grouped):
        name_index = index - index_base
        name = names[name_index] if 0 <= name_index < len(names) else str(index)
        result[name] = _failure_group(grouped[index])
    return result


def episode_metrics(records: Sequence[dict[str, Any]]) -> tuple[dict[str, float], dict[str, Any]]:
    """Return flat metrics plus a nested diagnostics object for completed episodes."""
    if not records:
        return {}, {
            "count": 0,
            "deck": {},
            "stake": {},
            "ante": {},
            "blind": {},
            "phase": {},
            "boss": {},
            "failure": {},
            "failure_by_deck": {},
            "failure_by_stake": {},
            "failure_by_ante": {},
            "failure_by_blind": {},
            "failure_by_phase": {},
            "failure_by_boss": {},
        }

    raw_returns = [float(row["raw_return"]) for row in records]
    tactical_returns = [float(row["tactical_return"]) for row in records]
    macro_returns = [float(row["macro_return"]) for row in records]
    flat = {
        "episode_raw_milestone_return_mean": float(np.mean(raw_returns)),
        "episode_raw_milestone_return_std": float(np.std(raw_returns)),
        "episode_tactical_reward_sum_mean": float(np.mean(tactical_returns)),
        "episode_macro_reward_sum_mean": float(np.mean(macro_returns)),
        "failure_rate": float(np.mean([_episode_failed(row) for row in records])),
    }
    nested = {
        "count": len(records),
        "deck": _episode_group(records, "deck", DECK_NAMES),
        # Stake is encoded as 1..8 in the canonical observation and training records.
        "stake": _episode_group(records, "stake", STAKE_NAMES, index_base=1),
        "ante": _episode_group(records, "ante_bucket", ANTE_NAMES),
        # Older episode buffers did not retain the final blind; classify those as unknown
        # instead of dropping the whole diagnostic batch.
        "blind": _episode_group(records, "blind", BLIND_NAMES, default_index=3),
        "phase": _episode_group(
            records, "phase", PHASE_NAMES, default_index=len(PHASE_NAMES) - 1
        ),
        "boss": _episode_group(records, "boss", BOSS_NAMES, default_index=0),
        "failure": _failure_group(records),
        "failure_by_deck": _failure_groups(records, "deck", DECK_NAMES),
        "failure_by_stake": _failure_groups(
            records, "stake", STAKE_NAMES, index_base=1
        ),
        "failure_by_ante": _failure_groups(records, "ante_bucket", ANTE_NAMES),
        "failure_by_blind": _failure_groups(
            records, "blind", BLIND_NAMES, default_index=3
        ),
        "failure_by_phase": _failure_groups(
            records,
            "phase",
            PHASE_NAMES,
            default_index=len(PHASE_NAMES) - 1,
        ),
        "failure_by_boss": _failure_groups(
            records, "boss", BOSS_NAMES, default_index=0
        ),
    }
    for group_name in ("deck", "stake", "ante", "blind", "phase", "boss"):
        for name, values in nested[group_name].items():
            flat[f"{group_name}_{name}_count"] = values["count"]
            flat[f"{group_name}_{name}_win_rate"] = values["win_rate"]
            flat[f"{group_name}_{name}_mean_ante"] = values["mean_ante"]
            flat[f"{group_name}_{name}_mean_return"] = values["mean_raw_return"]
    for reason, values in nested["failure"].items():
        flat[f"failure_{reason}_count"] = values["count"]
        flat[f"failure_{reason}_share"] = values["loss_share"]
    return flat, nested


def transition_metrics(
    rewards: Any,
    phase_indices: Any,
    is_macro: Any,
    *,
    boss_mask: Any | None = None,
    advantages: Any | None = None,
    returns: Any | None = None,
    deck_indices: Any | None = None,
    stake_indices: Any | None = None,
    ante_buckets: Any | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Break reward, advantage, and return tensors down by state/action slices."""
    reward = np.asarray(rewards, dtype=np.float64).reshape(-1)
    phase = np.asarray(phase_indices, dtype=np.int64).reshape(-1)
    macro = np.asarray(is_macro, dtype=bool).reshape(-1)
    if reward.shape != phase.shape or reward.shape != macro.shape:
        raise ValueError("rewards, phases, and is_macro must have the same shape")

    metric_values: dict[str, np.ndarray] = {"reward": reward}
    for name, values in (("advantage", advantages), ("gae_return", returns)):
        if values is None:
            continue
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.shape != reward.shape:
            raise ValueError(f"{name} must match reward shape")
        metric_values[name] = array

    nested: dict[str, Any] = {
        "phase": {},
        "chain": {},
        "boss": {},
        "deck": {},
        "stake": {},
        "ante": {},
    }
    flat: dict[str, float] = {}
    for index, name in enumerate(PHASE_NAMES):
        selected = phase == index
        reward_values = reward[selected]
        payload: dict[str, Any] = {
            "transitions": int(reward_values.size),
            "reward_sum": float(reward_values.sum()) if reward_values.size else 0.0,
            "reward_mean": float(reward_values.mean()) if reward_values.size else 0.0,
            "positive_frac": (
                float((reward_values > 0.0).mean()) if reward_values.size else 0.0
            ),
        }
        for metric_name, values in metric_values.items():
            metrics = distribution_metrics(values, metric_name, mask=selected)
            payload[metric_name] = metrics
            flat[f"{metric_name}_phase_{name}_count"] = metrics[
                f"{metric_name}_count"
            ]
            flat[f"{metric_name}_phase_{name}_mean"] = metrics[f"{metric_name}_mean"]
            if metric_name != "reward":
                flat[f"{metric_name}_phase_{name}_std"] = metrics[f"{metric_name}_std"]
        nested["phase"][name] = payload

    for name, selected in (("tactical", ~macro), ("macro", macro)):
        reward_values = reward[selected]
        payload = {
            "transitions": int(reward_values.size),
            "reward_sum": float(reward_values.sum()) if reward_values.size else 0.0,
            "reward_mean": float(reward_values.mean()) if reward_values.size else 0.0,
        }
        for metric_name, metric in metric_values.items():
            metrics = distribution_metrics(metric, metric_name, mask=selected)
            payload[metric_name] = metrics
            flat[f"{metric_name}_{name}_count"] = metrics[f"{metric_name}_count"]
            flat[f"{metric_name}_{name}_mean"] = metrics[f"{metric_name}_mean"]
            if metric_name == "reward":
                for key, value in metrics.items():
                    flat[f"{name}_reward_{key.removeprefix('reward_')}"] = value
            if metric_name != "reward":
                flat[f"{metric_name}_{name}_std"] = metrics[f"{metric_name}_std"]
        nested["chain"][name] = payload

    if boss_mask is not None:
        boss = np.asarray(boss_mask, dtype=bool).reshape(-1)
        if boss.shape != reward.shape:
            raise ValueError("boss_mask must match reward shape")
        for name, selected in (("non_boss", ~boss), ("boss", boss)):
            payload = {"transitions": int(selected.sum())}
            for metric_name, metric in metric_values.items():
                metrics = distribution_metrics(metric, metric_name, mask=selected)
                payload[metric_name] = metrics
                flat[f"{metric_name}_{name}_transition_mean"] = metrics[
                    f"{metric_name}_mean"
                ]
            nested["boss"][name] = payload

    groups = (
        ("deck", deck_indices, DECK_NAMES, 0),
        ("stake", stake_indices, STAKE_NAMES, 1),
        ("ante", ante_buckets, ANTE_NAMES, 0),
    )
    for group_name, indices, names, index_base in groups:
        if indices is None:
            continue
        group_values = np.asarray(indices, dtype=np.int64).reshape(-1)
        if group_values.shape != reward.shape:
            raise ValueError(f"{group_name}_indices must match reward shape")
        for raw_index in np.unique(group_values):
            index = int(raw_index)
            selected = group_values == index
            name_index = index - index_base
            name = names[name_index] if 0 <= name_index < len(names) else str(index)
            payload = {"transitions": int(selected.sum())}
            for metric_name, metric in metric_values.items():
                metrics = distribution_metrics(metric, metric_name, mask=selected)
                payload[metric_name] = metrics
                flat[f"{metric_name}_{group_name}_{name}_mean"] = metrics[
                    f"{metric_name}_mean"
                ]
                flat[f"{metric_name}_{group_name}_{name}_count"] = metrics[
                    f"{metric_name}_count"
                ]
            nested[group_name][name] = payload
    return flat, nested


def json_safe(value: Any) -> Any:
    """Recursively convert numpy scalar/container values into JSON-native values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def mean_rows(rows: Iterable[dict[str, float]], prefix: str = "") -> dict[str, float]:
    """Average metric rows while retaining counts by summing them."""
    rows = list(rows)
    if not rows:
        return {}
    keys = set.intersection(*(set(row) for row in rows))
    result: dict[str, float] = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[f"{prefix}{key}"] = (
            float(values.sum())
            if key.endswith("_count") or key == "count"
            else float(values.mean())
        )
    return result
