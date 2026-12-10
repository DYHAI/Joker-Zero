"""Tests for reusable fixed-seed evaluation cache cells."""

from __future__ import annotations

import json
from pathlib import Path

from prnt.eval_cache import (
    EvalCache,
    EvalRequest,
    file_sha256,
    import_matrix_report,
)
from prnt.evaluate import FastEvalResult
from prnt.seeds import SPLIT_MAP, split_sha256, wilson_ci


def _result(outcomes: tuple[bool, ...]) -> FastEvalResult:
    wins = sum(outcomes)
    return FastEvalResult(
        split="DEV-500",
        n_seeds=len(outcomes),
        win_ci=wilson_ci(wins, len(outcomes)),
        mean_ante=7.5,
        max_ante=9,
        mean_rounds=20.0,
        outcomes=outcomes,
    )


def test_eval_request_key_covers_checkpoint_and_eval_identity() -> None:
    request = EvalRequest(back="b_blue", stake=4, split="DEV-500", limit=50)
    other_limit = EvalRequest(back="b_blue", stake=4, split="DEV-500", limit=51)
    other_weights = EvalRequest(
        back="b_blue",
        stake=4,
        split="DEV-500",
        limit=50,
        weight_source="model",
    )

    assert request.cache_key("a" * 64) != request.cache_key("b" * 64)
    assert request.cache_key("a" * 64) != other_limit.cache_key("a" * 64)
    assert request.cache_key("a" * 64) != other_weights.cache_key("a" * 64)
    assert request.payload()["seed_sha256"] == split_sha256(SPLIT_MAP["DEV-500"][:50])


def test_cache_round_trip_and_invalid_payload_is_ignored(tmp_path: Path) -> None:
    cache = EvalCache(tmp_path / "cache")
    request = EvalRequest(back="b_blue", stake=4, split="DEV-500", limit=4)
    checkpoint_sha = "1" * 64
    checkpoint_meta = {"path": "checkpoint.pt", "global_step": 123, "model_config": {}}
    expected = _result((True, False, True, True))

    stored = cache.store(
        checkpoint_sha,
        request,
        expected,
        elapsed_s=12.5,
        checkpoint_meta=checkpoint_meta,
    )
    assert stored.cache_path.is_file()

    loaded = cache.load(checkpoint_sha, request, checkpoint_meta=checkpoint_meta)
    assert loaded is not None
    assert loaded.result == expected
    assert loaded.elapsed_s == 12.5
    assert loaded.cache_hit

    payload = json.loads(stored.cache_path.read_text(encoding="utf-8"))
    payload["result"]["outcomes"] = [True, True]
    stored.cache_path.write_text(json.dumps(payload), encoding="utf-8")
    assert cache.load(checkpoint_sha, request, checkpoint_meta=checkpoint_meta) is None


def test_import_matrix_report_seeds_each_existing_cell(tmp_path: Path) -> None:
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"checkpoint bytes")
    checkpoint_sha = file_sha256(checkpoint)
    outcomes = (True, False, True, True)
    ci = wilson_ci(3, 4)
    cell = {
        "n": 4,
        "wins": 3,
        "win_rate": ci.rate,
        "ci_low": ci.low,
        "ci_high": ci.high,
        "mean_ante": 8.0,
        "max_ante": 9,
        "mean_rounds": 20.0,
        "outcomes": list(outcomes),
        "elapsed_s": 1.25,
    }
    report = {
        "back": "b_blue",
        "split": "DEV-500",
        "seed_count": 4,
        "seed_sha256": split_sha256(SPLIT_MAP["DEV-500"][:4]),
        "model_order": ["black"],
        "checkpoints": {
            "black": {
                "checkpoint": checkpoint.name,
                "global_step": 456,
                "model_config": {},
                "weight_source": "ema",
                "stakes": {"4": cell, "5": cell},
            }
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    cache = EvalCache(tmp_path / "cache")
    imported, skipped = import_matrix_report(cache, report_path, base_dir=tmp_path)
    assert (imported, skipped) == (2, 0)

    for stake in (4, 5):
        request = EvalRequest(
            back="b_blue",
            stake=stake,
            split="DEV-500",
            limit=4,
        )
        loaded = cache.load(checkpoint_sha, request)
        assert loaded is not None
        assert loaded.result.outcomes == outcomes
