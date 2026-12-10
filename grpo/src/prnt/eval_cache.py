"""Content-addressed cache for fixed-seed Balatro evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from prnt.evaluate import FastEvalResult, evaluate_model
from prnt.model import BalatroEntityNet
from prnt.seeds import SPLIT_MAP, WilsonCI, split_sha256, wilson_ci

CACHE_SCHEMA_VERSION = 1
EVALUATOR_VERSION = "greedy-argmax-v1"


def file_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Return a stable digest for a checkpoint or other local artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _result_payload(result: FastEvalResult) -> dict[str, Any]:
    return {
        "n": result.n_seeds,
        "wins": result.win_ci.wins,
        "win_rate": result.win_ci.rate,
        "ci_low": result.win_ci.low,
        "ci_high": result.win_ci.high,
        "mean_ante": result.mean_ante,
        "max_ante": result.max_ante,
        "mean_rounds": result.mean_rounds,
        "outcomes": list(result.outcomes),
    }


def _result_from_payload(split: str, payload: dict[str, Any]) -> FastEvalResult:
    outcomes = tuple(bool(value) for value in payload["outcomes"])
    n = int(payload["n"])
    wins = int(payload["wins"])
    if n != len(outcomes):
        raise ValueError("cached result length does not match its outcome count")
    if n <= 0 or wins != sum(outcomes):
        raise ValueError("cached result has inconsistent win counts")

    expected_ci = wilson_ci(wins, n)
    if abs(float(payload["win_rate"]) - expected_ci.rate) > 1e-12:
        raise ValueError("cached result has an inconsistent win rate")

    return FastEvalResult(
        split=split,
        n_seeds=n,
        win_ci=WilsonCI(
            wins=wins,
            total=n,
            rate=expected_ci.rate,
            low=float(payload["ci_low"]),
            high=float(payload["ci_high"]),
        ),
        mean_ante=float(payload["mean_ante"]),
        max_ante=int(payload["max_ante"]),
        mean_rounds=float(payload["mean_rounds"]),
        outcomes=outcomes,
    )


@dataclass(frozen=True)
class EvalRequest:
    """Everything that changes the meaning of one evaluation result."""

    back: str
    stake: int
    split: str
    limit: int | None
    weight_source: str = "ema"
    max_free_moves: int = 6
    zero_previews: bool = False

    def __post_init__(self) -> None:
        if self.split not in SPLIT_MAP:
            raise ValueError(f"unknown split {self.split!r}")
        if not 1 <= self.stake <= 8:
            raise ValueError("stake must be in 1..8")
        if self.weight_source not in {"ema", "model"}:
            raise ValueError("weight_source must be 'ema' or 'model'")
        if self.limit is not None and not 1 <= self.limit <= len(SPLIT_MAP[self.split]):
            raise ValueError("limit is outside the selected seed split")

    @property
    def seeds(self) -> tuple[str, ...]:
        seeds = SPLIT_MAP[self.split]
        return seeds if self.limit is None else seeds[: self.limit]

    def payload(self) -> dict[str, Any]:
        seeds = self.seeds
        return {
            "evaluator_version": EVALUATOR_VERSION,
            "back": self.back,
            "stake": self.stake,
            "split": self.split,
            "limit": self.limit,
            "seed_count": len(seeds),
            "seed_sha256": split_sha256(seeds),
            "weight_source": self.weight_source,
            "max_free_moves": self.max_free_moves,
            "zero_previews": self.zero_previews,
        }

    def cache_key(self, checkpoint_sha256: str) -> str:
        canonical = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "checkpoint_sha256": checkpoint_sha256,
            "request": self.payload(),
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CachedEvaluation:
    result: FastEvalResult
    elapsed_s: float
    cache_hit: bool
    cache_path: Path


class EvalCache:
    """Store one JSON file per checkpoint/evaluation cell."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, checkpoint_sha256: str, request: EvalRequest) -> Path:
        key = request.cache_key(checkpoint_sha256)
        count = len(request.seeds)
        name = (
            f"{checkpoint_sha256[:16]}-{request.back}-s{request.stake}-"
            f"{request.split.lower()}-n{count}-{key[:20]}.json"
        )
        return self.root / checkpoint_sha256[:2] / name

    def load(
        self,
        checkpoint_sha256: str,
        request: EvalRequest,
        *,
        checkpoint_meta: dict[str, Any] | None = None,
    ) -> CachedEvaluation | None:
        path = self.path_for(checkpoint_sha256, request)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
                return None
            if payload.get("cache_key") != request.cache_key(checkpoint_sha256):
                return None
            if payload.get("request") != request.payload():
                return None
            if checkpoint_meta is not None:
                cached_checkpoint = payload.get("checkpoint", {})
                if (
                    cached_checkpoint.get("global_step") != checkpoint_meta.get("global_step")
                    or cached_checkpoint.get("model_config") != checkpoint_meta.get("model_config")
                ):
                    return None
            result = _result_from_payload(request.split, payload["result"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
            return None
        return CachedEvaluation(
            result=result,
            elapsed_s=float(payload.get("elapsed_s", 0.0)),
            cache_hit=True,
            cache_path=path,
        )

    def store(
        self,
        checkpoint_sha256: str,
        request: EvalRequest,
        result: FastEvalResult,
        *,
        elapsed_s: float,
        checkpoint_meta: dict[str, Any],
        imported_from: str | None = None,
    ) -> CachedEvaluation:
        path = self.path_for(checkpoint_sha256, request)
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": request.cache_key(checkpoint_sha256),
            "checkpoint": {
                "sha256": checkpoint_sha256,
                **checkpoint_meta,
            },
            "request": request.payload(),
            "result": _result_payload(result),
            "elapsed_s": round(float(elapsed_s), 6),
        }
        if imported_from is not None:
            payload["imported_from"] = imported_from
        _atomic_write_json(path, payload)
        return CachedEvaluation(
            result=result,
            elapsed_s=float(elapsed_s),
            cache_hit=False,
            cache_path=path,
        )


def evaluate_with_cache(
    model: BalatroEntityNet,
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    checkpoint_meta: dict[str, Any],
    request: EvalRequest,
    cache: EvalCache | None,
    device: torch.device,
    batch_envs: int,
    num_threads: int,
    refresh_cache: bool = False,
) -> CachedEvaluation:
    """Reuse a matching fixed-seed cell or evaluate and persist it."""
    if cache is not None and not refresh_cache:
        hit = cache.load(
            checkpoint_sha256,
            request,
            checkpoint_meta=checkpoint_meta,
        )
        if hit is not None:
            return hit

    started = time.perf_counter()
    result = evaluate_model(
        model,
        split=request.split,
        limit=request.limit,
        back=request.back,
        stake=request.stake,
        batch_envs=batch_envs,
        num_threads=num_threads,
        max_free_moves=request.max_free_moves,
        zero_previews=request.zero_previews,
        device=device,
    )
    elapsed_s = time.perf_counter() - started
    if cache is None:
        return CachedEvaluation(
            result=result,
            elapsed_s=elapsed_s,
            cache_hit=False,
            cache_path=Path(""),
        )
    return cache.store(
        checkpoint_sha256,
        request,
        result,
        elapsed_s=elapsed_s,
        checkpoint_meta={
            **(checkpoint_meta or {}),
            "path": str(checkpoint_path),
        },
    )


def import_matrix_report(
    cache: EvalCache,
    report_path: Path,
    *,
    base_dir: Path | None = None,
) -> tuple[int, int]:
    """Seed the cache from an existing eval_model_matrix JSON report.

    Returns ``(imported_cells, skipped_missing_checkpoints)``.
    """
    report = json.loads(report_path.read_text(encoding="utf-8"))
    split = report["split"]
    seed_count = int(report["seed_count"])
    full_seeds = SPLIT_MAP[split]
    expected_seed_sha = split_sha256(full_seeds[:seed_count])
    if report.get("seed_sha256") != expected_seed_sha:
        raise ValueError(f"{report_path}: seed metadata does not match {split}")

    limit = None if seed_count == len(full_seeds) else seed_count
    resolution_root = base_dir or Path.cwd()
    imported = 0
    skipped = 0
    for label in report["model_order"]:
        checkpoint_info = report["checkpoints"][label]
        raw_checkpoint_path = Path(checkpoint_info["checkpoint"])
        checkpoint_path = raw_checkpoint_path
        if not checkpoint_path.is_absolute() and not checkpoint_path.is_file():
            checkpoint_path = resolution_root / raw_checkpoint_path
        if not checkpoint_path.is_file():
            skipped += 1
            continue

        checkpoint_sha256 = file_sha256(checkpoint_path)
        checkpoint_meta = {
            "path": str(checkpoint_info["checkpoint"]),
            "global_step": int(checkpoint_info.get("global_step", 0)),
            "model_config": checkpoint_info.get("model_config", {}),
        }
        weight_source = str(checkpoint_info.get("weight_source", "ema"))
        for raw_stake, result_payload in checkpoint_info["stakes"].items():
            stake = int(raw_stake)
            request = EvalRequest(
                back=report["back"],
                stake=stake,
                split=split,
                limit=limit,
                weight_source=weight_source,
            )
            result = _result_from_payload(split, result_payload)
            cache.store(
                checkpoint_sha256,
                request,
                result,
                elapsed_s=float(result_payload.get("elapsed_s", 0.0)),
                checkpoint_meta=checkpoint_meta,
                imported_from=str(report_path),
            )
            imported += 1
    return imported, skipped
