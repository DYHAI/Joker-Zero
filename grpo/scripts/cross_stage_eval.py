"""Paired cross-stake evaluation for tracking forgetting across training stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from eval_matrix import STAKE_NAMES, load_model

from prnt.eval_cache import EvalCache, EvalRequest, evaluate_with_cache, file_sha256
from prnt.seeds import SPLIT_ALIASES, SPLIT_MAP, mcnemar_exact, split_sha256


def _parse_stakes(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() == "all":
        return tuple(range(1, 9))
    stakes = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    if not stakes or any(stake not in STAKE_NAMES for stake in stakes):
        raise argparse.ArgumentTypeError("stakes must be comma-separated values in 1..8")
    return stakes


def _result_payload(result: Any) -> dict[str, Any]:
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


def _print_result(label: str, result: Any, elapsed_s: float) -> None:
    print(
        f"  {label:8s}: {result.win_ci.rate * 100:5.2f}% "
        f"({result.win_ci.wins:3d}/{result.n_seeds}) "
        f"CI [{result.win_ci.low * 100:5.2f}%, {result.win_ci.high * 100:5.2f}%] | "
        f"ante={result.mean_ante:.2f} max={result.max_ante} "
        f"rounds={result.mean_rounds:.2f} ({elapsed_s:.1f}s)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate two checkpoints on identical seeds and report paired McNemar tests."
    )
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--baseline-label", default="baseline")
    p.add_argument("--candidate-label", default="candidate")
    p.add_argument("--back", default="b_blue")
    p.add_argument("--stakes", type=_parse_stakes, default=(1, 2))
    p.add_argument("--split", default="DEV-500")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=Path("eval-cache"))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    split = SPLIT_ALIASES.get(args.split, args.split)
    if split not in SPLIT_MAP:
        p.error(f"unknown split {args.split!r}; choose dev, test, final, or a canonical split name")
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = None if args.no_cache else EvalCache(args.cache_dir)
    if cache is not None:
        print(f"Evaluation cache: {cache.root}", flush=True)
    checkpoints = (
        (args.baseline_label, args.baseline),
        (args.candidate_label, args.candidate),
    )
    reports: dict[str, dict[str, Any]] = {}
    raw_results: dict[str, dict[int, Any]] = {}
    cache_hits = 0
    evaluated_cells = 0

    for label, checkpoint in checkpoints:
        checkpoint_sha256 = file_sha256(checkpoint)
        model, ckpt = load_model(checkpoint, device, use_ema=not args.no_ema)
        global_step = int(ckpt.get("global_step", 0))
        model_config = ckpt.get("model_config", {})
        weight_source = "ema" if not args.no_ema and "ema" in ckpt else "model"
        checkpoint_meta = {
            "path": str(checkpoint),
            "global_step": global_step,
            "model_config": model_config,
        }
        reports[label] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "global_step": global_step,
            "model_config": model_config,
            "weight_source": weight_source,
            "stakes": {},
        }
        raw_results[label] = {}
        print(
            f"\nLoaded {label}: {checkpoint} "
            f"(step={reports[label]['global_step']:,}, "
            f"weights={reports[label]['weight_source']})",
            flush=True,
        )

        for stake in args.stakes:
            print(
                f"=== {label} | {args.back} | Stake {stake} ({STAKE_NAMES[stake]}) | {split} ===",
                flush=True,
            )
            request = EvalRequest(
                back=args.back,
                stake=stake,
                split=split,
                limit=args.limit,
                weight_source=weight_source,
            )
            evaluation = evaluate_with_cache(
                model,
                checkpoint_path=checkpoint,
                checkpoint_sha256=checkpoint_sha256,
                checkpoint_meta=checkpoint_meta,
                request=request,
                cache=cache,
                device=device,
                batch_envs=args.batch_envs,
                num_threads=args.num_threads,
                refresh_cache=args.refresh_cache,
            )
            result = evaluation.result
            elapsed_s = evaluation.elapsed_s
            cache_hits += int(evaluation.cache_hit)
            evaluated_cells += int(not evaluation.cache_hit)
            reports[label]["stakes"][stake] = {
                **_result_payload(result),
                "elapsed_s": round(elapsed_s, 2),
                "cache_hit": evaluation.cache_hit,
            }
            raw_results[label][stake] = result
            print(f"  cache={'hit' if evaluation.cache_hit else 'miss'}", flush=True)
            _print_result(label, result, elapsed_s)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    paired_rows: list[dict[str, Any]] = []
    print("\n=== Paired changes (candidate - baseline) ===", flush=True)
    for stake in args.stakes:
        baseline_result = raw_results[args.baseline_label][stake]
        candidate_result = raw_results[args.candidate_label][stake]
        test = mcnemar_exact(
            list(baseline_result.outcomes),
            list(candidate_result.outcomes),
        )
        row = {
            "stake": stake,
            "name": STAKE_NAMES[stake],
            "baseline_wins": baseline_result.win_ci.wins,
            "candidate_wins": candidate_result.win_ci.wins,
            "delta_pp": test.delta_pp,
            "candidate_only_wins": test.b_only_wins,
            "baseline_only_wins": test.a_only_wins,
            "p_value": test.p_value,
        }
        paired_rows.append(row)
        print(
            f"  Stake {stake} ({STAKE_NAMES[stake]:6s}): "
            f"{test.delta_pp:+.2f} pp | "
            f"candidate-only={test.b_only_wins}, baseline-only={test.a_only_wins}, "
            f"exact McNemar p={test.p_value:.4g}",
            flush=True,
        )

    seeds = SPLIT_MAP[split][: args.limit]
    payload = {
        "back": args.back,
        "split": split,
        "seed_count": len(seeds),
        "seed_sha256": split_sha256(seeds),
        "seeds": list(seeds),
        "baseline_label": args.baseline_label,
        "candidate_label": args.candidate_label,
        "checkpoints": reports,
        "paired_changes": paired_rows,
        "cache": {
            "enabled": cache is not None,
            "root": str(cache.root) if cache is not None else None,
            "hits": cache_hits,
            "evaluated": evaluated_cells,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved paired report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
