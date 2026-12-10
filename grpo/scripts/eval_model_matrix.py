"""Evaluate multiple training stages on identical seeds and report a cross-stage matrix."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import torch
from eval_matrix import STAKE_NAMES, load_model

from prnt.eval_cache import (
    EvalCache,
    EvalRequest,
    evaluate_with_cache,
    file_sha256,
    import_matrix_report,
)
from prnt.evaluate import FastEvalResult
from prnt.seeds import SPLIT_ALIASES, SPLIT_MAP, mcnemar_exact, split_sha256


def _parse_model(raw: str) -> tuple[str, Path]:
    label, separator, raw_path = raw.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("models must use LABEL=CHECKPOINT")
    return label.strip(), Path(raw_path.strip())


def _parse_stakes(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() == "all":
        return tuple(range(1, 9))
    stakes = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    if not stakes or any(stake not in STAKE_NAMES for stake in stakes):
        raise argparse.ArgumentTypeError("stakes must be comma-separated values in 1..8")
    return stakes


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


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build a paired checkpoint × stake evaluation matrix using identical seeds."
    )
    p.add_argument("--model", type=_parse_model, action="append", required=True)
    p.add_argument("--back", default="b_blue")
    p.add_argument("--stakes", type=_parse_stakes, default=(1, 2, 3))
    p.add_argument("--split", default="DEV-500")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=Path("eval-cache"))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--import-report", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    labels = [label for label, _ in args.model]
    if len(labels) < 2:
        p.error("provide at least two --model LABEL=CHECKPOINT entries")
    if len(labels) != len(set(labels)):
        p.error("model labels must be unique")

    split = SPLIT_ALIASES.get(args.split, args.split)
    if split not in SPLIT_MAP:
        p.error(f"unknown split {args.split!r}; choose dev, test, final, or a canonical split name")
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")

    cache = None if args.no_cache else EvalCache(args.cache_dir)
    if cache is not None:
        for report_path in args.import_report:
            imported, skipped = import_matrix_report(cache, report_path)
            print(
                f"Imported {imported} cached cells from {report_path}"
                f" (missing checkpoints: {skipped})",
                flush=True,
            )
        print(f"Evaluation cache: {cache.root}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[int, FastEvalResult]] = {}
    cache_hits = 0
    evaluated_cells = 0

    for label, checkpoint in args.model:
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
        results[label] = {}
        print(
            f"\nLoaded {label}: {checkpoint} "
            f"(step={reports[label]['global_step']:,}, "
            f"weights={reports[label]['weight_source']})",
            flush=True,
        )

        for stake in args.stakes:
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
            results[label][stake] = result
            reports[label]["stakes"][stake] = {
                **_result_payload(result),
                "elapsed_s": round(elapsed_s, 2),
                "cache_hit": evaluation.cache_hit,
            }
            source = "cache" if evaluation.cache_hit else f"{elapsed_s:.1f}s"
            print(
                f"  {label:10s} S{stake} {STAKE_NAMES[stake]:6s}: "
                f"{result.win_ci.rate * 100:5.2f}% "
                f"({result.win_ci.wins:3d}/{result.n_seeds}) "
                f"ante={result.mean_ante:.2f} ({source})",
                flush=True,
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n=== Win-rate matrix ===", flush=True)
    header = f"{'Stake':16s}" + "".join(f"{label:>18s}" for label in labels)
    print(header, flush=True)
    matrix_rows: list[dict[str, Any]] = []
    for stake in args.stakes:
        cells = {
            label: {
                "wins": results[label][stake].win_ci.wins,
                "n": results[label][stake].n_seeds,
                "win_rate": results[label][stake].win_ci.rate,
                "mean_ante": results[label][stake].mean_ante,
            }
            for label in labels
        }
        matrix_rows.append(
            {
                "stake": stake,
                "name": STAKE_NAMES[stake],
                "models": cells,
            }
        )
        cell_text = "".join(
            f"{cells[label]['win_rate'] * 100:10.2f}% / {cells[label]['mean_ante']:.2f}"
            for label in labels
        )
        print(f"S{stake} {STAKE_NAMES[stake]:12s}{cell_text}", flush=True)

    print("\n=== Paired comparisons (later model - earlier model) ===", flush=True)
    pair_rows: list[dict[str, Any]] = []
    for (earlier_label, _), (later_label, _) in itertools.combinations(args.model, 2):
        for stake in args.stakes:
            test = mcnemar_exact(
                list(results[earlier_label][stake].outcomes),
                list(results[later_label][stake].outcomes),
            )
            row = {
                "earlier": earlier_label,
                "later": later_label,
                "stake": stake,
                "name": STAKE_NAMES[stake],
                "delta_pp": test.delta_pp,
                "later_only_wins": test.b_only_wins,
                "earlier_only_wins": test.a_only_wins,
                "p_value": test.p_value,
            }
            pair_rows.append(row)
            print(
                f"  {later_label:10s} vs {earlier_label:10s} S{stake}: "
                f"{test.delta_pp:+.2f} pp | "
                f"later-only={test.b_only_wins}, earlier-only={test.a_only_wins}, "
                f"p={test.p_value:.4g}",
                flush=True,
            )

    seeds = SPLIT_MAP[split][: args.limit]
    payload = {
        "back": args.back,
        "split": split,
        "seed_count": len(seeds),
        "seed_sha256": split_sha256(seeds),
        "seeds": list(seeds),
        "model_order": labels,
        "checkpoints": reports,
        "matrix": matrix_rows,
        "paired_comparisons": pair_rows,
        "cache": {
            "enabled": cache is not None,
            "root": str(cache.root) if cache is not None else None,
            "hits": cache_hits,
            "evaluated": evaluated_cells,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved cross-stage matrix to {args.out}", flush=True)


if __name__ == "__main__":
    main()
