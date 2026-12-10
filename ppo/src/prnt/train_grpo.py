"""Command-line entry point for all-deck White Stake GRPO training."""

from __future__ import annotations

import argparse

from prnt.grpo import ALL_BACK_KEYS, GRPOConfig, train


def _parse_decks(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_BACK_KEYS
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train PRNT's Entity Transformer with Group Relative Policy Optimization."
    )
    parser.add_argument("--run-dir", default="runs/grpo-white-all")
    parser.add_argument("--decks", default="all", help="Comma-separated b_* keys or 'all'")
    parser.add_argument("--stake", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-steps-per-ep", type=int, default=2500)
    parser.add_argument("--max-free-moves", type=int, default=6)
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--total-decisions", type=int, default=20_000_000)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--microbatch-size", type=int, default=512)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--target-kl", type=float, default=0.04)
    parser.add_argument("--lr-muon", type=float, default=5.0e-4)
    parser.add_argument("--lr-adam", type=float, default=2.5e-4)
    parser.add_argument("--win-weight", type=float, default=32.0)
    parser.add_argument("--rounds-weight", type=float, default=1.0)
    parser.add_argument("--ante-weight", type=float, default=0.25)
    parser.add_argument("--advantage-clip", type=float, default=5.0)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-seeds", type=int, default=8)
    parser.add_argument("--eval-batch-envs", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--stop-file")
    parser.add_argument("--zero-previews", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    cfg = GRPOConfig(
        decks=_parse_decks(args.decks),
        group_size=args.group_size,
        stake=args.stake,
        max_steps_per_ep=args.max_steps_per_ep,
        max_free_moves=args.max_free_moves,
        num_threads=args.num_threads,
        zero_previews=args.zero_previews,
        seed=args.seed,
        win_weight=args.win_weight,
        rounds_weight=args.rounds_weight,
        ante_weight=args.ante_weight,
        advantage_clip=args.advantage_clip,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=8,
        d_ff=args.d_ff,
        d_subset=64,
        total_decisions=args.total_decisions,
        grpo_epochs=args.grpo_epochs,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
        target_kl=args.target_kl,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        run_dir=args.run_dir,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        eval_batch_envs=args.eval_batch_envs,
        save_every=args.save_every,
        resume=args.resume,
        stop_file=args.stop_file,
        compile=args.compile,
    )
    train(cfg)


if __name__ == "__main__":
    main()
