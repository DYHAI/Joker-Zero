"""PPO trainer for the parameter-identical fixed or adaptive latent-recurrence model."""

from __future__ import annotations

import argparse

from prnt.loop_model import LoopBalatroEntityNet, LoopConfig
from prnt.train import TrainConfig, train, train_config_from_args


def build_train_loop_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train the parameter-identical latent-recurrence Balatro model with PPO."
    )
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument(
        "--backs",
        default="b_blue",
        help="Comma-separated back keys or 'all'; each episode samples one randomly when multiple",
    )
    p.add_argument("--stakes", default="1", help="Comma-separated stakes 1..8 or 'all'")
    p.add_argument("--max-steps-per-ep", type=int, default=2500)
    p.add_argument("--max-free-moves", type=int, default=6)
    p.add_argument("--total-steps", type=int, required=True)
    p.add_argument("--minibatch-size", type=int, default=8192)
    p.add_argument("--microbatch-size", type=int, default=1024)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam-tac", type=float, default=0.95)
    p.add_argument("--lam-mac", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--d-subset", type=int, default=64)
    p.add_argument("--lr-muon", type=float, default=2.5e-4)
    p.add_argument("--lr-adam", type=float, default=1.25e-4)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--ent-tac", type=float, default=0.002)
    p.add_argument("--ent-mac", type=float, default=0.002)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--reward-mode", choices=("milestone", "win_only"), default="milestone")
    p.add_argument("--zero-previews", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--eval-seeds", type=int, default=256)
    p.add_argument("--eval-batch-envs", type=int, default=128)
    p.add_argument("--eval-stake", type=int, default=None)
    p.add_argument("--eval-all-decks", action="store_true")
    p.add_argument("--save-every", type=int, default=16)
    p.add_argument("--save-eval-checkpoints", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", required=True)
    p.add_argument("--boss-practice-prob", type=float, default=0.1)
    p.add_argument("--boss-practice-min-ante", type=int, default=5)
    p.add_argument("--boss-practice-capacity", type=int, default=4096)
    p.add_argument("--boss-practice-warmup", type=int, default=256)
    p.add_argument("--boss-practice-max-replays", type=int, default=12)
    p.add_argument("--boss-practice-capture-prob", type=float, default=0.35)
    p.add_argument("--lr-plateau-patience", type=int, default=4)
    p.add_argument("--lr-min-scale", type=float, default=0.125)

    p.add_argument("--min-loops", type=int, default=2)
    p.add_argument("--max-loops", type=int, default=2)
    p.add_argument("--injection-scale", type=float, default=0.5)
    p.add_argument("--loop-kl-threshold", type=float, default=1.0e-3)
    p.add_argument("--loop-entropy-threshold", type=float, default=0.10)
    return p


def loop_config_from_args(args: argparse.Namespace) -> LoopConfig:
    return LoopConfig(
        min_loops=args.min_loops,
        max_loops=args.max_loops,
        injection_scale=args.injection_scale,
        kl_threshold=args.loop_kl_threshold,
        entropy_threshold=args.loop_entropy_threshold,
    )


def main() -> None:
    args = build_train_loop_parser().parse_args()
    cfg: TrainConfig = train_config_from_args(args)
    loop_cfg = loop_config_from_args(args)
    train(cfg, lambda mcfg: LoopBalatroEntityNet(mcfg, loop_cfg))


if __name__ == "__main__":
    main()
