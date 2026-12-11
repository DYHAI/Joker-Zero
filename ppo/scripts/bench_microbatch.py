#!/usr/bin/env python3
"""Benchmark one real PPO update at a requested microbatch size."""

from __future__ import annotations

import argparse
import json
import time

import torch

from prnt.env import ACTION_DIM, MAX_HAND_TOKENS, MAX_TOKENS
from prnt.model import ModelConfig
from prnt.ppo import ModelEMA, build_muon_adamw_optimizers
from prnt.Six_Tranformer_Rep.model import SixTransformerRepNet
from prnt.train import RolloutBuffer, TrainConfig, ppo_update


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--full-tokens", action="store_true")
    parser.add_argument("--fixed-tokens", action="store_true")
    parser.add_argument("--token-bucket", type=int)
    parser.add_argument(
        "--token-count",
        type=int,
        help="Number of active entity tokens; defaults to MAX_HAND_TOKENS or MAX_TOKENS",
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    if args.compile:
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit,
            32,
        )
    torch.manual_seed(20261210)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model_config = ModelConfig(
        d_model=256,
        n_layers=6,
        n_heads=4,
        d_ff=672,
        d_subset=64,
        value_min=-0.5,
        value_max=8.2,
    )
    raw_model = SixTransformerRepNet(
        model_config,
        dynamic_tokens=not args.fixed_tokens,
        token_bucket_override=args.token_bucket,
    ).to(device)
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model, lr_muon=2.0e-3, lr_adam=1.0e-3
    )
    ema = ModelEMA(raw_model, decay=0.995)
    model = torch.compile(raw_model) if args.compile else raw_model

    mb = args.microbatch
    buffer = RolloutBuffer(1, mb, pin_memory=True)
    buffer.global_feats[0, :, 0] = 1.0
    token_count = (
        args.token_count
        if args.token_count is not None
        else MAX_TOKENS
        if args.full_tokens
        else MAX_HAND_TOKENS
    )
    if not 1 <= token_count <= MAX_TOKENS:
        raise ValueError(f"token-count must be in 1..{MAX_TOKENS}")
    buffer.tok_valid[0, :, :token_count] = True
    buffer.tok_kind[0, :, :token_count] = 1
    buffer.tok_center[0, :, :token_count] = 1
    buffer.tok_slot[0, :, :token_count] = 0
    buffer.action_mask[0, :, :637] = True
    cfg = TrainConfig(
        minibatch_size=mb,
        microbatch_size=mb,
        ppo_epochs=1,
        target_kl=0.0,
        compile=args.compile,
    )
    advantages = torch.zeros((1, mb), dtype=torch.float32)
    returns = torch.zeros((1, mb), dtype=torch.float32)

    torch.cuda.synchronize()
    warmup_started = time.perf_counter()
    ppo_update(model, opt_muon, opt_adam, ema, buffer, advantages, returns, cfg, device)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_started

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    stats = ppo_update(model, opt_muon, opt_adam, ema, buffer, advantages, returns, cfg, device)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "microbatch": mb,
                "compile": args.compile,
                "warmup_seconds": warmup_seconds,
                "seconds": elapsed,
                "states_per_second": mb / elapsed,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                "params": sum(p.numel() for p in raw_model.parameters()),
                "max_tokens": MAX_TOKENS,
                "active_tokens": token_count + 1,
                "dynamic_tokens": not args.fixed_tokens,
                "token_bucket_override": args.token_bucket,
                "action_dim": ACTION_DIM,
                "stats": stats,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
