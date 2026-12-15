"""보고서 3장용: 신경망의 레이어별 입출력 shape와 파라미터 수를 표로 낸다.

예: python -m sigrl.model_summary --run runs/final8_base/ppo_s0
    python -m sigrl.model_summary --obs-dim 68 --actions 25
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .nets import ActorCritic


def layer_table(model: ActorCritic) -> list[tuple[str, str, str, str, int]]:
    rows = []
    for head_name, head in (("액터", model.actor), ("크리틱", model.critic)):
        if head is None:
            continue
        x = torch.zeros(1, model.obs_dim)
        for i, layer in enumerate(head):
            y = layer(x)
            n = sum(p.numel() for p in layer.parameters())
            rows.append((head_name, f"{i}", layer.__class__.__name__, f"{tuple(x.shape)} -> {tuple(y.shape)}", n))
            x = y
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="학습 폴더(model_best.pt가 있는 곳)")
    ap.add_argument("--obs-dim", type=int)
    ap.add_argument("--actions", type=int, default=25)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--no-critic", action="store_true", help="REINFORCE(크리틱 없음)")
    args = ap.parse_args(argv)
    if args.run:
        from .agents import load_policy
        model = load_policy(Path(args.run) / "model_best.pt")
        title = args.run
    else:
        model = ActorCritic(args.obs_dim, args.actions, args.hidden, use_critic=not args.no_critic)
        title = f"obs {args.obs_dim}, actions {args.actions}, hidden {args.hidden}"
    rows = layer_table(model)
    print(f"# {title}\n")
    print("| 부분 | 순서 | 레이어 | 입력 -> 출력 shape | 파라미터 수 |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:,} |")
    total = sum(p.numel() for n, p in model.named_parameters())
    actor = sum(p.numel() for p in model.actor.parameters())
    print(f"\n액터 {actor:,}개, 크리틱 {total - actor:,}개, 합계 {total:,}개(학습하는 파라미터)")


if __name__ == "__main__":
    main()
