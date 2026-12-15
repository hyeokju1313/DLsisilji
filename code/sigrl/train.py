"""학습 실행(한 실행 = 알고리즘 하나 x 학습 시드 하나). 최종 실험의 인자는 jobs/final.txt에 있다.

예: python -m sigrl.train --algo ppo --seed 0 --updates 2000 --out runs/ppo_s0

시드 범위(서로 겹치지 않는다, 보고서 표 2-2)
- 학습 에피소드: 0 ~ 399,999 (실행 시드에서 뽑음, 수요는 무작위 시나리오)
- 검증: 500,000 + i (이름 붙은 시나리오 8개, 가장 좋은 모델 고르기에만 사용)
- 개발: 700,000 + i (개선안끼리 비교에만 사용, compare.py --split dev)
- 시험: 900,000 + i (최종 비교에만 사용, compare.py). 학습과 모델 고르기에는 쓰지 않는다.

재현성: 실행 시드로 torch와 학습 에피소드 시드를 고정하고 CPU 스레드 1개로 돈다. 설정과 버전은
config.json, 업데이트마다의 학습 기록은 train_log.csv, 검증 기록은 val_log.csv에 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .agents import AlgoConfig, Trainer
from .config import EnvConfig
from .controllers import PolicyController
from .demand import SCENARIOS
from .env import SignalEnv
from .evaluate import run_episode

VAL_SEED_BASE = 500_000
DEV_SEED_BASE = 700_000  # 개선안끼리 비교할 때 쓰는 개발 시드(모델 고르기에도, 최종 시험에도 쓰지 않는다)
TEST_SEED_BASE = 900_000


def validate(model, n_seeds: int, cfg: EnvConfig) -> dict:
    """검증 시드로 시나리오 8개의 평균 대기를 잰다. 재는 동안 eval() 모드로 두고(행동 선택은 no_grad), 끝나면 train()으로 되돌린다."""
    model.eval()
    res = {}
    for sc in SCENARIOS:
        ds = []
        for i in range(n_seeds):
            m = run_episode(PolicyController(model), VAL_SEED_BASE + i, sc, cfg)
            ds.append(m["avg_delay"])
        res[sc] = float(np.mean(ds))
    model.train()
    res["mean"] = float(np.mean([res[s] for s in SCENARIOS]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="ppo", choices=["ppo", "a2c", "reinforce"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--episodes-per-update", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--val-seeds", type=int, default=3)
    # 아래 선택지 가운데 obs-noise, change-penalty, obs-norm, lr-anneal, action-mode target은 실패한 시도(보고서 6장)다
    ap.add_argument("--obs-noise", type=float, default=0.0)
    ap.add_argument("--obs-ema", action="store_true", help="관측에 도착 대수 지수평균을 더한다")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--action-mode", default="move", choices=["move", "target", "residual"])
    ap.add_argument("--obs-hint", action="store_true", help="관측에 산식 엔진의 제안값을 더한다")
    ap.add_argument("--hint-alpha", type=float, default=0.5, help="산식 제안의 점진 계수(기술설계서 기본 0.5)")
    ap.add_argument("--hint-beta", type=float, default=None, help="산식 제안의 도착 지수평균 beta(없으면 0.5)")
    ap.add_argument("--hint-spill", default="lane", choices=["lane", "move", "est"], help="산식 제안의 넘침 측정 방식")
    ap.add_argument("--obs-norm", action="store_true", help="관측 누적 표준화")
    ap.add_argument("--lr-anneal", action="store_true", help="학습률 선형 감소")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--left-bay", type=int, default=0, help="좌회전 차로 길이(대). 0이면 넘침 없음")
    ap.add_argument("--clip", type=float, default=0.2, help="PPO 확률 비 자르기(0이면 자르지 않음, ablation용)")
    ap.add_argument("--epochs", type=int, default=8, help="PPO가 같은 자료로 학습하는 횟수(ablation용)")
    ap.add_argument("--change-penalty", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(1)  # 재현성: 스레드 1개(같은 시드 -> 같은 가중치)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(obs_noise=args.obs_noise, obs_ema=args.obs_ema, action_mode=args.action_mode,
                    change_penalty=args.change_penalty, obs_hint=args.obs_hint, hint_alpha=args.hint_alpha,
                    hint_beta=args.hint_beta, hint_spill_mode=args.hint_spill)
    if args.left_bay:
        from dataclasses import replace as _r
        cfg = _r(cfg, flow=_r(cfg.flow, left_bay=args.left_bay))
    algo = AlgoConfig(algo=args.algo, updates=args.updates, episodes_per_update=args.episodes_per_update, lr=args.lr,
                      ent_coef=args.ent_coef, gamma=args.gamma, hidden=args.hidden, lr_anneal=args.lr_anneal,
                      obs_norm=args.obs_norm, clip=args.clip, epochs=args.epochs)
    env = SignalEnv(cfg)
    tr = Trainer(env, algo, seed=args.seed)
    meta = {
        "algo": asdict(tr.cfg), "env": asdict(cfg), "seed": args.seed, "args": vars(args),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    tf = open(out / "train_log.csv", "w", newline="")
    vf = open(out / "val_log.csv", "w", newline="")
    tw = csv.writer(tf)
    vw = csv.writer(vf)
    tw.writerow(["update", "episodes", "ep_return", "ep_delay", "pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac", "sec"])
    vw.writerow(["update", "mean", *SCENARIOS])
    best = float("inf")
    t_start = time.time()
    # 학습 루프: 에피소드 모으기 -> 신경망 갱신. eval_every마다 검증해 가장 좋은 모델을 model_best.pt로 저장한다
    for u in range(1, args.updates + 1):
        t0 = time.time()
        tr.set_progress((u - 1) / args.updates)
        batch = tr.collect(tr.cfg.episodes_per_update)
        st = tr.update(batch)
        tw.writerow([u, u * tr.cfg.episodes_per_update, round(batch["ep_return"], 5), round(batch["ep_delay"], 3),
                     round(st["pg_loss"], 6), round(st["v_loss"], 6), round(st["entropy"], 5),
                     round(st["approx_kl"], 6), round(st["clipfrac"], 4), round(time.time() - t0, 3)])
        tf.flush()
        if u % args.eval_every == 0 or u == args.updates:
            v = validate(tr.model, args.val_seeds, cfg)
            vw.writerow([u, round(v["mean"], 3), *[round(v[s], 3) for s in SCENARIOS]])
            vf.flush()
            if v["mean"] < best:
                best = v["mean"]
                tr.save(out / "model_best.pt")
            el = time.time() - t_start
            eta = el / u * (args.updates - u)
            (out / "progress.txt").write_text(
                f"update {u}/{args.updates}  train_delay {batch['ep_delay']:.1f}  val {v['mean']:.1f}  best {best:.1f}  "
                f"elapsed {el/60:.1f}m  eta {eta/60:.1f}m\n")
    tr.save(out / "model_last.pt")
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["best_val"] = best
    meta["train_minutes"] = round((time.time() - t_start) / 60, 2)
    (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    tf.close()
    vf.close()
    print(f"done {out} best_val {best:.2f} ({meta['train_minutes']} min)")


if __name__ == "__main__":
    main()
