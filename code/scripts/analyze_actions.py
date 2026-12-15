"""최종 정책이 산식 제안을 어떻게 고치는지 집계한다(보고서 6장 오류 분석).

사용: python scripts/analyze_actions.py --runs runs/final8_base --family ppo --seeds 10 [--md 출력.md]
- 시험 시드 900,000 ~ 900,000 + seeds - 1에서 학습 시드마다 가장 확률 높은 행동을 고른다(평가와 같다).
- 보정 행동이면 행동 0 = 산식 그대로, 나머지 = (주는 현시 -> 받는 현시, 옮기는 초).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sigrl.agents import load_policy  # noqa: E402
from sigrl.compare import algo_of, find_runs, run_env_config  # noqa: E402
from sigrl.demand import SCENARIOS  # noqa: E402
from sigrl.env import SignalEnv  # noqa: E402
from sigrl.train import TEST_SEED_BASE  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--family", default="ppo")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    runs = {k: v for k, v in find_runs(Path(a.runs)).items() if algo_of(k) == a.family}
    rng = np.random.default_rng(0)
    per_sc = {sc: {"n": 0, "keep": 0, "sec": []} for sc in SCENARIOS}
    pairs = Counter()
    n_moves = 0
    for name, path in runs.items():
        cfg = run_env_config(path.parent)
        pol = load_policy(path)
        for sc in SCENARIOS:
            for i in range(a.seeds):
                env = SignalEnv(cfg)
                obs, _ = env.reset(seed=TEST_SEED_BASE + i, options={"scenario": sc})
                done = False
                while not done:
                    act = pol.act(obs, env.action_mask(), sample=False, rng=rng)
                    d = per_sc[sc]
                    d["n"] += 1
                    if act == 0:
                        d["keep"] += 1
                    else:
                        gi, gj, s = env.actions[act]
                        d["sec"].append(s)
                        pairs[(gi, gj)] += 1
                        n_moves += 1
                    obs, _, term, trunc, _ = env.step(act)
                    done = term or trunc
    mode = cfg.action_mode
    lines = [f"# {a.runs} {a.family}: 행동 분석(학습 시드 {len(runs)}개 x 시험 시드 {a.seeds}개, 행동 방식 {mode})", "",
             "| 시나리오 | 행동 0 비율 | 옮길 때 평균 초 |", "|---|---|---|"]
    for sc in SCENARIOS:
        d = per_sc[sc]
        sec = f"{np.mean(d['sec']):.1f}" if d["sec"] else "-"
        lines.append(f"| {sc} | {100 * d['keep'] / d['n']:.0f}% | {sec} |")
    lines += ["", "| 옮긴 방향(주는 현시 -> 받는 현시) | 옮긴 행동 중 비율 |", "|---|---|"]
    for (gi, gj), c in pairs.most_common(6):
        lines.append(f"| P{gi + 1} -> P{gj + 1} | {100 * c / max(n_moves, 1):.0f}% |")
    txt = "\n".join(lines) + "\n"
    if a.md:
        Path(a.md).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
