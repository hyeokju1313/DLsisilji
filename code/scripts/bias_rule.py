"""PPO의 보정이 고정된 치우침인지 확인한다(보고서 6.1절).

산식이 낸 녹색에서 매 주기 "주는 현시 -> 받는 현시"로 n초씩만 옮기는 규칙을 개발 시드로 잰다.
사용: python scripts/bias_rule.py --formula formula_a1_b0.25 --moves 2:3,4:1 --n 1,2,3 --md results/final8_base/bias_rule_dev.md
(현시 번호는 1부터. 2:3은 P2 -> P3)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sigrl.compare import baseline  # noqa: E402
from sigrl.config import EnvConfig  # noqa: E402
from sigrl.controllers import Controller  # noqa: E402
from sigrl.demand import SCENARIOS  # noqa: E402
from sigrl.evaluate import run_episode  # noqa: E402
from sigrl.train import DEV_SEED_BASE, TEST_SEED_BASE  # noqa: E402


class BiasRule(Controller):
    def __init__(self, base, moves, n):
        self.base, self.moves, self.n = base, moves, n
        self.name = f"bias{n}"

    def reset(self, env):
        self.base.reset(env)

    def greens(self, env):
        g = list(self.base.greens(env))
        for i, j in self.moves:
            lo_i, _ = env.bounds[i]
            _, hi_j = env.bounds[j]
            s = max(0, min(self.n, g[i] - lo_i, hi_j - g[j]))
            g[i] -= s
            g[j] += s
        # 실제로 켠 녹색을 산식 엔진의 "현재 녹색"으로 맞춘다(강화학습 환경의 산식 제안과 같은 방식)
        self.base.engine.current = {f"P{p + 1}": int(v) for p, v in enumerate(g)}
        return tuple(g)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--formula", default="formula")
    ap.add_argument("--moves", default="2:3,4:1")
    ap.add_argument("--n", default="1,2,3")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--left-bay", type=int, default=0)
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="test는 개발 시드로 n을 고른 뒤 한 번만")
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    moves = [tuple(int(x) - 1 for x in m.split(":")) for m in a.moves.split(",")]
    cfg = EnvConfig()
    if a.left_bay:
        from dataclasses import replace
        cfg = replace(cfg, flow=replace(cfg.flow, left_bay=a.left_bay))
    base_seed = DEV_SEED_BASE if a.split == "dev" else TEST_SEED_BASE
    seeds = [base_seed + i for i in range(a.seeds)]
    make = baseline(a.formula)
    split = "개발" if a.split == "dev" else "시험"
    lines = [f"# 고정 치우침 규칙({a.formula}에서 매 주기 {a.moves}로 n초, {split} 시드 {a.seeds}개 x 8, 좌회전 차로 "
             f"{a.left_bay or '무한'})", "",
             "| 규칙 | 평균 대기 | " + " | ".join(SCENARIOS) + " |", "|---|---|" + "---|" * len(SCENARIOS)]
    rows = []
    for n in [0] + [int(x) for x in a.n.split(",")]:
        per = {}
        for sc in SCENARIOS:
            ds = []
            for s in seeds:
                d = run_episode(BiasRule(make(), moves, n), s, sc, cfg)["avg_delay"]
                ds.append(d)
                rows.append({"rule": f"n{n}", "scenario": sc, "seed": s, "avg_delay": d})
            per[sc] = np.mean(ds)
        lines.append(f"| n = {n} | {np.mean(list(per.values())):.1f} | " + " | ".join(f"{per[sc]:.1f}" for sc in SCENARIOS) + " |")
    txt = "\n".join(lines) + "\n"
    if a.md:
        Path(a.md).write_text(txt)
        import csv
        with open(Path(a.md).with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(txt)


if __name__ == "__main__":
    main()
