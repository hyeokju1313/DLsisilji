"""산식 제어기의 측정 방식(spill_mode)과 계수(alpha, beta)를 개발 시드로 비교한다.

강화학습 설정을 개발 시드로 골랐으므로 기준선인 산식도 같은 시드로 맞춘다(같은 조건 비교).
시험 시드는 쓰지 않는다. 여기서 고른 설정만 compare.py로 시험 시드에서 한 번 잰다.

사용: python scripts/formula_grid.py --left-bay 12 --modes lane,move,est --out results/dev_formula/spill12
"""
import argparse
import csv
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sigrl.config import EnvConfig  # noqa: E402
from sigrl.controllers import FormulaController  # noqa: E402
from sigrl.demand import SCENARIOS  # noqa: E402
from sigrl.evaluate import mean_ci, run_episode  # noqa: E402
from sigrl.train import DEV_SEED_BASE  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--left-bay", type=int, default=0)
    ap.add_argument("--modes", default="lane")
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--betas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = EnvConfig()
    if a.left_bay:
        cfg = replace(cfg, flow=replace(cfg.flow, left_bay=a.left_bay))
    seeds = [DEV_SEED_BASE + i for i in range(a.seeds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = list(itertools.product(a.modes.split(","), map(float, a.alphas.split(",")), map(float, a.betas.split(","))))
    for mode, al, be in grid:
        name = f"{mode}_a{al:g}_b{be:g}"
        for sc in SCENARIOS:
            for s in seeds:
                m = run_episode(FormulaController(alpha=al, beta=be, spill_mode=mode), s, sc, cfg)
                rows.append({"config": name, "mode": mode, "alpha": al, "beta": be, "scenario": sc, "seed": s,
                             "avg_delay": m["avg_delay"], "worst_approach_delay": m["worst_approach_delay"],
                             "blocked_sec": m["blocked_sec"]})
    with open(out / "grid_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 요약: 설정마다 평균(시나리오 8개 x 시드), 설계서 기본값(lane, 0.5, 0.5) 대비 짝지은 차이
    ref = {(r["scenario"], r["seed"]): r["avg_delay"] for r in rows if r["config"] == "lane_a0.5_b0.5"}
    lines = [f"# 산식 측정 방식·계수 비교(개발 시드 {a.seeds}개 x 시나리오 {len(SCENARIOS)}개, 좌회전 차로 "
             f"{a.left_bay or '무한'})", "",
             "| 설정 | 평균 대기 | 기본 산식 대비(95% CI) | " + " | ".join(SCENARIOS) + " |",
             "|---|---|---|" + "---|" * len(SCENARIOS)]
    summ = []
    for name in dict.fromkeys(r["config"] for r in rows):
        sel = [r for r in rows if r["config"] == name]
        mean = float(np.mean([r["avg_delay"] for r in sel]))
        cells = [f"{np.mean([r['avg_delay'] for r in sel if r['scenario'] == sc]):.1f}" for sc in SCENARIOS]
        if ref:
            dm, dci = mean_ci([r["avg_delay"] - ref[(r["scenario"], r["seed"])] for r in sel])
            diff = f"{dm:+.1f} ({dci:.1f})" if name != "lane_a0.5_b0.5" else "기준"
        else:
            diff = "-"  # 이 격자에 설계서 기본값(lane, 0.5, 0.5)이 없다
        summ.append((mean, name, diff, cells))
    for mean, name, diff, cells in sorted(summ):
        lines.append(f"| {name} | {mean:.1f} | {diff} | " + " | ".join(cells) + " |")
    (out / "grid_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3] + lines[3:4] + lines[4:16]))


if __name__ == "__main__":
    main()
