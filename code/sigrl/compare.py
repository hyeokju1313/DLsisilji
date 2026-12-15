"""시험 시드로 모든 제어기를 비교한다(최종 평가에만 사용).

예: python -m sigrl.compare --runs runs/final8_base --seeds 30 --out results/final8_base

- 기준 제어기(고정, 시간대별 고정, 산식, 무작위)와 학습한 정책(실행 폴더마다 model_best.pt)을
  같은 시험 시드(900,000 + i)로 돌린다. 같은 시드면 차량 도착이 같다(짝지은 비교).
- 강화학습은 학습 시드마다 시험 평균을 낸 뒤, 시드 사이 평균과 표준편차로 요약한다(과제 안내: 시드 3개 이상).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from .agents import load_policy
from .config import EnvConfig, env_config_from_dict
from .controllers import FixedPlan, FormulaController, PolicyController, RandomPolicy, WebsterTOD
from .demand import SCENARIOS
from .evaluate import METRICS, mean_ci, run_episode
from .train import DEV_SEED_BASE, TEST_SEED_BASE

BASELINES = {"fixed": FixedPlan, "tod": WebsterTOD, "formula": FormulaController, "random": lambda: RandomPolicy(0),
             "formula_ovf": lambda: FormulaController(use_overflow=True),
             "formula_mv": lambda: FormulaController(spill_mode="move"),
             "formula_est": lambda: FormulaController(spill_mode="est")}
_FORMULA_RE = re.compile(r"^formula(_mv|_est)?_a([0-9.]+)_b([0-9.]+)$")


def baseline(name: str):
    """기준 제어기를 만드는 함수. 계수를 바꾼 산식은 formula[_mv|_est]_a<alpha>_b<beta>로 쓴다(scripts/formula_grid.py)."""
    if name in BASELINES:
        return BASELINES[name]
    m = _FORMULA_RE.match(name)
    if not m:
        raise KeyError(f"모르는 기준 제어기: {name}")
    mode = {None: "lane", "_mv": "move", "_est": "est"}[m.group(1)]
    al, be = float(m.group(2)), float(m.group(3))
    return lambda: FormulaController(alpha=al, beta=be, spill_mode=mode, name=name)


def find_runs(root: Path) -> dict[str, Path]:
    out = {}
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "model_best.pt").exists():
            out[d.name] = d / "model_best.pt"
    return out


def run_env_config(run_dir: Path) -> EnvConfig:
    meta = json.loads((Path(run_dir) / "config.json").read_text())
    return env_config_from_dict(meta["env"])


def _controller(path: Path, name: str):
    return PolicyController(load_policy(path), name)


def algo_of(run_name: str) -> str:
    return re.sub(r"_s\d+$", "", run_name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="실행 폴더(여러 개면 이름 앞에 폴더 이름을 붙인다). 없으면 기준 제어기만")
    ap.add_argument("--split", default="test", choices=["test", "dev"], help="dev는 개선안 비교용 개발 시드")
    ap.add_argument("--baselines", default="fixed,tod,formula,random")
    ap.add_argument("--left-bay", type=int, default=0, help="좌회전 차로 길이(대). 0이면 넘침 없음")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="model_best.pt")
    ap.add_argument("--obs-noise", type=float, default=None, help="평가 때만 측정 오차를 넣는다(산식·정책 모두, 재학습 없음)")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig()
    if args.left_bay:
        from dataclasses import replace as _r
        cfg = _r(cfg, flow=_r(cfg.flow, left_bay=args.left_bay))
    if args.obs_noise is not None:
        from dataclasses import replace as _replace
        cfg = _replace(cfg, obs_noise=args.obs_noise)
    base = TEST_SEED_BASE if args.split == "test" else DEV_SEED_BASE
    seeds = [base + i for i in range(args.seeds)]
    runs = {}
    for root in args.runs:
        rp = Path(root)
        pre = f"{rp.name}/" if len(args.runs) > 1 else ""
        for k, v in find_runs(rp).items():
            runs[pre + k] = v.parent / args.model
    baselines = {k: baseline(k) for k in args.baselines.split(",") if k}
    run_cfg = {k: run_env_config(p.parent) for k, p in runs.items()}
    if args.obs_noise is not None:
        from dataclasses import replace as _replace
        run_cfg = {k: _replace(c, obs_noise=args.obs_noise) for k, c in run_cfg.items()}
    for k, c in run_cfg.items():
        if (c.signal, c.flow, c.demand, c.n_cycles) != (cfg.signal, cfg.flow, cfg.demand, cfg.n_cycles):
            raise ValueError(f"{k}의 교통 설정이 기본값과 다릅니다(같은 조건 비교가 아님)")
    rows = []
    for sc in SCENARIOS:
        for s in seeds:
            for name, make in baselines.items():
                m = run_episode(make(), s, sc, cfg)
                m.update(controller=name, family=name)
                rows.append(m)
            for rname, path in runs.items():
                m = run_episode(_controller(path, rname), s, sc, run_cfg[rname])
                m.update(controller=rname, family=algo_of(rname))
                rows.append(m)
    keys = ["scenario", "seed", "controller", "family", *METRICS, "arrived", "departed", "spilled", "blocked_sec"]
    with open(out / "test_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # 요약: 기준 제어기는 시드 평균과 95% 신뢰구간, 강화학습은 학습 시드별 평균의 평균과 표준편차
    summary: dict = {"scenarios": list(SCENARIOS), "split": args.split, "n_test_seeds": len(seeds), "metrics": {}}
    families = list(dict.fromkeys(r["family"] for r in rows))
    for metric in METRICS:
        table: dict = {}
        for fam in families:
            fam_rows = [r for r in rows if r["family"] == fam]
            ctrls = sorted(set(r["controller"] for r in fam_rows))
            per_sc = {}
            for sc in list(SCENARIOS) + ["mean"]:
                sel = fam_rows if sc == "mean" else [r for r in fam_rows if r["scenario"] == sc]
                per_ctrl = [float(np.mean([r[metric] for r in sel if r["controller"] == c])) for c in ctrls]
                if len(ctrls) > 1:
                    per_sc[sc] = {"mean": float(np.mean(per_ctrl)), "std_over_train_seeds": float(np.std(per_ctrl, ddof=1)),
                                  "per_train_seed": dict(zip(ctrls, per_ctrl))}
                else:
                    vals = [r[metric] for r in sel]
                    if sc == "mean":
                        by_seed = {}
                        for r in sel:
                            by_seed.setdefault(r["seed"], []).append(r[metric])
                        vals = [float(np.mean(v)) for v in by_seed.values()]
                    m, ci = mean_ci(vals)
                    per_sc[sc] = {"mean": m, "ci95": ci}
            table[fam] = per_sc
        summary["metrics"][metric] = table

    # 짝지은 차이: 각 강화학습 실행 - 산식, 시나리오별(같은 시험 시드끼리)
    paired = {}
    ref = {(r["scenario"], r["seed"]): r["avg_delay"] for r in rows if r["controller"] == "formula"}
    for c in sorted(set(r["controller"] for r in rows)) if ref else []:  # 산식(formula)을 같이 돌렸을 때만
        if c == "formula":
            continue
        d = {}
        for sc in SCENARIOS:
            diffs = [r["avg_delay"] - ref[(sc, r["seed"])] for r in rows if r["controller"] == c and r["scenario"] == sc]
            m, ci = mean_ci(diffs)
            d[sc] = {"diff": m, "ci95": ci}
        paired[c] = d
    summary["paired_vs_formula_avg_delay"] = paired
    (out / "test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # 사람이 읽는 표
    lines = [f"# {'시험' if args.split == 'test' else '개발 시드'} 결과(차량당 평균 대기, 초)", "",
             f"시험 시드 {len(seeds)}개, 시나리오 {len(SCENARIOS)}개. 기준 제어기는 평균 ± 95% 신뢰구간, "
             "강화학습은 학습 시드 3개의 평균 ± 표준편차.", "",
             "| 제어기 | " + " | ".join(SCENARIOS) + " | 평균 |", "|---|" + "---|" * (len(SCENARIOS) + 1)]
    t = summary["metrics"]["avg_delay"]
    for fam in families:
        cells = []
        for sc in list(SCENARIOS) + ["mean"]:
            e = t[fam][sc]
            spread = e.get("std_over_train_seeds", e.get("ci95", float("nan")))
            cells.append(f"{e['mean']:.1f} ± {spread:.1f}")
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    (out / "test_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
