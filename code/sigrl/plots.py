"""보고서 그림(matplotlib): 학습 곡선, 시험 결과, ablation, 수요 분포.

예:
  python -m sigrl.plots curves --runs runs/final8_base --out figures/final8_base
  python -m sigrl.plots results --summary results/final8_base/test_summary.json --out figures/final8_base
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 제어기마다 고정한 범주 색(그림이 달라도 같은 제어기는 같은 색)
ORDER = ("ppo", "formula", "fixed", "tod", "reinforce", "a2c", "random")
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
COLOR = dict(zip(ORDER, COLORS))
LABEL = {"ppo": "PPO", "formula": "산식", "fixed": "현행 계획", "tod": "시간대별 고정", "reinforce": "REINFORCE",
         "a2c": "A2C", "random": "무작위"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _setup_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Pretendard", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    else:
        for p in Path.home().glob("Library/Fonts/Pretendard-Regular.otf"):
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = "Pretendard"
    plt.rcParams.update({
        "axes.unicode_minus": False, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titlecolor": TEXT,
        "legend.frameon": False, "legend.labelcolor": TEXT2, "savefig.dpi": 160, "figure.dpi": 100,
    })


def _algo(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def _read_csv(p: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(p)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _smooth(y: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return y
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def curves(runs: Path, out: Path, smooth: int = 25) -> list[Path]:
    """에피소드 보상(학습 중, 표본 행동)과 검증 대기(가장 확률 높은 행동)를 시드 평균 ± 표준편차로 그린다."""
    groups: dict[str, list[Path]] = {}
    for d in sorted(runs.iterdir()):
        if (d / "train_log.csv").exists():
            groups.setdefault(_algo(d.name), []).append(d)
    order = [a for a in ORDER if a in groups] + [a for a in groups if a not in ORDER]
    made = []
    for key, ylabel, fname, src in (
        ("ep_return", "에피소드 보상(합, 클수록 좋음)", "reward_curve.png", "train_log.csv"),
        ("mean", "검증 차량당 평균 대기(초, 작을수록 좋음)", "val_curve.png", "val_log.csv"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for a in order:
            logs = [_read_csv(d / src) for d in groups[a]]
            n = min(len(l[key]) for l in logs)
            x = logs[0]["episodes"][:n] if "episodes" in logs[0] else logs[0]["update"][:n] * 16
            ys = np.stack([_smooth(l[key][:n], smooth if src == "train_log.csv" else 5) for l in logs])
            m, s = ys.mean(0), ys.std(0, ddof=1) if len(ys) > 1 else np.zeros(n)
            col = COLOR.get(a, TEXT2)
            ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=col, linewidth=1.6, label=f"{LABEL.get(a, a)} (시드 {len(logs)}개)")
        ax.set_xlabel("학습 에피소드 수")
        ax.set_ylabel(ylabel)
        ax.legend(loc="lower right" if key == "ep_return" else "upper right")
        ax.set_title(f"{runs.name}: 시드 평균, 띠는 ±1 표준편차")
        fig.tight_layout()
        p = out / fname
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


def results(summary: Path, out: Path, formula: str = "formula", formula_label: str | None = None) -> Path:
    """왼쪽: 제어기별 8개 시나리오 평균 대기. 오른쪽: 시나리오별 산식 대비 차이(같은 시드끼리 뺀 값).

    기준 제어기의 막대는 시드 평균의 95% 신뢰구간, 강화학습은 학습 시드 3개의 표준편차다.
    formula: "산식" 자리(색 순서의 두 번째)에 놓을 산식 제어기 이름(예: formula_est_a0.75_b0.15).
    범주 색을 늘리지 않으려고 산식 변형은 한 번에 하나만 그린다.
    """
    S = json.loads(summary.read_text())
    t = dict(S["metrics"]["avg_delay"])
    if formula != "formula":
        t["formula"] = t[formula]
    if formula_label:
        LABEL["formula"] = formula_label
    fams = [f for f in ORDER if f in t]
    scs = S["scenarios"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    order = sorted(fams, key=lambda f: t[f]["mean"]["mean"])
    ys = np.arange(len(order))[::-1]
    for y, f in zip(ys, order):
        e = t[f]["mean"]
        m, err = e["mean"], e.get("std_over_train_seeds", e.get("ci95", 0.0))
        ax1.barh(y, m, height=0.6, color=COLOR[f], alpha=0.9)
        ax1.errorbar(m, y, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax1.text(m + err + 2, y, f"{m:.1f}", va="center", fontsize=9, color=TEXT)
    ax1.set_yticks(ys, [LABEL[f] for f in order])
    ax1.set_xlabel("차량당 평균 대기(초, 시나리오 8개 평균)")
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(0, max(t[f]["mean"]["mean"] for f in fams) * 1.18)
    # 산식 대비 차이: 강화학습은 학습 시드를 합친 짝지은 차이, 시간대별 고정은 시드 짝 차이
    rows = list(csv.DictReader(open(summary.parent / "test_rows.csv")))
    ref = {(r["scenario"], r["seed"]): float(r["avg_delay"]) for r in rows if r["controller"] == formula}
    show = [f for f in ("ppo", "a2c", "reinforce") if f in t]  # 시간대별 고정은 왼쪽 그림에만(오른쪽 축이 너무 넓어진다)
    step = 0.8 / len(show)
    for k, f in enumerate(show):
        xs = np.arange(len(scs)) - 0.4 + step * (k + 0.5)
        means, cis = [], []
        for sc in scs:
            d = [float(r["avg_delay"]) - ref[(sc, r["seed"])] for r in rows if r["family"] == f and r["scenario"] == sc]
            means.append(np.mean(d))
            cis.append(1.96 * np.std(d, ddof=1) / np.sqrt(len(d)))
        ax2.errorbar(xs, means, yerr=cis, fmt="o", ms=4.5, color=COLOR[f], ecolor=COLOR[f], elinewidth=1.2,
                     label=LABEL[f], markeredgecolor="white", markeredgewidth=0.8)
    ax2.axhline(0, color=TEXT2, linewidth=1)
    ax2.text(len(scs) - 0.5, 0, " 기준 산식", va="center", ha="left", fontsize=9, color=TEXT2)
    ax2.set_xticks(range(len(scs)), scs, rotation=20)
    ax2.set_ylabel("기준 산식 대비 평균 대기 차이(초, 음수면 더 나음)")
    ax2.legend(ncol=len(show), loc="upper left", fontsize=9)
    fig.suptitle(f"{summary.parent.name}: 시험 시드 {S['n_test_seeds']}개 x 시나리오 {len(scs)}개, 기준 산식 = {LABEL['formula']}", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    p = out / "test_delay.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def ablation(table_md: Path, out: Path, ref_label: str = "최종 PPO", formula: str = "formula",
             formula_label: str = "산식") -> Path:
    """ablation 표(scripts/dev_table.py --ref 결과)를 막대 그림으로. 막대 = 최종 대비 차이, 선 = 95% 신뢰구간."""
    names = {"ppo_noema": "도착 지수평균 관측 빼기", "ppo_noclip": "clip 빼기", "ppo_ep1": "반복 학습 1번",
             "a2c": "A2C(clip·반복 모두 빼기)", "reinforce": "REINFORCE(크리틱까지 빼기)", "ppo_g095": "할인율 0.95",
             "ppo_move": "산식 보정 행동 빼기", "ppo_hintdefault": "출발점 산식의 계수 맞춤 빼기",
             formula: formula_label, "tod": "시간대별 고정"}
    rows, ref_formula = [], None
    for line in table_md.read_text().splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        key = cells[0].split("/")[-1]
        if key not in names:
            continue
        m = re.match(r"([+-]?[\d.]+) \(([\d.]+)\)", cells[3])
        if key == formula:
            ref_formula = float(m.group(1))  # 막대 대신 세로 점선으로
            continue
        if key == "tod" or key.startswith("formula"):
            continue
        rows.append((names[key], float(m.group(1)), float(m.group(2)), key))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.0))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, d, ci, key) in zip(ys, rows):
        col = COLOR.get(key, COLOR["ppo"] if key.startswith("ppo") else TEXT2)
        ax.barh(y, d, height=0.6, color=col, alpha=0.85)
        ax.errorbar(d, y, xerr=ci, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax.text(d + ci + 0.05, y, f"+{d:.1f}" if d >= 0 else f"{d:.1f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.axvline(0, color=TEXT2, linewidth=1)
    if ref_formula is not None:
        ax.axvline(ref_formula, color=COLOR["formula"], linewidth=1.2, linestyle="--")
        ax.text(ref_formula, ys[0] + 0.55, f" {formula_label} +{ref_formula:.1f}", color=TEXT2, fontsize=9, va="bottom")
    ax.set_xlabel(f"{ref_label} 대비 평균 대기 증가(초, 같은 시험 시드끼리 뺀 값)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Ablation: 한 가지씩 뺐을 때", loc="left")
    fig.tight_layout()
    p = out / "ablation.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def demand(out: Path, n: int = 5000) -> Path:
    """학습용 무작위 수요의 분포와 평가 시나리오 위치(보고서 2장 "분포 확인")."""
    from .config import DemandConfig
    from .demand import SCENARIOS, random_rates, scenario_rates
    dcfg, rng = DemandConfig(), np.random.default_rng(0)
    ratio, left, total = [], [], []
    for _ in range(n):
        r = random_rates(dcfg, 25, rng).mean(axis=0)  # (4, 3) 에피소드 평균
        ratio.append(r[[1, 3]].sum() / r[[0, 2]].sum())
        left.append(r[:, 0].sum() / r.sum())
        total.append(r.sum())
    sc_pts = {}
    for sc in SCENARIOS:
        r = scenario_rates(sc, dcfg, 25, np.random.default_rng(1)).mean(axis=0)
        sc_pts[sc] = (r[[1, 3]].sum() / r[[0, 2]].sum(), r[:, 0].sum() / r.sum(), r.sum())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    data = (np.log2(ratio), np.array(left) * 100, np.array(total))
    xl = ("동서/남북 수요 비(log2)", "좌회전 비율(%)", "교차로 전체 수요(대/시)")
    for k, (ax, d, lab) in enumerate(zip(axes, data, xl)):
        ax.hist(d, bins=40, color=COLORS[0], alpha=0.85, edgecolor="white", linewidth=0.4)
        for sc, p in sc_pts.items():
            v = (np.log2(p[0]), p[1] * 100, p[2])[k]
            ax.axvline(v, color=TEXT2, linewidth=0.8, alpha=0.6)
        ax.set_xlabel(lab)
        ax.set_ylabel("에피소드 수" if k == 0 else "")
    axes[0].set_title(f"학습용 무작위 수요 {n:,}개 에피소드(세로선 = 평가 시나리오 8개)", loc="left")
    fig.tight_layout()
    p = out / "demand_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("--runs", required=True)
    c.add_argument("--out", required=True)
    ab = sub.add_parser("ablation")
    ab.add_argument("--table", required=True)
    ab.add_argument("--out", required=True)
    ab.add_argument("--formula", default="formula", help="점선으로 그릴 산식 제어기 이름")
    ab.add_argument("--formula-label", default="산식")
    dm = sub.add_parser("demand")
    dm.add_argument("--out", required=True)
    r = sub.add_parser("results")
    r.add_argument("--summary", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--formula", default="formula", help="산식 자리에 놓을 산식 제어기 이름")
    r.add_argument("--formula-label", default=None)
    args = ap.parse_args(argv)
    _setup_font()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "curves":
        made = curves(Path(args.runs), out)
    elif args.cmd == "demand":
        made = [demand(out)]
    elif args.cmd == "ablation":
        made = [ablation(Path(args.table), out, formula=args.formula, formula_label=args.formula_label)]
    else:
        made = [results(Path(args.summary), out, args.formula, args.formula_label)]
    for p in made:
        print("wrote", p)


if __name__ == "__main__":
    main()
