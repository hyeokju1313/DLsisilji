"""compare.py 결과(시험 또는 개발 시드)를 여러 폴더에서 모아 짝지은 차이 표를 만든다.

사용: python scripts/dev_table.py results/final8_base results/ablation8_base --ref final8_base/ppo --unit seed [--md 출력.md]
- 강화학습은 학습 시드별 평균을 낸 뒤 시드 사이 평균 ± 표준편차
- 산식 대비 차이는 같은 (시나리오, 시드) 짝끼리 뺀 값의 평균과 95% 신뢰구간(모든 학습 시드를 합쳐서)
- --unit seed: 신뢰구간을 시험 시드 단위로 낸다(시드마다 시나리오 x 학습 시드 차이를 평균, 시드 사이 t 분포). 최종 표에 쓴다
"""
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = {"fixed", "tod", "formula", "random", "formula_ovf"}


def _t975(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}
    for k in sorted(table):
        if df <= k:
            return table[k]
    return 1.96
SC = ["balanced", "ew_2to1", "ew_3to1", "directional", "left_heavy", "surge", "shift", "daily_var"]


def main(argv):
    md_out = None
    ref_name = "formula"
    if "--ref" in argv:
        i = argv.index("--ref")
        ref_name = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    unit = "pair"
    if "--unit" in argv:
        i = argv.index("--unit")
        unit = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if "--md" in argv:
        i = argv.index("--md")
        md_out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    rows = []
    seen = set()
    for d in argv:
        for r in csv.DictReader(open(Path(d) / "test_rows.csv")):
            if r["controller"] not in BASE and not r["controller"].startswith("formula"):
                r["controller"] = f"{Path(d).name}/{r['controller']}"  # 폴더가 달라도 실행 이름(ppo_s0)이 같다
            key = (r["controller"], r["scenario"], r["seed"])
            if key in seen:
                continue  # 기준 제어기는 폴더마다 같은 값이 다시 들어 있다
            seen.add(key)
            r["avg_delay"] = float(r["avg_delay"])
            rows.append(r)
    # 기준: 산식(기본) 또는 --ref로 준 묶음(학습 시드 평균을 같은 (시나리오, 시드)마다 낸 값)
    ref_rows = defaultdict(list)
    for r in rows:
        if re.sub(r"_s\d+$", "", r["controller"]) == ref_name:
            ref_rows[(r["scenario"], r["seed"])].append(r["avg_delay"])
    ref = {k: float(np.mean(v)) for k, v in ref_rows.items()}
    fam = defaultdict(lambda: defaultdict(list))  # family -> controller -> [rows]
    for r in rows:
        f = re.sub(r"_s\d+$", "", r["controller"])
        fam[f][r["controller"]].append(r)
    ref_label = "산식" if ref_name == "formula" else ref_name
    lines = [f"| 제어기 | 평균 대기 | 학습 시드별 | {ref_label} 대비(95% CI) | " + " | ".join(SC) + " |",
             "|---|---|---|---|" + "---|" * len(SC)]
    out = []
    for f, ctrls in fam.items():
        per_ctrl = {c: np.mean([r["avg_delay"] for r in rs]) for c, rs in ctrls.items()}
        vals = list(per_ctrl.values())
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
        diffs = [r["avg_delay"] - ref[(r["scenario"], r["seed"])] for rs in ctrls.values() for r in rs]
        dm = float(np.mean(diffs))
        if unit == "seed":
            # 시험 시드 하나를 단위로: 시드마다 (시나리오 x 학습 시드) 차이를 평균한 뒤 시드 사이 t 신뢰구간
            by_seed = defaultdict(list)
            for rs in ctrls.values():
                for r in rs:
                    by_seed[r["seed"]].append(r["avg_delay"] - ref[(r["scenario"], r["seed"])])
            d = np.array([np.mean(v) for v in by_seed.values()])
            dci = _t975(len(d) - 1) * float(np.std(d, ddof=1)) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        else:
            dci = 1.96 * float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
        scs = [np.mean([r["avg_delay"] for rs in ctrls.values() for r in rs if r["scenario"] == s]) for s in SC]
        out.append((mean, f, sd, vals, dm, dci, scs))
    for mean, f, sd, vals, dm, dci, scs in sorted(out):
        seeds = "/".join(f"{v:.1f}" for v in vals) if len(vals) > 1 else ""
        sds = f" ± {sd:.1f}" if not math.isnan(sd) else ""
        lines.append(f"| {f} | {mean:.1f}{sds} | {seeds} | {dm:+.1f} ({dci:.1f}) | " + " | ".join(f"{x:.1f}" for x in scs) + " |")
    text = "\n".join(lines)
    print(text)
    if md_out:
        Path(md_out).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
