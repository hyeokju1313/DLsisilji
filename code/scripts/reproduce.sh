#!/bin/bash
# 보고서의 표, 그림, 동작 영상을 위에서 아래로 다시 만든다.
#
# 사용:
#   bash scripts/reproduce.sh               # 전체: 단위 시험 -> 학습 -> 산식 기준선 -> 시험 시드 비교 -> 분석 -> 그림 -> GIF
#   SKIP_TRAIN=1 bash scripts/reproduce.sh  # 학습은 건너뛰고 함께 낸 가중치(runs/*/model_best.pt)로 나머지를 만든다
#
# 학습(jobs/final.txt, 36개)은 같은 시드면 같은 가중치가 나온다(CPU, 스레드 1개, 같은 버전에서 확인).
# 실행 하나에 CPU 1코어로 약 20~45분이고 P개를 동시에 돌린다(기본 15).
set -eu
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/sigrl-mpl}

echo "[0/6] 단위 시험"
$PY -m unittest discover -s tests -t .

echo "[1/6] 학습(jobs/final.txt): 두 환경의 REINFORCE·A2C·PPO와 기본 환경 ablation, 학습 시드 3개씩"
if [ -z "${SKIP_TRAIN:-}" ]; then
  P=${P:-15} bash scripts/run_batch.sh jobs/final.txt
fi

echo "[2/6] 기준선 산식: 측정 방식과 계수를 개발 시드로 고른다(results/dev_formula)"
$PY scripts/formula_grid.py --modes lane --out results/dev_formula/base
$PY scripts/formula_grid.py --modes lane --alphas 0.75,1.0 --betas 0.1,0.15,0.2,0.25 --out results/dev_formula/base_ext
$PY scripts/formula_grid.py --left-bay 12 --modes lane,move,est --out results/dev_formula/spill12
$PY scripts/formula_grid.py --left-bay 12 --modes est --alphas 0.75,1.0 --betas 0.1,0.15,0.2,0.25 --out results/dev_formula/spill12_ext

echo "[3/6] 시험 시드 30개 x 시나리오 8개로 최종 비교"
BASE_B=fixed,tod,formula,formula_a1_b0.25,random
SPILL_B=fixed,tod,formula,formula_est,formula_est_a0.75_b0.15,formula_mv_a0.75_b1,random
$PY -m sigrl.compare --runs runs/final8_base --seeds 30 --baselines $BASE_B --out results/final8_base
$PY -m sigrl.compare --runs runs/ablation8_base --seeds 30 --baselines formula,formula_a1_b0.25 --out results/ablation8_base
$PY -m sigrl.compare --runs runs/final8_spill12 --seeds 30 --left-bay 12 --baselines $SPILL_B --out results/final8_spill12
# 짝지은 차이 표(신뢰구간은 시험 시드 단위)
$PY scripts/dev_table.py results/final8_base results/ablation8_base --ref final8_base/ppo --unit seed --md results/ablation8_base/ablation_table.md
$PY scripts/dev_table.py results/final8_base --ref formula_a1_b0.25 --unit seed --md results/final8_base/vs_formula_tuned.md
$PY scripts/dev_table.py results/final8_spill12 --ref formula_est_a0.75_b0.15 --unit seed --md results/final8_spill12/vs_formula_est_tuned.md
$PY scripts/dev_table.py results/final8_spill12 --ref final8_spill12/ppo --unit seed --md results/final8_spill12/vs_ppo.md

echo "[4/6] 분석: 정책 행동, 고정 보정 규칙(n은 개발 시드로 고르고 시험 시드에서는 한 번만 잰다)"
$PY scripts/analyze_actions.py --runs runs/final8_base --seeds 10 --md results/final8_base/actions.md
$PY scripts/analyze_actions.py --runs runs/final8_spill12 --seeds 10 --md results/final8_spill12/actions.md
$PY scripts/bias_rule.py --formula formula_a1_b0.25 --moves 2:3,4:1 --n 1,2,3 --md results/final8_base/bias_rule_dev.md
$PY scripts/bias_rule.py --split test --seeds 30 --formula formula_a1_b0.25 --moves 2:3,4:1 --n 1 \
  --md results/final8_base/bias_rule_test.md
$PY scripts/bias_rule.py --left-bay 12 --formula formula_est_a0.75_b0.15 --moves 4:2,4:1 --n 1,2 \
  --md results/final8_spill12/bias_rule_dev.md

echo "[5/6] 그림(figures/)"
$PY -m sigrl.plots demand --out figures/env
$PY -m sigrl.plots curves --runs runs/final8_base --out figures/final8_base
$PY -m sigrl.plots curves --runs runs/final8_spill12 --out figures/final8_spill12
$PY -m sigrl.plots results --summary results/final8_base/test_summary.json --out figures/final8_base \
  --formula formula_a1_b0.25 --formula-label "산식(계수 맞춤)"
$PY -m sigrl.plots results --summary results/final8_spill12/test_summary.json --out figures/final8_spill12 \
  --formula formula_est_a0.75_b0.15 --formula-label "산식(넘침 추정·계수 맞춤)"
$PY -m sigrl.plots ablation --table results/ablation8_base/ablation_table.md --out figures/final8_base \
  --formula formula_a1_b0.25 --formula-label "산식(계수 맞춤)"
$PY -m sigrl.model_summary --run runs/final8_base/ppo_s0 > figures/final8_base/model_summary.md
$PY -m sigrl.model_summary --run runs/final8_spill12/ppo_s0 > figures/final8_spill12/model_summary.md

echo "[6/6] 동작 영상(media/)"
$PY -m sigrl.make_gif --run runs/final8_base/ppo_s0 --scenario directional --compare formula_a1_b0.25 \
  --compare-label "산식(계수 맞춤)" --start-cycle 6 --cycles 8 --step 4 --label "PPO(산식 보정)" \
  --out media/final8_base_ppo_vs_formula_directional.gif
$PY -m sigrl.make_gif --run runs/final8_spill12/ppo_s0 --scenario ew_3to1 --compare formula_est_a0.75_b0.15 \
  --compare-label "산식(넘침 추정·계수 맞춤)" --start-cycle 6 --cycles 8 --step 4 --label "PPO(산식 보정)" \
  --out media/final8_spill12_ppo_vs_formula_ew_3to1.gif
echo "완료. 표는 results/final8_*와 results/ablation8_base, 그림은 figures/, 영상은 media/"
