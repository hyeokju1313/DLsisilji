#!/bin/bash
# 작업 목록 파일의 학습을 동시에 돌린다.
# 사용: P=15 bash scripts/run_batch.sh jobs/final.txt
# 한 줄 = "<출력 폴더> <train.py 인자...>", #으로 시작하는 줄과 빈 줄은 건너뛴다.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=${PYTHON:-.venv/bin/python}
P=${P:-14}
grep -v '^[[:space:]]*#' "$1" | grep -v '^[[:space:]]*$' | while read -r out rest; do
  printf '%s\0' "mkdir -p $out && $PY -m sigrl.train $rest --out $out > $out.log 2>&1"
done | xargs -0 -P "$P" -n 1 sh -c
echo "all done $1"
