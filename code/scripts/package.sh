#!/bin/bash
# 제출물을 폴더로 모은다(과제 안내 4장: 파일명은 학번_이름_항목, 코드는 zip 또는 GitHub 링크).
# 압축은 하지 않는다. 내용을 검토한 뒤 제출 방식에 맞춰 직접 압축하거나 GitHub에 올린다.
#
# 사용: bash scripts/package.sh <학번> <이름> [보고서 파일(.docx 또는 .pdf)]
# 결과(dist/):
#   <학번>_<이름>_코드/        코드(.py), 노트북 3개(.ipynb, 실행 출력 포함), README, 최종 가중치, 최종 결과 표, 그림, 동작 영상
#   <학번>_<이름>_실험기록/    개선 과정 전체의 학습 로그(config.json, train_log.csv, val_log.csv), 결과 표, 그림,
#                              동작 영상, 개선 기록(docs/개선기록.md). 가중치는 코드 폴더에 있으므로 뺀다
#   <학번>_<이름>_보고서.<확장자> (보고서 파일을 주면)
#   repo/                      GitHub에 올릴 폴더(코드와 실험 기록을 합친 것). 파일 하나가 50MB를 넘지 않는지 확인한다
#
# zip으로 낼 때는 폴더 안에서 압축하면 된다. 예: (cd dist/<학번>_<이름>_코드 && zip -qrX ../<학번>_<이름>_코드.zip .)
#
# 실행에 필요한 외부 데이터셋은 없다(시뮬레이터가 시드로 차량 도착을 만든다). 가상환경, 캐시, 노트북 실행 중 생긴 폴더는 뺀다.
set -eu
if [ $# -lt 2 ]; then echo "사용: bash scripts/package.sh <학번> <이름> [보고서 파일]"; exit 1; fi
cd "$(dirname "$0")/.."
ID=$1; NAME=$2; REPORT=${3:-}
P="${ID}_${NAME}"
OUT=dist
C="$OUT/${P}_코드"; L="$OUT/${P}_실험기록"
rm -rf "$C" "$L" "$OUT/repo"
mkdir -p "$C" "$L" "$OUT/repo"
EXCL=(--exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' --exclude '.claude' --exclude 'model_last.pt'
      --exclude 'nb_runs' --exclude '_shipped')

# 폴더 하나를 같은 상대 경로로 복사한다. 추가 인자는 rsync 옵션(예: --exclude '/v2_ema')
cpd() { local dst=$1 src=$2; shift 2; mkdir -p "$dst/$src"; rsync -a "${EXCL[@]}" "$@" "$src/" "$dst/$src/"; }
cpf() { local dst=$1; shift; for f in "$@"; do mkdir -p "$dst/$(dirname "$f")"; cp -p "$f" "$dst/$f"; done; }

# 1) 코드: 실행과 재현에 필요한 것(보고서 수치를 만드는 코드, 최종 가중치, 최종 결과)
cpf "$C" README.md requirements.txt .gitignore jobs/final.txt \
  media/final8_base_ppo_vs_formula_directional.gif media/final8_spill12_ppo_vs_formula_ew_3to1.gif
for d in sigrl tests scripts notebooks runs/final8_base runs/final8_spill12 runs/ablation8_base \
  results/final8_base results/final8_spill12 results/ablation8_base results/dev_formula \
  figures/env figures/final8_base figures/final8_spill12; do
  cpd "$C" "$d"
done

# 2) 실험 기록: 개선 과정 전체의 학습 로그와 결과(가중치 제외), 개선 기록
for d in runs results figures media jobs; do cpd "$L" "$d" --exclude '*.pt'; done
mkdir -p "$L/docs" && cp -p ../작업기록/개선기록.md "$L/docs/개선기록.md"

# 3) GitHub 저장소용 폴더 = 코드 + 실험 기록
rsync -a "$C/" "$OUT/repo/"
rsync -a "$L/" "$OUT/repo/"
big=$(find "$OUT/repo" -type f -size +50M)
if [ -n "$big" ]; then echo "50MB가 넘는 파일(GitHub 경고): $big"; fi

if [ -n "$REPORT" ]; then cp "$REPORT" "$OUT/${P}_보고서.${REPORT##*.}"; fi
du -sh "$C" "$L" "$OUT/repo"
ls -1 "$OUT"
