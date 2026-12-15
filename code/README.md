# 신호주기를 바꾸지 않는 녹색시간 배분 강화학습: REINFORCE, A2C, PPO 직접 구현과 비교

딥러닝프레임워크 기말 프로젝트(트랙 E, 강화학습) 코드다. 왕복 8차로 4방면 교차로 시뮬레이터를 직접 만들고 신호주기(160초)는 그대로 둔 채 주기마다 네 현시의 녹색시간 배분만 바꾸는 정책을 PyTorch로 직접 구현한 REINFORCE(베이스라인), A2C, PPO(개선 모델)로 학습한다. 학습한 정책은 현행 고정 계획, 평균 수요를 미리 아는 고정 계획, 규칙 기반 배분 산식(본인이 팀 프로젝트에서 작성)과 같은 시드로 비교한다.

## 빠른 실행

Colab(또는 Kaggle)에서는 노트북을 위에서 아래로 실행한다. 세 노트북 모두 Kaggle 무료 T4 런타임에서 실행한 출력이 남아 있어, 다시 실행하지 않아도 결과를 볼 수 있다. 직접 확인할 때는 `00_quick_test.ipynb`를 권한다.

| 노트북 | 하는 일 | 시간(Kaggle, CPU 4개) |
|---|---|---|
| `notebooks/00_quick_test.ipynb`(빠른 확인) | 설치, 단위 시험, 함께 낸 최종 가중치를 시험 시드 2개 x 시나리오 8개로 평가해 함께 낸 결과와 같은 값인지 확인, PPO 학습 코드를 짧게(업데이트 30번) 돌려 보기 | 약 4분 |
| `notebooks/01_reproduce_results.ipynb`(전체 실행본) | 함께 낸 가중치로 보고서의 모든 표, 그림, 동작 영상을 다시 만들고 함께 낸 결과와 행 단위로 대조 | 약 15분 |
| `notebooks/02_retrain_from_scratch.ipynb`(전체 실행본) | PPO를 처음부터 다시 학습(학습 시드 0, 두 환경)하고 함께 낸 가중치와 비교 | 약 1시간 |

코드를 가져오는 방법: 노트북 첫 번째 셀의 `REPO_URL`에 GitHub 저장소 주소(https://github.com/hyeokju1313/DLsisilji)가 적혀 있어, Colab에서 노트북만 열어도 저장소를 받아 실행한다. zip만 쓸 때는 `REPO_URL`을 `""`로 비우고 코드 zip을 Colab 왼쪽 파일 창에 올리거나 Google Drive에 둔다(둘 다 없으면 실행 중에 업로드 창이 뜬다). 저장소나 zip을 푼 폴더 안에서 노트북을 열면 그 폴더를 그대로 쓴다.

로컬(macOS, Linux)에서는 다음과 같다.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.10 이상, CPU로 충분
SKIP_TRAIN=1 bash scripts/reproduce.sh  # 함께 낸 가중치로 표, 그림, 영상만 다시 만든다
bash scripts/reproduce.sh               # 학습(jobs/final.txt, 36개)부터 모두 다시 한다
```

## 과제 요건과 코드 위치

| 요건 | 위치 |
|---|---|
| nn.Module로 모델 정의 | `sigrl/nets.py`의 `ActorCritic`(액터와 크리틱, 레이어별 shape와 파라미터 수는 `python -m sigrl.model_summary --run runs/final8_base/ppo_s0`) |
| 학습 루프 직접 작성(순전파 → 손실 → backward → step) | `sigrl/agents.py`의 `Trainer.update`, 이점 추정 `gae`, PPO 손실 `ppo_policy_loss` |
| 평가 모드와 no_grad | `sigrl/train.py`의 `validate`(eval 후 train), `sigrl/nets.py`의 `act`(no_grad), `sigrl/agents.py`의 `load_policy`(eval) |
| MDP 정의(상태, 행동, 보상, 종료) | `sigrl/env.py` 첫머리 설명과 `_observe`, `action_mask`, `step_greens` |
| 재현성(시드 고정, 하이퍼파라미터와 로그 저장) | `sigrl/train.py`(실행마다 `config.json`, `train_log.csv`, `val_log.csv`), 시드 범위는 아래 "시드와 자료 분리" |
| 베이스라인 대비 개선 모델 | REINFORCE와 PPO를 같은 신경망, 예산, 시드로 학습(`jobs/final.txt`, `runs/final8_*`) |
| Ablation | `runs/ablation8_base`, `results/ablation8_base/ablation_table.md` |
| 시드 3개 이상의 보상 곡선(평균과 편차) | `figures/final8_*/reward_curve.png` |
| 최종 정책의 동작 영상 | `media/final8_base_ppo_vs_formula_directional.gif`, `media/final8_spill12_ppo_vs_formula_ew_3to1.gif` |

## 폴더

| 경로 | 내용 |
|---|---|
| `sigrl/env.py` | 시뮬레이터와 강화학습 환경(reset/step은 Gymnasium과 같은 형태), 좌회전 차로 넘침 |
| `sigrl/config.py`, `sigrl/demand.py` | 교차로, 신호, 수요 설정과 가정 목록. 평가 시나리오 8개, 학습용 무작위 수요, 초 단위 포아송 도착 |
| `sigrl/nets.py`, `sigrl/agents.py`, `sigrl/train.py` | 신경망, 세 알고리즘의 학습 루프, 학습 실행(검증, 저장, 로그) |
| `sigrl/controllers.py`, `sigrl/green_split.py` | 비교 기준 제어기(현행 계획, 시간대별 고정, 산식, 무작위, 학습한 정책)와 배분 산식 엔진(팀 프로젝트에서 본인이 작성, 고치지 않고 복사, `sigrl/VENDORED.md`) |
| `sigrl/evaluate.py`, `sigrl/compare.py` | 같은 시드로 제어기를 돌려 비교(시험 시드 또는 개발 시드) |
| `sigrl/plots.py`, `sigrl/model_summary.py`, `sigrl/make_gif.py` | 보고서 그림, 레이어별 shape와 파라미터 수, 동작 영상 |
| `tests/` | 단위, 통합 시험(unittest) |
| `scripts/` | `reproduce.sh`(전체 재현), `run_batch.sh`(동시 학습), `dev_table.py`(짝지은 차이 표), `formula_grid.py`(기준선 산식의 측정 방식과 계수, 개발 시드), `analyze_actions.py`(정책 행동 분석), `bias_rule.py`(고정 보정 규칙), `package.sh`(제출 묶음) |
| `jobs/final.txt` | 최종 학습 36개의 인자(두 환경의 세 알고리즘, 기본 환경 ablation, 학습 시드 3개씩) |
| `runs/final8_base`, `runs/final8_spill12`, `runs/ablation8_base` | 최종 학습 기록과 가중치(실행마다 `config.json`, `train_log.csv`, `val_log.csv`, `model_best.pt`) |
| `results/` | 최종 비교 결과(`test_rows.csv`, `test_summary.md`, 짝지은 차이 `vs_*.md`, ablation 표, 행동 분석, 고정 보정 규칙), 기준선 산식 선택(`results/dev_formula/`) |
| `figures/`, `media/` | 보고서 그림, 동작 영상 |
| `notebooks/` | Colab 노트북 3개(모두 실행 출력 포함) |

개선 과정 전체(회차별 학습 기록, 개발 시드 비교, 실패한 시도, 개선 기록 `docs/개선기록.md`)는 실험기록 폴더에 있다. GitHub 저장소에서는 `code/runs`, `code/results`, `code/figures`, `code/media`에 함께 들어 있고 개선 기록은 `작업기록/개선기록.md`다.

## 환경(MDP)

| 요소 | 정의 |
|---|---|
| 결정 시점 | 주기(160초)가 끝날 때마다 한 번. 첫 주기는 현행 계획으로 돌리고 이후 24번 결정한다(약 67분) |
| 상태(관측) | 차로 16개마다 직전 주기 도착 대수, 녹색이 끝날 때 남은 대기, 주기 끝 대기, 도착 대수 지수평균 + 현시 4개의 현행 계획 대비 녹색 편차 + 산식의 다음 녹색과 목표 녹색(76차원) |
| 행동 | 그대로 두기 + 현시 i에서 j로 2초 또는 5초 옮기기(25개). 산식이 낸 다음 녹색에서 옮긴다(행동 0 = 산식 그대로). 최소, 보행, 최대 녹색과 현행 대비 ±10초를 벗어나는 행동은 확률을 0으로 가린다 |
| 보상 | -(그 주기 동안 대기 차량 수 x 초) / 10,000 |
| 종료 | 25주기가 지나면 끝(시간 제한이므로 마지막 상태 가치로 이어 붙인다) |

두 환경을 쓴다. 기본 환경은 좌회전 차로가 무한히 길고 넘침 환경(`--left-bay 12`)은 좌회전 차로에 12대까지만 서며 넘친 좌회전 차량이 2차로에서 직진을 막는다.

## 시드와 자료 분리

| 구분 | 시드 | 쓰임 |
|---|---|---|
| 학습 | 0 ~ 399,999(실행 시드에서 뽑음, 무작위 수요) | 학습 |
| 검증 | 500,000 ~ 500,002(시나리오 8개) | 10번 업데이트마다 재서 가장 좋은 모델 고르기 |
| 개발 | 700,000 ~ 700,009(시나리오 8개) | 개선안끼리 비교, 기준선 산식 고르기(`compare.py --split dev`) |
| 시험 | 900,000 ~ 900,029(시나리오 8개) | 최종 비교에만 |

같은 시드면 어느 제어기든 똑같은 차량이 들어온다(짝지은 비교).

## 결과

시험 시드 30개 x 시나리오 8개, 차량당 평균 대기(초). 기준 제어기는 평균 ± 95% 신뢰구간, 강화학습은 학습 시드 3개의 평균 ± 표준편차. 원본은 `results/final8_base/test_summary.md`, `results/final8_spill12/test_summary.md`다.

| 제어기 | 기본 환경 | 넘침 환경(좌회전 차로 12대) |
|---|---|---|
| PPO(개선 모델) | **64.1 ± 0.3** | **90.4 ± 0.4** |
| A2C | 64.2 ± 0.2 | 90.4 ± 0.4 |
| REINFORCE(베이스라인) | 64.6 ± 0.2 | 93.7 ± 2.4 |
| 고친 산식(PPO의 출발점, 개발 시드로 계수와 측정 방식을 고름) | 64.7 ± 1.5 | 92.4 ± 3.7 |
| 산식(설계서 계수, 고치기 전) | 65.5 ± 1.6 | 129.2 ± 5.3 |
| 시간대별 고정(평균 수요를 미리 앎) | 71.0 ± 1.5 | 95.8 ± 3.5 |
| 현행 계획(고정) | 128.9 ± 3.1 | 171.7 ± 4.4 |
| 무작위 정책 | 161.4 ± 3.2 | 214.5 ± 4.9 |

기본 환경 ablation(최종 PPO 대비, 같은 시험 시드끼리 뺀 차이와 시험 시드 단위 95% 신뢰구간, `results/ablation8_base/ablation_table.md`):

| 뺀 요인 | 차이(초) |
|---|---|
| 도착 지수평균 관측 | +0.1 (0.1) |
| 출발점 산식의 계수 맞춤 | +0.1 (0.2) |
| clip과 반복 학습(A2C) | +0.1 (0.1) |
| PPO의 반복 학습(8번 → 1번) | +0.2 (0.1) |
| PPO의 clip | +0.5 (0.2) |
| 여기에 크리틱까지(REINFORCE) | +0.5 (0.2) |
| 할인율 조정(0.6 → 0.95) | +0.7 (0.2) |
| 산식 보정 행동(기본 행동으로) | +1.8 (0.4) |

## 재현 확인(Kaggle)

세 노트북을 Kaggle 무료 T4 런타임(Colab 계열 이미지, Python 3.13, CPU 4개)에서 그대로 실행해 출력이 남은 노트북을 `notebooks/`에 넣었다(2026-12-11, 실행 기록은 실험기록의 `results/kaggle_repro/notebooks/`). `requirements.txt`의 고정 버전이 그대로 설치됐다. 계산 대부분이 시뮬레이터라 GPU는 쓰지 않는다.

| 노트북 | Kaggle 실행 시간 | 결과 |
|---|---|---|
| `00_quick_test.ipynb` | 4.0분 | 오류 없음. 시험 시드 2개 x 시나리오 8개 평가 384개 에피소드가 함께 낸 결과와 모두 같음. 짧은 PPO 학습, 저장, 불러오기, 평가 확인 |
| `01_reproduce_results.ipynb` | 14.3분(독립 작업 14개 동시 실행) | 오류 없음. 시험 시드 평가(정책, 기준 제어기, 고정 보정 규칙) 12,480행과 개발 시드 고정 보정 규칙 560행이 함께 낸 결과와 모두 같음. 기준선 산식의 계수 탐색(개발 시드) 6,400행 중 5행이 에피소드당 0.08초 이내로 달랐고(모두 beta 1.0 설정, Mac에서는 같음), 고른 설정은 같음(`results/kaggle_repro/notebooks/01_full/row_diff.txt`) |
| `02_retrain_from_scratch.ipynb` | 61.3분(두 환경 PPO를 동시에 학습, 55분과 58분) | 오류 없음. 다시 학습한 PPO(학습 시드 0)의 시험 평균: 기본 환경 64.31초(함께 낸 가중치 64.37초), 넘침 환경 90.16초(90.18초) |

- 시험 시드 평가는 플랫폼이 달라도 같은 값이 나온다. 학습은 같은 플랫폼에서는 가중치까지 같지만(Mac에서 확인), Mac과 Kaggle 사이에서는 부동소수점 계산 차이로 가중치가 조금 달라진다. 시험 평균 차이는 0.06초 이하로 학습 시드 사이 편차(0.3~0.4초)보다 작다.
- 학습 1회는 Kaggle에서 1시간 안팎이다(과제 안내: Colab 무료 GPU로 학습 1회 약 2시간 이내). Colab에서는 직접 재지 않았다.

## 데이터

- 코드를 실행하는 데 필요한 외부 데이터셋은 없다. 시뮬레이터가 시드로 차량 도착을 만들고 산식 엔진도 코드 안에 있다.
- 신호주기 160초의 근거: 경찰청 인천광역시경찰청 교통신호등 신호주기(공공데이터포털 데이터셋 15095520, 2025-12-15 갱신, 이용허락 제한 없음). 과제 안내에 따라 원본은 제출하지 않고 받는 방법만 적는다. https://www.data.go.kr/data/15095520/fileData.do 에서 CSV(CP949)를 받는다. 코드 실행에는 필요 없다.

## 제출 형태(zip 또는 GitHub)

`bash scripts/package.sh <학번> <이름> <보고서 파일>`이 `dist/`에 제출할 파일을 폴더로 모은다. 압축은 하지 않는다. 내용을 확인한 뒤 제출 방식에 맞춰 직접 압축하거나 GitHub에 올린다.

- `<학번>_<이름>_코드/`(약 26MB): 코드(.py), 노트북 3개(.ipynb, 실행 출력 포함), README, 최종 가중치(`model_best.pt`, 하나에 약 0.2MB), 최종 결과 표, 그림, 동작 영상
- `<학번>_<이름>_실험기록/`(약 60MB): 개선 과정 전체의 학습 로그, 결과 표, 그림, 동작 영상, 개선 기록(`docs/개선기록.md`)
- `dist/repo/`(약 76MB): 코드와 실험 기록을 한 폴더로 합친 것(50MB가 넘는 파일 없음).
- GitHub 저장소(https://github.com/hyeokju1313/DLsisilji)에는 `dist/repo/` 대신 기말 프로젝트 폴더를 그대로 올렸다(`code/`, `report/`, `작업기록/개선기록.md`, 가상환경 제외). 모든 회차의 학습 기록과 가중치가 들어 있어 저장소만으로 실행된다. 노트북의 `REPO_URL`이 이 주소다.
- zip으로 낼 때: 폴더째 압축해도(macOS Finder의 "압축" 포함) 되고 폴더 안에서 압축해도 된다. 노트북은 압축을 푼 곳 아래에서 `sigrl/env.py`를 찾아 코드 폴더를 정한다. Google Drive에 두고 쓸 때는 파일 이름에 "코드"가 들어 있어야 찾는다(`<학번>_<이름>_코드.zip`).

## 출처와 생성형 AI 사용

- `sigrl/green_split.py`: 팀 프로젝트에서 본인이 작성한 산식 엔진을 그대로 가져왔다(`sigrl/VENDORED.md`에 원본 경로와 SHA). 넘침 측정 보정은 이 파일이 아니라 `sigrl/controllers.py`에 있다.
- 알고리즘: 딥러닝프레임워크 Week11·Week12 교안, Schulman et al.(2017, PPO), Schulman et al.(2016, GAE).
- 이 코드는 Claude Code(Anthropic)가 사용자 지시로 작성했다. 보고서 8장에 도구 이름, 쓴 부분, 목적을 적는다.
