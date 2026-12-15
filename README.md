# 신호주기를 바꾸지 않는 녹색시간 배분 강화학습: REINFORCE, A2C, PPO 직접 구현과 비교

딥러닝프레임워크 기말 프로젝트(트랙 E, 강화학습)다. 왕복 8차로 4방면 교차로 시뮬레이터를 직접 만들고, 신호주기(160초)는 그대로 둔 채 주기마다 네 현시의 녹색시간 배분만 바꾸는 정책을 PyTorch로 직접 구현한 REINFORCE, A2C, PPO로 학습해 규칙 기반 산식, 고정 계획과 비교한다.

## 폴더

| 경로 | 내용 |
|---|---|
| `code/` | 코드(.py), 노트북 3개(실행 출력 포함), 모든 회차의 학습 기록과 가중치(`runs/`), 결과 표(`results/`), 그림(`figures/`), 동작 영상(`media/`). 자세한 설명은 [`code/README.md`](code/README.md) |
| `report/` | 최종 보고서 [`보고서_제출본.pdf`](report/보고서_제출본.pdf)(Word 원본 `보고서_제출본.docx`, 원고 `보고서_제출본.md`) |
| `작업기록/개선기록.md` | 회차별 가설, 바꾼 것, 결과, 판단(실패한 시도 포함) |

## 실행

외부 데이터셋은 필요 없다. 시뮬레이터가 시드로 차량 도착을 만들고, 보고서 수치를 만든 가중치와 결과 파일이 모두 이 저장소에 들어 있다.

Colab에서 노트북을 열어 위에서 아래로 실행한다. 첫 셀이 이 저장소를 받아 온다.

| 노트북 | 하는 일 | 시간(Kaggle, CPU 4개) |
|---|---|---|
| [`00_quick_test.ipynb`](https://colab.research.google.com/github/hyeokju1313/DLsisilji/blob/main/code/notebooks/00_quick_test.ipynb) | 단위 시험, 함께 낸 가중치로 시험 시드 일부를 평가해 결과 파일과 대조, 짧은 PPO 학습 | 약 4분 |
| [`01_reproduce_results.ipynb`](https://colab.research.google.com/github/hyeokju1313/DLsisilji/blob/main/code/notebooks/01_reproduce_results.ipynb) | 보고서의 모든 표, 그림, 동작 영상을 다시 만들고 결과 파일과 행 단위로 대조 | 약 15분 |
| [`02_retrain_from_scratch.ipynb`](https://colab.research.google.com/github/hyeokju1313/DLsisilji/blob/main/code/notebooks/02_retrain_from_scratch.ipynb) | PPO를 처음부터 다시 학습(두 환경)하고 함께 낸 가중치와 비교 | 약 1시간 |

로컬(macOS, Linux, Python 3.10 이상)에서는 다음과 같다.

```sh
git clone https://github.com/hyeokju1313/DLsisilji.git
cd DLsisilji/code
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .
SKIP_TRAIN=1 bash scripts/reproduce.sh   # 함께 낸 가중치로 표, 그림, 영상만 다시 만든다
bash scripts/reproduce.sh                # 학습(36개)부터 모두 다시 한다
```
