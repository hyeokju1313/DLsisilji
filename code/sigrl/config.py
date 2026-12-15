"""실험 설정을 한곳에 모은다(보고서 표 2-1).

값마다 출처를 적는다.
  [근거] 문서, 공개 자료, 설계 결정에서 가져온 값
  [가정] 시뮬레이션을 위해 정한 값. 실측 자료가 생기면 바꾼다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

APPROACHES = ("N", "E", "S", "W")  # 교차로로 들어오는 방면(북, 동, 남, 서)
MOVES = ("L", "T", "R")  # 좌회전, 직진, 우회전
LANES_PER_APPROACH = 4  # [근거] 왕복 8차로, 방면당 진입 4차로(설계 결정)
N_LANES = len(APPROACHES) * LANES_PER_APPROACH  # 16

# 차로 쓰임 [근거] 설계 결정
# 1차로 좌회전 전용, 2·3차로 직진, 4차로 직진·우회전 공용
LANE_MOVES = {1: ("L",), 2: ("T",), 3: ("T",), 4: ("T", "R")}

PHASE_NAMES = ("P1 동서 직진", "P2 동서 좌회전", "P3 남북 직진", "P4 남북 좌회전")
# 현시마다 녹색을 받는 (방면, 차로). [근거] 기술설계서 6.6절의 4현시(선직진 후좌회전)
PHASE_LANES = (
    (("E", 2), ("E", 3), ("E", 4), ("W", 2), ("W", 3), ("W", 4)),
    (("E", 1), ("W", 1)),
    (("N", 2), ("N", 3), ("N", 4), ("S", 2), ("S", 3), ("S", 4)),
    (("N", 1), ("S", 1)),
)
# 적색 우회전이 막히는 현시. 우회전 차량이 먼저 지나는 가까운 횡단보도는 그 방면이 달리는 도로를
# 건너는 보행자가 쓰고 그 보행자는 교차 방향 직진 현시에 녹색을 받는다.
# 동서 방면은 P3(남북 직진) 동안, 남북 방면은 P1(동서 직진) 동안 적색 우회전을 하지 않는다. [가정]
RTOR_BLOCK_PHASE = {"N": 0, "E": 2, "S": 0, "W": 2}


def lane_index(approach: str, lane: int) -> int:
    """(방면, 차로 번호 1~4)를 0~15 차로 번호로 바꾼다. 순서는 N1..N4, E1..E4, S1..S4, W1..W4."""
    return APPROACHES.index(approach) * LANES_PER_APPROACH + (lane - 1)


LANE_LABELS = tuple(f"{a}{l}" for a in APPROACHES for l in range(1, LANES_PER_APPROACH + 1))
PHASE_LANE_IDX = tuple(tuple(lane_index(a, l) for a, l in lanes) for lanes in PHASE_LANES)
LANE_PHASE = tuple(next(p for p, idx in enumerate(PHASE_LANE_IDX) if i in idx) for i in range(N_LANES))


@dataclass(frozen=True)
class SignalConfig:
    cycle: int = 160  # [근거] 인천경찰청 신호주기 자료(2025-12-15) 4현시 사거리 822곳의 아침 주기 중앙값
    yellow: int = 3  # [근거] 기술설계서 6.6절
    all_red: int = 2  # [근거] 기술설계서 6.6절
    # 현행 계획. [가정] 기본 수요를 Webster 방식(임계 차로 유율 비)으로 나눈 값. controllers.webster_split로 다시 계산할 수 있다.
    plan: tuple[int, ...] = (46, 24, 46, 24)
    min_green: tuple[int, ...] = (15, 15, 15, 15)  # [근거] 기술설계서 6.6절
    # 보행 최소 녹색. [근거] 보행진입 7초 + 횡단 1m당 1초(서울시 설명), [가정] 횡단 길이 28m(8차로 x 3.25m + 분리대 2m)
    ped_min_green: tuple[int, ...] = (35, 0, 35, 0)
    max_green: tuple[int, ...] = (70, 40, 70, 40)  # [가정]
    max_change: int = 10  # [근거] 기술설계서 6.6절 현행 대비 허용 폭 B

    @property
    def n_phases(self) -> int:
        return len(self.plan)

    @property
    def lost_time(self) -> int:
        return self.n_phases * (self.yellow + self.all_red)

    @property
    def total_green(self) -> int:
        return self.cycle - self.lost_time

    def bounds(self) -> tuple[tuple[int, int], ...]:
        """현시별 녹색 하한과 상한. 산식 엔진(green_split._bounds)의 기본 범위와 같은 규칙이다."""
        out = []
        for p in range(self.n_phases):
            lo = max(self.min_green[p], self.ped_min_green[p], self.plan[p] - self.max_change)
            hi = min(self.max_green[p], self.plan[p] + self.max_change)
            out.append((lo, hi))
        return tuple(out)


@dataclass(frozen=True)
class FlowConfig:
    startup_loss: float = 2.0  # [근거] 기술설계서 6.6절 출발 손실시간
    sat_headway: float = 2.0  # [근거] 기술설계서 6.6절 포화 차두시간(초/대/차로)
    right_factor: float = 0.75  # [가정] 녹색 중 우회전은 보행자와 엇갈려 포화 유율의 75%로 빠진다
    rtor_wait: int = 4  # [가정] 적색 우회전은 맨 앞에서 4초 이상 멈춘 뒤 출발(일시정지 + 틈 기다림)
    rtor: bool = True  # [근거] 도로교통법(2023-01 시행) 적색 시 일시정지 후 우회전 허용, 우회전 신호등 없음(설계 결정)
    # 좌회전 차로(1차로)에 설 수 있는 차량 대수. 0이면 무한(넘침 없음, 기본 환경), 넘침 환경은 12. [가정]
    # 차면 뒤에 온 좌회전 차량은 2차로(직진)에 서서 기다리고 그 차량이 2차로 맨 앞에 오면 직진도 막힌다.
    left_bay: int = 0


@dataclass(frozen=True)
class DemandConfig:
    # 방면당 시간당 교통량(좌, 직, 우). [가정] 첨두 수준, 현행 계획에서 포화도 약 0.8
    base_vph: tuple[float, float, float] = (200.0, 1000.0, 150.0)


def env_config_from_dict(d: dict) -> "EnvConfig":
    """config.json에 저장한 환경 설정을 다시 만든다(실행마다 관측 구성이 다를 수 있어 평가 때 필요)."""
    sig = SignalConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["signal"].items()})
    flow = FlowConfig(**d["flow"])
    demand = DemandConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["demand"].items()})
    rest = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k not in ("signal", "flow", "demand")}
    return EnvConfig(signal=sig, flow=flow, demand=demand, **rest)


# 보고서 표 2-1의 설정 목록: (항목, 값, 구분, 출처나 설명)
ASSUMPTIONS = (
    ("교차로", "왕복 8차로 두 도로가 만나는 4방면, 방면당 진입 4차로", "근거", "설계 결정"),
    ("차로 쓰임", "1차로 좌회전 전용, 2·3차로 직진, 4차로 직진·우회전 공용", "근거", "설계 결정"),
    ("우회전", "우회전 신호등 없음, 적색 시 일시정지 후 우회전", "근거", "도로교통법(2023-01 시행)"),
    ("신호주기", "160초", "근거", "인천경찰청 신호주기(2025-12-15) 4현시 사거리 822곳 아침 주기 중앙값"),
    ("현시", "P1 동서 직진 → P2 동서 좌회전 → P3 남북 직진 → P4 남북 좌회전", "근거", "기술설계서 6.6절(선직진 후좌회전)"),
    ("황색·전적색", "현시마다 3초 + 2초, 녹색 합 140초", "근거", "기술설계서 6.6절"),
    ("현행 계획", "46/24/46/24초", "가정", "기본 수요를 Webster 방식으로 나눈 값"),
    ("최소 녹색", "15초", "근거", "기술설계서 6.6절"),
    ("보행 최소 녹색", "직진 현시 35초", "근거·가정", "보행진입 7초 + 1m당 1초(서울시), 횡단 길이 28m는 가정"),
    ("최대 녹색", "직진 70초, 좌회전 40초", "가정", ""),
    ("현행 대비 허용 폭", "±10초", "근거", "기술설계서 6.6절"),
    ("출발 손실·포화 차두시간", "2초, 차로당 2.0초", "근거", "기술설계서 6.6절"),
    ("녹색 중 우회전", "포화 유율의 75%", "가정", "보행자와 엇갈림"),
    ("적색 우회전", "맨 앞에서 4초 이상 정지 후 출발, 가까운 횡단보도 보행 녹색에는 금지", "가정", ""),
    ("기본 수요", "방면당 좌 200, 직 1,000, 우 150대/시", "가정", "현행 계획에서 포화도 약 0.8"),
    ("차량 모형", "차로별 점 대기열, 1초 격자, 주행 시간 없음", "가정", "교차로 하나만 모형화(연동 효과 없음)"),
    ("좌회전 차로 길이", "기본 환경 무한(넘침 없음), 넘침 환경 12대", "가정", ""),
)


@dataclass(frozen=True)
class EnvConfig:
    signal: SignalConfig = field(default_factory=SignalConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    demand: DemandConfig = field(default_factory=DemandConfig)
    n_cycles: int = 25  # 첫 주기는 현행 계획으로 돌리고 이후 24번 결정한다(약 67분)
    action_steps: tuple[int, ...] = (2, 5)  # 한 번에 현시 사이로 옮기는 초
    obs_scale: float = 20.0  # 관측값을 나누는 수(대)
    reward_scale: float = 10000.0  # 보상 = -(주기 동안 대기 차량 x 초) / reward_scale
    obs_noise: float = 0.0  # 측정 오차 표준편차 비율(0이면 완전 관측). 측정 오차 실험에만 쓴다
    obs_ema: bool = False  # 관측에 도착 대수의 지수평균(산식 엔진과 같은 beta)을 더한다
    # 행동 방식. "residual": 산식이 낸 다음 주기 녹색에서 몇 초 옮기기(최종 모델, 행동 0 = 산식 그대로, obs_hint 필요)
    # "move": 지금 녹색에서 몇 초 옮기기(ablation의 기본 행동)
    # "target": 현행 계획 대비 편차를 target_step초 단위로 직접 고르기(실패한 시도)
    action_mode: str = "move"
    target_step: int = 5
    change_penalty: float = 0.0  # 보상에서 (옮긴 녹색 초 x 이 값)을 뺀다. 0이면 순수 대기(벌점은 실패한 시도)
    ema_beta: float = 0.5  # [근거] 기술설계서 6.6절 beta
    # 관측에 산식 엔진의 제안(다음 주기 녹색, 제약 안 목표)을 현행 계획 대비 편차로 더한다(8차원)
    obs_hint: bool = False
    hint_alpha: float = 0.5  # [근거] 기술설계서 6.6절 alpha(산식 제어기와 같은 값)
    hint_beta: float | None = None  # 산식 제안의 도착 지수평균 beta. None이면 ema_beta
    # 산식 제안의 측정 방식(controllers.FormulaController의 spill_mode: lane, move, est). 넘침이 없으면 모두 같다
    hint_spill_mode: str = "lane"
