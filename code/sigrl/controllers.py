"""비교 기준 제어기. 모두 주기가 끝날 때 다음 주기의 현시별 녹색시간(합 140초)을 낸다.

- FixedPlan: 현행 계획 그대로
- WebsterTOD: 그 시나리오의 평균 수요로 한 번 다시 나눈 고정 계획(평균 수요를 미리 안다고 가정한 유리한 기준)
- FormulaController: 규칙 기반 배분 산식(green_split.py, 팀 프로젝트에서 본인 작성)으로 주기마다 다시 나눈다
- RandomPolicy: 허용 행동 가운데 무작위(무작위 정책 기준선)
- PolicyController: 학습한 정책 신경망(가장 확률 높은 허용 행동)
"""
from __future__ import annotations

import numpy as np

from .config import (APPROACHES, LANE_LABELS, LANE_PHASE, LANES_PER_APPROACH, N_LANES, PHASE_LANE_IDX, FlowConfig,
                     SignalConfig)
from .green_split import EngineConfig, GreenSplitController, Movement, MovementMeasure, Phase, round_preserving_sum


class Controller:
    name = "controller"

    def reset(self, env) -> None:  # 에피소드 시작(env.reset 직후)
        pass

    def greens(self, env) -> tuple[int, ...]:  # 다음 주기 녹색시간
        raise NotImplementedError


class FixedPlan(Controller):
    name = "fixed"

    def greens(self, env):
        return tuple(env.cfg.signal.plan)


def lane_flows(mean_rates: np.ndarray) -> np.ndarray:
    """방면·이동류 교통량(4, 3)을 차로 교통량(16)으로 나눈다. 직진·우회전은 2~4차로에 고르게 나눈다고 본다."""
    out = np.zeros(N_LANES)
    for a in range(4):
        b = a * 4
        out[b] = mean_rates[a, 0]
        out[b + 1:b + 4] = (mean_rates[a, 1] + mean_rates[a, 2]) / 3
    return out


def webster_split(mean_rates: np.ndarray, sig: SignalConfig, flow: FlowConfig) -> tuple[int, ...]:
    """임계 차로 유율 비로 녹색 합을 나눈다(Webster 방식). 최소·보행·최대 녹색은 지키되 현행 대비 허용 폭은 적용하지 않는다."""
    sat = 3600.0 / flow.sat_headway
    lf = lane_flows(mean_rates)
    y = np.array([max(lf[i] for i in idx) / sat for idx in PHASE_LANE_IDX])
    lo = np.array([max(sig.min_green[p], sig.ped_min_green[p]) for p in range(sig.n_phases)], dtype=float)
    hi = np.array(sig.max_green, dtype=float)
    G = sig.total_green
    # 범위를 넘는 현시는 경계에 고정하고 남은 녹색을 나머지에 다시 나눈다(기술설계서 6.4절과 같은 방식)
    fixed: dict[int, float] = {}
    for _ in range(sig.n_phases + 1):
        free = [p for p in range(sig.n_phases) if p not in fixed]
        rest = G - sum(fixed.values())
        ysum = sum(y[p] for p in free) or 1.0
        raw = {p: rest * y[p] / ysum for p in free}
        moved = False
        for p, v in raw.items():
            if v < lo[p]:
                fixed[p] = lo[p]; moved = True
            elif v > hi[p]:
                fixed[p] = hi[p]; moved = True
        if not moved:
            break
    vals = {str(p): (fixed[p] if p in fixed else raw[p]) for p in range(sig.n_phases)}
    order = [str(p) for p in range(sig.n_phases)]
    out = round_preserving_sum(vals, G, order)
    return tuple(out[str(p)] for p in range(sig.n_phases))


class WebsterTOD(Controller):
    name = "tod"

    def reset(self, env):
        self._g = webster_split(env.mean_rates, env.cfg.signal, env.cfg.flow)

    def greens(self, env):
        return self._g


def formula_phases(sig: SignalConfig, flow: FlowConfig) -> list[Phase]:
    """교차로를 산식 엔진의 현시·이동류로 옮긴다. 차로 하나를 이동류 하나(차로 수 1)로 본다."""
    phases = []
    for p, idx in enumerate(PHASE_LANE_IDX):
        movs = tuple(Movement(LANE_LABELS[i], lanes=1, sat_headway=flow.sat_headway) for i in idx)
        phases.append(Phase(f"P{p + 1}", movs, plan_green=sig.plan[p], min_green=sig.min_green[p],
                            max_green=sig.max_green[p], ped_min_green=sig.ped_min_green[p]))
    return phases


SPILL_MODES = ("lane", "move", "est")


def movement_arrays(m: dict, left_bay: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """측정값(env.last_measure)에서 산식 엔진에 넣을 차로별 (도착, 잔류)를 만든다(FormulaController 설명 참고).

    강화학습 환경의 산식 제안(obs_hint, hint_spill_mode)도 같은 함수를 써서, 보정 행동 0이 같은 산식이 되게 한다.
    """
    if mode not in SPILL_MODES:
        raise ValueError(f"spill_mode는 {', '.join(SPILL_MODES)} 가운데 하나입니다: {mode}")
    arr = np.array(m["arrivals"], dtype=float)
    res = np.array(m["residual"], dtype=float)
    if not left_bay or mode == "lane":
        return arr, res
    for a in range(len(APPROACHES)):
        b = a * LANES_PER_APPROACH  # 1차로(좌회전), b + 1은 2차로, b + 2는 3차로
        if mode == "move":
            sa = float(m["spill_arr"][a])
            arr[b] += sa
            arr[b + 1] -= sa
            res[b] += float(m["spill_res"][b])  # 좌회전 녹색이 끝날 때 아직 2차로에 있던 좌회전 차량
            res[b + 1] -= float(m["spill_res"][b + 1])  # 직진 녹색이 끝날 때 2차로에 있던 좌회전 차량
        else:
            q = m["q_green_end"]
            e_arr = max(0.0, arr[b + 1] - arr[b + 2])
            arr[b] += e_arr
            arr[b + 1] -= e_arr
            p_left = LANE_PHASE[b]
            res[b] += max(0.0, float(q[p_left][b + 1] - q[p_left][b + 2]))  # 좌회전 녹색 끝에 2차로가 더 긴 만큼
            res[b + 1] = min(res[b + 1], res[b + 2])  # 직진 녹색 끝에 2차로가 3차로보다 긴 만큼은 좌회전으로 본다
    return arr, res


class FormulaController(Controller):
    """주기마다 차로별 도착 대수와 녹색 종료 시 잔류 대기를 넣어 산식으로 배분한다.

    spill_mode는 좌회전 차로가 넘칠 때(left_bay > 0) 측정값을 이동류에 어떻게 붙이는지 정한다.
    산식 엔진(green_split.py)은 그대로 두고 엔진에 넣는 측정값만 바꾼다. 넘침이 없으면 세 방식이 같다.

    - "lane"(기본, formula): 차로 하나를 이동류 하나로 본다. 2차로에 선 좌회전 차량이 직진 수요로 잡힌다.
    - "move"(formula_mv): 기술설계서 6.2절의 정의대로 이동류 기준으로 집계한다. 2차로에서 좌회전 차로를 기다리는
      차량을 좌회전 도착·잔류로 옮긴다. 차량마다 좌회전할지 안다고 보는 완전 관측이라 이 방식의 상한이다.
    - "est"(formula_est): 차로별 대기 대수만으로 추정한다. 직진 차량은 2·3·4차로 가운데 짧은 차로로 가므로
      넘침이 없으면 2차로와 3차로의 대기가 비슷하다. 2차로가 3차로보다 긴 만큼을 넘친 좌회전으로 본다.
    """

    name = "formula"
    _NAMES = {"lane": "formula", "move": "formula_mv", "est": "formula_est"}

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, use_overflow: bool = False, spill_mode: str = "lane",
                 name: str | None = None):
        if spill_mode not in self._NAMES:
            raise ValueError(f"spill_mode는 {', '.join(self._NAMES)} 가운데 하나입니다: {spill_mode}")
        self.alpha, self.beta = alpha, beta
        # use_overflow: 좌회전 차로가 찬 것(대기 >= 좌회전 차로 길이)을 산식 엔진의 관측 한계 표시(queue_overflow)로
        # 넘긴다. 엔진은 그 현시의 녹색을 줄이지 않는다(기술설계서 6.4절의 관측 한계 규칙). 넘침 실험의 공정한 기준용
        self.use_overflow = use_overflow
        self.spill_mode = spill_mode
        self.name = name or ("formula_ovf" if use_overflow else self._NAMES[spill_mode])

    def reset(self, env):
        sig, flow = env.cfg.signal, env.cfg.flow
        cfg = EngineConfig(startup_loss=flow.startup_loss, alpha=self.alpha, beta=self.beta, max_change=sig.max_change)
        self.engine = GreenSplitController(formula_phases(sig, flow), cfg)
        self.last_decision = None

    def movement_measures(self, env) -> tuple[np.ndarray, np.ndarray]:
        """엔진에 넣을 차로별 (도착, 잔류). spill_mode에 따라 2차로의 넘친 좌회전을 1차로(좌회전)로 옮긴다."""
        return movement_arrays(env.last_measure, env.cfg.flow.left_bay, self.spill_mode)

    def greens(self, env):
        m = env.last_measure
        bay = env.cfg.flow.left_bay
        arr, res = self.movement_measures(env)
        over = [bool(self.use_overflow and bay and i % 4 == 0 and m["queue"][i] >= bay) for i in range(N_LANES)]
        measures = {LANE_LABELS[i]: MovementMeasure(arrivals=float(arr[i]), residual=float(res[i]),
                                                    queue_overflow=over[i])
                    for i in range(N_LANES)}
        d = self.engine.step(measures)
        self.last_decision = d
        return tuple(d.greens[f"P{p + 1}"] for p in range(env.n_phases))


class RandomPolicy(Controller):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def greens(self, env):
        valid = np.flatnonzero(env.action_mask())
        return env.action_to_greens(int(self.rng.choice(valid)))


class PolicyController(Controller):
    """학습한 정책. 평가 때는 확률이 가장 높은 허용 행동을 고른다(sample=False)."""

    def __init__(self, policy, name: str = "rl", sample: bool = False, seed: int = 0):
        self.policy, self.name, self.sample = policy, name, sample
        self.rng = np.random.default_rng(seed)
        self._obs = None

    def observe(self, obs):
        self._obs = obs

    def greens(self, env):
        a = self.policy.act(self._obs, env.action_mask(), sample=self.sample, rng=self.rng)
        return env.action_to_greens(a)
