"""교통 수요 시나리오와 차량 도착 생성.

수요는 (주기, 방면, 이동류) 별 시간당 교통량(vph)으로 정한다. 방면 순서는 N, E, S, W, 이동류 순서는 L, T, R.
도착은 초마다 포아송 분포로 뽑는다. 도착은 난수 시드와 시나리오로만 정해지므로 같은 시드면 어떤
제어 방식이든 똑같은 차량이 들어온다(짝지은 비교).
"""
from __future__ import annotations

import numpy as np

from .config import DemandConfig

N, E, S, W = 0, 1, 2, 3
EW, NS = [E, W], [N, S]

# 평가용 이름 붙은 시나리오. 방면 간 쏠림(1:1~3:1), 날마다의 변동, 쏠림 방향이 바뀌는 경우를 덮는다.
SCENARIOS = (
    "balanced",  # 네 방면 같은 수요
    "ew_2to1",  # 동서:남북 = 2:1 (총량 유지)
    "ew_3to1",  # 동서:남북 = 3:1 (총량 유지)
    "directional",  # 동쪽 방면만 많음(출근 방향)
    "left_heavy",  # 동서 좌회전이 많음
    "surge",  # 9~16번째 주기에 북쪽 직진·우회전이 1.6배(행사, 사고)
    "shift",  # 앞쪽은 동서가, 뒤쪽은 남북이 많음(쏠림 방향이 바뀜)
    "daily_var",  # 방면·이동류마다 날마다 다른 배율(로그정규, 표준편차 0.25)
)


def _const(mult: np.ndarray, base: np.ndarray, n_cycles: int) -> np.ndarray:
    return np.repeat((base[None, :] * mult)[None], n_cycles, axis=0)


def scenario_rates(name: str, demand: DemandConfig, n_cycles: int, rng: np.random.Generator) -> np.ndarray:
    """이름 붙은 시나리오의 (n_cycles, 4, 3) 교통량(vph)."""
    base = np.asarray(demand.base_vph, dtype=float)
    m = np.ones((4, 3))
    if name == "balanced":
        pass
    elif name == "ew_2to1":
        m[EW] *= 4 / 3
        m[NS] *= 2 / 3
    elif name == "ew_3to1":
        m[EW] *= 1.5
        m[NS] *= 0.5
    elif name == "directional":
        m[E] *= 1.4
        m[W] *= 0.8
    elif name == "left_heavy":
        m[EW, 0] *= 1.7
        m[EW, 1] *= 0.9
    elif name == "surge":
        rates = _const(m, base, n_cycles)
        lo, hi = 8, min(16, n_cycles)
        rates[lo:hi, N, 1:] *= 1.6
        return rates
    elif name == "shift":
        rates = np.empty((n_cycles, 4, 3))
        for k in range(n_cycles):
            # 0~7주기 동서 1.4배, 8~15주기에 선형으로 바뀌고 16주기부터 남북 1.4배
            w = np.clip((k - 8) / 8, 0.0, 1.0)
            ew = 1.4 * (1 - w) + 0.6 * w
            ns = 0.6 * (1 - w) + 1.4 * w
            mk = np.ones((4, 3))
            mk[EW] *= ew
            mk[NS] *= ns
            rates[k] = base[None, :] * mk
        return rates
    elif name == "daily_var":
        m = np.exp(rng.normal(0.0, 0.25, size=(4, 3)))
    else:
        raise ValueError(f"모르는 시나리오: {name}")
    return _const(m, base, n_cycles)


def random_rates(demand: DemandConfig, n_cycles: int, rng: np.random.Generator) -> np.ndarray:
    """학습용 무작위 수요. 평가 시나리오들을 넓게 덮도록 쏠림, 방향, 좌회전 비율, 급증, 쏠림 변화를 섞는다."""
    base = np.asarray(demand.base_vph, dtype=float)
    ratio = float(np.exp(rng.uniform(np.log(0.33), np.log(3.0))))  # 동서/남북 비
    ew, ns = 2 * ratio / (1 + ratio), 2 / (1 + ratio)
    m = np.ones((4, 3)) * rng.uniform(0.8, 1.1)
    m[EW] *= ew
    m[NS] *= ns
    m *= np.exp(rng.normal(0.0, 0.15, size=(4, 1)))  # 방면마다 다름
    m[:, 0] *= rng.uniform(0.7, 1.7, size=4)  # 좌회전 비율
    rates = _const(m, base, n_cycles)
    if rng.random() < 0.3:  # 쏠림 방향이 바뀜
        end_ratio = 1.0 / ratio
        e2, n2 = 2 * end_ratio / (1 + end_ratio), 2 / (1 + end_ratio)
        a, b = sorted(rng.integers(0, n_cycles, size=2))
        for k in range(n_cycles):
            w = 0.0 if k < a else 1.0 if k >= b else (k - a) / max(b - a, 1)
            rates[k, EW] *= (1 - w) + w * e2 / ew
            rates[k, NS] *= (1 - w) + w * n2 / ns
    if rng.random() < 0.35:  # 한 방면 급증
        app = int(rng.integers(0, 4))
        start = int(rng.integers(2, max(3, n_cycles - 6)))
        length = int(rng.integers(4, 11))
        rates[start:start + length, app, 1:] *= rng.uniform(1.3, 1.7)
    return rates


def generate_arrivals(rates: np.ndarray, cycle: int, rng: np.random.Generator) -> np.ndarray:
    """(n_cycles * cycle, 4, 3) 정수 배열. 초마다 이동류별 도착 대수."""
    per_sec = np.repeat(rates / 3600.0, cycle, axis=0)
    return rng.poisson(per_sec).astype(np.int16)
