"""평가: 여러 제어기를 같은 시드(같은 차량 도착)로 돌려 짝지어 비교한다.

학습한 정책은 controllers.PolicyController가 eval() 모드의 신경망으로 행동만 고른다(ActorCritic.act는 no_grad).
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .env import SignalEnv

METRICS = ("avg_delay", "worst_approach_delay", "end_queue", "max_queue", "residual_ratio")


def run_episode(controller, seed: int, scenario: str, cfg: EnvConfig | None = None, record: bool = False):
    """제어기 하나로 에피소드 하나(25주기)를 돌리고 지표를 돌려준다. 지표의 주 값은 차량당 평균 대기(avg_delay)다."""
    env = SignalEnv(cfg, record=record)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    controller.reset(env)
    if hasattr(controller, "observe"):
        controller.observe(obs)
    done = False
    info = {}
    while not done:
        g = controller.greens(env)
        obs, _, term, trunc, info = env.step_greens(g)
        if hasattr(controller, "observe"):
            controller.observe(obs)
        done = term or trunc
    m = dict(info["episode"])
    m.update(scenario=scenario, seed=seed, controller=controller.name)
    return (m, env) if record else m


def evaluate(controllers: dict, scenarios, seeds, cfg: EnvConfig | None = None) -> list[dict]:
    """controllers: 이름 -> 인자 없이 새 제어기를 만드는 함수."""
    rows = []
    for sc in scenarios:
        for s in seeds:
            for name, make in controllers.items():
                m = run_episode(make(), s, sc, cfg)
                m["controller"] = name
                rows.append(m)
    return rows


def _t975(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}
    keys = sorted(table)
    for k in keys:
        if df <= k:
            return table[k]
    return 1.96


def mean_ci(x) -> tuple[float, float]:
    """평균과 95% 신뢰구간 반폭(t 분포)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), _t975(len(x) - 1) * float(x.std(ddof=1)) / math.sqrt(len(x))


def summarize(rows: list[dict], metric: str = "avg_delay", reference: str = "fixed") -> dict:
    """시나리오 x 제어기 평균과 95% 신뢰구간, 기준 대비 짝지은 차이(같은 시드끼리 뺀 값)."""
    out: dict = {}
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    names = list(dict.fromkeys(r["controller"] for r in rows))
    for sc in scenarios:
        by = {n: {r["seed"]: r[metric] for r in rows if r["scenario"] == sc and r["controller"] == n} for n in names}
        out[sc] = {}
        for n in names:
            mean, ci = mean_ci(list(by[n].values()))
            entry = {"mean": mean, "ci95": ci, "n": len(by[n])}
            if reference in by and n != reference:
                common = sorted(set(by[n]) & set(by[reference]))
                d = [by[n][s] - by[reference][s] for s in common]
                dm, dci = mean_ci(d)
                entry.update(diff_vs_ref=dm, diff_ci95=dci)
            out[sc][n] = entry
    return out
