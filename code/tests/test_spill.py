"""좌회전 차로 넘침(left_bay) 시험."""
import unittest
from dataclasses import replace

from tests import helpers  # noqa: F401

from sigrl.config import EnvConfig
from sigrl.controllers import FixedPlan, FormulaController
from sigrl.env import SignalEnv
from sigrl.evaluate import run_episode


def bay_cfg(n):
    c = EnvConfig()
    return replace(c, flow=replace(c.flow, left_bay=n))


class TestSpill(unittest.TestCase):
    def test_zero_bay_is_unchanged(self):
        a = run_episode(FormulaController(), 21, "left_heavy", EnvConfig())
        b = run_episode(FormulaController(), 21, "left_heavy", bay_cfg(0))
        self.assertEqual(a["total_wait"], b["total_wait"])
        self.assertEqual(b["spilled"], 0)

    def test_vehicles_conserved(self):
        env = SignalEnv(bay_cfg(6))
        env.reset(seed=4, options={"scenario": "left_heavy"})
        done = False
        while not done:
            _, _, term, trunc, info = env.step(0)
            done = term or trunc
            in_queue = sum(len(ln.q) for ln in env.lanes)
            self.assertEqual(env.ep["arrived"], env.ep["departed"] + in_queue)
        self.assertGreater(env.ep["spilled"], 0)

    def test_bay_never_overfilled(self):
        env = SignalEnv(bay_cfg(6))
        env.reset(seed=5, options={"scenario": "left_heavy"})
        for _ in range(10):
            env.step(0)
            for a in range(4):
                self.assertLessEqual(len(env.lanes[a * 4].q), 6)

    def test_short_bay_hurts(self):
        for sc in ("left_heavy", "balanced"):
            w0 = run_episode(FixedPlan(), 7, sc, bay_cfg(0))["total_wait"]
            w6 = run_episode(FixedPlan(), 7, sc, bay_cfg(6))["total_wait"]
            self.assertGreaterEqual(w6, w0, sc)

    def test_spilled_left_blocks_through_lane(self):
        # 동쪽 방면: 좌회전 차로(길이 1대)가 찼고 2차로 맨 앞에 넘친 좌회전 차량, 그 뒤에 직진 차량이 있다.
        # 도착이 없을 때 P1(동서 직진) 녹색에도 2차로 직진은 빠지지 못하고 P2(동서 좌회전)에 좌회전 두 대가 빠진다.
        env = SignalEnv(bay_cfg(1))
        env.reset(seed=0, options={"scenario": "balanced"})
        env.arrivals[:] = 0
        for ln in env.lanes:
            ln.q.clear()
        e1, e2 = env.lanes[4], env.lanes[5]
        e1.q.append((env.t, False))
        e2.q.append((env.t, None))
        e2.q.append((env.t, False))
        env._spill_n[1] = 1
        env.step(0)
        self.assertEqual(len(e1.q), 0)  # 좌회전 두 대 모두 좌회전 차로로 빠짐
        self.assertEqual(list(e2.q), [(e2.q[0][0], False)])  # 직진 차량은 아직 남음(P1 동안 막혀 있었음)
        self.assertGreater(env.ep["blocked_sec"], 0)

    def test_trace_marks_spilled_positions(self):
        # 시각화용 기록(s2): 방면마다 2차로 대기열에서 넘친 좌회전 차량 위치를 비트로 담는다
        env = SignalEnv(bay_cfg(5), record=True)
        env.reset(seed=4, options={"scenario": "left_heavy"})
        for _ in range(6):
            env.step(0)
        last = env.trace["s2"][-1]
        for a in range(4):
            q = list(env.lanes[a * 4 + 1].q)
            want = sum(1 << j for j, v in enumerate(q[:32]) if v[1] is None)
            self.assertEqual(last[a], want)
        self.assertTrue(any(any(row) for row in env.trace["s2"]))

    def test_formula_overflow_same_without_bay(self):
        a = run_episode(FormulaController(), 3, "surge", EnvConfig())
        b = run_episode(FormulaController(use_overflow=True), 3, "surge", EnvConfig())
        self.assertEqual(a["total_wait"], b["total_wait"])


if __name__ == "__main__":
    unittest.main()
