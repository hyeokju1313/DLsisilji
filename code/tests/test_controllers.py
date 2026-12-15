"""비교 기준 제어기와 가져온 산식 엔진을 확인한다."""
import hashlib
import unittest
from pathlib import Path

import numpy as np

from tests import helpers  # noqa: F401
from sigrl.controllers import FixedPlan, FormulaController, RandomPolicy, WebsterTOD, webster_split
from sigrl.config import EnvConfig
from sigrl.env import SignalEnv
from sigrl.evaluate import run_episode, summarize, evaluate
from sigrl.green_split import EngineConfig, GreenSplitController, Movement, MovementMeasure, Phase

ORIGINAL = Path.home() / "Desktop/sisilji_traffic/system/backend/engine/green_split.py"
VENDORED = Path(__file__).resolve().parents[1] / "sigrl/green_split.py"


class VendoredEngineTest(unittest.TestCase):
    @unittest.skipUnless(ORIGINAL.exists(), "원본 저장소가 이 컴퓨터에 없음")
    def test_vendored_file_is_unchanged(self):
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(h(VENDORED), h(ORIGINAL))

    def test_reproduces_design_doc_section_6_6(self):
        # 원본 저장소의 시험(test_green_split.py)과 같은 기술설계서 6.6절 예시
        phases = [
            Phase("P1", (Movement("EW_T", lanes=2),), plan_green=30, min_green=15, max_green=45),
            Phase("P2", (Movement("EW_L", lanes=1),), plan_green=20, min_green=15, max_green=45),
            Phase("P3", (Movement("NS_T", lanes=2),), plan_green=30, min_green=15, max_green=45),
            Phase("P4", (Movement("NS_L", lanes=1),), plan_green=20, min_green=15, max_green=45),
        ]
        m = {"EW_T": MovementMeasure(30, 6), "EW_L": MovementMeasure(8), "NS_T": MovementMeasure(16), "NS_L": MovementMeasure(6)}
        ctl = GreenSplitController(phases, EngineConfig(alpha=0.5, max_change=10))
        self.assertEqual(ctl.step(m).greens, {"P1": 35, "P2": 21, "P3": 26, "P4": 18})
        self.assertEqual(ctl.step(m).greens, {"P1": 38, "P2": 21, "P3": 24, "P4": 17})


class ControllerTest(unittest.TestCase):
    def _greens_over_episode(self, ctl, scenario, seed=0):
        env = SignalEnv()
        env.reset(seed=seed, options={"scenario": scenario})
        ctl.reset(env)
        out = []
        done = False
        while not done:
            g = ctl.greens(env)
            out.append(g)
            *_, done, _ = env.step_greens(g)
        return env, out

    def test_formula_stays_in_bounds_and_follows_demand(self):
        env, gs = self._greens_over_episode(FormulaController(), "ew_3to1")
        for g in gs:
            self.assertEqual(sum(g), env.cfg.signal.total_green)
            for x, (lo, hi) in zip(g, env.bounds):
                self.assertTrue(lo <= x <= hi, (g, env.bounds))
        self.assertGreater(gs[-1][0], env.cfg.signal.plan[0])  # 동서 직진에 더 준다
        self.assertLess(gs[-1][2], env.cfg.signal.plan[2])

    def test_formula_follows_shift(self):
        env, gs = self._greens_over_episode(FormulaController(), "shift")
        self.assertGreater(gs[5][0], gs[5][2])  # 앞쪽은 동서
        self.assertLess(gs[-1][0], gs[-1][2])  # 뒤쪽은 남북

    def test_tod_split(self):
        env, gs = self._greens_over_episode(WebsterTOD(), "balanced")
        self.assertEqual(gs[0], env.cfg.signal.plan)
        env, gs = self._greens_over_episode(WebsterTOD(), "ew_3to1")
        self.assertGreater(gs[0][0], gs[0][2])
        self.assertEqual(len(set(gs)), 1)  # 한 번 정하면 고정

    def test_random_policy_stays_valid(self):
        env, gs = self._greens_over_episode(RandomPolicy(3), "balanced")
        for g in gs:
            for x, (lo, hi) in zip(g, env.bounds):
                self.assertTrue(lo <= x <= hi)

    def test_paired_evaluation_uses_same_traffic(self):
        a = run_episode(FixedPlan(), 900_001, "daily_var")
        b = run_episode(FormulaController(), 900_001, "daily_var")
        self.assertEqual(a["arrived"], b["arrived"])

    def test_giving_green_to_heavy_road_reduces_delay(self):
        # 시뮬레이터가 "붐비는 쪽에 녹색을 더 주면 낫다"를 반영하는지(모형 타당성)
        class Shifted(FixedPlan):
            name = "shifted"

            def greens(self, env):
                return (56, 24, 36, 24)

        fixed = np.mean([run_episode(FixedPlan(), s, "ew_3to1")["avg_delay"] for s in range(5)])
        shifted = np.mean([run_episode(Shifted(), s, "ew_3to1")["avg_delay"] for s in range(5)])
        self.assertLess(shifted, fixed * 0.6)

    def test_summarize_paired_difference(self):
        rows = evaluate({"fixed": FixedPlan, "formula": FormulaController}, ["ew_2to1"], range(3))
        s = summarize(rows)
        self.assertEqual(s["ew_2to1"]["fixed"]["n"], 3)
        self.assertLess(s["ew_2to1"]["formula"]["diff_vs_ref"], 0)


if __name__ == "__main__":
    unittest.main()
