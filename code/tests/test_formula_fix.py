"""산식의 측정 방식 보정(FormulaController.spill_mode) 시험."""
import unittest
from dataclasses import replace

from tests import helpers  # noqa: F401

from sigrl.compare import baseline
from sigrl.config import EnvConfig, LANES_PER_APPROACH
from sigrl.controllers import FormulaController
from sigrl.env import SignalEnv
from sigrl.evaluate import run_episode


def bay_cfg(n):
    c = EnvConfig()
    return replace(c, flow=replace(c.flow, left_bay=n))


def greens_seq(ctrl, seed, scenario, cfg):
    env = SignalEnv(cfg)
    env.reset(seed=seed, options={"scenario": scenario})
    ctrl.reset(env)
    out, done = [], False
    while not done:
        g = ctrl.greens(env)
        out.append(g)
        _, _, term, trunc, _ = env.step_greens(g)
        done = term or trunc
    return out


class TestFormulaFix(unittest.TestCase):
    def test_modes_equal_without_spill(self):
        # 넘침이 없으면(left_bay 0) 세 측정 방식이 같은 녹색을 낸다
        for sc in ("left_heavy", "surge"):
            ref = greens_seq(FormulaController(), 3, sc, EnvConfig())
            for mode in ("move", "est"):
                self.assertEqual(greens_seq(FormulaController(spill_mode=mode), 3, sc, EnvConfig()), ref)

    def test_move_counts_all_left_arrivals(self):
        # 이동류 기준이면 좌회전 도착 = 그 주기에 생긴 좌회전 차량 전부(넘쳐서 2차로에 선 차량 포함)
        cfg = bay_cfg(8)
        env = SignalEnv(cfg)
        env.reset(seed=11, options={"scenario": "left_heavy"})
        ctrl = FormulaController(spill_mode="move")
        ctrl.reset(env)
        C = cfg.signal.cycle
        spilled_seen = False
        for _ in range(12):
            arr, res = ctrl.movement_measures(env)
            gen = env.arrivals[env.t - C:env.t]
            for a in range(4):
                b = a * LANES_PER_APPROACH
                self.assertEqual(arr[b], gen[:, a, 0].sum())
                self.assertGreaterEqual(arr[b + 1], 0)
                self.assertGreaterEqual(res[b + 1], 0)
            spilled_seen |= bool(env.last_measure["spill_arr"].sum())
            env.step_greens(ctrl.greens(env))
        self.assertTrue(spilled_seen)

    def test_est_nonnegative_and_moves_toward_left(self):
        cfg = bay_cfg(8)
        env = SignalEnv(cfg)
        env.reset(seed=12, options={"scenario": "left_heavy"})
        lane, est = FormulaController(), FormulaController(spill_mode="est")
        lane.reset(env)
        est.reset(env)
        for _ in range(12):
            a0, r0 = lane.movement_measures(env)
            a1, r1 = est.movement_measures(env)
            self.assertTrue((a1 >= 0).all() and (r1 >= 0).all())
            self.assertAlmostEqual(a0.sum(), a1.sum())  # 도착은 차로 사이로 옮기기만 한다
            for b in range(0, 16, LANES_PER_APPROACH):
                self.assertGreaterEqual(a1[b], a0[b])
                self.assertGreaterEqual(r1[b], r0[b])
            env.step_greens(est.greens(env))

    def test_spill_fix_helps(self):
        # 넘침이 심한 시나리오에서 이동류 기준 산식이 기존 산식보다 짧아야 한다(보정의 목적)
        cfg = bay_cfg(12)
        old = run_episode(FormulaController(), 700000, "ew_3to1", cfg)["avg_delay"]
        new = run_episode(FormulaController(spill_mode="move"), 700000, "ew_3to1", cfg)["avg_delay"]
        self.assertLess(new, old)

    def test_baseline_names(self):
        c = baseline("formula_mv_a0.75_b1")()
        self.assertEqual((c.name, c.spill_mode, c.alpha, c.beta), ("formula_mv_a0.75_b1", "move", 0.75, 1.0))
        self.assertEqual(baseline("formula_a1_b0.25")().spill_mode, "lane")
        self.assertEqual(baseline("formula_est")().name, "formula_est")
        with self.assertRaises(KeyError):
            baseline("formula_xx")
        with self.assertRaises(ValueError):
            FormulaController(spill_mode="nope")


class TestHintMatchesFormula(unittest.TestCase):
    """보정 행동 0(산식 그대로)만 고르면 같은 설정의 산식 제어기와 같은 에피소드가 나와야 한다."""

    def _check(self, cfg, ctrl, scenario, seed=700002):
        env = SignalEnv(cfg)
        env.reset(seed=seed, options={"scenario": scenario})
        done = False
        while not done:
            _, _, term, trunc, info = env.step(0)
            done = term or trunc
        ref = run_episode(ctrl, seed, scenario, replace(cfg, action_mode="move", obs_hint=False))
        self.assertEqual(info["episode"]["total_wait"], ref["total_wait"])
        self.assertEqual(info["episode"]["avg_delay"], ref["avg_delay"])

    def test_est_tuned(self):
        cfg = replace(bay_cfg(12), obs_hint=True, action_mode="residual", hint_alpha=0.75, hint_beta=0.15,
                      hint_spill_mode="est")
        self._check(cfg, FormulaController(alpha=0.75, beta=0.15, spill_mode="est"), "left_heavy")

    def test_move_tuned(self):
        cfg = replace(bay_cfg(12), obs_hint=True, action_mode="residual", hint_alpha=0.75, hint_beta=1.0,
                      hint_spill_mode="move")
        self._check(cfg, FormulaController(alpha=0.75, beta=1.0, spill_mode="move"), "ew_3to1")

    def test_lane_tuned_base(self):
        cfg = replace(EnvConfig(), obs_hint=True, action_mode="residual", hint_alpha=1.0, hint_beta=0.25)
        self._check(cfg, FormulaController(alpha=1.0, beta=0.25), "surge")

    def test_old_default_unchanged(self):
        cfg = replace(EnvConfig(), obs_hint=True, action_mode="residual")
        self._check(cfg, FormulaController(), "shift")


if __name__ == "__main__":
    unittest.main()
