"""관측 지수평균, 행동 방식, 설정 저장·복원을 확인한다."""
import json
import unittest
from dataclasses import asdict

import numpy as np

from tests import helpers  # noqa: F401
from sigrl.config import EnvConfig, env_config_from_dict
from sigrl.env import SignalEnv


class ObsEmaTest(unittest.TestCase):
    def test_ema_matches_formula_definition(self):
        env = SignalEnv(EnvConfig(obs_ema=True))
        self.assertEqual(env.obs_dim, 68)
        obs, _ = env.reset(seed=2, options={"scenario": "surge"})
        sc = env.cfg.obs_scale
        a0 = obs[:16] * sc
        self.assertTrue(np.allclose(obs[48:64] * sc, a0))  # 첫 주기는 그 값 그대로
        obs, *_ = env.step(0)
        a1 = obs[:16] * sc
        self.assertTrue(np.allclose(obs[48:64] * sc, 0.5 * a1 + 0.5 * a0, atol=1e-4))

    def test_ema_does_not_change_traffic(self):
        a, b = SignalEnv(), SignalEnv(EnvConfig(obs_ema=True))
        a.reset(seed=8, options={"scenario": "shift"})
        b.reset(seed=8, options={"scenario": "shift"})
        for _ in range(5):
            _, ra, *_ = a.step(0)
            _, rb, *_ = b.step(0)
            self.assertEqual(ra, rb)


class ActionModeTest(unittest.TestCase):
    def test_target_actions_sum_and_bounds(self):
        env = SignalEnv(EnvConfig(action_mode="target"))
        env.reset(seed=0, options={"scenario": "balanced"})
        self.assertEqual(env.actions[0], ("target", (0, 0, 0, 0)))
        G = env.cfg.signal.total_green
        for a in range(env.n_actions):
            g = env.action_to_greens(a)
            self.assertEqual(sum(g), G)
            inside = all(lo <= x <= hi for x, (lo, hi) in zip(g, env.bounds))
            self.assertEqual(bool(env.action_mask()[a]), inside)
        # 목표 행동은 현재 배분과 관계없이 같은 배분을 낸다(제자리 유지 = 같은 행동 반복)
        a = int(np.flatnonzero(env.action_mask())[5])
        env.step(a)
        self.assertEqual(env.action_to_greens(a), env.greens)

    def test_change_penalty(self):
        env = SignalEnv(EnvConfig(change_penalty=0.1))
        env.reset(seed=0, options={"scenario": "balanced"})
        a = env.actions.index((2, 0, 5))
        _, r, *_, info = env.step(a)
        self.assertAlmostEqual(r, -info["wait"] / env.cfg.reward_scale - 0.1 * 5)
        _, r, *_, info = env.step(0)
        self.assertAlmostEqual(r, -info["wait"] / env.cfg.reward_scale)


class ConfigRoundTripTest(unittest.TestCase):
    def test_json_round_trip(self):
        cfg = EnvConfig(obs_ema=True, obs_noise=0.1)
        back = env_config_from_dict(json.loads(json.dumps(asdict(cfg))))
        self.assertEqual(back, cfg)


if __name__ == "__main__":
    unittest.main()
