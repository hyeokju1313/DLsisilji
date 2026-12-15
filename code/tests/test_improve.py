"""개선 실험용 선택지(산식 제안 관측, 산식 보정 행동, 관측 정규화, 학습률 감소) 시험."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests import helpers  # noqa: F401

import numpy as np
import torch

from sigrl.agents import AlgoConfig, Trainer, load_policy
from sigrl.config import EnvConfig
from sigrl.controllers import FormulaController, PolicyController, RandomPolicy
from sigrl.env import SignalEnv
from sigrl.evaluate import run_episode
from sigrl.nets import ActorCritic


class Always(PolicyController):
    """항상 같은 행동을 고르는 제어기(시험용)."""

    def __init__(self, a=0):
        super().__init__(None, "always")
        self.a = a

    def greens(self, env):
        return env.action_to_greens(self.a)


class TestHint(unittest.TestCase):
    def test_obs_dim(self):
        env = SignalEnv(EnvConfig(obs_ema=True, obs_hint=True))
        obs, _ = env.reset(seed=1, options={"scenario": "balanced"})
        self.assertEqual(env.obs_dim, 4 * 16 + 4 + 8)
        self.assertEqual(obs.shape, (env.obs_dim,))

    def test_hint_equals_formula_first_decision(self):
        cfg = EnvConfig(obs_hint=True)
        env = SignalEnv(cfg)
        env.reset(seed=3, options={"scenario": "ew_3to1"})
        f = FormulaController()
        f.reset(env)
        self.assertEqual(env.hint_next, f.greens(env))

    def test_hint_does_not_change_traffic(self):
        # 관측만 늘었을 뿐 같은 녹색이면 대기가 같아야 한다
        a = run_episode(FormulaController(), 11, "surge", EnvConfig())
        b = run_episode(FormulaController(), 11, "surge", EnvConfig(obs_hint=True))
        self.assertEqual(a["total_wait"], b["total_wait"])


class TestResidual(unittest.TestCase):
    def test_requires_hint(self):
        with self.assertRaises(ValueError):
            SignalEnv(EnvConfig(action_mode="residual"))

    def test_action0_is_formula(self):
        cfg = EnvConfig(obs_ema=True, obs_hint=True, action_mode="residual")
        for sc, seed in (("surge", 5), ("shift", 6), ("directional", 7)):
            a = run_episode(Always(0), seed, sc, cfg)
            b = run_episode(FormulaController(), seed, sc, EnvConfig())
            self.assertEqual(a["total_wait"], b["total_wait"], sc)

    def test_random_corrections_stay_in_bounds(self):
        cfg = EnvConfig(obs_hint=True, action_mode="residual")
        env = SignalEnv(cfg)
        rng = np.random.default_rng(0)
        env.reset(seed=8, options={"scenario": "random"})
        done = False
        while not done:
            mask = env.action_mask()
            a = int(rng.choice(np.flatnonzero(mask)))
            g = env.action_to_greens(a)
            env.check_greens(g, within_bounds=True)
            _, _, term, trunc, _ = env.step(a)
            done = term or trunc


class TestObsNorm(unittest.TestCase):
    def test_running_stats_match_numpy(self):
        m = ActorCritic(5, 3, 16, obs_norm=True)
        rng = np.random.default_rng(0)
        chunks = [rng.normal(3, 2, size=(n, 5)).astype(np.float32) for n in (7, 50, 13)]
        for c in chunks:
            m.update_obs_stats(torch.as_tensor(c))
        allx = np.concatenate(chunks)
        np.testing.assert_allclose(m.obs_mean.numpy(), allx.mean(0), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(m.obs_var.numpy(), allx.var(0), rtol=1e-3, atol=1e-3)

    def test_save_load_roundtrip(self):
        env = SignalEnv(EnvConfig(obs_ema=True))
        tr = Trainer(env, AlgoConfig(algo="ppo", obs_norm=True, episodes_per_update=2, minibatch=16, epochs=1), seed=0)
        tr.update(tr.collect(2))
        self.assertGreater(float(tr.model.obs_count), 1.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            tr.save(p)
            m2 = load_policy(p)
        obs, _ = env.reset(seed=2, options={"scenario": "balanced"})
        mask = env.action_mask()
        o = torch.as_tensor(obs).unsqueeze(0)
        mk = torch.as_tensor(mask).unsqueeze(0)
        tr.model.eval()
        torch.testing.assert_close(tr.model.dist(o, mk).probs, m2.dist(o, mk).probs)

    def test_old_checkpoint_loads(self):
        p = Path(helpers.ROOT) / "runs" / "final8_base" / "ppo_s0" / "model_best.pt"  # 함께 낸 최종 가중치
        if not p.exists():
            self.skipTest("최종 가중치 없음")
        m = load_policy(p)
        self.assertFalse(m.obs_norm)
        self.assertEqual((m.obs_dim, m.n_actions), (76, 25))
        self.assertFalse(m.training)  # 평가용으로 eval() 모드


class TestAblationFlags(unittest.TestCase):
    def test_ppo_keeps_overrides_a2c_resets(self):
        self.assertEqual(AlgoConfig(algo="ppo", clip=0.0, epochs=1).resolved().clip, 0.0)
        self.assertEqual(AlgoConfig(algo="ppo", clip=0.0, epochs=1).resolved().epochs, 1)
        r = AlgoConfig(algo="a2c", clip=0.3, epochs=5).resolved()
        self.assertEqual((r.clip, r.epochs, r.minibatch), (0.0, 1, 0))

    def test_train_cli_passes_flags(self):
        import json
        from sigrl import train
        with tempfile.TemporaryDirectory() as d:
            train.main(["--algo", "ppo", "--updates", "1", "--eval-every", "1", "--val-seeds", "1", "--clip", "0",
                        "--epochs", "1", "--gamma", "0.6", "--out", d])
            meta = json.loads((Path(d) / "config.json").read_text())
        self.assertEqual((meta["algo"]["clip"], meta["algo"]["epochs"], meta["algo"]["gamma"]), (0.0, 1, 0.6))


class TestLrAnneal(unittest.TestCase):
    def test_linear_decay(self):
        env = SignalEnv(EnvConfig())
        tr = Trainer(env, AlgoConfig(lr=1e-3, lr_anneal=True), seed=0)
        tr.set_progress(0.5)
        self.assertAlmostEqual(tr.opt.param_groups[0]["lr"], 5e-4)
        tr2 = Trainer(env, AlgoConfig(lr=1e-3), seed=0)
        tr2.set_progress(0.5)
        self.assertAlmostEqual(tr2.opt.param_groups[0]["lr"], 1e-3)


if __name__ == "__main__":
    unittest.main()
