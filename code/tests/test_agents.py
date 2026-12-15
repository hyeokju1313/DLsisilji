"""학습 알고리즘의 계산과 학습 능력을 확인한다."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tests import helpers  # noqa: F401
from sigrl.agents import AlgoConfig, RunningStd, Trainer, discounted_returns, gae, load_policy, ppo_policy_loss
from sigrl.nets import ActorCritic


class ToyEnv:
    """정답 행동이 상태에 따라 달라지는 작은 문제. 관측 [1,0]이면 행동 1, [0,1]이면 행동 2가 보상 1.
    행동 3은 항상 가려져 있다. 강화학습 코드가 상태에 맞는 행동을 배우는지 본다."""

    obs_dim, n_actions, horizon = 2, 4, 6

    def reset(self, seed=None, options=None):
        self.rng = np.random.default_rng(seed)
        self.k = 0
        self._new()
        return self.obs, {}

    def _new(self):
        self.s = int(self.rng.integers(0, 2))
        self.obs = np.array([1.0, 0.0] if self.s == 0 else [0.0, 1.0], dtype=np.float32)

    def action_mask(self):
        return np.array([True, True, True, False])

    def step(self, a):
        assert a != 3, "가려진 행동이 뽑혔다"
        r = 1.0 if a == 1 + self.s else 0.0
        self.k += 1
        self._new()
        done = self.k >= self.horizon
        self.total = getattr(self, "total", 0) + r
        info = {"episode": {"avg_delay": 0.0}} if done else {}
        return self.obs, r, False, done, info


class MathTest(unittest.TestCase):
    def test_discounted_returns(self):
        r = discounted_returns(np.array([1.0, 0.0, 2.0]), 0.5)
        self.assertTrue(np.allclose(r, [1 + 0.25 * 2, 0.5 * 2, 2.0]))

    def test_gae_matches_hand_computation(self):
        r = np.array([1.0, 2.0])
        v = np.array([0.5, 1.0])
        g, lam, last = 0.9, 0.8, 3.0
        d1 = 2.0 + g * last - 1.0
        d0 = 1.0 + g * 1.0 - 0.5
        adv, ret = gae(r, v, last, g, lam)
        self.assertTrue(np.allclose(adv, [d0 + g * lam * d1, d1]))
        self.assertTrue(np.allclose(ret, adv + v))

    def test_gae_lambda_one_is_bootstrapped_return_minus_value(self):
        r = np.array([1.0, -1.0, 0.5])
        v = np.array([0.2, 0.1, -0.3])
        adv, _ = gae(r, v, 2.0, 0.9, 1.0)
        mc = discounted_returns(np.array([1.0, -1.0, 0.5 + 0.9 * 2.0]), 0.9)
        self.assertTrue(np.allclose(adv, mc - v))

    def test_ppo_clip_cuts_gradient_outside_range(self):
        old = torch.zeros(2)
        new = torch.tensor([np.log(1.5), np.log(0.5)], dtype=torch.float32, requires_grad=True)
        adv = torch.tensor([1.0, -1.0])
        loss, frac = ppo_policy_loss(new, old, adv, clip=0.2)
        loss.backward()
        # 이득 방향으로 비가 1.2를 넘었거나(첫째), 손해 방향으로 0.8 아래로 갔으면(둘째) 기울기 0
        self.assertTrue(torch.allclose(new.grad, torch.zeros(2)))
        self.assertEqual(frac, 1.0)

    def test_ppo_clip_keeps_gradient_inside_range(self):
        old = torch.zeros(1)
        new = torch.tensor([np.log(1.1)], dtype=torch.float32, requires_grad=True)
        loss, _ = ppo_policy_loss(new, old, torch.tensor([1.0]), clip=0.2)
        loss.backward()
        self.assertLess(float(new.grad[0]), 0.0)

    def test_no_clip_is_policy_gradient(self):
        logp = torch.tensor([-1.0, -2.0], requires_grad=True)
        loss, _ = ppo_policy_loss(logp, logp.detach(), torch.tensor([2.0, -1.0]), clip=0.0)
        self.assertAlmostEqual(loss.detach().item(), -((-1.0 * 2.0) + (-2.0 * -1.0)) / 2)

    def test_running_std(self):
        rs = RunningStd()
        x = np.random.default_rng(0).normal(3, 2, 1000)
        rs.update(x)
        self.assertAlmostEqual(rs.std, float(x.std()), places=6)

    def test_masked_actions_have_zero_probability(self):
        torch.manual_seed(0)
        net = ActorCritic(5, 6)
        obs = torch.randn(4, 5)
        mask = torch.tensor([[True, False, True, False, False, False]] * 4)
        p = net.dist(obs, mask).probs
        self.assertTrue(torch.all(p[:, ~mask[0]] < 1e-12))
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(4)))
        for _ in range(20):
            a = net.act(obs[0].numpy(), mask[0].numpy(), sample=True, rng=np.random.default_rng(1))
            self.assertIn(a, (0, 2))

    def test_variants_share_common_hyperparameters(self):
        ppo = AlgoConfig("ppo").resolved()
        a2c = AlgoConfig("a2c").resolved()
        rf = AlgoConfig("reinforce").resolved()
        self.assertGreater(ppo.clip, 0)
        self.assertEqual((a2c.clip, a2c.epochs), (0.0, 1))
        self.assertTrue(a2c.use_critic)
        self.assertFalse(rf.use_critic)
        for c in (a2c, rf):
            self.assertEqual((c.lr, c.gamma, c.ent_coef, c.hidden), (ppo.lr, ppo.gamma, ppo.ent_coef, ppo.hidden))


class LearningTest(unittest.TestCase):
    def _train_toy(self, algo, updates):
        torch.manual_seed(0)
        tr = Trainer(ToyEnv(), AlgoConfig(algo=algo, episodes_per_update=16, minibatch=32, lr=3e-3, hidden=32), seed=0)
        for _ in range(updates):
            tr.update(tr.collect(16))
        mask = torch.tensor([[True, True, True, False]] * 2)
        p = tr.model.dist(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), mask).probs.detach()
        return float(p[0, 1]), float(p[1, 2])

    def test_ppo_learns_state_dependent_action(self):
        a, b = self._train_toy("ppo", 25)
        self.assertGreater(a, 0.9)
        self.assertGreater(b, 0.9)

    def test_a2c_learns(self):
        a, b = self._train_toy("a2c", 80)
        self.assertGreater(a, 0.7)
        self.assertGreater(b, 0.7)

    def test_reinforce_learns(self):
        a, b = self._train_toy("reinforce", 80)
        self.assertGreater(a, 0.7)
        self.assertGreater(b, 0.7)


class SaveLoadTest(unittest.TestCase):
    def test_save_and_load_give_same_policy(self):
        from sigrl.env import SignalEnv
        env = SignalEnv()
        tr = Trainer(env, AlgoConfig("ppo"), seed=1)
        obs, _ = env.reset(seed=0, options={"scenario": "balanced"})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            tr.save(path)
            m = load_policy(path)
        o = torch.as_tensor(obs).unsqueeze(0)
        mask = torch.as_tensor(env.action_mask()).unsqueeze(0)
        self.assertTrue(torch.allclose(tr.model.dist(o, mask).probs, m.dist(o, mask).probs))


class TrainCliTest(unittest.TestCase):
    def test_short_training_run_writes_outputs(self):
        from sigrl import train
        with tempfile.TemporaryDirectory() as d:
            for algo in ("ppo", "a2c", "reinforce"):
                out = Path(d) / algo
                train.main(["--algo", algo, "--updates", "2", "--eval-every", "1", "--val-seeds", "1",
                            "--episodes-per-update", "2", "--out", str(out)])
                for f in ("config.json", "train_log.csv", "val_log.csv", "model_best.pt", "model_last.pt"):
                    self.assertTrue((out / f).exists(), (algo, f))
                self.assertEqual(len((out / "val_log.csv").read_text().strip().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
