"""시뮬레이터 규칙과 강화학습 인터페이스를 확인한다."""
import unittest

import numpy as np

from tests import helpers  # noqa: F401
from sigrl.config import (LANE_PHASE, N_LANES, RTOR_BLOCK_PHASE, APPROACHES, EnvConfig, FlowConfig,
                          SignalConfig, lane_index)
from sigrl.demand import SCENARIOS
from sigrl.env import ALL_RED, GREEN, YELLOW, SignalEnv, cycle_schedule


def rates_only(cfg, approach, move_vph, n_cycles=None):
    """한 방면에만 교통량을 준다. move_vph = (좌, 직, 우)."""
    n = n_cycles or cfg.n_cycles
    r = np.zeros((n, 4, 3))
    r[:, APPROACHES.index(approach)] = move_vph
    return r


def random_rollout(env, seed, scenario, policy_seed=0):
    rng = np.random.default_rng(policy_seed)
    obs, info = env.reset(seed=seed, options={"scenario": scenario})
    infos = [info]
    done = False
    while not done:
        a = int(rng.choice(np.flatnonzero(env.action_mask())))
        obs, r, term, trunc, info = env.step(a)
        infos.append(info)
        done = term or trunc
    return infos


class ScheduleTest(unittest.TestCase):
    def test_schedule_lengths_and_order(self):
        greens = (46, 24, 46, 24)
        ph, st, starts, ends = cycle_schedule(greens, 3, 2)
        self.assertEqual(len(ph), 160)
        for p, g in enumerate(greens):
            self.assertEqual(ends[p] - starts[p], g)
            self.assertTrue(all(st[t] == GREEN and ph[t] == p for t in range(starts[p], ends[p])))
            self.assertEqual(st[ends[p]:ends[p] + 3], [YELLOW] * 3)
            self.assertEqual(st[ends[p] + 3:ends[p] + 5], [ALL_RED] * 2)
        self.assertEqual(st.count(GREEN), 140)


class ConservationTest(unittest.TestCase):
    def test_vehicles_are_conserved_every_cycle(self):
        env = SignalEnv()
        for sc in SCENARIOS:
            infos = random_rollout(env, seed=11, scenario=sc)
            arrived = departed = 0
            for info in infos:
                arrived += info["arrived"]
                departed += info["departed"]
                self.assertEqual(arrived - departed, info["queue"], sc)
            self.assertEqual(arrived, int(env.arrivals.sum()), sc)

    def test_wait_equals_sum_of_individual_delays(self):
        env = SignalEnv()
        for sc in ("balanced", "ew_3to1", "surge"):
            random_rollout(env, seed=5, scenario=sc)
            remaining = sum(env.t - at for ln in env.lanes for at, _ in ln.q)
            self.assertEqual(env.ep["wait"], env.ep["delay_sum"] + remaining, sc)

    def test_queues_stay_first_in_first_out(self):
        env = SignalEnv()
        rng = np.random.default_rng(0)
        env.reset(seed=3, options={"scenario": "ew_3to1"})
        done = False
        while not done:
            _, _, _, done, _ = env.step(int(rng.choice(np.flatnonzero(env.action_mask()))))
            for ln in env.lanes:
                times = [at for at, _ in ln.q]
                self.assertEqual(times, sorted(times))


class SignalRuleTest(unittest.TestCase):
    def test_departures_only_on_green_or_legal_right_on_red(self):
        env = SignalEnv(record=True)
        random_rollout(env, seed=21, scenario="directional")
        lane4 = {lane_index(a, 4): a for a in APPROACHES}
        n_rtor = 0
        for (p, st), deps in zip(env.trace["sig"], env.trace["dep"]):
            for i, right in deps:
                on_green = st == GREEN and LANE_PHASE[i] == p
                if on_green:
                    continue
                n_rtor += 1
                self.assertIn(i, lane4, "적색 출발은 4차로만")
                self.assertEqual(right, 1, "적색 출발은 우회전 차량만")
                blocked = st == GREEN and RTOR_BLOCK_PHASE[lane4[i]] == p
                self.assertFalse(blocked, "가까운 횡단보도 보행 녹색에는 적색 우회전 없음")
        self.assertGreater(n_rtor, 0)

    def test_rtor_waits_at_head(self):
        cfg = EnvConfig(n_cycles=3)
        env = SignalEnv(cfg, record=True)
        env.reset(seed=0, options={"rates": rates_only(cfg, "E", (0, 0, 3000))})
        done = False
        while not done:
            _, _, _, done, _ = env.step(0)
        # 적색 우회전 사이 간격은 최소 rtor_wait초
        i = lane_index("E", 4)
        times = [t for t, deps in enumerate(env.trace["dep"])
                 for li, _ in deps if li == i and not (env.trace["sig"][t][1] == GREEN and env.trace["sig"][t][0] == 0)]
        gaps = np.diff(times)
        self.assertTrue(len(times) > 10)
        self.assertGreaterEqual(gaps.min(), cfg.flow.rtor_wait)

    def test_saturated_through_lane_capacity(self):
        # 녹색 g초, 출발 손실 2초, 차두시간 2초면 한 주기에 floor((g-1-2)/2)+1대가 빠진다
        cfg = EnvConfig(n_cycles=4)
        env = SignalEnv(cfg)
        env.reset(seed=0, options={"rates": rates_only(cfg, "E", (0, 20000, 0))})
        for _ in range(3):
            g = env.greens
            env.step(0)
        # 마지막 주기의 차로별 출발 대수는 env 통계를 다시 계산해 확인
        env2 = SignalEnv(cfg)
        env2.reset(seed=0, options={"rates": rates_only(cfg, "E", (0, 20000, 0))})
        stats = env2._run_cycle((46, 24, 46, 24))
        expected = (46 - 1 - 2) // 2 + 1
        for lane in (2, 3, 4):
            self.assertEqual(int(stats["lane_dep"][lane_index("E", lane)]), expected)
        self.assertEqual(int(stats["lane_dep"][lane_index("E", 1)]), 0)

    def test_shared_lane_right_turns_are_slower_on_green(self):
        cfg = EnvConfig(n_cycles=2, flow=FlowConfig(rtor=False))
        env = SignalEnv(cfg)
        env.reset(seed=0, options={"rates": rates_only(cfg, "E", (0, 0, 20000))})
        stats = env._run_cycle((46, 24, 46, 24))
        through_cap = (46 - 1 - 2) // 2 + 1
        right = int(stats["lane_dep"][lane_index("E", 4)])
        self.assertLess(right, through_cap)
        self.assertGreaterEqual(right, int((46 - 2) * 0.75 / 2))

    def test_lane_choice(self):
        cfg = EnvConfig(n_cycles=3)
        env2 = SignalEnv(cfg)
        env2.reset(seed=1, options={"rates": rates_only(cfg, "N", (0, 1200, 0))})
        st = env2._run_cycle((46, 24, 46, 24))
        t_lanes = [int(st["lane_arr"][lane_index("N", l)]) for l in (2, 3, 4)]
        self.assertEqual(int(st["lane_arr"][lane_index("N", 1)]), 0)
        for n in t_lanes:  # 직진은 2~4차로에 고르게 나뉜다(각 20% 이상)
            self.assertGreaterEqual(n, 0.2 * sum(t_lanes), t_lanes)
        env3 = SignalEnv(cfg)
        env3.reset(seed=1, options={"rates": rates_only(cfg, "N", (300, 0, 300))})
        st3 = env3._run_cycle((46, 24, 46, 24))
        self.assertEqual(int(st3["lane_arr"][lane_index("N", 2)]) + int(st3["lane_arr"][lane_index("N", 3)]), 0)
        self.assertGreater(int(st3["lane_arr"][lane_index("N", 1)]), 0)
        self.assertGreater(int(st3["lane_arr"][lane_index("N", 4)]), 0)


class InterfaceTest(unittest.TestCase):
    def test_same_seed_same_arrivals_regardless_of_actions(self):
        env = SignalEnv()
        env.reset(seed=42, options={"scenario": "daily_var"})
        a1 = env.arrivals.copy()
        random_rollout(env, seed=42, scenario="daily_var", policy_seed=9)
        self.assertTrue(np.array_equal(a1, env.arrivals))
        env.reset(seed=43, options={"scenario": "daily_var"})
        self.assertFalse(np.array_equal(a1, env.arrivals))

    def test_same_seed_same_trajectory(self):
        r1 = [i["wait"] for i in random_rollout(SignalEnv(), 7, "surge", 3)]
        r2 = [i["wait"] for i in random_rollout(SignalEnv(), 7, "surge", 3)]
        self.assertEqual(r1, r2)

    def test_action_mask_keeps_bounds_and_sum(self):
        env = SignalEnv()
        env.reset(seed=0, options={"scenario": "balanced"})
        rng = np.random.default_rng(1)
        G = env.cfg.signal.total_green
        for _ in range(env.cfg.n_cycles - 1):
            mask = env.action_mask()
            self.assertTrue(mask[0])
            for a in range(env.n_actions):
                g = env.action_to_greens(a)
                inside = all(lo <= x <= hi for x, (lo, hi) in zip(g, env.bounds))
                self.assertEqual(bool(mask[a]), inside)
                self.assertEqual(sum(g), G)
            env.step(int(rng.choice(np.flatnonzero(mask))))

    def test_invalid_action_and_overrun_raise(self):
        env = SignalEnv(EnvConfig(n_cycles=2))
        env.reset(seed=0, options={"scenario": "balanced"})
        obs, r, term, trunc, info = env.step(0)
        self.assertTrue(trunc)
        self.assertIn("episode", info)
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=0, options={"scenario": "balanced"})
        with self.assertRaises(ValueError):
            env.step_greens((100, 10, 20, 10))

    def test_mask_blocks_moves_past_bounds(self):
        env = SignalEnv()
        env.reset(seed=0, options={"scenario": "balanced"})
        # P3에서 P1로 5초씩 두 번 옮기면 P1이 상한(56)에 닿는다
        a = env.actions.index((2, 0, 5))
        env.step(a)
        env.step(a)
        self.assertEqual(env.greens[0], 56)
        self.assertFalse(env.action_mask()[a])
        with self.assertRaises(ValueError):
            env.step(a)

    def test_observation_shape_and_reward(self):
        env = SignalEnv()
        obs, _ = env.reset(seed=0, options={"scenario": "balanced"})
        self.assertEqual(obs.shape, (env.obs_dim,))
        self.assertEqual(env.obs_dim, 52)
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(np.allclose(obs[-4:], 0.0))  # 현행 계획에서 녹색 편차 0
        obs, r, *_ , info = env.step(0)
        self.assertAlmostEqual(r, -info["wait"] / env.cfg.reward_scale)

    def test_measurement_noise_changes_obs_not_traffic(self):
        clean, noisy = SignalEnv(), SignalEnv(EnvConfig(obs_noise=0.2))
        o1, _ = clean.reset(seed=4, options={"scenario": "balanced"})
        o2, _ = noisy.reset(seed=4, options={"scenario": "balanced"})
        self.assertTrue(np.array_equal(clean.arrivals, noisy.arrivals))
        self.assertFalse(np.allclose(o1, o2))
        self.assertTrue(np.all(o2 >= -1.0))

    def test_other_cycle_lengths_are_consistent(self):
        # 140초·180초 시나리오를 나중에 만들 때 필요한 조건: 주기만 바꿔도 환경이 돈다
        for cycle, plan in ((140, (39, 21, 39, 21)), (180, (53, 27, 53, 27))):
            sig = SignalConfig(cycle=cycle, plan=plan)
            env = SignalEnv(EnvConfig(signal=sig))
            env.reset(seed=0, options={"scenario": "balanced"})
            _, _, _, _, info = env.step(0)
            self.assertEqual(env.t, 2 * cycle)


if __name__ == "__main__":
    unittest.main()
