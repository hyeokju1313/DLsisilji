"""설정 값끼리 맞는지 확인한다."""
import unittest

import numpy as np

from tests import helpers  # noqa: F401
from sigrl.config import (APPROACHES, LANE_PHASE, N_LANES, PHASE_LANE_IDX, RTOR_BLOCK_PHASE, EnvConfig,
                          SignalConfig, lane_index)
from sigrl.controllers import webster_split


class ConfigTest(unittest.TestCase):
    def test_cycle_and_green_sum(self):
        s = SignalConfig()
        self.assertEqual(s.cycle, 160)
        self.assertEqual(s.lost_time, 20)
        self.assertEqual(s.total_green, 140)
        self.assertEqual(sum(s.plan), s.total_green)

    def test_pedestrian_minimum(self):
        # 보행진입 7초 + 28m / 1.0m/s = 35초를 직진 현시(횡단보도와 함께 켜짐)에 둔다
        s = SignalConfig()
        self.assertEqual(s.ped_min_green, (7 + 28, 0, 7 + 28, 0))

    def test_bounds_contain_plan_and_are_feasible(self):
        s = SignalConfig()
        b = s.bounds()
        for p, (lo, hi) in enumerate(b):
            self.assertLessEqual(lo, s.plan[p])
            self.assertGreaterEqual(hi, s.plan[p])
            self.assertGreaterEqual(lo, max(s.min_green[p], s.ped_min_green[p]))
            self.assertLessEqual(hi, s.max_green[p])
        self.assertLessEqual(sum(lo for lo, _ in b), s.total_green)
        self.assertGreaterEqual(sum(hi for _, hi in b), s.total_green)

    def test_plan_is_webster_split_of_base_demand(self):
        cfg = EnvConfig()
        mean = np.tile(np.asarray(cfg.demand.base_vph), (4, 1))
        self.assertEqual(webster_split(mean, cfg.signal, cfg.flow), cfg.signal.plan)

    def test_every_lane_belongs_to_exactly_one_phase(self):
        seen = sorted(i for idx in PHASE_LANE_IDX for i in idx)
        self.assertEqual(seen, list(range(N_LANES)))
        for a in APPROACHES:
            # 1차로(좌회전)는 좌회전 현시, 2~4차로는 직진 현시
            left_phase = LANE_PHASE[lane_index(a, 1)]
            self.assertIn(left_phase, (1, 3))
            for lane in (2, 3, 4):
                self.assertEqual(LANE_PHASE[lane_index(a, lane)], left_phase - 1)

    def test_rtor_blocked_by_crossing_through_phase(self):
        # 동서 방면 우회전은 남북 직진(P3) 동안, 남북 방면은 동서 직진(P1) 동안 막힌다
        for a in APPROACHES:
            own_through = LANE_PHASE[lane_index(a, 2)]
            self.assertNotEqual(RTOR_BLOCK_PHASE[a], own_through)
            self.assertIn(RTOR_BLOCK_PHASE[a], (0, 2))


if __name__ == "__main__":
    unittest.main()
