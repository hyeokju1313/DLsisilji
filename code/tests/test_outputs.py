"""학습, 시험 비교, GIF 만들기가 끝까지 도는지 확인한다(아주 작은 학습 결과로)."""
import json
import tempfile
import unittest
from pathlib import Path


from tests import helpers  # noqa: F401
from sigrl import compare, make_gif, train


class OutputPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.runs = root / "runs"
        for algo, seed in (("ppo", 0), ("ppo", 1), ("reinforce", 0), ("reinforce", 1)):
            train.main(["--algo", algo, "--seed", str(seed), "--updates", "2", "--eval-every", "2", "--val-seeds", "1",
                        "--episodes-per-update", "2", "--obs-ema", "--out", str(cls.runs / f"{algo}_s{seed}")])
        cls.results = root / "results"
        compare.main(["--runs", str(cls.runs), "--seeds", "2", "--out", str(cls.results)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_compare_summary(self):
        s = json.loads((self.results / "test_summary.json").read_text())
        t = s["metrics"]["avg_delay"]
        self.assertIn("formula", t)
        self.assertIn("per_train_seed", t["ppo"]["mean"])  # 강화학습은 학습 시드별 값이 남는다
        self.assertEqual(s["n_test_seeds"], 2)

    def test_gif(self):
        out = Path(self.tmp.name) / "a.gif"
        make_gif.main(["--run", str(self.runs / "ppo_s0"), "--scenario", "surge", "--start-cycle", "1", "--cycles", "1",
                       "--step", "40", "--out", str(out)])
        self.assertGreater(out.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
