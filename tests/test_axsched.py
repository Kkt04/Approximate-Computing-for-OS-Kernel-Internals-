"""
test_axsched.py
===============
Unit tests for all AxSched components.
Run with: python test_axsched.py
Expected: all 16 tests PASS

Each test class covers one module:
  TestExactVruntime      → exact_scheduler.py arithmetic
  TestBitShiftApprox     → BitShiftScheduler correctness
  TestLUTApprox          → LUTScheduler correctness
  TestPolynomialApprox   → PolynomialScheduler (verifies it IS unsafe)
  TestJainsFairnessIndex → fairness metric formula
  TestAdaptiveController → controller state transitions
"""

import sys, os, unittest, random, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from exact_scheduler import (
    Task, ExactCFSScheduler, exact_vruntime_delta,
    compute_timeslice, jains_fairness_index, NICE_TO_WEIGHT, NICE_0_LOAD
)
from approximations  import BitShiftScheduler, LUTScheduler, PolynomialScheduler, _LUT
from adaptive_controller import AdaptivePrecisionController, PrecisionLevel


class TestExactVruntime(unittest.TestCase):

    def test_nice0_task(self):
        """
        A nice=0 task has weight=1024=NICE_0_LOAD.
        Formula: delta = exec_ns × 1024 / 1024 = exec_ns.
        So vruntime advances at exactly the same rate as real time.
        """
        delta = exact_vruntime_delta(1_000_000, 1024)
        self.assertEqual(delta, 1_000_000)

    def test_heavy_task_smaller_delta(self):
        """
        A heavy task (nice=-5, weight=3121) should advance vruntime SLOWER
        than a light task (nice=5, weight=335).
        Slower vruntime = more CPU time = correct priority handling.
        """
        heavy = exact_vruntime_delta(1_000_000, NICE_TO_WEIGHT[-5])
        light = exact_vruntime_delta(1_000_000, NICE_TO_WEIGHT[5])
        self.assertLess(heavy, light)

    def test_proportionality(self):
        """
        Running for 2ms should give exactly double the vruntime of 1ms.
        Verifies the linear relationship between exec_ns and delta.
        """
        d1 = exact_vruntime_delta(1_000_000, 1024)
        d2 = exact_vruntime_delta(2_000_000, 1024)
        self.assertAlmostEqual(d2, 2 * d1, places=0)

    def test_always_positive(self):
        """
        vruntime must always increase. A negative delta would cause a task
        to jump to the front of the queue — a serious scheduler bug.
        """
        for nice in range(-20, 20):
            w = NICE_TO_WEIGHT.get(nice, 1024)
            self.assertGreater(exact_vruntime_delta(1_000_000, w), 0)


class TestBitShiftApprox(unittest.TestCase):

    def test_never_zero(self):
        """Bit-shift delta must be positive for all valid nice values."""
        sched = BitShiftScheduler.__new__(BitShiftScheduler)
        for nice in range(-5, 11):
            w = NICE_TO_WEIGHT.get(nice, 1024)
            self.assertGreater(sched._approx_delta(1_000_000, w), 0,
                               f"Zero delta for nice={nice}")

    def test_error_bounded(self):
        """
        Relative error must be < 1.0 for all nice values.
        Error > 1.0 would mean the approximation is completely wrong.
        """
        sched = BitShiftScheduler.__new__(BitShiftScheduler)
        for nice in range(-10, 10):
            w      = NICE_TO_WEIGHT.get(nice, 1024)
            exact  = exact_vruntime_delta(1_000_000, w)
            approx = sched._approx_delta(1_000_000, w)
            rel    = abs(exact - approx) / exact if exact > 0 else 0
            self.assertLess(rel, 1.0,
                            f"Error {rel:.3f} too large for nice={nice}")

    def test_steady_state_fairness(self):
        """
        The second half of the simulation (steady-state, after warm-up)
        should have Jain's Index ≥ 0.95.
        The first half may dip due to the cold-start transient.
        """
        random.seed(42); np.random.seed(42)
        tasks = [Task(i, random.choice(range(-5, 10))) for i in range(8)]
        r     = BitShiftScheduler(tasks).run(steps=600)
        # Steady-state = second half of simulation
        steady = r["fairness_history"][len(r["fairness_history"]) // 2:]
        avg    = float(np.mean(steady))
        self.assertGreaterEqual(avg, 0.95,
                                f"Steady-state fairness {avg:.4f} < 0.95")


class TestLUTApprox(unittest.TestCase):

    def test_exact_at_power_of_two(self):
        """
        When weight is exactly a power of 2, LUT gives zero error
        because round(log2(1024)) = 10 exactly → divide by 2^10 = 1024.
        """
        sched  = LUTScheduler.__new__(LUTScheduler)
        exact  = exact_vruntime_delta(1_000_000, 1024)
        approx = sched._approx_delta(1_000_000, 1024)
        self.assertEqual(exact, approx)

    def test_lut_size(self):
        """
        The LUT must have exactly 32 entries (one per bit position).
        32 entries × 8 bytes = 256 bytes = well within L1 cache.
        """
        self.assertEqual(len(_LUT), 32)


class TestPolynomialApprox(unittest.TestCase):

    def test_accurate_near_baseline(self):
        """
        Polynomial is accurate when weight = 1024 (the expansion point).
        Error should be < 1% at the exact expansion point.
        """
        sched  = PolynomialScheduler.__new__(PolynomialScheduler)
        exact  = exact_vruntime_delta(1_000_000, 1024)
        approx = sched._approx_delta(1_000_000, 1024)
        rel    = abs(exact - approx) / exact if exact > 0 else 0
        self.assertLess(rel, 0.01)

    def test_inaccurate_far_from_baseline(self):
        """
        Polynomial diverges for extreme weights.
        nice=-10 has weight=9548 (far from expansion point 1024).
        Error should be > 30% — confirming it's unsafe for extreme tasks.
        """
        sched  = PolynomialScheduler.__new__(PolynomialScheduler)
        w      = NICE_TO_WEIGHT[-10]   # 9548 — far from 1024
        exact  = exact_vruntime_delta(1_000_000, w)
        approx = sched._approx_delta(1_000_000, w)
        rel    = abs(exact - approx) / exact if exact > 0 else 0
        self.assertGreater(rel, 0.3)


class TestJainsFairnessIndex(unittest.TestCase):

    def test_perfect_fairness(self):
        """
        When every task gets exactly its ideal share, J = 1.0.
        This is the theoretical maximum fairness.
        """
        tasks = [Task(i, 0) for i in range(4)]
        for t in tasks:
            t.actual_runtime = 1_000_000
            t.ideal_runtime  = 1_000_000
        self.assertAlmostEqual(jains_fairness_index(tasks), 1.0, places=5)

    def test_starved_task(self):
        """
        If one task gets zero CPU while others are served, J drops.
        This simulates what starvation looks like in the fairness metric.
        """
        tasks = [Task(i, 0) for i in range(4)]
        for i, t in enumerate(tasks):
            t.ideal_runtime  = 1_000_000
            t.actual_runtime = 0 if i == 0 else 1_000_000
        self.assertLess(jains_fairness_index(tasks), 0.95)

    def test_range(self):
        """J must always be in [1/n, 1.0] regardless of allocation."""
        random.seed(1)
        tasks = [Task(i, 0) for i in range(5)]
        for t in tasks:
            t.ideal_runtime  = 1_000_000
            t.actual_runtime = random.randint(100_000, 2_000_000)
        j = jains_fairness_index(tasks)
        self.assertGreaterEqual(j, 1/5)
        self.assertLessEqual   (j, 1.0)


class TestAdaptiveController(unittest.TestCase):

    def test_uses_exact_at_some_point(self):
        """
        The controller must use EXACT mode at some point.
        Either the PSI spike or the high-load phase should trigger it.
        """
        random.seed(42)
        tasks = [Task(i, random.choice(range(-5, 10))) for i in range(8)]
        ctrl  = AdaptivePrecisionController(tasks, seed=42)
        r     = ctrl.run(steps=600)
        self.assertIn("EXACT", r["level_counts"])
        self.assertGreater(r["level_counts"]["EXACT"], 0)

    def test_uses_multiple_levels(self):
        """
        The controller should use at least 2 different precision levels
        across a 600-step simulation (the load varies enough to trigger
        transitions between levels).
        """
        random.seed(42)
        tasks  = [Task(i, random.choice(range(-5, 10))) for i in range(8)]
        ctrl   = AdaptivePrecisionController(tasks, seed=42)
        r      = ctrl.run(steps=600)
        active = [k for k, v in r["level_counts"].items() if v > 0]
        self.assertGreaterEqual(len(active), 2,
                                f"Only {len(active)} level used: {active}")


if __name__ == "__main__":
    print("AxSched Unit Tests")
    print("Aryan Soni · Kalash Kumari Thakur · Soniya Malviya")
    print("-" * 55)
    unittest.main(verbosity=2)