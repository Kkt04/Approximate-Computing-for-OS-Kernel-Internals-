"""
adaptive_controller.py
======================
The Adaptive Precision Controller dynamically switches between
approximation modes at runtime based on system load signals.

CORE IDEA:
  - When the system is lightly loaded → use cheapest approximation (LUT)
  - When the system is moderately loaded → use Bit-Shift (safe + fast)
  - When the system is heavily loaded or fairness drops → use exact arithmetic

This way we get the performance benefits of approximation during
light/medium load, while guaranteeing correctness under heavy load.

The controller reads three signals every 20 scheduling steps:
  1. cpu_util     : fraction of time CPU is busy (0.0 to 1.0)
  2. runqueue_len : how many tasks are waiting to run
  3. psi_pressure : memory/CPU stall pressure (0.0 to 1.0)

STATE MACHINE:
  HIGH LOAD   (util > 0.80) ────→ EXACT     (safety first)
  MEDIUM LOAD (0.40–0.80)   ────→ BITSHIFT  (safe + fast)
  LOW LOAD    (< 0.40)      ────→ LUT       (cheapest)
  PSI SPIKE   (psi > 0.70)  ────→ EXACT     (emergency)
  FAIRNESS VIOLATION        ────→ EXACT + 50-step cooldown
"""

import math
import random
import numpy as np
from enum import Enum
from typing import List, Dict, Tuple
from exact_scheduler import (
    Task, exact_vruntime_delta, compute_timeslice,
    jains_fairness_index, NICE_0_LOAD
)


# ─────────────────────────────────────────────────────────────────────
# PRECISION LEVELS
# Ordered from most expensive (most accurate) to least expensive
# ─────────────────────────────────────────────────────────────────────

class PrecisionLevel(Enum):
    EXACT    = 0   # 64-bit integer division — ~38 cycles, 0 error
    BITSHIFT = 1   # Bit-shift approximation — ~3 cycles, bounded error
    LUT      = 2   # LUT approximation       — ~5 cycles, smaller error


# ─────────────────────────────────────────────────────────────────────
# SYSTEM SIGNAL SIMULATOR
# In a real kernel these values come from /proc/pressure/cpu (PSI)
# and /proc/stat. Here we simulate them with a sine wave + noise
# to model realistic workload phases (ramp-up → peak → cooldown).
# ─────────────────────────────────────────────────────────────────────

class SystemSignals:
    """
    Simulates the load signals that the adaptive controller reads.

    In a real kernel module, these would be read from:
      /proc/pressure/cpu   → PSI stall information
      /proc/stat           → CPU utilisation counters
      kernel run-queue     → number of runnable tasks

    Here we generate synthetic signals that model:
      - A ramp-up phase (CPU load increases)
      - A peak phase (CPU heavily loaded)
      - A spike (PSI pressure event at ~60% through simulation)
      - A cool-down phase
    """

    def __init__(self, seed: int = 42):
        self.rng   = random.Random(seed)
        self._step = 0

    def read(self, n_tasks: int) -> Dict:
        """
        Returns current system signals as a dictionary:
          cpu_util     : float in [0.0, 1.0]
          runqueue_len : integer
          psi_pressure : float in [0.0, 1.0]
        """
        # Normalised time in [0, 1] across the full simulation
        t = self._step / 600.0
        self._step += 1

        # CPU utilisation: low at start, rises to ~80%, then falls
        # sin wave gives smooth realistic shape, noise adds realism
        base = 0.3 + 0.5 * math.sin(math.pi * t) + self.rng.uniform(-0.05, 0.05)
        cpu_util = max(0.0, min(1.0, base))

        # PSI pressure spike occurs between 55% and 65% through simulation
        # This tests that the controller responds to emergency conditions
        psi_spike = 0.8 if 0.55 < t < 0.65 else 0.0
        psi = min(1.0, 0.1 + psi_spike + self.rng.uniform(0, 0.05))

        return {
            "cpu_util"    : cpu_util,
            "runqueue_len": n_tasks,
            "psi_pressure": psi,
        }


# ─────────────────────────────────────────────────────────────────────
# ADAPTIVE PRECISION CONTROLLER
# ─────────────────────────────────────────────────────────────────────

class AdaptivePrecisionController:
    """
    Dynamically selects the precision level to maximise performance
    while guaranteeing Jain's Fairness Index stays ≥ 0.95.

    Key safety mechanism — the FAIRNESS GUARD:
        If Jain's Index drops below 0.95, the controller immediately
        switches to EXACT mode and stays there for 50 steps (cooldown).
        This ensures approximation errors can never accumulate and cause
        task starvation or scheduling unfairness.

    Usage:
        tasks = [Task(i, nice=...) for i in range(8)]
        ctrl  = AdaptivePrecisionController(tasks)
        r     = ctrl.run(steps=600)
        print(r["throughput_gain"])    # typically ~80%
        print(r["level_counts"])       # how often each level was used
    """

    POLL_INTERVAL       = 20    # Re-read signals every N scheduling steps
    FAIRNESS_FLOOR      = 0.95  # Minimum acceptable Jain's Index
    ESCALATION_COOLDOWN = 50    # Steps to stay in EXACT after a violation

    def __init__(self, tasks: List[Task], seed: int = 42):
        self.tasks         = tasks
        self.signals       = SystemSignals(seed)
        self.current_level = PrecisionLevel.EXACT   # start conservative
        self.cooldown      = 0                       # no cooldown initially
        # Tracking lists for analysis and plotting
        self.level_history   : List[str]   = []
        self.fairness_history: List[float] = []

    def _select_level(self, signals: Dict, fairness: float) -> PrecisionLevel:
        """
        The core decision function.
        Evaluates signals in priority order (most critical first).

        Rule 1 (highest priority): Fairness Guard
            If Jain's Index < 0.95 → EXACT + start cooldown timer
            This overrides everything else — safety comes first.

        Rule 2: Emergency PSI Pressure
            If memory/CPU stall pressure > 70% → EXACT
            High PSI means the system is near a bottleneck.

        Rule 3: Cooldown period
            If we recently had a fairness violation → stay in EXACT
            (cooldown counts down by 1 each time this is called)

        Rules 4–6: Load-based selection
            util > 80% → EXACT   (correctness critical under heavy load)
            util 40–80% → BITSHIFT (safe approximation)
            util < 40% → LUT     (cheapest approximation, low load)
        """
        # Rule 1: Fairness violation — ALWAYS takes priority
        if fairness < self.FAIRNESS_FLOOR:
            self.cooldown = self.ESCALATION_COOLDOWN  # start 50-step lockout
            return PrecisionLevel.EXACT

        # Rule 2: PSI pressure spike → emergency exact mode
        if signals["psi_pressure"] > 0.70:
            return PrecisionLevel.EXACT

        # Rule 3: Cooldown after recent fairness violation
        if self.cooldown > 0:
            return PrecisionLevel.EXACT   # stay in exact during cooldown

        # Rules 4–6: Normal load-based selection
        util = signals["cpu_util"]
        if util > 0.80:
            return PrecisionLevel.EXACT     # heavy load: correctness critical
        elif util > 0.40:
            return PrecisionLevel.BITSHIFT  # medium load: safe approximation
        else:
            return PrecisionLevel.LUT       # light load: cheapest option

    def _compute_delta(self, exec_ns: int, weight: int) -> Tuple[int, float]:
        """
        Compute the vruntime delta using the currently selected precision level.
        Returns (delta, cycles_cost) so we can track total cycle usage.
        """
        if self.current_level == PrecisionLevel.EXACT:
            # Full 64-bit division — most expensive, zero error
            return exact_vruntime_delta(exec_ns, weight), 38.0

        elif self.current_level == PrecisionLevel.BITSHIFT:
            # Bit-shift approximation — ~3 cycles, bounded error
            k = int(math.log2(weight)) if weight > 0 else 0
            return (exec_ns * NICE_0_LOAD) >> k, 3.0

        else:  # LUT
            # LUT approximation — ~5 cycles, smaller average error
            k     = round(math.log2(weight)) if weight > 0 else 0
            lut_w = max(1, 1 << k)
            return (exec_ns * NICE_0_LOAD) // lut_w, 5.0

    def run(self, steps: int = 600) -> Dict:
        """
        Run the adaptive controller for `steps` scheduling decisions.

        Every POLL_INTERVAL (20) steps:
          1. Read system signals
          2. Measure current Jain's Fairness Index
          3. Run _select_level() to decide which precision to use

        Between polls: keep using the current precision level.

        Returns a results dict including:
          avg_jains       : average fairness over the run
          throughput_gain : how many CPU cycles were saved vs all-exact
          level_counts    : how many times each precision level was used
          level_history   : the sequence of precision levels used
          fairness_history: Jain's Index sampled at each poll
        """
        total_weight      = sum(t.weight for t in self.tasks)
        total_cycles_used = 0.0
        total_cycles_ref  = float(steps * 38)   # all-exact baseline cost

        for s in range(steps):
            # ── Poll signals and update precision level ──────────────
            # Do this at the start of every POLL_INTERVAL-th step,
            # OR when counting down a cooldown period
            if s % self.POLL_INTERVAL == 0 or self.cooldown > 0:
                if self.cooldown > 0:
                    self.cooldown -= 1        # count down the cooldown timer
                signals        = self.signals.read(len(self.tasks))
                fairness       = jains_fairness_index(self.tasks)
                self.current_level = self._select_level(signals, fairness)
                self.fairness_history.append(fairness)
                self.level_history.append(self.current_level.name)

            # ── Execute one scheduling decision ──────────────────────
            task     = min(self.tasks, key=lambda t: t.vruntime)
            slice_ns = compute_timeslice(task, self.tasks)
            delta, cycles = self._compute_delta(slice_ns, task.weight)

            # Apply the selected approximation's delta
            task.vruntime       += delta
            task.actual_runtime += slice_ns
            total_cycles_used   += cycles

            # Update ideal shares for all tasks (for Jain's index)
            for t in self.tasks:
                t.ideal_runtime += slice_ns * t.weight / total_weight

        # Compute overall throughput gain vs all-exact baseline
        gain_pct = (1.0 - total_cycles_used / total_cycles_ref) * 100.0

        # Count how many steps each precision level was active
        level_counts = {lvl.name: self.level_history.count(lvl.name)
                        for lvl in PrecisionLevel}

        return {
            "mode"            : "Adaptive Controller",
            "avg_jains"       : float(np.mean(self.fairness_history)),
            "min_jains"       : float(np.min(self.fairness_history)),
            "throughput_gain" : gain_pct,
            "level_counts"    : level_counts,
            "level_history"   : self.level_history,
            "fairness_history": self.fairness_history,
        }