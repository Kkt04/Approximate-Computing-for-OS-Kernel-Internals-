"""
exact_scheduler.py
==================
This is the BASELINE scheduler — it uses exact 64-bit integer division
exactly like Linux CFS does today. Every other variant is compared against
the results this file produces.

Run this file alone to see a quick demo:
    python exact_scheduler.py
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import List, Dict

# ─────────────────────────────────────────────────────────────────────
# CONSTANTS
# These values are taken directly from the Linux kernel source:
# kernel/sched/fair.c and include/linux/sched/prio.h
# ─────────────────────────────────────────────────────────────────────

NICE_0_LOAD     = 1024       # Weight of a nice=0 task (the reference weight)
SCHED_LATENCY   = 6_000_000  # How often every task should run at least once: 6ms in ns
MIN_GRANULARITY = 750_000    # Smallest allowed time slice: 0.75ms in ns

# Linux maps each nice value to a CPU weight.
# Lower nice value = higher priority = bigger weight = more CPU time.
# Each step of nice is approximately 10% more/less CPU than the previous.
# Source: kernel/sched/core.c  prio_to_weight[]
NICE_TO_WEIGHT = {
    -20:88761, -19:71755, -18:56483, -17:46273, -16:36291,
    -15:29154, -14:23254, -13:18705, -12:14949, -11:11916,
    -10: 9548,  -9: 7620,  -8: 6100,  -7: 4904,  -6: 3906,
     -5: 3121,  -4: 2501,  -3: 1991,  -2: 1586,  -1: 1277,
      0: 1024,   1:  820,   2:  655,   3:  526,   4:  423,
      5:  335,   6:  272,   7:  215,   8:  172,   9:  137,
     10:  110,  11:   87,  12:   70,  13:   56,  14:   45,
     15:   36,  16:   29,  17:   23,  18:   18,  19:   15
}


# ─────────────────────────────────────────────────────────────────────
# TASK DATA MODEL
# Represents one Linux process sitting in the CFS run queue.
# Mirrors the fields of struct sched_entity in the Linux kernel.
# ─────────────────────────────────────────────────────────────────────

@dataclass
class Task:
    """
    One process in the CFS run queue.

    tid            : unique task ID (integer)
    nice           : Linux nice value, range [-20, 19]
    weight         : CPU weight derived from nice (set automatically)
    vruntime       : virtual runtime in nanoseconds — CFS always runs
                     the task with the SMALLEST vruntime next
    actual_runtime : total real CPU time this task has received (ns)
    ideal_runtime  : the proportional share this task SHOULD have received
                     under perfect fairness — used to compute Jain's Index
    """
    tid           : int
    nice          : int
    weight        : int   = 0
    vruntime      : int   = 0
    actual_runtime: int   = 0
    ideal_runtime : float = 0.0

    def __post_init__(self):
        # Automatically set weight from the nice-to-weight table
        # This runs right after __init__ is called
        self.weight = NICE_TO_WEIGHT.get(self.nice, NICE_0_LOAD)


# ─────────────────────────────────────────────────────────────────────
# CORE ARITHMETIC — exact 64-bit division
# This is the function that costs ~38 CPU cycles every scheduling tick.
# This is what AxSched's approximations replace.
# ─────────────────────────────────────────────────────────────────────

def exact_vruntime_delta(exec_ns: int, weight: int) -> int:
    """
    Computes by how much a task's vruntime should increase after
    running for exec_ns nanoseconds.

    Formula : delta = (exec_ns × NICE_0_LOAD) ÷ weight
    Mirrors : calc_delta_fair() in kernel/sched/fair.c
    Cost    : ~38 CPU cycles (integer DIV instruction on x86-64)
    Error   : 0 — this is the exact ground truth

    Why divide by weight?
      A task with weight=2048 (nice=-1) should advance vruntime SLOWER
      than a task with weight=512 (nice=+3), meaning it gets MORE real CPU
      time before being preempted. Dividing by weight achieves this.
    """
    return (exec_ns * NICE_0_LOAD) // weight


def compute_timeslice(task: Task, all_tasks: List[Task]) -> int:
    """
    Decides how long a task runs before being preempted (its time slice).

    Formula : slice = max(MIN_GRAN, latency × task_weight / total_weight)
    Mirrors : sched_slice() in kernel/sched/fair.c

    A high-weight (low nice) task gets a larger slice.
    The slice is always at least MIN_GRANULARITY to prevent
    very low-weight tasks from getting tiny unusable slices.
    """
    total_weight = sum(t.weight for t in all_tasks)
    n            = len(all_tasks)
    # Scale the target latency up when there are many tasks
    # so each task still gets a reasonable minimum slice
    latency = max(SCHED_LATENCY, MIN_GRANULARITY * n)
    raw     = int(latency * task.weight / total_weight)
    return max(MIN_GRANULARITY, raw)


# ─────────────────────────────────────────────────────────────────────
# FAIRNESS METRIC — Jain's Fairness Index
# ─────────────────────────────────────────────────────────────────────

def jains_fairness_index(tasks: List[Task]) -> float:
    """
    Measures how fairly CPU has been distributed among all tasks.

    Formula : J = (Σ xᵢ)² / (n × Σ xᵢ²)
              where xᵢ = actual_runtime[i] / ideal_runtime[i]

    Range   : 1/n (completely unfair) to 1.0 (perfectly fair)
    We require J ≥ 0.95 for any approximation to be considered SAFE.

    Example : 4 tasks each getting exactly their fair share → J = 1.0
              1 task starved, others over-served → J drops toward 0.25
    """
    # Only include tasks that have had a chance to run (ideal > 0)
    ratios = [t.actual_runtime / t.ideal_runtime
              for t in tasks if t.ideal_runtime > 0]
    if not ratios:
        return 1.0
    n   = len(ratios)
    num = sum(ratios) ** 2
    den = n * sum(r ** 2 for r in ratios)
    return num / den if den > 0 else 1.0


# ─────────────────────────────────────────────────────────────────────
# EXACT SCHEDULER — the full simulation
# ─────────────────────────────────────────────────────────────────────

class ExactCFSScheduler:
    """
    Simulates Linux CFS using exact 64-bit arithmetic.
    This is what every Linux system runs today.
    All approximation variants are measured against this.

    Usage:
        tasks = [Task(0, nice=0), Task(1, nice=5), Task(2, nice=-3)]
        sched = ExactCFSScheduler(tasks)
        results = sched.run(steps=600)
        print(results["avg_jains"])   # → ~0.975
    """

    def __init__(self, tasks: List[Task]):
        self.tasks            = tasks
        self.sim_time         = 0      # global wall-clock (ns)
        self.fairness_history : List[float] = []   # sampled every 10 steps
        self.error_history    : List[float] = []   # always 0.0 for exact mode

    def _pick_next(self) -> Task:
        """
        CFS scheduling rule: always run the task with the smallest vruntime.
        In the real kernel this is an O(log n) red-black tree lookup.
        Here we use O(n) min() for simulation simplicity — same result.
        """
        return min(self.tasks, key=lambda t: t.vruntime)

    def _update_ideal_shares(self, slice_ns: int):
        """
        After each scheduling decision, update every task's ideal_runtime.
        ideal_runtime grows proportionally to each task's weight —
        this is what perfect fair-share scheduling would have given them.
        Used later to compute Jain's Fairness Index.
        """
        total_weight = sum(t.weight for t in self.tasks)
        for t in self.tasks:
            t.ideal_runtime += slice_ns * t.weight / total_weight

    def step(self) -> Dict:
        """
        Execute one complete scheduling decision:
          1. Pick the task with minimum vruntime
          2. Compute its time slice
          3. Compute the exact vruntime delta
          4. Apply the delta and advance the clock
          5. Update ideal shares for all tasks
        Returns a log dict for debugging/analysis.
        """
        task     = self._pick_next()
        slice_ns = compute_timeslice(task, self.tasks)
        delta    = exact_vruntime_delta(slice_ns, task.weight)

        # Apply the scheduling decision
        task.vruntime       += delta       # task moves forward in virtual time
        task.actual_runtime += slice_ns    # record real CPU time received
        self.sim_time       += slice_ns    # advance global clock
        self._update_ideal_shares(slice_ns)
        self.error_history.append(0.0)    # exact mode has zero error

        return {
            "tid"      : task.tid,
            "slice_ns" : slice_ns,
            "delta_vrt": delta,
            "error"    : 0.0
        }

    def run(self, steps: int = 600) -> Dict:
        """
        Run the scheduler for `steps` scheduling decisions.
        Samples Jain's Fairness Index every 10 steps.

        Returns a results dictionary with:
          avg_jains        : average Jain's Index over all samples
          min_jains        : worst (lowest) Jain's Index observed
          avg_error        : average approximation error (0 for exact)
          max_error        : maximum approximation error (0 for exact)
          throughput_gain  : CPU cycle savings vs exact (0% — this IS exact)
          fairness_history : list of Jain's values over time
          error_history    : list of per-step errors (all zeros)
        """
        for s in range(steps):
            self.step()
            # Sample fairness every 10 steps to track it over time
            if s % 10 == 0:
                self.fairness_history.append(jains_fairness_index(self.tasks))

        return {
            "mode"            : "Exact (64-bit)",
            "avg_jains"       : float(np.mean(self.fairness_history)),
            "min_jains"       : float(np.min(self.fairness_history)),
            "avg_error"       : 0.0,
            "max_error"       : 0.0,
            "throughput_gain" : 0.0,
            "fairness_history": self.fairness_history,
            "error_history"   : self.error_history,
        }


# ─────────────────────────────────────────────────────────────────────
# QUICK DEMO — run this file directly to see a sample output
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import random
    random.seed(42)

    # Create 5 tasks with varied nice values
    tasks = [Task(i, nice=random.choice(range(-5, 10))) for i in range(5)]

    print("Tasks created:")
    for t in tasks:
        print(f"  Task {t.tid}: nice={t.nice}, weight={t.weight}")

    sched = ExactCFSScheduler(tasks)
    r     = sched.run(steps=300)

    print(f"\nResults after 300 scheduling decisions:")
    print(f"  Average Jain's Fairness Index : {r['avg_jains']:.4f}")
    print(f"  Minimum Jain's Fairness Index : {r['min_jains']:.4f}")
    print(f"  Throughput gain vs exact      : {r['throughput_gain']:.1f}%")