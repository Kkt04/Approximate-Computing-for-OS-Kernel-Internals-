"""
comparator.py
=============
THE MAIN RUNNER. Run this file to execute all experiments
and generate all result graphs.

HOW TO RUN:
    cd AxSched_Project/src
    python comparator.py

WHAT IT DOES:
    Runs 4 experiments:
      1. Main comparison — all 4 variants, 8 tasks, 600 steps
      2. Epsilon sweep  — how aggressive can Bit-Shift safely be?
      3. Scalability    — does fairness hold as task count grows?
      4. Adaptive ctrl  — how does the controller perform end-to-end?

    Then generates a 9-panel result dashboard saved to ../results/

AUTHORS: Aryan Soni (230049), Kalash Kumari Thakur (230136), Soniya Malviya (230159)
"""

import sys, os, math, random
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (saves to file, no GUI needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

# ── Make sure all our modules are importable ─────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from exact_scheduler     import Task, NICE_TO_WEIGHT, jains_fairness_index
from approximations      import BitShiftScheduler, LUTScheduler, PolynomialScheduler
from exact_scheduler     import ExactCFSScheduler
from adaptive_controller import AdaptivePrecisionController

# ── Where to save result graphs ───────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Colour palette for all charts ─────────────────────────────────────
BG     = "#0D1B2A"   # dark navy background
PANEL  = "#131F2E"   # slightly lighter panel background
COLORS = {
    "Exact (64-bit)": "#2196F3",   # blue
    "Bit-Shift"     : "#4CAF50",   # green
    "LUT"           : "#FF9800",   # orange
    "Polynomial"    : "#9C27B0",   # purple
}
TITLE_KW = dict(color="white",   fontsize=12, fontweight="bold", pad=10)
LABEL_KW = dict(color="#CCCCCC", fontsize=10)
GRID_KW  = dict(color="#2A3A4A", linestyle="--", alpha=0.5)
LEG_KW   = dict(fontsize=8, facecolor="#1A2A3A", labelcolor="white")


# ─────────────────────────────────────────────────────────────────────
# TASK FACTORY
# Creates a set of tasks with randomised nice values.
# Using a fixed seed ensures all variants see identical tasks.
# ─────────────────────────────────────────────────────────────────────

def make_tasks(n: int, seed: int = 42) -> list:
    """
    Create n tasks with random nice values in [-5, +10].
    Fixed seed means every variant gets the exact same tasks,
    so any differences in results are due to the arithmetic,
    not the task set.
    """
    random.seed(seed)
    np.random.seed(seed)
    nices = random.choices(list(range(-5, 11)), k=n)
    return [Task(tid=i, nice=nv) for i, nv in enumerate(nices)]


# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT 1 — All four variants side by side
# ─────────────────────────────────────────────────────────────────────

def run_main_experiment(n_tasks=8, steps=600) -> dict:
    """
    Runs Exact, Bit-Shift, LUT, and Polynomial with identical task sets.
    This is the primary comparison and the source of Table III in the report.

    Returns: dict keyed by variant name → results dict from .run()
    """
    print(f"\n[1] Main experiment: {n_tasks} tasks, {steps} steps")
    results    = {}
    schedulers = {
        "Exact (64-bit)": lambda t: ExactCFSScheduler(t),
        "Bit-Shift"     : lambda t: BitShiftScheduler(t),
        "LUT"           : lambda t: LUTScheduler(t),
        "Polynomial"    : lambda t: PolynomialScheduler(t),
    }
    for name, factory in schedulers.items():
        tasks = make_tasks(n_tasks)   # fresh identical task set per variant
        r     = factory(tasks).run(steps)
        results[name] = r
        safe  = "✓ SAFE" if r["avg_jains"] >= 0.95 else "✗ UNSAFE"
        print(f"  {name:22s}: Jain={r['avg_jains']:.4f}  "
              f"err={r['avg_error']:.4f}  gain={r['throughput_gain']:.1f}%  {safe}")
    return results


# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT 2 — Epsilon sweep
# ─────────────────────────────────────────────────────────────────────

def run_epsilon_sweep(n_tasks=6, steps=400) -> list:
    """
    Tests how aggressive the Bit-Shift approximation can be before
    fairness breaks. We add 0 to 6 extra shift bits and measure fairness.

    extra_shift=0 : standard Bit-Shift (k = floor(log2(weight)))
    extra_shift=1 : shift one more bit (double the error)
    extra_shift=6 : very aggressive (64× more error than standard)

    This establishes the formal ε safety boundary:
    'the maximum error before fairness breaks is extra_shift=0'

    Returns: list of tuples (extra_shift, avg_jains, avg_error)
    """
    print(f"\n[2] Epsilon sweep: {n_tasks} tasks, {steps} steps")
    results = []
    for extra_shift in range(7):

        # Build a custom Bit-Shift variant with extra aggressiveness
        class AggressiveBS(BitShiftScheduler):
            def _approx_delta(self, exec_ns, weight):
                # Subtract extra_shift from k to make the shift more aggressive
                # (shifting more bits = dividing by a larger power of 2 = more error)
                k = max(0, int(math.log2(weight)) - extra_shift) if weight > 0 else 0
                return (exec_ns * 1024) >> k

        tasks = make_tasks(n_tasks, seed=7)   # different seed for variety
        r     = AggressiveBS(tasks).run(steps)
        safe  = "SAFE" if r["avg_jains"] >= 0.95 else "UNSAFE"
        print(f"  extra_shift={extra_shift}: Jain={r['avg_jains']:.4f}  "
              f"err={r['avg_error']:.4f}  [{safe}]")
        results.append((extra_shift, r["avg_jains"], r["avg_error"]))
    return results


# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT 3 — Scalability test
# ─────────────────────────────────────────────────────────────────────

def run_scalability(steps=400) -> tuple:
    """
    Tests whether Bit-Shift remains safe as the number of tasks grows.
    If fairness degrades significantly at high task counts, the ε budget
    must be tightened for high-concurrency workloads.

    Returns: (task_counts, exact_jains_list, bitshift_jains_list)
    """
    print(f"\n[3] Scalability test: 2–18 tasks, {steps} steps")
    counts, exact_j, bshift_j = [], [], []
    for n in [2, 4, 6, 8, 10, 14, 18]:
        # Same seed for both — ensures identical task sets for fair comparison
        te = make_tasks(n, seed=1)
        tb = make_tasks(n, seed=1)
        re = ExactCFSScheduler(te).run(steps)
        rb = BitShiftScheduler(tb).run(steps)
        counts.append(n)
        exact_j.append(re["avg_jains"])
        bshift_j.append(rb["avg_jains"])
        print(f"  n={n:2d}: Exact={re['avg_jains']:.4f}  "
              f"BitShift={rb['avg_jains']:.4f}  "
              f"gap={re['avg_jains']-rb['avg_jains']:.4f}")
    return counts, exact_j, bshift_j


# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT 4 — Adaptive controller end-to-end
# ─────────────────────────────────────────────────────────────────────

def run_adaptive(n_tasks=8, steps=600) -> dict:
    """
    Runs the full adaptive precision controller and returns its results.
    This tests the complete AxSched system as it would run in production.
    """
    print(f"\n[4] Adaptive controller: {n_tasks} tasks, {steps} steps")
    tasks = make_tasks(n_tasks, seed=42)
    ctrl  = AdaptivePrecisionController(tasks, seed=42)
    r     = ctrl.run(steps)
    print(f"  Avg Jain's: {r['avg_jains']:.4f}  "
          f"Throughput gain: {r['throughput_gain']:.1f}%")
    print(f"  Level usage: {r['level_counts']}")
    return r


# ─────────────────────────────────────────────────────────────────────
# PLOTTING — 9-panel master results dashboard
# ─────────────────────────────────────────────────────────────────────

def plot_dashboard(results, eps_data, scale_data, adaptive):
    """
    Creates the 9-panel result dashboard and saves it as a PNG.
    This is Figure 1 in the IEEE report.

    Panel layout:
      [Fairness over time] [Error distribution] [Throughput gain]
      [Fairness-error scatter] [Epsilon sweep] [Scalability]
      [Summary table] [Error over time] [Complexity chart]
    """
    fig = plt.figure(figsize=(22, 15))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "AxSched — Phase 2 Simulation Results\n"
        "Aryan Soni (230049)  ·  Kalash Kumari Thakur (230136)  ·  Soniya Malviya (230159)",
        color="white", fontsize=14, fontweight="bold", y=0.99
    )
    gs     = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.33)
    step_x = list(range(0, 61 * 10, 10))   # x-axis values for fairness history

    # ── Panel 1: Jain's Fairness Index over time ──────────────────────
    # Shows how fairness evolves across all 600 scheduling steps.
    # The red dashed line at 0.95 is the safety threshold.
    ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor(PANEL)
    for name, r in results.items():
        fh = r["fairness_history"]
        ax.plot(step_x[:len(fh)], fh, color=COLORS[name], label=name, lw=2)
    ax.axhline(0.95, color="red", ls=":", lw=1.5, label="Safety floor (0.95)")
    ax.set_title("Jain's Fairness Index Over Time", **TITLE_KW)
    ax.set_xlabel("Scheduling Step", **LABEL_KW)
    ax.set_ylabel("Jain's Index", **LABEL_KW)
    ax.set_ylim(0.5, 1.05); ax.grid(**GRID_KW); ax.legend(**LEG_KW)
    ax.tick_params(colors="#AAAAAA")

    # ── Panel 2: Error distribution histogram ─────────────────────────
    # Shows the distribution of relative errors for each approximation.
    # Wider/taller histogram = more error. Exact is not shown (0 error).
    ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor(PANEL)
    for name, r in results.items():
        if name == "Exact (64-bit)": continue
        clipped = [min(e, 1.0) for e in r["error_history"]]  # cap at 1.0 for legibility
        ax.hist(clipped, bins=35, alpha=0.7, color=COLORS[name], label=name, edgecolor="none")
    ax.set_title("vruntime Error Distribution (ε)", **TITLE_KW)
    ax.set_xlabel("Relative Error |exact − approx| / exact", **LABEL_KW)
    ax.set_ylabel("Frequency", **LABEL_KW)
    ax.grid(**GRID_KW); ax.legend(**LEG_KW); ax.tick_params(colors="#AAAAAA")

    # ── Panel 3: Throughput gain bar chart ────────────────────────────
    # Shows % of CPU cycles saved per variant vs exact baseline.
    # Yellow dashed = 8% minimum target, green dashed = 15% maximum target.
    ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor(PANEL)
    gains = {n: r["throughput_gain"] for n, r in results.items()}
    bars  = ax.bar(
        [n.split()[0] for n in gains], list(gains.values()),
        color=[COLORS[n] for n in gains], width=0.5, zorder=3, edgecolor="none"
    )
    for bar, g in zip(bars, gains.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, g + 0.5,
                f"{g:.1f}%", ha="center", color="white", fontsize=10, fontweight="bold")
    ax.axhline(8,  color="yellow", ls="--", lw=1.2, label="Min target (8%)")
    ax.axhline(15, color="lime",   ls="--", lw=1.2, label="Max target (15%)")
    ax.set_title("Throughput Gain vs Exact", **TITLE_KW)
    ax.set_ylabel("Improvement (%)", **LABEL_KW)
    ax.grid(axis="y", **GRID_KW); ax.legend(**LEG_KW); ax.tick_params(colors="#AAAAAA")

    # ── Panel 4: Fairness vs Error scatter plot ───────────────────────
    # Each dot = one variant. Green region = safe zone (Jain's ≥ 0.95).
    # Ideal: high Jain's (Y) with high error allowed (X) = top-right.
    ax = fig.add_subplot(gs[1, 0]); ax.set_facecolor(PANEL)
    for name, r in results.items():
        ax.scatter(min(r["avg_error"], 0.8), r["avg_jains"],
                   color=COLORS[name], s=220, zorder=5)
        ax.annotate(name.split()[0], (min(r["avg_error"], 0.8), r["avg_jains"]),
                    textcoords="offset points", xytext=(7, 4),
                    color=COLORS[name], fontsize=9)
    ax.axhline(0.95, color="red", ls=":", lw=1.5, label="Safety floor")
    ax.fill_between([0, 0.9], 0.95, 1.05, alpha=0.08, color="green")
    ax.set_title("Fairness–Error Trade-off", **TITLE_KW)
    ax.set_xlabel("Avg Error (ε)", **LABEL_KW)
    ax.set_ylabel("Avg Jain's Index", **LABEL_KW)
    ax.set_ylim(0.5, 1.05); ax.grid(**GRID_KW)
    ax.legend(**LEG_KW); ax.tick_params(colors="#AAAAAA")

    # ── Panel 5: Epsilon sweep ────────────────────────────────────────
    # Shows how fairness (green line) and error (orange line) change as
    # we make the Bit-Shift more aggressive (shift more bits).
    # Green-shaded region = safe operating zone.
    ax = fig.add_subplot(gs[1, 1]); ax.set_facecolor(PANEL)
    ax2 = ax.twinx()   # second y-axis for error values
    eps_x = [x[0] for x in eps_data]
    eps_j = [x[1] for x in eps_data]
    eps_e = [x[2] for x in eps_data]
    l1, = ax.plot(eps_x,  eps_j, "o-", color="#4CAF50", lw=2.2, label="Jain's Index")
    l2, = ax2.plot(eps_x, eps_e, "s--", color="#FF9800", lw=2,   label="Avg ε")
    ax.axhline(0.95, color="red", ls=":", lw=1.5)
    ax.fill_between(eps_x, 0.95, eps_j,
                    where=[j >= 0.95 for j in eps_j], alpha=0.15, color="green")
    ax.set_title("ε Sweep: Aggressiveness vs Fairness", **TITLE_KW)
    ax.set_xlabel("Extra Shift Bits (0=standard)", **LABEL_KW)
    ax.set_ylabel("Jain's Index", **LABEL_KW)
    ax2.set_ylabel("Avg ε", color="#FF9800", fontsize=10)
    ax.tick_params(colors="#AAAAAA"); ax2.tick_params(colors="#FF9800")
    ax.legend([l1, l2], ["Jain's", "ε"], **LEG_KW)
    ax.grid(**GRID_KW); ax.set_ylim(0.4, 1.05)

    # ── Panel 6: Scalability ──────────────────────────────────────────
    # Shows whether fairness holds as we add more tasks.
    # The orange shaded gap shows the Exact vs Bit-Shift fairness difference.
    ax = fig.add_subplot(gs[1, 2]); ax.set_facecolor(PANEL)
    counts, exact_j, bshift_j = scale_data
    ax.plot(counts, exact_j,  "o-", color="#2196F3", lw=2, label="Exact")
    ax.plot(counts, bshift_j, "s-", color="#4CAF50", lw=2, label="Bit-Shift")
    ax.axhline(0.95, color="red", ls=":", lw=1.5, label="Safety floor")
    ax.fill_between(counts, exact_j, bshift_j, alpha=0.15, color="orange")
    ax.set_title("Scalability: Task Count vs Fairness", **TITLE_KW)
    ax.set_xlabel("Number of Tasks", **LABEL_KW)
    ax.set_ylabel("Jain's Index", **LABEL_KW)
    ax.set_ylim(0.85, 1.02); ax.grid(**GRID_KW)
    ax.legend(**LEG_KW); ax.tick_params(colors="#AAAAAA")

    # ── Panel 7: Summary table ────────────────────────────────────────
    # Quick-reference table of key metrics for all variants.
    # Green cell = safe, red cell = unsafe.
    ax = fig.add_subplot(gs[2, 0]); ax.set_facecolor(BG); ax.axis("off")
    col_labels = ["Mode", "Avg J", "Min J", "Avg ε", "Max ε", "Safe?"]
    rows = []
    for name, r in results.items():
        safe = "✓ YES" if r["avg_jains"] >= 0.95 else "✗ NO"
        rows.append([name.split("(")[0].strip(),
                     f"{r['avg_jains']:.4f}", f"{r['min_jains']:.4f}",
                     f"{r['avg_error']:.3f}", f"{min(r['max_error'], 9.99):.3f}", safe])
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (row, col_i), cell in tbl.get_celld().items():
        cell.set_facecolor("#1565C0" if row == 0 else
                           ("#1A2A3A" if row % 2 == 0 else "#0F1A2A"))
        cell.set_text_props(color="white",
                            fontweight="bold" if row == 0 else "normal")
        cell.set_edgecolor("#2A3A4A")
        if row > 0 and col_i == 5:
            cell.set_facecolor("#1B5E20" if "✓" in rows[row-1][5] else "#B71C1C")
    tbl.scale(1, 2.2); ax.set_title("Results Summary", **TITLE_KW)

    # ── Panel 8: Error over time (rolling average) ─────────────────────
    # 30-step rolling average smooths out noise to show the underlying trend.
    # A flat line = error is stable. Rising line = error accumulating.
    ax = fig.add_subplot(gs[2, 1]); ax.set_facecolor(PANEL)
    for name, r in results.items():
        if name == "Exact (64-bit)": continue
        clipped  = [min(e, 1.0) for e in r["error_history"]]
        # np.convolve with a uniform window = rolling average
        smoothed = np.convolve(clipped, np.ones(30) / 30, mode="valid")
        ax.plot(smoothed, color=COLORS[name], label=name, lw=1.8)
    ax.set_title("Error Over Time (30-step rolling avg)", **TITLE_KW)
    ax.set_xlabel("Scheduling Step", **LABEL_KW)
    ax.set_ylabel("Relative Error ε", **LABEL_KW)
    ax.grid(**GRID_KW); ax.legend(**LEG_KW); ax.tick_params(colors="#AAAAAA")

    # ── Panel 9: Complexity analysis ──────────────────────────────────
    # Side-by-side bar chart: blue=CPU cycles, orange=memory (KB).
    # Shows the cost-vs-space tradeoff for each variant.
    ax = fig.add_subplot(gs[2, 2]); ax.set_facecolor(PANEL)
    cats   = ["Exact\n64-bit", "Bit-Shift", "LUT", "Polynomial"]
    cycles = [38, 3, 5, 12]
    space  = [0,  0, 0.25, 0]   # LUT uses 256 bytes = 0.25 KB
    x = np.arange(len(cats)); w = 0.35
    b1 = ax.bar(x - w/2, cycles, w, color="#2196F3", label="Cycles", zorder=3)
    ax3 = ax.twinx()
    ax3.bar(x + w/2, space,  w, color="#FF9800", label="Space (KB)", zorder=3)
    for bar, v in zip(b1, cycles):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, str(v),
                ha="center", color="white", fontsize=10, fontweight="bold")
    ax.set_title("Complexity: Cycles vs Space", **TITLE_KW)
    ax.set_xticks(x); ax.set_xticklabels(cats, color="#AAAAAA", fontsize=8.5)
    ax.set_ylabel("CPU Cycles / Operation", **LABEL_KW)
    ax3.set_ylabel("Memory (KB)", color="#FF9800", fontsize=10)
    ax.tick_params(colors="#AAAAAA"); ax3.tick_params(colors="#FF9800")
    handles = [mpatches.Patch(color="#2196F3", label="Cycles"),
               mpatches.Patch(color="#FF9800", label="Space (KB)")]
    ax.legend(handles=handles, **LEG_KW); ax.grid(axis="y", **GRID_KW)

    # ── Save the figure ───────────────────────────────────────────────
    path = os.path.join(RESULTS_DIR, "axsched_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"\n  Graph saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  AxSched Phase 2 — Complete Experiment Suite")
    print("  Aryan Soni · Kalash Kumari Thakur · Soniya Malviya")
    print("  Newton School of Technology")
    print("=" * 65)

    main_results = run_main_experiment(n_tasks=8,  steps=600)
    eps_data     = run_epsilon_sweep  (n_tasks=6,  steps=400)
    scale_data   = run_scalability    (            steps=400)
    adaptive_r   = run_adaptive       (n_tasks=8,  steps=600)

    print("\n[5] Generating result plots...")
    plot_dashboard(main_results, eps_data, scale_data, adaptive_r)

    print("\n" + "=" * 65)
    print("  FINAL SUMMARY")
    print("=" * 65)
    for name, r in main_results.items():
        safe = "✓ SAFE" if r["avg_jains"] >= 0.95 else "✗ UNSAFE"
        print(f"  {name:22s}  Jain={r['avg_jains']:.4f}  "
              f"ε={r['avg_error']:.4f}  gain={r['throughput_gain']:.1f}%  {safe}")
    print(f"\n  Adaptive controller gain: {adaptive_r['throughput_gain']:.1f}%")
    print("=" * 65)