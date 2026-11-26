"""
plotting.py
===========
Task 2 and Task 3 plots.

Input is the `summary` produced by benchmark.summarise():
    one dict per (algorithm, V) with keys "mean_s" and "std_s".

numpy / matplotlib are used here ONLY for plotting and curve fitting,
never inside the algorithms themselves.

Three figures (each with error bars = +/- 1 standard deviation):
    1. plot_linear     : all 3 algorithms, normal axes
    2. plot_loglog     : all 3 algorithms, log-log axes + fitted slopes
    3. plot_per_algo   : one subplot per algorithm + fitted c * V^k curve
"""

import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np

from benchmark import ALGORITHMS, summarise
from significance import speedup   # the ONE speedup definition (geometric mean)

# Exponent of V that Task 2 Part A predicts when E = 3V:
#   Dijkstra (array scan)  O(V^2 + E)  = O(V^2)
#   Bellman-Ford (strict)  O(V * E)    = O(3V^2) = O(V^2)
#   Floyd-Warshall         O(V^3)
THEORY_EXPONENT = {"Dijkstra": 2, "Bellman-Ford": 2, "Floyd-Warshall": 3}

# One fixed colour + marker per algorithm, used in every figure.
STYLE = {
    "Dijkstra":       {"color": "tab:blue",   "marker": "o"},
    "Bellman-Ford":   {"color": "tab:orange", "marker": "s"},
    "Floyd-Warshall": {"color": "tab:green",  "marker": "^"},
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def series(summary, algo):
    """Return numpy arrays (V, mean, std) for one algorithm, sorted by V."""
    pts = sorted((r["V"], r["mean_s"], r["std_s"])
                 for r in summary if r["algorithm"] == algo)
    V, mean, std = (np.array(col, dtype=float) for col in zip(*pts))
    return V, mean, std


def loglog_slope(V, t):
    """
    Fit a straight line to log(t) against log(V).

    If t ~ c * V^k, then log t = log c + k * log V, which is a straight
    line with slope k. So the fitted slope estimates the exponent k.
    Returns (k, c).
    """
    k, log_c = np.polyfit(np.log(V), np.log(t), 1)   # degree-1 fit
    return k, np.exp(log_c)


def fit_constant(V, t, k):
    """
    With the exponent k FIXED by theory, find the best c in t ~ c * V^k
    (least squares): minimise sum (t_i - c V_i^k)^2
                  -> c = sum(t_i V_i^k) / sum(V_i^(2k)).
    """
    Vk = V ** k
    return float(np.sum(t * Vk) / np.sum(Vk * Vk))


def _save(fig, out_dir, filename):
    """Save the figure as a high-resolution PNG if out_dir is given."""
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, filename), dpi=200, bbox_inches="tight")


# ----------------------------------------------------------------------
# Figure 1: linear axes, all 3 algorithms together
# ----------------------------------------------------------------------
def plot_linear(summary, out_dir=None, filename="task2_linear.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ALGORITHMS:
        V, mean, std = series(summary, algo)
        ax.errorbar(V, mean, yerr=std, label=algo, capsize=3,
                    markersize=4, **STYLE[algo])
    ax.set_xlabel("Number of nodes |V|   (|E| = 3|V|)")
    ax.set_ylabel("Mean running time (s)")
    ax.set_title("Baseline running time vs |V| (linear axes, mean ± 1 std, 5 graphs)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, out_dir, filename)
    return fig


# ----------------------------------------------------------------------
# Figure 2: log-log axes, all 3 algorithms + measured slopes
# ----------------------------------------------------------------------
def plot_loglog(summary, out_dir=None, filename="task2_loglog.png"):
    """
    On log-log axes a power law c * V^k becomes a straight line with
    slope k, so the three curves can be compared directly with the
    theoretical exponents (2, 2, 3). The legend shows the fitted slope.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ALGORITHMS:
        V, mean, std = series(summary, algo)
        k, c = loglog_slope(V, mean)
        ax.errorbar(V, mean, yerr=std, capsize=3, markersize=4, linestyle="none",
                    label=f"{algo}: slope = {k:.2f} (theory {THEORY_EXPONENT[algo]})",
                    **STYLE[algo])
        # Dashed fitted line c * V^k
        ax.plot(V, c * V ** k, linestyle="--", color=STYLE[algo]["color"], alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of nodes |V|   (log scale, |E| = 3|V|)")
    ax.set_ylabel("Mean running time (s, log scale)")
    ax.set_title("Baseline running time vs |V| (log-log, dashed = fitted power law)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, out_dir, filename)
    return fig


# ----------------------------------------------------------------------
# Figure 3: one subplot per algorithm + theoretical curve c * V^k
# ----------------------------------------------------------------------
def plot_per_algo(summary, out_dir=None, filename="task2_per_algorithm.png"):
    """
    Each algorithm gets its own y-axis (so Dijkstra is not flattened by
    Floyd-Warshall). The dashed line is c * V^k with k from theory and
    c fitted to the data: if the points follow the line, the measured
    growth matches the predicted complexity.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, algo in zip(axes, ALGORITHMS):
        V, mean, std = series(summary, algo)
        k = THEORY_EXPONENT[algo]
        c = fit_constant(V, mean, k)
        ax.errorbar(V, mean, yerr=std, capsize=3, markersize=4, linestyle="none",
                    label="measured (mean ± 1 std)", **STYLE[algo])
        V_smooth = np.linspace(V.min(), V.max(), 200)
        ax.plot(V_smooth, c * V_smooth ** k, "k--",
                label=f"fit  c·V^{k},  c = {c:.2e}")
        ax.set_title(algo)
        ax.set_xlabel("|V|   (|E| = 3|V|)")
        ax.set_ylabel("Mean running time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Each baseline vs its theoretical growth rate")
    fig.tight_layout()
    _save(fig, out_dir, filename)
    return fig


# ======================================================================
# Task 3 — Dijkstra variants (ablation study)
# ======================================================================
# One colour / marker per variant, in registry order (D0 ... D5).
VARIANT_COLORS = ["black", "tab:red", "tab:blue", "tab:cyan", "tab:purple", "tab:olive"]
VARIANT_MARKERS = ["o", "v", "s", "D", "^", "P"]


def variant_names(summary):
    """Variant names in the order they appear in the summary (D0 first)."""
    names = []
    for r in summary:
        if r["algorithm"] not in names:
            names.append(r["algorithm"])
    return names


# Which variants go in which figure. Every Task 3 figure is drawn twice:
#   MAIN_VARIANTS     : baseline, chosen version and the alternatives
#   STALE_SKIP_PAIR   : D1 vs D2 only (effect of the stale-entry skip, T3)
MAIN_VARIANTS = ("D0", "D2", "D3", "D4", "D5")
STALE_SKIP_PAIR = ("D1", "D2")


def selected(names, variants=None):
    """
    (i, name) for every name whose ID ("D0", "D1", ...) is in `variants`
    (all names if variants is None). i is the index in the FULL list, so
    a variant keeps the same colour/marker in every figure.
    """
    return [(i, n) for i, n in enumerate(names)
            if variants is None or n.split()[0] in variants]


def variant_style(i):
    return {"color": VARIANT_COLORS[i % len(VARIANT_COLORS)],
            "marker": VARIANT_MARKERS[i % len(VARIANT_MARKERS)]}


def series_x(summary, algo, x="V"):
    """Like series(), but the x-axis can be "V" or "E"."""
    pts = sorted((r[x], r["mean_s"], r["std_s"])
                 for r in summary if r["algorithm"] == algo)
    X, mean, std = (np.array(col, dtype=float) for col in zip(*pts))
    return X, mean, std


# ----------------------------------------------------------------------
# Figure T3-1: E1, time vs |V| for all variants (log-log + slopes)
# ----------------------------------------------------------------------
def plot_variants_loglog(summary, out_dir=None, filename="task3_E1_loglog.png",
                         title="E1: Dijkstra variants vs |V| (mean ± 1 std, 5 graphs; dashed = fitted power law)",
                         xlabel="Number of nodes |V|   (log scale, |E| = 3|V|)",
                         variants=None):
    """
    Expected slopes: D0 ~ 2 (V^2). Heap variants ~ 1 (V log V looks like
    a slope slightly above 1). D5 ~ 1 as well (E + maxdist, both ~ V).
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, algo in selected(variant_names(summary), variants):
        V, mean, std = series_x(summary, algo, "V")
        k, c = loglog_slope(V, mean)
        st = variant_style(i)
        ax.errorbar(V, mean, yerr=std, capsize=2, markersize=4, linestyle="none",
                    label=f"{algo}: slope = {k:.2f}", **st)
        ax.plot(V, c * V ** k, linestyle="--", color=st["color"], alpha=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean running time (s, log scale)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    _save(fig, out_dir, filename)
    return fig


# ----------------------------------------------------------------------
# Figure T3-2: E1, speedup over the baseline vs |V|
# ----------------------------------------------------------------------
def plot_speedup(raw, baseline="D0 array scan", x="V", out_dir=None,
                 filename="task3_E1_speedup.png", xlabel=None, logx=False,
                 variants=None):
    """
    raw : RAW rows (one per run), not the summary, because the speedup is
          significance.speedup: geometric mean of time(D0)/time(variant)
          over the paired graphs, per point.
    > 1 means the variant is faster than the baseline; the horizontal
    line at 1 marks "no change".
    """
    points = sorted({(r["V"], r["E"]) for r in raw})
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, algo in selected(variant_names(raw), variants):
        if algo == baseline:
            continue
        X = [V if x == "V" else E for V, E in points]
        S = [speedup(raw, baseline, algo, V, E) for V, E in points]
        ax.plot(X, S, label=algo, markersize=4, **variant_style(i))
    ax.axhline(1.0, color="black", linewidth=1, linestyle=":")
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel or ("Number of nodes |V|   (|E| = 3|V|)" if x == "V" else x))
    ax.set_ylabel(f"Speedup = time({baseline.split()[0]}) / time(variant)   (log scale)")
    ax.set_title("Speedup of each variant over the array-scan baseline")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    _save(fig, out_dir, filename)
    return fig


# ----------------------------------------------------------------------
# Figure T3-3: E2, time vs |E| at fixed |V| (density / crossover)
# ----------------------------------------------------------------------
def plot_density(summary, out_dir=None, filename="task3_E2_density.png",
                 variants=None):
    """
    V is fixed, so the baseline D0 costs O(V^2 + E): almost flat until
    E approaches V^2. Heap variants cost O(E log V): they grow with E and
    can overtake D0 when the graph is dense -> crossover.
    """
    V = summary[0]["V"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, algo in selected(variant_names(summary), variants):
        E, mean, std = series_x(summary, algo, "E")
        ax.errorbar(E, mean, yerr=std, capsize=2, markersize=4,
                    label=algo, **variant_style(i))
    ax.axvline(V * (V - 1), color="grey", linestyle=":", linewidth=1)
    # x in data units, y in axis units (0 = bottom, 1 = top of the plot)
    ax.text(V * (V - 1), 0.02, "complete graph\nE = V(V-1) ", transform=ax.get_xaxis_transform(),
            fontsize=8, color="grey", va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Number of edges |E|   (log scale, |V| = {V} fixed)")
    ax.set_ylabel("Mean running time (s, log scale)")
    ax.set_title(f"E2: Dijkstra variants vs graph density (|V| = {V}, mean ± 1 std, 5 graphs)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    _save(fig, out_dir, filename)
    return fig


# ----------------------------------------------------------------------
# Figure T3-4: ablation bar chart at one sparse and one dense point
# ----------------------------------------------------------------------
def plot_ablation(panels, out_dir=None, filename="task3_ablation.png",
                  variants=None):
    """
    panels : list of (title, raw, V, E) — one bar chart per panel,
             one bar per variant (mean ± std), labelled with its speedup
             relative to D0 (the first variant). raw = RAW rows, because
             the label is significance.speedup (geometric mean of the
             paired ratios), not mean(D0) / mean(variant).
    variants : IDs to show (e.g. ("D1", "D2")); labels stay "vs D0" even
               when D0 itself is not drawn.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5))
    axes = np.atleast_1d(axes)
    for ax, (title, raw, V, E) in zip(axes, panels):
        all_rows = [r for r in summarise(raw) if r["V"] == V and r["E"] == E]
        baseline = all_rows[0]["algorithm"]                     # D0
        keep = selected([r["algorithm"] for r in all_rows], variants)
        rows = [all_rows[i] for i, _ in keep]
        names = [r["algorithm"] for r in rows]
        means = np.array([r["mean_s"] for r in rows]) * 1e3   # ms
        stds = np.array([r["std_s"] for r in rows]) * 1e3
        colors = [variant_style(i)["color"] for i, _ in keep]
        x = np.arange(len(rows))
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
        # If bars differ by more than 50x, a linear axis squashes the small
        # ones to nothing -> switch that panel to a log axis.
        log_y = means.max() / means.min() > 50
        for xi, name, m, sd in zip(x, names, means, stds):
            s = 1.0 if name == baseline else speedup(raw, baseline, name, V, E)
            label = f"{s:.1f}×" if s >= 0.1 else f"{s:.3f}×"
            # label just above the top of the error bar, so they don't overlap
            y = (m + sd) * 1.15 if log_y else m + sd + 0.01 * means.max()
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        if log_y:
            ax.set_yscale("log")
            ax.set_ylim(means.min() * 0.5, (means + stds).max() * 3)
            ax.set_ylabel("Mean running time (ms, log scale)")
        else:
            ax.set_ylim(0, (means + stds).max() * 1.12)  # room for the labels
        ax.set_xticks(x)
        # "D2 heap + stale skip" -> "D2\nheap + stale\nskip" (wrapped, no overlap)
        ax.set_xticklabels([n.split(" ", 1)[0] + "\n" + textwrap.fill(n.split(" ", 1)[1], 12)
                            for n in names], fontsize=8)
        if not log_y:
            ax.set_ylabel("Mean running time (ms)")
        ax.set_title(f"{title}\n|V| = {V}, |E| = {E}   (label = speedup vs D0)")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Ablation study: contribution of each technique")
    fig.tight_layout()
    _save(fig, out_dir, filename)
    return fig
