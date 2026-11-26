"""
significance.py
===============
Task 3 — Is the measured speed difference statistically significant?

Method: PAIRED t-test on log(running time), with Holm-Bonferroni correction.

Why PAIRED?
    In every experiment both algorithms ran on the SAME 5 graphs (same
    seeds). Some graphs are simply harder than others, and that affects
    both algorithms. Taking the difference per graph cancels this
    graph-to-graph variation, so the test only sees the algorithm effect.
    (An unpaired test would treat that variation as noise and lose power.)

Why log(time)?
    We care about the RATIO "A is 40x faster than B", not about a
    difference in seconds. Since log(tA / tB) = log(tA) - log(tB), testing
    the mean of the log-differences tests the speedup ratio, and timing
    noise is roughly multiplicative, so logs also make the differences
    closer to normal (the t-test's assumption).

For one comparison at one (V, E) point, with n paired runs:
    d_i   = log(tA_i) - log(tB_i)              i = 1..n   (one per graph)
    mean  = average of d_i,  s = sample std of d_i
    t     = mean / (s / sqrt(n)),  df = n - 1
    p     = two-sided p-value of t (H0: mean = 0, i.e. no speed difference)
    speedup = exp(mean)                  (geometric-mean ratio tA / tB)
    95% CI  = exp(mean ± t_{0.975, n-1} * s / sqrt(n))
speedup > 1 means B is faster than A; < 1 means B is slower.

Why Holm-Bonferroni?
    Each comparison is tested at many points (e.g. 20 values of |V|). With
    20 tests at alpha = 0.05, about 1 "significant" result is expected by
    pure chance. Holm adjusts the p-values so that the chance of ANY false
    positive within a family stays <= alpha. Family = one comparison
    (e.g. D0 vs D2) in one experiment (e.g. E1).

scipy is used only for the t-distribution (p-values and critical values);
it is never used inside the algorithms.
"""

import math
import statistics

from scipy import stats

ALPHA = 0.05

# The comparisons we test: (A, B, question). speedup = time(A) / time(B).
COMPARISONS = [
    ("D0 array scan", "D2 heap + stale skip",
     "main: optimised (D2) vs baseline (D0)"),
    ("D1 heap, no stale skip", "D2 heap + stale skip",
     "ablation T3: does the stale-entry skip help?"),
    ("D2 heap + stale skip", "D3 D2 + micro-opts",
     "ablation T5: do micro-optimisations help?"),
    ("D2 heap + stale skip", "D4 indexed heap",
     "alternative T4: indexed heap vs lazy heapq"),
    ("D2 heap + stale skip", "D5 Dial buckets",
     "alternative T6: Dial buckets vs heap"),
]


def paired_times(raw, algo_a, algo_b, V, E):
    """
    Return two lists (tA, tB) of times at point (V, E), PAIRED by seed:
    tA[i] and tB[i] were measured on the same graph.
    """
    a = {r["seed"]: r["time_s"] for r in raw
         if r["algorithm"] == algo_a and r["V"] == V and r["E"] == E}
    b = {r["seed"]: r["time_s"] for r in raw
         if r["algorithm"] == algo_b and r["V"] == V and r["E"] == E}
    seeds = sorted(a.keys() & b.keys())          # graphs both algorithms ran on
    return [a[s] for s in seeds], [b[s] for s in seeds]


def diff_of_logs(t_a, t_b):
    """d_i = log(tA_i) - log(tB_i) for each paired graph i."""
    return [math.log(x) - math.log(y) for x, y in zip(t_a, t_b)]


def speedup(raw, algo_a, algo_b, V, E):
    """
    THE speedup of B over A at one point (V, E), used everywhere in the
    project (tables, plots, t-tests):
        speedup = exp(mean_i d_i)  = geometric mean of tA_i / tB_i
    over the graphs both ran on. > 1: B faster, < 1: B slower.
    """
    t_a, t_b = paired_times(raw, algo_a, algo_b, V, E)
    return math.exp(statistics.mean(diff_of_logs(t_a, t_b)))


def paired_log_ttest(t_a, t_b):
    """
    Paired t-test on log times for one point. Returns a dict with
    n, speedup (= geometric mean of tA/tB), its 95% CI, t and p.
    """
    n = len(t_a)
    d = diff_of_logs(t_a, t_b)
    mean = statistics.mean(d)
    s = statistics.stdev(d)                      # sample std (n - 1)
    se = s / math.sqrt(n)                        # standard error of the mean
    df = n - 1
    t = mean / se
    p = 2 * stats.t.sf(abs(t), df)               # two-sided p-value
    t_crit = stats.t.ppf(1 - ALPHA / 2, df)      # 2.776 for df = 4
    return {
        "n": n,
        "speedup": math.exp(mean),
        "ci_low": math.exp(mean - t_crit * se),
        "ci_high": math.exp(mean + t_crit * se),
        "t": t,
        "p": p,
    }


def holm(pvalues):
    """
    Holm-Bonferroni adjusted p-values (same order as the input).

    Sort p ascending: p_(1) <= ... <= p_(m). The j-th smallest is multiplied
    by (m - j + 1): the smallest by m, the next by m-1, ... The running
    maximum keeps the adjusted values in the same order as the raw ones.
    Reject H0 for every test whose adjusted p <= alpha.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):             # rank = 0, 1, ..., m-1
        value = min(1.0, (m - rank) * pvalues[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted


def test_experiment(raw, experiment, comparisons=COMPARISONS):
    """
    Run every comparison at every (V, E) point of one experiment, then
    Holm-correct within each comparison.

    Returns one row per (comparison, point):
        experiment, A, B, V, E, n, speedup, ci_low, ci_high, t, p, p_holm,
        verdict ("B faster" / "B slower" / "no significant difference")
    """
    points = sorted({(r["V"], r["E"]) for r in raw})
    rows = []
    for algo_a, algo_b, _question in comparisons:
        family = []
        for V, E in points:
            t_a, t_b = paired_times(raw, algo_a, algo_b, V, E)
            res = paired_log_ttest(t_a, t_b)
            family.append({"experiment": experiment, "A": algo_a, "B": algo_b,
                           "V": V, "E": E, **res})
        for row, p_adj in zip(family, holm([r["p"] for r in family])):
            row["p_holm"] = p_adj
            if p_adj > ALPHA:
                row["verdict"] = "no significant difference"
            elif row["speedup"] > 1:
                row["verdict"] = "B faster"
            else:
                row["verdict"] = "B slower"
        rows.extend(family)
    return rows


def summarise_tests(rows, comparisons=COMPARISONS):
    """
    One line per comparison: how many points are significantly faster,
    slower, or not different, and the speedup range across points.
    """
    lines = []
    for algo_a, algo_b, question in comparisons:
        fam = [r for r in rows if r["A"] == algo_a and r["B"] == algo_b]
        if not fam:
            continue
        count = {v: sum(r["verdict"] == v for r in fam)
                 for v in ("B faster", "B slower", "no significant difference")}
        lo = min(r["speedup"] for r in fam)
        hi = max(r["speedup"] for r in fam)
        lines.append(
            f"{question}\n"
            f"    {algo_b.split()[0]} vs {algo_a.split()[0]}: "
            f"faster at {count['B faster']}, slower at {count['B slower']}, "
            f"no sig. difference at {count['no significant difference']} "
            f"of {len(fam)} points;  speedup range {lo:.2f}x – {hi:.2f}x")
    return "\n".join(lines)


# The comparisons shown in the speedup table (columns), in this order.
TABLE_COMPARISONS = [
    ("D0 array scan", "D2 heap + stale skip"),
    ("D2 heap + stale skip", "D3 D2 + micro-opts"),
    ("D2 heap + stale skip", "D4 indexed heap"),
    ("D2 heap + stale skip", "D5 Dial buckets"),
]


def speedup_table(raw, title, comparisons=TABLE_COMPARISONS):
    """
    Return a printable table of speedups over ALL (V, E) points of one
    experiment. Rows = configurations (V, E); columns = "A vs B" pairs.

    Each cell is speedup(...) above (= the speedup paired_log_ttest reports):
    the geometric-mean ratio tA / tB over the paired graphs.
        > 1  ->  B is faster than A      < 1  ->  B is slower than A
    """
    points = sorted({(r["V"], r["E"]) for r in raw})
    # column headers, e.g. "D0 vs D2" (first word of each algorithm name)
    headers = [f"{a.split()[0]} vs {b.split()[0]}" for a, b in comparisons]

    lines = [title,
             "  (cell = time(A) / time(B);  > 1: B faster,  < 1: B slower)",
             f"{'configuration':>22} | " + " | ".join(f"{h:>10}" for h in headers)]
    lines.append("-" * len(lines[-1]))
    for V, E in points:
        cells = []
        for algo_a, algo_b in comparisons:
            cells.append(f"{speedup(raw, algo_a, algo_b, V, E):9.2f}x")
        config = f"|V|={V}, |E|={E}"
        lines.append(f"{config:>22} | " + " | ".join(cells))
    return "\n".join(lines)


def compare_verdicts(rows_a, rows_b):
    """
    Compare two runs of test_experiment on the SAME points and comparisons
    (e.g. scattered vs contiguous adjacency lists). Returns the rows whose
    verdict changed, as (row_a, row_b) pairs. Used to check whether a
    conclusion depends on the memory layout.
    """
    changed = []
    for a, b in zip(rows_a, rows_b):
        assert (a["A"], a["B"], a["V"], a["E"]) == (b["A"], b["B"], b["V"], b["E"])
        if a["verdict"] != b["verdict"]:
            changed.append((a, b))
    return changed
