"""
benchmark.py
============
Benchmarking: timing experiments for Task 2 and Task 3.

This module contains ONLY the timing / experiment logic. It does not
implement any algorithm (those live in algorithms.py) and does not plot
anything (that lives in plotting.py).

Used by Task 2 (three baselines vs |V|) and Task 3 (Dijkstra variants
vs |V| and vs |E|).

Task 2 experiment design (agreed setup):
    - |V| = 50, 100, 150, ..., 1000          (20 data points)
    - |E| = 3|V|                              (edge count proportional to V)
    - 5 random graphs per data point          (experimental control)
    - every graph gets its own fixed seed     (reproducible results)
    - on EACH graph, all 3 algorithms are run (fair comparison: same input)
    - reported value = mean and standard deviation over the 5 runs

Experimental controls used (and why):
    1. Graph generation and conversion to adjacency list / matrix happen
       OUTSIDE the timed region -> we time only the algorithm itself.
    2. time.perf_counter() is used: the highest-resolution clock Python has,
       meant for measuring short durations.
    3. The garbage collector is switched off while timing (the same thing
       Python's own `timeit` module does), so a random GC pause cannot land
       inside one measurement and distort it.
    4. Every benchmark graph is also checked for correctness (outside the
       timer): every algorithm must give the same distances from node 0
       as the FIRST algorithm in the registry (Task 2: Dijkstra ==
       Bellman-Ford == Floyd-Warshall row 0; Task 3: Dx == D0).
       This way we know we are timing algorithms that give correct answers.
"""

import csv
import gc
import os
import statistics
import time

from graph_generator import (generate_edge_list, generate_dijkstra_worst_case,
                             to_adjacency_list, to_adjacency_matrix)
from algorithms import dijkstra, bellman_ford, floyd_warshall
from optimized import (dijkstra_heap_nostale, dijkstra_heap, dijkstra_heap_fast,
                       dijkstra_indexed_heap, dijkstra_dial)


# Default experiment settings (the notebook can override any of them).
DEFAULT_V_VALUES = list(range(50, 1001, 50))   # 50, 100, ..., 1000
DEFAULT_RUNS = 5                               # graphs per data point
DEFAULT_EDGE_FACTOR = 3                        # E = 3 * V

# ----------------------------------------------------------------------
# Algorithm registries: name -> (function, input representation)
#   "adj"    -> called as func(V, adj, 0)   , returns a list of V distances
#   "matrix" -> called as func(V, matrix)   , returns a V x V matrix
# The FIRST entry of a registry is the reference for the correctness
# check: every other algorithm must give the same distances from node 0.
# ----------------------------------------------------------------------
BASELINES = {                                  # Task 2
    "Dijkstra":       (dijkstra, "adj"),
    "Bellman-Ford":   (bellman_ford, "adj"),
    "Floyd-Warshall": (floyd_warshall, "matrix"),
}
ALGORITHMS = list(BASELINES)                   # Task 2 names, in plot order

DIJKSTRA_VARIANTS = {                          # Task 3 ablation study
    "D0 array scan":          (dijkstra, "adj"),        # baseline = reference
    "D1 heap, no stale skip": (dijkstra_heap_nostale, "adj"),
    "D2 heap + stale skip":   (dijkstra_heap, "adj"),
    "D3 D2 + micro-opts":     (dijkstra_heap_fast, "adj"),
    "D4 indexed heap":        (dijkstra_indexed_heap, "adj"),
    "D5 Dial buckets":        (dijkstra_dial, "adj"),
}


# ======================================================================
# 1. Timing ONE call
# ======================================================================
def time_call(func, *args):
    """
    Run func(*args) once and return (elapsed_seconds, result).

    Only the call itself sits between the two clock readings, so nothing
    else (graph building, checks, printing) is counted.
    """
    gc_was_enabled = gc.isenabled()
    gc.disable()                       # control 3: no GC pause during timing
    try:
        start = time.perf_counter()    # control 2: high-resolution clock
        result = func(*args)
        end = time.perf_counter()
    finally:
        # `finally` makes sure GC is switched back on even if func crashes.
        if gc_was_enabled:
            gc.enable()
    return end - start, result


# ======================================================================
# 2. Which seed does graph number `run` use?
# ======================================================================
def graph_seed(V, E, run):
    """
    Seed for the |V|-scaling experiments (Task 2 and Task 3 E1).

    e.g. V=50 -> seeds 50000..50004, V=100 -> seeds 100000..100004.
    Different seeds -> 5 genuinely different random graphs per V.
    Fixed seeds     -> running the experiment again gives the same graphs.
    E is not used, so Task 3 E1 (E = 3V) times EXACTLY the same graphs
    as Task 2.
    """
    return V * 1000 + run


def density_seed(V, E, run):
    """
    Seed for the density experiment (Task 3 E2: V fixed, E varies).
    graph_seed would give every E the same seeds (V is fixed), so E is
    built into the seed: a different, fixed seed for every (E, run).
    """
    return 10**9 + 10 * E + run


# ======================================================================
# 3. The experiment: time every algorithm on every (V, E) point
# ======================================================================
def random_graph(V, E, seed):
    """Default graph source: the Task 1 random generator."""
    return generate_edge_list(V, E, seed=seed)


def worst_case_graph(V, E, seed):
    """Task 3 E3 graph source: adversarial complete graph (E must be V(V-1))."""
    edges = generate_dijkstra_worst_case(V, seed=seed)
    assert len(edges) == E, "worst-case graphs are complete: use E = V*(V-1)"
    return edges


def run_grid(points, runs=DEFAULT_RUNS, algorithms=BASELINES,
             seed_fn=graph_seed, graph_fn=random_graph, adj_fn=None, verbose=True):
    """
    General experiment loop.

    points     : list of (V, E) pairs to measure
    runs       : random graphs per point
    algorithms : registry {name: (func, "adj" | "matrix")}
    seed_fn    : seed_fn(V, E, run) -> seed of that graph
    graph_fn   : graph_fn(V, E, seed) -> edge list (default: random graph)
    adj_fn     : optional adj_fn(adj) -> adj, applied after building the
                 adjacency list and OUTSIDE the timer. Used for the layout
                 robustness check (adj_fn=contiguous_copy): same graph, same
                 edge order, but each node's tuples contiguous in memory.

    Returns
    -------
    rows : list of dicts, ONE row per single measurement:
           {"algorithm", "V", "E", "run", "seed", "time_s"}
           (len(rows) = len(points) * runs * len(algorithms))
    """
    # Only build the matrix if some algorithm needs it (it costs O(V^2)).
    need_matrix = any(rep == "matrix" for _, rep in algorithms.values())
    rows = []

    for V, E in points:
        for run in range(runs):
            seed = seed_fn(V, E, run)

            # --- Build the graph: NOT timed (control 1) ---
            edges = graph_fn(V, E, seed)
            adj = to_adjacency_list(V, edges)
            if adj_fn is not None:
                adj = adj_fn(adj)
            matrix = to_adjacency_matrix(V, edges) if need_matrix else None

            reference = None        # distances of the first algorithm
            for name, (func, rep) in algorithms.items():
                # --- Time each algorithm on the SAME graph ---
                if rep == "adj":
                    t, result = time_call(func, V, adj, 0)
                    dist0 = result
                else:
                    t, result = time_call(func, V, matrix)
                    dist0 = result[0]          # row 0 = distances from node 0

                # --- Correctness check: NOT timed (control 4) ---
                if reference is None:
                    reference = dist0
                elif dist0 != reference:
                    raise AssertionError(
                        f"{name} differs from the reference: V={V}, E={E}, seed={seed}")

                rows.append({"algorithm": name, "V": V, "E": E,
                             "run": run, "seed": seed, "time_s": t})

        if verbose:
            # Progress line, because the large points take a while.
            parts = []
            for name in algorithms:
                ts = [r["time_s"] for r in rows
                      if r["V"] == V and r["E"] == E and r["algorithm"] == name]
                parts.append(f"{name}={statistics.mean(ts):.5f}")
            print(f"V={V:5d}  E={E:6d}  mean time (s): " + "  ".join(parts))

    return rows


def run_experiment(V_values=DEFAULT_V_VALUES, runs=DEFAULT_RUNS,
                   edge_factor=DEFAULT_EDGE_FACTOR, algorithms=BASELINES,
                   verbose=True):
    """
    |V|-scaling experiment: E = edge_factor * V for every V in V_values.
    (Task 2 uses the defaults; Task 3 E1 passes algorithms=DIJKSTRA_VARIANTS.)
    """
    points = [(V, edge_factor * V) for V in V_values]
    return run_grid(points, runs=runs, algorithms=algorithms,
                    seed_fn=graph_seed, verbose=verbose)


# ======================================================================
# 4. Mean and standard deviation per (algorithm, V)
# ======================================================================
def summarise(rows):
    """
    Collapse the raw rows into one row per (algorithm, V, E):
        {"algorithm", "V", "E", "runs", "mean_s", "std_s"}

    std_s is the SAMPLE standard deviation (divides by n-1), because our
    5 runs are a sample of all graphs the generator could produce.
    Algorithms keep the order in which they first appear in `rows`.
    """
    # Group the measured times: (algorithm, V, E) -> [t1, t2, ...]
    groups = {}
    order = []
    for r in rows:
        if r["algorithm"] not in order:
            order.append(r["algorithm"])
        key = (r["algorithm"], r["V"], r["E"])
        groups.setdefault(key, []).append(r["time_s"])

    summary = []
    for algo in order:
        for (a, V, E) in sorted(k for k in groups if k[0] == algo):
            times = groups[(a, V, E)]
            summary.append({
                "algorithm": algo,
                "V": V,
                "E": E,
                "runs": len(times),
                "mean_s": statistics.mean(times),
                # stdev needs at least 2 values
                "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
            })
    return summary


# ======================================================================
# 5. Save / load CSV files
# ======================================================================
def save_csv(rows, path):
    """Write a list of dicts to a CSV file (column names = dict keys)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_raw_csv(path):
    """Read a raw-results CSV written by save_csv back into rows."""
    with open(path, newline="") as fh:
        return [{"algorithm": r["algorithm"], "V": int(r["V"]), "E": int(r["E"]),
                 "run": int(r["run"]), "seed": int(r["seed"]),
                 "time_s": float(r["time_s"])}
                for r in csv.DictReader(fh)]


# ======================================================================
# 6. Memory-layout experiment (Task 3 discussion: why is D0 faster on
#    E3 than on E2's complete graph, although V and E are identical?)
# ======================================================================
def contiguous_copy(adj):
    """
    Same graph, same edge ORDER, but every (v, w) tuple is re-created.

    CPython's small-object allocator (pymalloc) hands out consecutive
    blocks for consecutive allocations, so rebuilding adj[u] in one go puts
    its tuples next to each other in memory. Only the memory LAYOUT
    changes; the algorithm sees exactly the same values in the same order.
    """
    return [[(v, w) for v, w in edges] for edges in adj]


def _median_time(func, V, adj, reps):
    """Median of `reps` timings of func on one graph (robust to outliers)."""
    return statistics.median(time_call(func, V, adj, 0)[0] for _ in range(reps))


def layout_order_experiment(V=500, run=0, reps=7, func=dijkstra):
    """
    Separate the two possible causes at one (V, E = V(V-1)) point:
      ORDER  : sorting / shuffling each adjacency list (same tuple objects)
      LAYOUT : re-creating the tuples contiguously (same order)
    Returns {condition: median time in seconds}.
    """
    import random
    E = V * (V - 1)
    rng = random.Random(run)
    e2 = to_adjacency_list(V, generate_edge_list(V, E, seed=density_seed(V, E, run)))
    e3 = to_adjacency_list(V, generate_dijkstra_worst_case(V, seed=graph_seed(V, E, run)))
    e3_shuffled = [edges[:] for edges in e3]
    for edges in e3_shuffled:
        rng.shuffle(edges)
    conditions = {
        "E2 as generated: random order, scattered tuples": e2,
        "E2 sorted by target, same scattered tuples": [sorted(edges) for edges in e2],
        "E2 random order, contiguous tuples":         contiguous_copy(e2),
        "E3 as generated: sorted order, contiguous":  e3,
        "E3 shuffled order, same tuples":             e3_shuffled,
        "E3 shuffled order, re-created contiguous":   contiguous_copy(e3_shuffled),
    }
    return {name: _median_time(func, V, adj, reps) for name, adj in conditions.items()}


def layout_size_experiment(V_values=(50, 100, 200, 300, 500, 700), runs=5, reps=5,
                           func=dijkstra):
    """
    For complete random graphs of growing size: time func on the graph as
    generated (tuples scattered in memory) and on a contiguous copy.
    If the slowdown is a cache effect, it should appear only once the
    adjacency data no longer fits in the CPU cache.

    Returns one row per V: {"V", "E", "data_MB", "ratio_mean", "ratio_min", "ratio_max"}
    where ratio = time(scattered) / time(contiguous).
    data_MB estimates the adjacency data: per edge one 56-byte tuple object
    plus one 8-byte pointer in the list.
    """
    rows = []
    for V in V_values:
        E = V * (V - 1)
        ratios = []
        for run in range(runs):
            adj = to_adjacency_list(V, generate_edge_list(V, E, seed=density_seed(V, E, run)))
            ratios.append(_median_time(func, V, adj, reps)
                          / _median_time(func, V, contiguous_copy(adj), reps))
        rows.append({"V": V, "E": E, "data_MB": E * (56 + 8) / 1e6,
                     "ratio_mean": statistics.mean(ratios),
                     "ratio_min": min(ratios), "ratio_max": max(ratios)})
    return rows
