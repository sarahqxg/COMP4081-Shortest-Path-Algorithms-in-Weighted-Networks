# COMP4081 — Shortest Path Algorithms in Weighted Networks

Implementation, correctness tests and benchmarks for Dijkstra, Bellman-Ford and
Floyd-Warshall on random directed weighted graphs, plus an optimised Dijkstra
(array scan → priority queue) with an ablation study.

All algorithms are written in **pure Python** (built-ins, `random`, `heapq`).
numpy, matplotlib and scipy are used only for curve fitting, plotting and statistical tests.

## Requirements

| Package | Version used |
|---|---|
| Python | 3.11.5 |
| numpy | 1.26.4 |
| matplotlib | 3.7.2 |
| scipy | 1.11.1 |
| jupyter notebook + nbconvert | notebook 6.5.4 |

Any recent Anaconda installation includes all of these. Otherwise:

```bash
pip install numpy matplotlib scipy notebook nbconvert
```

## How to run

All commands are run **from this folder** (the one containing `tasks.ipynb`), because the
notebook imports the `.py` modules from its own directory.

**Interactive:**

```bash
jupyter notebook tasks.ipynb      # then: Kernel → Restart & Run All
```

**Non-interactive** (runs everything and saves the outputs into the notebook):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 tasks.ipynb
```

### Saved results vs re-measuring

Benchmark results are written to `../result/`, a folder **next to** this one, which is
created automatically. Two switches in the notebook control whether the experiments run
again:

| Switch (notebook cell) | `False` (default) | `True` | Run time when measuring |
|---|---|---|---|
| `RUN_EXPERIMENT` (Task 2) | reload `../result/task2_raw.csv` | re-measure | ~12 min |
| `RUN_TASK3` (Task 3) | reload `../result/task3_E*_raw.csv` | re-measure | ~4 min |

If a CSV does not exist yet (for example on a fresh clone), that experiment **runs
automatically**, whatever the switch says. Timings were measured on an Apple-silicon
Mac; absolute times will differ on other machines, but growth rates and ratios should not.

## Files

| File | Contents |
|---|---|
| `graph_generator.py` | Random graph generator (chain `0→1→…→V-1`, then random edges up to E; positive integer weights, default [1, 100]; optional seed), edge list → adjacency list / adjacency matrix builders, and the adversarial worst-case graph for Task 3 E3 |
| `algorithms.py` | Baselines: Dijkstra (array scan, O(V²)), Bellman-Ford (V-1 full passes, O(VE)), Floyd-Warshall (triple loop, O(V³)) |
| `optimized.py` | Task 3 Dijkstra variants D1–D5 (see below) |
| `instrumented.py` | Operation-counting copies of the variants (pushes, pops, stale pops, relaxations); used to explain timings, **never timed** |
| `benchmark.py` | Timing and experiment loop: algorithm registries, (V, E) grids, fixed seeds, CSV save/load, mean ± std |
| `plotting.py` | All figures and power-law fits |
| `significance.py` | Paired t-test on log(time) with Holm-Bonferroni correction (is a speed difference statistically significant?) |
| `tasks.ipynb` | Driver: correctness tests, theoretical analysis (Tasks 2 and 3), all experiments, tables and plots. It only imports and calls the modules above |

## What the notebook does

**Task 1 — Correctness of the baselines**
- A hand-checked 5-node graph.
- 30 random graphs, comparing every source node (Dijkstra = Bellman-Ford = Floyd-Warshall row).
- A graph with an unreachable node, which must give `inf`.

**Task 2 — Baselines: theory and experiment**
- Best, average and worst-case derivations.
- Running time vs |V| for |V| = 50…1000 (step 50) with |E| = 3|V|.

**Task 3 — Optimised Dijkstra (ablation study)**

| Variant | Technique |
|---|---|
| D0 | Baseline array scan |
| D1 | Binary heap (`heapq`) + lazy deletion |
| D2 | D1 + stale-entry skip (**main optimised version**) |
| D3 | D2 + Python micro-optimisations |
| D4 | Own indexed binary heap with true decrease-key |
| D5 | Dial's bucket queue (uses integer weights) |

Experiments:
- **E1**: |V| = 50…1000, |E| = 3|V|. These are the same graphs as Task 2.
- **E2**: |V| = 500 with |E| from 3|V| to the complete graph.
- **E3**: an adversarial complete graph where every relaxation succeeds, |V| = 50…500.

Plus operation counts, theory-vs-measurement tables, and significance tests: a paired t-test on log(time) over the 5 shared graphs, Holm-Bonferroni corrected, for D0 vs D2 and the ablation steps. A final discussion uses a memory-layout experiment (always runs, about 1–2 min) to explain why the baseline is faster on E3 than on E2: adjacency tuples are scattered in memory versus contiguous, which is a CPU-cache effect. A robustness check then re-runs E1 and E2 on contiguous adjacency lists (`run_grid(..., adj_fn=contiguous_copy)`) and confirms that no conclusion depends on the layout.

## Experimental controls

- 5 random graphs per data point. Every graph has a fixed seed (reproducible), and the
  result is reported as mean ± sample standard deviation.
- All algorithms in an experiment run on the **same** graph, each in its natural
  representation.
- Graph generation and conversion happen **outside** the timed region. Only the
  algorithm call is timed, with `time.perf_counter()`.
- The garbage collector is disabled during each timed call (as `timeit` does).
- Every benchmark graph is also checked for correctness (outside the timer): every
  algorithm must return the same distances as the reference algorithm.

## Outputs (`../result/`)

| File | Contents |
|---|---|
| `task2_raw.csv`, `task2_summary.csv` | Every measurement / mean ± std per point |
| `task2_linear.png`, `task2_loglog.png`, `task2_per_algorithm.png` | Baseline plots |
| `task3_E{1,2,3}_raw.csv`, `task3_E{1,2,3}_summary.csv` | Task 3 measurements |
| `task3_counts.csv` | Operation counts |
| `task3_layout_order.csv`, `task3_layout_size.csv` | Memory-layout experiment (order vs layout; slowdown vs data size) |
| `task3_E1_contiguous_raw.csv`, `task3_E2_contiguous_raw.csv` | Robustness check: E1/E2 re-run with contiguous adjacency lists |
| `task3_ttests.csv` | Significance tests: speedup, 95% CI, t, p, Holm-adjusted p, verdict per comparison and point |
| `task3_E1_loglog.png`, `task3_E1_speedup.png`, `task3_E2_density.png`, `task3_E2_speedup.png`, `task3_E3_loglog.png`, `task3_E3_speedup.png`, `task3_ablation.png` | Task 3 plots |
