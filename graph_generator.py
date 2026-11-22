"""
graph_generator.py
==================
Task 1 — Random graph generation for COMP4081 coursework.

Generates a random DIRECTED graph with POSITIVE INTEGER weights, using the
2-step method from the assessment sheet:

    Step 1: build a chain 0 -> 1 -> ... -> V-1   (guarantees every node is
            reachable from source node 0; uses V-1 edges)
    Step 2: add random edges (u, v), u != v, no duplicates, until there are
            exactly E edges in total.

The generator's primary output is an EDGE LIST: [(u, v, w), ...].
Two helper functions convert that edge list into the other representations:

    - adjacency list   -> used by Dijkstra and Bellman-Ford
    - adjacency matrix -> used by Floyd-Warshall

Because both representations are built from the SAME edge list, all three
algorithms are guaranteed to run on exactly the same graph.
"""

import random

# Python's built-in floating-point infinity.
# Useful property: INF + any_number == INF, and any_number < INF,
# so "relax" comparisons work without special cases.
INF = float("inf")


def generate_edge_list(V, E, weight_range=(1, 100), seed=None):
    """
    Generate a random directed weighted graph as an edge list.

    Parameters
    ----------
    V : int
        Number of nodes. Nodes are labelled 0, 1, ..., V-1.
    E : int
        Total number of edges. Must satisfy V-1 <= E <= V*(V-1).
    weight_range : tuple (w_min, w_max)
        Edge weights are random integers in [w_min, w_max] (both inclusive).
        Default is (1, 100). w_min must be >= 1 so all weights are positive.
    seed : int or None
        If an int is given, the same (V, E, weight_range, seed) always
        produces the same graph (reproducible experiments).
        If None, the graph is different on every call.

    Returns
    -------
    list of tuples (u, v, w)
        Each tuple is a directed edge u -> v with weight w.
    """

    # ------------------------------------------------------------------
    # 0. Input validation
    # ------------------------------------------------------------------
    w_min, w_max = weight_range

    if V < 1:
        raise ValueError(f"V must be at least 1, got V={V}")

    # A directed graph with no self-loops and no duplicate edges can have at
    # most V*(V-1) edges (every ordered pair (u, v) with u != v, once).
    max_edges = V * (V - 1)

    # Lower bound: the chain in Step 1 alone needs V-1 edges.
    # Upper bound: more than V*(V-1) is impossible -> Step 2 would loop forever.
    if E < V - 1 or E > max_edges:
        raise ValueError(
            f"E must satisfy V-1 <= E <= V*(V-1), i.e. {V - 1} <= E <= {max_edges}; got E={E}"
        )

    # Weights must be positive so that no negative cycles exist
    # (required so all three algorithms can run on the same graph).
    if w_min < 1 or w_min > w_max:
        raise ValueError(
            f"weight_range must satisfy 1 <= w_min <= w_max, got {weight_range}"
        )

    # A LOCAL random generator (not the global `random` module state).
    # This way, seeding here does not affect any other random code in the
    # program, and other code cannot disturb this graph's randomness.
    rng = random.Random(seed)

    edges = []          # the result: list of (u, v, w)
    existing = set()    # set of (u, v) pairs already used -> O(1) duplicate check

    # ------------------------------------------------------------------
    # Step 1: chain 0 -> 1 -> 2 -> ... -> V-1   (V-1 edges)
    # ------------------------------------------------------------------
    for i in range(V - 1):            # i = 0, 1, ..., V-2
        w = rng.randint(w_min, w_max)  # randint is inclusive on both ends
        edges.append((i, i + 1, w))
        existing.add((i, i + 1))

    # ------------------------------------------------------------------
    # Step 2: add random edges until we have exactly E edges
    # ------------------------------------------------------------------
    # "Rejection sampling": pick a random pair; if it is invalid
    # (self-loop or duplicate), throw it away and try again.
    # This is fast when the graph is sparse (e.g. E = 3V), because almost
    # every random pair is still free.
    while len(edges) < E:
        u = rng.randint(0, V - 1)
        v = rng.randint(0, V - 1)

        if u == v:                 # self-loop -> reject
            continue
        if (u, v) in existing:     # edge already exists -> reject
            continue

        w = rng.randint(w_min, w_max)
        edges.append((u, v, w))
        existing.add((u, v))

    return edges


def to_adjacency_list(V, edges):
    """
    Convert an edge list into an adjacency list.

    adj[u] is a list of (v, w) pairs: one entry for every edge u -> v
    with weight w.

    Memory: O(V + E). Iterating over the neighbours of u costs O(out-degree(u)),
    which is what lets Dijkstra/Bellman-Ford reach their O(E)-based bounds.
    """
    adj = [[] for _ in range(V)]   # V separate empty lists (NOT [[]] * V,
                                   # which would be V references to ONE list)
    for u, v, w in edges:
        adj[u].append((v, w))
    return adj


def to_adjacency_matrix(V, edges):
    """
    Convert an edge list into a V x V adjacency matrix.

    matrix[i][j] = weight of edge i -> j, if it exists
                 = 0                       if i == j  (distance to yourself)
                 = INF                     otherwise  (no direct edge)

    Memory: O(V^2). Used by Floyd-Warshall, which needs O(1) access to any
    pair (i, j).
    """
    # Build each row separately (again, avoid [[INF]*V]*V which shares rows).
    matrix = [[INF] * V for _ in range(V)]

    for i in range(V):
        matrix[i][i] = 0

    for u, v, w in edges:
        matrix[u][v] = w

    return matrix


def generate_dijkstra_worst_case(V, weight_range=(1, 100), seed=None):
    """
    Task 3 (E3) — an ADVERSARIAL complete graph for heap-based Dijkstra.

    Random graphs almost never make a heap-based Dijkstra do its worst-case
    work, because most relaxations FAIL (they do not improve dist[v]), and
    only successful relaxations touch the heap. This graph is built so that
    EVERY forward relaxation succeeds.

    Forward edges i -> k (i < k), weights chosen on purpose:
        w(0, k) = 2k
        w(i, k) = 2(k - i) - 1        for i >= 1
    Final distances: dist[0] = 0, dist[k] = k + 1 for k >= 1 (via the chain).
    Nodes are therefore finalised in the order 0, 1, 2, ..., V-1, and when
    node i is finalised, the path through i to any later node k costs
        dist[i] + w(i, k) = 2k - i,
    which is exactly 1 less than the path through i-1 (2k - i + 1).
    So all V(V-1)/2 forward edges are successful relaxations -> V(V-1)/2
    heap pushes, the maximum order possible (Theta(E)).

    Backward edges i -> k (i > k) get random weights in weight_range.
    They can never succeed (k is already final when i is processed), but
    they make the graph complete: E = V(V-1), the same size as the densest
    random graph in E2, so E2 (random) and E3 (adversarial) compare directly.

    Weights here go up to 2(V-1), outside [1, 100]; this graph is only used
    for the worst-case experiment, never for the baseline experiments.
    """
    rng = random.Random(seed)
    w_min, w_max = weight_range
    edges = []
    for i in range(V):
        for k in range(V):
            if i == k:
                continue
            if i < k:                                   # forward: adversarial
                w = 2 * k if i == 0 else 2 * (k - i) - 1
            else:                                       # backward: random
                w = rng.randint(w_min, w_max)
            edges.append((i, k, w))
    return edges
