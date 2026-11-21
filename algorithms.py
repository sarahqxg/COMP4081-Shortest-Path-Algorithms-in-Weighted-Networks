"""
algorithms.py
=============
Task 1 — Baseline shortest-path algorithms for COMP4081 coursework.

All three are the STANDARD (unoptimised) versions, written in pure Python:

    dijkstra(V, adj, source)       array-scan version, O(V^2 + E) = O(V^2)
    bellman_ford(V, adj, source)   V-1 full passes, O(V * E)
    floyd_warshall(V, matrix)      triple loop,      O(V^3)

Input representations come from graph_generator.py:
    adj    : adjacency list,   adj[u] = [(v, w), ...]
    matrix : adjacency matrix, matrix[i][j] = w / 0 (i == j) / INF

These functions contain NO timing code — benchmarking is done elsewhere,
so the measured time is purely the algorithm itself.
"""

from graph_generator import INF


# ======================================================================
# Dijkstra's algorithm (baseline: linear array scan, no heap)
# ======================================================================
def dijkstra(V, adj, source=0):
    """
    Single-source shortest paths for graphs with NON-NEGATIVE weights.

    Idea (greedy):
        Keep a tentative distance for every node. Repeatedly pick the
        unvisited node u with the smallest tentative distance. Because all
        weights are non-negative, no later path can make u's distance
        smaller, so u is now FINAL. Then relax every edge leaving u.

    Baseline choice:
        "Pick the smallest" is done by scanning ALL V nodes -> O(V) per
        step, V steps -> O(V^2). (A heap would make this O(log V); that is
        a possible Task 3 optimisation, so it is deliberately NOT used here.)

    Parameters
    ----------
    V      : number of nodes
    adj    : adjacency list, adj[u] = [(v, w), ...]
    source : start node (default 0)

    Returns
    -------
    dist : list of length V, dist[v] = shortest distance source -> v
           (INF if v is unreachable)
    """
    dist = [INF] * V          # tentative distances, all unknown at first
    dist[source] = 0          # distance from source to itself is 0
    visited = [False] * V     # visited[u] = True once dist[u] is final

    # Each iteration finalises exactly one node -> at most V iterations.
    for _ in range(V):

        # --- 1. Find the unvisited node with the smallest distance: O(V) ---
        u = -1                # -1 means "not found yet"
        best = INF
        for i in range(V):
            if not visited[i] and dist[i] < best:
                best = dist[i]
                u = i

        # If no reachable unvisited node is left, the remaining nodes are
        # unreachable (dist stays INF) -> stop early.
        # (With our chain generator every node is reachable, but the
        #  algorithm should still be correct on any graph.)
        if u == -1:
            break

        visited[u] = True     # dist[u] is now final

        # --- 2. Relax all outgoing edges of u: O(out-degree(u)) ---
        # Over the whole run, every edge is relaxed once -> O(E) in total.
        for v, w in adj[u]:
            # "Relaxation": is going source -> u -> v shorter than the
            # best path to v found so far?
            if not visited[v] and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w

    return dist


# ======================================================================
# Bellman-Ford algorithm (baseline: always V-1 passes, no early exit)
# ======================================================================
def bellman_ford(V, adj, source=0):
    """
    Single-source shortest paths. The algorithm also works with NEGATIVE
    edge weights; our generator only produces positive weights, so no
    negative cycles can exist and no negative-cycle check is performed.

    Idea:
        A shortest path in a graph with no negative cycles uses at most
        V-1 edges (otherwise it would repeat a node). After pass k of
        relaxing EVERY edge, all shortest paths that use <= k edges are
        correct. So V-1 passes are enough for every node.

    Baseline choice (strict textbook version):
        - Always performs all V-1 passes, even if distances stopped changing
          earlier. (Stopping early is a possible Task 3 optimisation, so it
          is deliberately NOT used here.)
        - Every pass relaxes EVERY edge, including edges leaving nodes that
          are still unreachable (dist[u] = INF). Those relaxations simply do
          nothing, because INF + w = INF is never < dist[v].

    Parameters
    ----------
    V      : number of nodes
    adj    : adjacency list, adj[u] = [(v, w), ...]
    source : start node (default 0)

    Returns
    -------
    dist : list of length V, dist[v] = shortest distance source -> v
           (INF if v is unreachable)
    """
    dist = [INF] * V
    dist[source] = 0

    # --- V-1 passes; each pass relaxes ALL E edges -> O(V * E) ---
    for _ in range(V - 1):
        # Looping over every u and every (v, w) in adj[u] visits each of the
        # E edges exactly once per pass.
        for u in range(V):
            for v, w in adj[u]:
                # Relaxation: is source -> u -> v shorter than the current
                # best known path to v?
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w

    return dist


# ======================================================================
# Floyd-Warshall algorithm (baseline: plain triple loop)
# ======================================================================
def floyd_warshall(V, matrix):
    """
    ALL-PAIRS shortest paths (every node to every other node).

    Idea (dynamic programming):
        dist_k[i][j] = shortest i -> j path that may only pass through
        intermediate nodes from {0, 1, ..., k}.
        When we allow node k as a new intermediate, the best i -> j path
        either does NOT use k (keep dist[i][j]) or goes i -> k -> j
        (dist[i][k] + dist[k][j]). Take the smaller one.
        After k = V-1, every node is allowed -> true shortest distances.

    The k loop MUST be the outermost loop: step k needs the results of
    step k-1 for every pair (i, j).

    Parameters
    ----------
    V      : number of nodes
    matrix : V x V adjacency matrix (INF = no edge, 0 on the diagonal)

    Returns
    -------
    dist : V x V list of lists, dist[i][j] = shortest distance i -> j
           (INF if unreachable). Row dist[0] corresponds to source 0.

    The input matrix is NOT modified (we work on a copy), so the same
    matrix can be reused for repeated benchmark runs.
    """
    # Copy each row (a shallow `matrix[:]` would still share the row lists).
    dist = [row[:] for row in matrix]

    # --- Three nested loops of V each -> exactly V^3 iterations: O(V^3) ---
    for k in range(V):              # allowed intermediate node
        for i in range(V):          # start node
            for j in range(V):      # end node
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]

    return dist
