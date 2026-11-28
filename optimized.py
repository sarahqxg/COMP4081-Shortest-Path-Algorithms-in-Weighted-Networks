"""
optimized.py
============
Task 3 — Optimised versions of Dijkstra's algorithm (ablation study).

The baseline D0 (array scan, O(V^2)) lives in algorithms.py. Here are five
variants, each adding or swapping ONE idea, so we can measure what every
technique contributes:

    D1  dijkstra_heap_nostale  ablated version of D2, without T3 stale-entry skip
    D2  dijkstra_heap          D1 + T3 stale-entry skip   <- main optimised version
    D3  dijkstra_heap_fast     D2 + T5 Python micro-optimisations
    D4  dijkstra_indexed_heap  T1 + T4 own heap with true decrease-key
    D5  dijkstra_dial          T6 Dial's bucket queue (uses integer weights)

All variants:
    - have the same signature f(V, adj, source=0) -> dist (like D0),
    - use the adjacency list adj[u] = [(v, w), ...],
    - are pure Python (built-ins + heapq), with NO timing code inside.

The central idea (shared by every variant):
    The baseline spends O(V) per step SCANNING all nodes to find the
    unvisited node with the smallest distance -> O(V^2) in total.
    A priority queue answers "which node is closest?" much faster.
"""

import heapq

from graph_generator import INF


# ======================================================================
# D1 — Binary heap + lazy deletion, WITHOUT the stale-entry skip
# ======================================================================
def dijkstra_heap_nostale(V, adj, source=0):
    """
    T1 (binary heap): keep (distance, node) pairs in a min-heap. heappop
       returns the pair with the smallest distance in O(log n), instead of
       scanning all V nodes in O(V).
       (Tuples compare by their first element first, so the heap is
        ordered by distance; ties are broken by node number.)

    T2 (lazy deletion): Python's heapq has no "decrease-key" operation.
       So when dist[v] improves we simply PUSH A NEW pair (new_dist, v)
       and leave the old, larger pair in the heap. The old pair is now
       "stale" (out of date). The heap can therefore hold up to E+1 pairs.

    This version deliberately does NOT detect stale pairs: when one is
    popped, u's edges are scanned again. That wastes work but is still
    correct — dist[u] is already final, so no relaxation can succeed.
    (Exists only so the ablation can measure what T3 adds.)
    """
    dist = [INF] * V
    dist[source] = 0
    heap = [(0, source)]            # start: only the source, at distance 0

    while heap:                     # until no candidate is left
        # Closest pair in the heap: O(log heap size). The distance part is
        # not needed (dist[u] is used instead), hence the name `_d`.
        _d, u = heapq.heappop(heap)

        # No stale check here (that is D2's improvement).
        for v, w in adj[u]:
            # Relaxation, exactly as in the baseline.
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(heap, (dist[v], v))   # lazy: add, never update

    return dist


# ======================================================================
# D2 — Binary heap + lazy deletion + stale-entry skip (MAIN VERSION)
# ======================================================================
def dijkstra_heap(V, adj, source=0):
    """
    Same as D1 plus T3 (stale-entry skip):

        d, u = heappop(heap)
        if d > dist[u]: continue

    Why this test detects stale pairs: dist[u] only ever DECREASES, and
    each decrease pushes a new pair. So the pair that carries the current
    value dist[u] is the newest one; any pair with d > dist[u] is an older,
    out-of-date one. We throw it away without looking at u's edges.

    Effect: each node's edge list is scanned only once (when its first,
    smallest pair is popped), so edge scanning is O(E) in total, exactly
    like the baseline. Only the heap operations cost O(log V) each.

    Note: no `visited` array is needed; the d > dist[u] test plays that role.
    """
    dist = [INF] * V
    dist[source] = 0
    heap = [(0, source)]

    while heap:
        d, u = heapq.heappop(heap)

        if d > dist[u]:             # T3: stale pair -> ignore it
            continue

        # Here d == dist[u] and dist[u] is FINAL (same greedy argument as
        # the baseline: all weights are positive).
        for v, w in adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(heap, (dist[v], v))

    return dist


# ======================================================================
# D3 — D2 + Python micro-optimisations
# ======================================================================
def dijkstra_heap_fast(V, adj, source=0):
    """
    Identical algorithm to D2 (same Big-O, same operations). Only Python
    "constant-factor" overheads are removed (T5):

      1. heappush / heappop are bound to LOCAL names. A local variable
         lookup is faster in Python than `heapq.heappush`, which needs a
         global lookup (heapq) plus an attribute lookup (.heappush) on
         every call.
      2. The popped distance d is reused instead of indexing dist[u]
         again, and the new distance nd = d + w is computed ONCE
         (D2 computes dist[u] + w twice and then reads dist[v] again).

    It answers: how much of the running time is interpreter overhead
    rather than algorithmic work?
    """
    push = heapq.heappush           # 1. local aliases
    pop = heapq.heappop

    dist = [INF] * V
    dist[source] = 0
    heap = [(0, source)]

    while heap:
        d, u = pop(heap)
        if d > dist[u]:             # stale-entry skip (as in D2)
            continue
        for v, w in adj[u]:
            nd = d + w              # 2. computed once; d == dist[u] here
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))

    return dist


# ======================================================================
# D4 — Indexed binary heap with true decrease-key
# ======================================================================
# The heap is a list of NODES, ordered by dist[node] (a min-heap):
#     heap[0] is the node with the smallest distance,
#     children of index i are at 2i+1 and 2i+2, parent at (i-1)//2.
# pos[node] = index of that node inside `heap` (-1 = not in heap).
# Keeping `pos` up to date lets us find a node in O(1) and move it,
# which is what "decrease-key" needs.

def _sift_up(heap, pos, dist, i):
    """Move heap[i] up while it is smaller than its parent. O(log n)."""
    node = heap[i]
    key = dist[node]
    while i > 0:
        parent = (i - 1) // 2
        p_node = heap[parent]
        if dist[p_node] <= key:     # heap order already holds -> stop
            break
        heap[i] = p_node            # move parent down one level
        pos[p_node] = i
        i = parent
    heap[i] = node                  # drop our node into its final slot
    pos[node] = i


def _sift_down(heap, pos, dist, i):
    """Move heap[i] down while a child is smaller. O(log n)."""
    n = len(heap)
    node = heap[i]
    key = dist[node]
    while True:
        child = 2 * i + 1                       # left child
        if child >= n:                          # no children -> stop
            break
        right = child + 1
        if right < n and dist[heap[right]] < dist[heap[child]]:
            child = right                       # pick the smaller child
        if dist[heap[child]] >= key:            # heap order holds -> stop
            break
        heap[i] = heap[child]                   # move child up one level
        pos[heap[i]] = i
        i = child
    heap[i] = node
    pos[node] = i


def dijkstra_indexed_heap(V, adj, source=0):
    """
    T4: instead of lazy deletion, every node is in the heap AT MOST ONCE.
    When dist[v] improves and v is already in the heap, we DECREASE its
    key in place (sift it up) instead of pushing a duplicate.

    Pros (in theory): heap size <= V (not E+1), no stale pops at all.
    Cons (in practice): the heap is written in pure Python, while
    heapq is implemented in C, so each operation is much slower.
    This variant tests whether "cleaner theory" beats "faster constants".
    """
    dist = [INF] * V
    dist[source] = 0
    pos = [-1] * V                  # -1 = not currently in the heap
    heap = [source]
    pos[source] = 0

    while heap:
        # --- extract-min: take the root, move the last node to the root,
        #     then sift it down to restore heap order. O(log V) ---
        u = heap[0]
        last = heap.pop()
        pos[u] = -1
        if heap:                    # (if u was the only node, heap is now empty)
            heap[0] = last
            pos[last] = 0
            _sift_down(heap, pos, dist, 0)

        # dist[u] is final. Every node is extracted at most once, because
        # once out of the heap its distance can never improve again.
        du = dist[u]
        for v, w in adj[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                if pos[v] == -1:            # not in heap -> insert
                    heap.append(v)
                    pos[v] = len(heap) - 1
                # in both cases v's key just got smaller -> sift up
                # (for a new node this is the normal "insert" sift-up;
                #  for an existing node this IS decrease-key)
                _sift_up(heap, pos, dist, pos[v])

    return dist


# ======================================================================
# D5 — Dial's algorithm (bucket queue for small integer weights)
# ======================================================================
def dijkstra_dial(V, adj, source=0):
    """
    T6: our weights are INTEGERS in [1, C] (C = 100 by default). So every
    distance is an integer, and we can use an array of "buckets" instead
    of a heap: bucket[d] holds the nodes whose tentative distance is d.
    We sweep d = 0, 1, 2, ... and settle the nodes found in each bucket.
    No comparisons between keys are needed at all.

    Circular buckets: while we are processing distance d, every new
    tentative distance lies in [d+1, d+C] (weights are 1..C). So only C+1
    distinct distances can be "alive" at once, and C+1 buckets reused
    circularly (index = distance % (C+1)) are enough.

    Lazy deletion again: a node may sit in several buckets; an entry is
    stale if the node's distance is no longer equal to the bucket's d.

    Cost: O(E) relaxations + O(V) settles + O(maxdist) empty-bucket steps,
    where maxdist <= (V-1)*C. No log factor, but the sweep cost depends on
    the weights.
    """
    # C = largest edge weight. Computed here (O(E)), so it is part of the
    # measured time — the algorithm does not get any extra information.
    C = 0
    for edges in adj:
        for _, w in edges:
            if w > C:
                C = w
    nb = C + 1                      # number of circular buckets

    dist = [INF] * V
    dist[source] = 0
    buckets = [[] for _ in range(nb)]
    buckets[0].append(source)
    pending = 1                     # entries currently stored in all buckets

    d = 0                           # the distance being processed now
    while pending:                  # stop when every bucket is empty
        bucket = buckets[d % nb]
        while bucket:
            u = bucket.pop()
            pending -= 1
            if dist[u] != d:        # stale entry (dist[u] got smaller later)
                continue
            # dist[u] == d is final: every smaller distance was already
            # processed. Each (node, distance) pair is pushed at most once
            # (dist only decreases strictly), so u is settled exactly once.
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    # w >= 1 and w <= C, so nd % nb != d % nb:
                    # we never append to the bucket we are emptying.
                    buckets[nd % nb].append(v)
                    pending += 1
        d += 1                      # move on to the next distance

    return dist
