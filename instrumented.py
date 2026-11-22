"""
instrumented.py
===============
Task 3 — Operation-counting copies of the Dijkstra variants.

These functions are NEVER timed. Adding counters inside the real
algorithms would slow them down and distort the benchmark, so the
counting lives in separate copies here. They run the same logic as
algorithms.dijkstra / optimized.* and additionally return a dict of
counts that EXPLAINS the measured times, for example:

    pushes        items added to the priority queue (heap or buckets)
    pops          items removed from it
    stale_pops    removed items that were out of date (wasted work)
    edges_scanned edge (u, v, w) examined in a relaxation loop
    relaxations   successful relaxations (dist[v] decreased)
    scan_steps    D0 only: nodes inspected while searching for the minimum
    bucket_steps  D5 only: bucket positions visited (incl. empty ones)

D3 is not listed: it performs exactly the same operations as D2
(only Python overhead differs), so its counts equal D2's.

Each function returns (dist, counts). `dist` is checked against the real
algorithm in the notebook, which proves the copies follow the same logic.
"""

import heapq

from graph_generator import INF
from optimized import _sift_up, _sift_down


def count_d0(V, adj, source=0):
    """D0 baseline (array scan), with counters."""
    c = {"scan_steps": 0, "edges_scanned": 0, "relaxations": 0}
    dist = [INF] * V
    dist[source] = 0
    visited = [False] * V
    for _ in range(V):
        u, best = -1, INF
        for i in range(V):
            c["scan_steps"] += 1
            if not visited[i] and dist[i] < best:
                best, u = dist[i], i
        if u == -1:
            break
        visited[u] = True
        for v, w in adj[u]:
            c["edges_scanned"] += 1
            if not visited[v] and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                c["relaxations"] += 1
    return dist, c


def count_d1(V, adj, source=0):
    """D1 heap + lazy deletion, no stale skip, with counters."""
    c = {"pushes": 1, "pops": 0, "stale_pops": 0, "edges_scanned": 0,
         "relaxations": 0, "max_heap": 1}
    dist = [INF] * V
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        c["pops"] += 1
        if d > dist[u]:
            c["stale_pops"] += 1    # counted, but (as in D1) NOT skipped
        for v, w in adj[u]:
            c["edges_scanned"] += 1
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(heap, (dist[v], v))
                c["pushes"] += 1
                c["relaxations"] += 1
                c["max_heap"] = max(c["max_heap"], len(heap))
    return dist, c


def count_d2(V, adj, source=0):
    """D2 heap + lazy deletion + stale skip, with counters."""
    c = {"pushes": 1, "pops": 0, "stale_pops": 0, "edges_scanned": 0,
         "relaxations": 0, "max_heap": 1}
    dist = [INF] * V
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        c["pops"] += 1
        if d > dist[u]:
            c["stale_pops"] += 1
            continue
        for v, w in adj[u]:
            c["edges_scanned"] += 1
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(heap, (dist[v], v))
                c["pushes"] += 1
                c["relaxations"] += 1
                c["max_heap"] = max(c["max_heap"], len(heap))
    return dist, c


def count_d4(V, adj, source=0):
    """D4 indexed heap with decrease-key, with counters."""
    c = {"pushes": 1, "pops": 0, "decrease_keys": 0, "edges_scanned": 0,
         "relaxations": 0, "max_heap": 1}
    dist = [INF] * V
    dist[source] = 0
    pos = [-1] * V
    heap = [source]
    pos[source] = 0
    while heap:
        u = heap[0]
        last = heap.pop()
        pos[u] = -1
        c["pops"] += 1
        if heap:
            heap[0] = last
            pos[last] = 0
            _sift_down(heap, pos, dist, 0)
        du = dist[u]
        for v, w in adj[u]:
            c["edges_scanned"] += 1
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                c["relaxations"] += 1
                if pos[v] == -1:
                    heap.append(v)
                    pos[v] = len(heap) - 1
                    c["pushes"] += 1
                    c["max_heap"] = max(c["max_heap"], len(heap))
                else:
                    c["decrease_keys"] += 1
                _sift_up(heap, pos, dist, pos[v])
    return dist, c


def count_d5(V, adj, source=0):
    """D5 Dial's bucket queue, with counters."""
    c = {"pushes": 1, "pops": 0, "stale_pops": 0, "edges_scanned": 0,
         "relaxations": 0, "bucket_steps": 0}
    C = 0
    for edges in adj:
        for _, w in edges:
            if w > C:
                C = w
    nb = C + 1
    dist = [INF] * V
    dist[source] = 0
    buckets = [[] for _ in range(nb)]
    buckets[0].append(source)
    pending = 1
    d = 0
    while pending:
        c["bucket_steps"] += 1
        bucket = buckets[d % nb]
        while bucket:
            u = bucket.pop()
            pending -= 1
            c["pops"] += 1
            if dist[u] != d:
                c["stale_pops"] += 1
                continue
            for v, w in adj[u]:
                c["edges_scanned"] += 1
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    buckets[nd % nb].append(v)
                    pending += 1
                    c["pushes"] += 1
                    c["relaxations"] += 1
        d += 1
    return dist, c


# Registry used by the notebook: variant name -> counting function.
COUNTERS = {
    "D0 array scan": count_d0,
    "D1 heap, no stale skip": count_d1,
    "D2 heap + stale skip": count_d2,
    "D4 indexed heap": count_d4,
    "D5 Dial buckets": count_d5,
}
