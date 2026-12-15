"""
algorithms.py - five shortest-path algorithms written from scratch.

Every function returns a Result with:
    dist      - shortest distance from source to goal (inf if unreachable)
    path      - list of nodes on the shortest path
    explored  - how many nodes were taken out / processed (the "work" done)

Algorithm               Data structure used        Time complexity
-------------------------------------------------------------------------
BFS                     Queue (deque)              O(V + E)   (ignores weights)
Dijkstra (array)        Plain list, linear scan    O(V^2)
Dijkstra (binary heap)  Min-heap (heapq)           O((V + E) log V)
A* search               Min-heap + heuristic       O((V + E) log V), usually less work
Bellman-Ford            Edge relaxation, V-1 passes O(V * E)
"""
import heapq
from collections import deque
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class Result:
    dist: float
    path: list = field(default_factory=list)
    explored: int = 0


def _build_path(parent, source, goal):
    if goal is None or parent[goal] is None and goal != source:
        return []
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def _finish(dist, parent, source, goal, explored):
    """goal=None means 'find distances to ALL nodes' (single-source mode).
    Then dist reported = largest finite distance (the farthest node)."""
    if goal is None:
        return Result(max(d for d in dist if d < INF), [], explored)
    path = _build_path(parent, source, goal) if dist[goal] < INF else []
    return Result(dist[goal], path, explored)


# ---------------------------------------------------------------- BFS
def bfs(graph, source, goal):
    """Fewest edges, NOT least weight. Fast but wrong on weighted graphs.
    We report the real weighted length of the path it finds."""
    n = len(graph)
    parent = [None] * n
    seen = [False] * n
    seen[source] = True
    q = deque([source])
    explored = 0
    while q:
        u = q.popleft()
        explored += 1
        if u == goal:
            break
        for v, _w in graph[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)
    if not seen[goal]:
        return Result(INF, [], explored)
    path = _build_path(parent, source, goal)
    weight = {(u, v): w for u in path for v, w in graph[u]}
    dist = sum(weight[(path[i], path[i + 1])] for i in range(len(path) - 1))
    return Result(dist, path, explored)


# ---------------------------------------------------------------- Dijkstra (array)
def dijkstra_array(graph, source, goal):
    """Dijkstra where the next node is found by scanning every node: O(V^2)."""
    n = len(graph)
    dist = [INF] * n
    parent = [None] * n
    done = [False] * n
    dist[source] = 0
    explored = 0
    for _ in range(n):
        u, best = -1, INF
        for i in range(n):                 # linear scan = the O(V) step
            if not done[i] and dist[i] < best:
                u, best = i, dist[i]
        if u == -1:
            break
        done[u] = True
        explored += 1
        if u == goal:
            break
        for v, w in graph[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
    return _finish(dist, parent, source, goal, explored)


# ---------------------------------------------------------------- Dijkstra (heap)
def dijkstra_heap(graph, source, goal):
    """Dijkstra with a binary min-heap (lazy deletion of stale entries)."""
    n = len(graph)
    dist = [INF] * n
    parent = [None] * n
    dist[source] = 0
    heap = [(0, source)]
    explored = 0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue                        # stale entry, skip
        explored += 1
        if u == goal:
            break
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))
    return _finish(dist, parent, source, goal, explored)


# ---------------------------------------------------------------- A*
def astar(graph, source, goal, coords, min_weight=1):
    """A* with Manhattan-distance heuristic. Admissible because every step
    costs at least min_weight, so the answer is still optimal."""
    n = len(graph)
    gr, gc = coords[goal]

    def h(u):
        r, c = coords[u]
        return (abs(r - gr) + abs(c - gc)) * min_weight

    g = [INF] * n
    parent = [None] * n
    closed = [False] * n
    g[source] = 0
    heap = [(h(source), 0, source)]
    explored = 0
    while heap:
        _f, d, u = heapq.heappop(heap)
        if closed[u] or d > g[u]:
            continue
        closed[u] = True
        explored += 1
        if u == goal:
            break
        for v, w in graph[u]:
            nd = d + w
            if nd < g[v]:
                g[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd + h(v), nd, v))
    return Result(g[goal], _build_path(parent, source, goal) if g[goal] < INF else [], explored)


# ---------------------------------------------------------------- Bellman-Ford
def bellman_ford(graph, source, goal):
    """Relax every edge up to V-1 times. Stops early if a pass changes nothing.
    Slowest, but the only one here that also works with negative weights."""
    n = len(graph)
    dist = [INF] * n
    parent = [None] * n
    dist[source] = 0
    passes = 0
    for _ in range(n - 1):
        changed = False
        passes += 1
        for u in range(n):
            du = dist[u]
            if du == INF:
                continue
            for v, w in graph[u]:
                if du + w < dist[v]:
                    dist[v] = du + w
                    parent[v] = u
                    changed = True
        if not changed:
            break
    # 'explored' = number of full passes over all edges
    return _finish(dist, parent, source, goal, passes)


ALGORITHMS = {
    "BFS": bfs,
    "Dijkstra (array)": dijkstra_array,
    "Dijkstra (heap)": dijkstra_heap,
    "A*": astar,
    "Bellman-Ford": bellman_ford,
}
