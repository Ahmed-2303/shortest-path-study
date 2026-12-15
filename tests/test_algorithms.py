"""
Correctness tests. Run with:  python tests/test_algorithms.py
(or: python -m pytest tests)

Checks that Dijkstra (array), Dijkstra (heap), A* and Bellman-Ford all
return the SAME shortest distance on many random graphs, and that every
returned path is a real path whose weights add up to that distance.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from algorithms import bfs, dijkstra_array, dijkstra_heap, astar, bellman_ford, INF
from graphs import make_grid, make_random_graph


def path_cost(graph, path):
    total = 0
    for a, b in zip(path, path[1:]):
        total += min(w for v, w in graph[a] if v == b)
    return total


def test_hand_made_graph():
    #   0 --4--> 1 --1--> 3
    #   0 --1--> 2 --1--> 1      shortest 0->3 is 0-2-1-3 = 3
    g = [[(1, 4), (2, 1)], [(3, 1)], [(1, 1)], []]
    for fn in (dijkstra_array, dijkstra_heap, bellman_ford):
        r = fn(g, 0, 3)
        assert r.dist == 3 and r.path == [0, 2, 1, 3], fn.__name__
    # BFS picks the fewest edges (0-1-3) which costs 5, not the cheapest
    assert bfs(g, 0, 3).dist == 5


def test_grids_agree():
    for seed in range(20):
        g, coords, s, t, _ = make_grid(15, 15, seed=seed)
        ref = dijkstra_heap(g, s, t).dist
        assert dijkstra_array(g, s, t).dist == ref
        assert bellman_ford(g, s, t).dist == ref
        a = astar(g, s, t, coords)
        assert a.dist == ref
        if ref < INF:
            assert path_cost(g, a.path) == ref
            assert bfs(g, s, t).dist >= ref     # BFS is never better


def test_random_graphs_agree():
    for seed in range(10):
        g = make_random_graph(80, 400, seed=seed)
        ref = dijkstra_heap(g, 0, 79)
        assert dijkstra_array(g, 0, 79).dist == ref.dist
        assert bellman_ford(g, 0, 79).dist == ref.dist
        assert path_cost(g, ref.path) == ref.dist


def test_unreachable():
    g = [[(1, 2)], [], []]
    for fn in (bfs, dijkstra_array, dijkstra_heap, bellman_ford):
        assert fn(g, 0, 2).dist == INF


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")
