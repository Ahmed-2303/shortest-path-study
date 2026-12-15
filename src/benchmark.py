"""
benchmark.py - runs all experiments and saves results to results/*.csv

Experiment 1: grid "city maps" of growing size, all 5 algorithms.
Experiment 2: random graphs with the same nodes but more and more edges
              (sparse -> dense), Dijkstra array vs Dijkstra heap.

Usage:  python src/benchmark.py          (takes about 1-2 minutes)
        python src/benchmark.py --quick  (small sizes only, ~10 seconds)
"""
import csv
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from algorithms import ALGORITHMS, astar, bfs
from graphs import make_grid, make_random_graph, edge_count

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
REPEATS = 3

# Slow algorithms are skipped on big inputs (they would take minutes).
LIMITS = {"Dijkstra (array)": 5_000, "Bellman-Ford": 25_000}


def time_it(fn, *args):
    times, res = [], None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        res = fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), res


def reachable_grid(side, max_weight):
    """Try seeds 42, 43, ... until start and goal are connected."""
    seed = 42
    while True:
        graph, coords, s, t, blocked = make_grid(side, side, max_weight=max_weight, seed=seed)
        if bfs(graph, s, t).dist < float("inf"):
            return graph, coords, s, t
        seed += 1


def experiment_grids(sides):
    rows = []
    for mode, max_w in (("uniform", 1), ("traffic", 9)):
      for side in sides:
        graph, coords, s, t = reachable_grid(side, max_w)
        n, e = len(graph), edge_count(graph)
        for name, fn in ALGORITHMS.items():
            if n > LIMITS.get(name, 10**9):
                continue
            args = (graph, s, t, coords) if fn is astar else (graph, s, t)
            ms, res = time_it(fn, *args)
            rows.append({
                "weights": mode, "grid": f"{side}x{side}", "nodes": n, "edges": e, "algorithm": name,
                "time_ms": round(ms, 3), "distance": res.dist,
                "path_length": len(res.path), "explored": res.explored,
            })
            print(f"{mode:<8}{side:>4}x{side:<4} {name:<18} {ms:10.2f} ms  dist={res.dist}  explored={res.explored}")
    return rows


def experiment_density(n, edge_counts):
    rows = []
    for m in edge_counts:
        graph = make_random_graph(n, m)
        e = edge_count(graph)
        for name in ("Dijkstra (array)", "Dijkstra (heap)"):
            ms, res = time_it(ALGORITHMS[name], graph, 0, None)  # all nodes
            rows.append({"nodes": n, "edges": e, "avg_degree": round(e / n, 1),
                         "algorithm": name, "time_ms": round(ms, 3), "farthest_distance": res.dist})
            print(f"n={n} E={e:>8} {name:<18} {ms:10.2f} ms  farthest={res.dist}")
    return rows


def save(rows, filename):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, filename)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    sides = [10, 25, 50] if quick else [10, 25, 50, 70, 100, 150, 200, 300]
    print("== Experiment 1: grid maps ==")
    save(experiment_grids(sides), "grid_results.csv")
    print("\n== Experiment 2: sparse vs dense ==")
    n = 300 if quick else 1000
    counts = [2 * n, 10 * n, 50 * n, 200 * n, n * (n - 1) // 2] if not quick else [2 * n, 50 * n]
    save(experiment_density(n, counts), "density_results.csv")
