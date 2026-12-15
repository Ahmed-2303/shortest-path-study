"""
demo.py - live demo for the presentation.

Builds a small city map, runs all five algorithms on it, prints a table of
results and draws the shortest path in the terminal.

Usage:
    python src/demo.py                 (20 x 20 map, traffic weights)
    python src/demo.py 30 uniform      (30 x 30 map, every road costs 1)
    python src/demo.py 15 traffic 5    (15 x 15 map, random seed 5)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from algorithms import ALGORITHMS, astar, bfs
from graphs import make_grid, edge_count


def main():
    side = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    mode = sys.argv[2] if len(sys.argv) > 2 else "traffic"
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    max_w = 1 if mode == "uniform" else 9

    while True:   # pick a seed where start and goal are connected
        graph, coords, s, t, blocked = make_grid(side, side, max_weight=max_w, seed=seed)
        if bfs(graph, s, t).path:
            break
        seed += 1

    print(f"\nCity map {side}x{side}  |  {len(graph)} junctions, {edge_count(graph)} roads"
          f"  |  weights: {mode}  |  seed {seed}")
    print(f"Start = top-left (S), Goal = bottom-right (G)\n")
    print(f"{'Algorithm':<18}{'Time (ms)':>11}{'Route cost':>12}{'Steps':>8}{'Explored':>10}")
    print("-" * 59)
    best = None
    for name, fn in ALGORITHMS.items():
        args = (graph, s, t, coords) if fn is astar else (graph, s, t)
        t0 = time.perf_counter()
        res = fn(*args)
        ms = (time.perf_counter() - t0) * 1000
        note = "  (passes)" if name == "Bellman-Ford" else ""
        print(f"{name:<18}{ms:>11.3f}{res.dist:>12}{len(res.path):>8}{res.explored:>10}{note}")
        if name == "Dijkstra (heap)":
            best = res

    on_path = set(best.path)
    print(f"\nShortest route (cost {best.dist}) found by Dijkstra:\n")
    for r in range(side):
        line = ""
        for c in range(side):
            u = r * side + c
            if u == s:
                line += "S "
            elif u == t:
                line += "G "
            elif blocked[r][c]:
                line += "# "
            elif u in on_path:
                line += "* "
            else:
                line += ". "
        print("  " + line)
    print("\n  # = blocked   * = route   . = open road\n")


if __name__ == "__main__":
    main()
