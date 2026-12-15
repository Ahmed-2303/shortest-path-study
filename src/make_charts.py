"""
make_charts.py - turns results/*.csv into PNG charts in charts/.
Run after benchmark.py:   python src/make_charts.py
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(__file__))
from graphs import make_grid
from algorithms import dijkstra_heap, astar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS = os.path.join(ROOT, "charts")
COLORS = {"BFS": "#257de0", "Dijkstra (array)": "#f47230", "Dijkstra (heap)": "#00b894",
          "A*": "#f2a600", "Bellman-Ford": "#ee7fac"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "figure.dpi": 150, "lines.linewidth": 2,
})


def read(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    os.makedirs(CHARTS, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, name), facecolor="white")
    plt.close(fig)
    print("saved charts/" + name)


def chart_time_vs_size(rows):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = [r for r in rows if r["weights"] == "traffic"]
    for algo, color in COLORS.items():
        pts = [(int(r["nodes"]), float(r["time_ms"])) for r in data if r["algorithm"] == algo]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=6, color=color, label=algo)
        ax.annotate(algo, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Number of nodes in the grid (log scale)")
    ax.set_ylabel("Run time in ms (log scale)")
    ax.set_title("Run time vs graph size (grid with traffic weights 1-9)", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    save(fig, "1_time_vs_size.png")


def chart_explored(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, mode, title in zip(axes, ("uniform", "traffic"), ("All roads cost 1", "Traffic weights 1-9")):
        data = [r for r in rows if r["weights"] == mode]
        sizes = [r["grid"] for r in data if r["algorithm"] == "Dijkstra (heap)"]
        x = range(len(sizes))
        w = 0.38
        for i, algo in enumerate(("Dijkstra (heap)", "A*")):
            ys = [int(r["explored"]) / 1000 for r in data if r["algorithm"] == algo]
            ax.bar([j + (i - 0.5) * (w + 0.02) for j in x], ys, width=w, color=COLORS[algo], label=algo)
        ax.set_xticks(list(x)); ax.set_xticklabels(sizes, rotation=45, fontsize=8)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Grid size")
    axes[0].set_ylabel("Nodes explored (thousands)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("A* explores fewer nodes only when its heuristic is close to the real cost",
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    save(fig, "2_nodes_explored.png")


def chart_bfs_error(rows):
    data = [r for r in rows if r["weights"] == "traffic"]
    sizes, extra = [], []
    for size in dict.fromkeys(r["grid"] for r in data):
        b = next(float(r["distance"]) for r in data if r["grid"] == size and r["algorithm"] == "BFS")
        d = next(float(r["distance"]) for r in data if r["grid"] == size and r["algorithm"] == "Dijkstra (heap)")
        sizes.append(size); extra.append((b - d) / d * 100)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(sizes, extra, color=COLORS["BFS"], width=0.6)
    for b, v in zip(bars, extra):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_ylabel("Extra cost vs optimal (%)")
    ax.set_xlabel("Grid size")
    ax.set_title("BFS route costs more than the true shortest route on weighted maps", color=TEXT, loc="left")
    save(fig, "3_bfs_extra_cost.png")


def chart_density(rows):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in ("Dijkstra (array)", "Dijkstra (heap)"):
        pts = [(int(r["edges"]), float(r["time_ms"])) for r in rows if r["algorithm"] == algo]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=6, color=COLORS[algo], label=algo)
    ax.set_xscale("log")
    ax.set_xlabel("Number of edges, 1,000 nodes (log scale: sparse -> dense)")
    ax.set_ylabel("Run time (ms)")
    ax.set_title("Heap beats array on sparse graphs; the gap closes as graphs get dense",
                 color=TEXT, loc="left")
    ax.legend(frameon=False)
    save(fig, "4_sparse_vs_dense.png")


def chart_search_area():
    """Picture of which cells Dijkstra and A* looked at on a 40x40 map."""
    side = 40
    graph, coords, s, t, blocked = make_grid(side, side, wall_prob=0.22, max_weight=1, seed=3)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    cmap = ListedColormap(["#ffffff", "#3a3a3a", "#cce3fd", "#f47230"])
    for ax, (name, res) in zip(axes, (("Dijkstra", _explored_cells(dijkstra_heap, graph, s, t)),
                                       ("A*", _explored_cells(astar, graph, s, t, coords)))):
        cells, path = res
        img = [[1 if blocked[r][c] else 0 for c in range(side)] for r in range(side)]
        for u in cells:
            img[u // side][u % side] = 2
        for u in path:
            img[u // side][u % side] = 3
        ax.imshow(img, cmap=cmap, vmin=0, vmax=3)
        ax.set_title(f"{name}: {len(cells)} cells explored", color=TEXT, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Light blue = explored, orange = shortest path, dark = blocked", color=MUTED, fontsize=10)
    save(fig, "5_search_area.png")


def _explored_cells(fn, graph, s, t, *extra):
    """Re-run while recording which nodes were explored (wraps the graph)."""
    seen = []

    class Spy(list):
        def __getitem__(self, u):
            if isinstance(u, int):
                seen.append(u)
            return list.__getitem__(self, u)
    res = fn(Spy(graph), s, t, *extra)
    return set(seen), res.path


if __name__ == "__main__":
    grid = read("grid_results.csv")
    chart_time_vs_size(grid)
    chart_explored(grid)
    chart_bfs_error(grid)
    chart_density(read("density_results.csv"))
    chart_search_area()
