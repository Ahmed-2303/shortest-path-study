"""
graphs.py - builds the test graphs used in the study.

A graph is stored as an ADJACENCY LIST:
    graph[u] = [(v, weight), (v2, weight2), ...]
Nodes are numbered 0 .. n-1.

Two kinds of graphs are generated:
  1. Grid graphs  - like a city map. Each cell is a junction, roads go
                    up/down/left/right, some cells are blocked (buildings).
  2. Random graphs - n nodes with a chosen number of edges, used to compare
                    sparse graphs (few edges) with dense graphs (many edges).
All graphs use a fixed random seed, so every run gives the same data.
"""
import random


def make_grid(rows, cols, wall_prob=0.2, max_weight=9, seed=42):
    """Return (graph, coords, start, goal) for a rows x cols grid.

    coords[u] = (row, col) of node u. Needed by A* for its heuristic.
    Walls are removed from the start and goal corners so a path usually exists.
    """
    rng = random.Random(seed)
    blocked = [[rng.random() < wall_prob for _ in range(cols)] for _ in range(rows)]
    blocked[0][0] = False
    blocked[rows - 1][cols - 1] = False
    # cost of entering a cell (traffic level 1..max_weight)
    cost = [[rng.randint(1, max_weight) for _ in range(cols)] for _ in range(rows)]

    def node(r, c):
        return r * cols + c

    n = rows * cols
    graph = [[] for _ in range(n)]
    coords = [(u // cols, u % cols) for u in range(n)]
    for r in range(rows):
        for c in range(cols):
            if blocked[r][c]:
                continue
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not blocked[nr][nc]:
                    graph[node(r, c)].append((node(nr, nc), cost[nr][nc]))
    return graph, coords, node(0, 0), node(rows - 1, cols - 1), blocked


def make_random_graph(n, m, max_weight=100, seed=7):
    """Random connected directed graph with n nodes and about m edges.

    First a chain 0->1->2->...->n-1 is added so every node is reachable,
    then the remaining edges are added at random.
    """
    rng = random.Random(seed)
    graph = [[] for _ in range(n)]
    edges = set()
    for u in range(n - 1):
        graph[u].append((u + 1, rng.randint(1, max_weight)))
        edges.add((u, u + 1))
    m = min(m, n * (n - 1))
    while len(edges) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and (u, v) not in edges:
            edges.add((u, v))
            graph[u].append((v, rng.randint(1, max_weight)))
    return graph


def edge_count(graph):
    return sum(len(adj) for adj in graph)
