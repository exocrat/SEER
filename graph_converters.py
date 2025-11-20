from numpy.typing import NDArray

import igraph as ig
import networkx as nx


def array_to_graph(arr: NDArray[int]) -> nx.Graph:
    """Convert a numpy array of a 2D map to a networkx graph."""
    rows, cols = arr.shape
    G = nx.Graph()

    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]

    for r in range(rows):
        for c in range(cols):
            if arr[r, c] == 1:
                G.add_node((r, c))

    for r in range(rows):
        for c in range(cols):
            if arr[r, c] != 1:
                continue
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and arr[nr, nc] == 1:
                    G.add_edge((r, c), (nr, nc))

    return G


def numpy_to_igraph(arr: NDArray[int]) -> ig.Graph:
    """Convert a numpy array of a 2D map to a igraph graph."""
    rows, cols = arr.shape
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]

    g = ig.Graph()
    
    node_ids = {}
    next_id = 0

    for r in range(rows):
        for c in range(cols):
            if arr[r, c] == 1:
                node_ids[(r, c)] = next_id
                next_id += 1

    g.add_vertices(next_id)
    
    g.vs["pos"] = [
        pos for pos, _id in sorted(node_ids.items(), key=lambda x: x[1])
    ]

    edge_list = []
    for r, c in node_ids:
        src = node_ids[(r, c)]
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if (nr, nc) in node_ids:
                tgt = node_ids[(nr, nc)]
                edge_list.append((src, tgt))

    g.add_edges(edge_list)

    return g
