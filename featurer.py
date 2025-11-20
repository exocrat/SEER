"""Feature vector for given node pair coordinates."""

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from graph_converters import array_to_graph


def normalize(x):
    return (x - x.min()) / (x.max() - x.min())


cl = np.loadtxt("closeness_scores.csv", delimiter=",")
bw = np.loadtxt("betweenness_scores.csv", delimiter=",")
ev = np.loadtxt("eccentricity_scores.csv", delimiter=",")
pr = np.loadtxt("harmonic_scores.csv", delimiter=",")
emb = np.loadtxt("node2vec_8d.csv", delimiter=",")

# Combination of centrality and node2vec
centralities = np.stack([
    normalize(cl),
    normalize(bw),
    normalize(ev),
    normalize(pr)
], axis = 1)

features = np.concatenate([centralities, emb], axis = 1)

# Node data in memory
maze = np.loadtxt("maze_256x256.csv", delimiter = ",", dtype = int)
G = array_to_graph(maze)
nodes = list(G.nodes())
node_index = {n: i for i, n in enumerate(nodes)}


def create_feature_vector(
    node: tuple[int,int], goal: tuple[int,int]
) -> np.ndarray:
    """Create proper feature vector."""
    ux, uy = node
    gx, gy = goal
    dx = gx - ux
    dy = gy - uy
    fU = features[node_index[node]]
    fG = features[node_index[goal]]
    return [
        ux, uy, gx, gy,
        *fU.tolist(), *fG.tolist(),
        dx, dy,
        #output:dist[u]
    ]
