"""Generation of maps and node features."""

from numpy.typing import NDArray

import igraph as ig
import matplotlib
import networkx as nx
import numpy as np
import random
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from node2vec import Node2Vec

from graph_converters import array_to_graph, numpy_to_igraph
from procgen import generate_map

# 2D maze map creation
maze = generate_map(131072, 256, 256)
G = array_to_graph(maze)
np.savetxt("maze_256x256.csv", maze, fmt="%d", delimiter=",")
pos = {node: (node[1], -node[0]) for node in G.nodes()}

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

### Centrality Scores (4 Dimensions)

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

nodes = list(G.nodes())
index = {n: i for i, n in enumerate(nodes)}
edges = [(index[u], index[v]) for u, v in G.edges()]

graph = ig.Graph(edges = edges, directed = False)
graph.vs["name"] = nodes

print("Calculating centrality scores.")

# Calculating centrality scores
cl_score = np.array(graph.closeness())
bw_score = np.array(graph.betweenness())
ev_score = np.array(graph.eccentricity())
pr_score = np.array(graph.harmonic_centrality())

# Saving centrality scores
np.savetxt("closeness_scores.csv", cl_score, delimiter = ",")
np.savetxt("betweenness_scores.csv", bw_score, delimiter = ",")
np.savetxt("eccentricity_scores.csv", ev_score, delimiter = ",")
np.savetxt("harmonic_scores.csv", pr_score, delimiter = ",")

# Loading centrality scores
cl_score = np.loadtxt("closeness_scores.csv", delimiter = ",")
bw_score = np.loadtxt("betweenness_scores.csv", delimiter = ",")
ev_score = np.loadtxt("eccentricity_scores.csv", delimiter = ",")
pr_score = np.loadtxt("harmonic_scores.csv", delimiter = ",")

# Calculating normalised scores
cl_norm = (cl_score - cl_score.min()) / (cl_score.max() - cl_score.min())
bw_norm = (bw_score - bw_score.min()) / (bw_score.max() - bw_score.min())
ev_norm = (ev_score - ev_score.min()) / (ev_score.max() - ev_score.min())
pr_norm = (pr_score - pr_score.min()) / (pr_score.max() - pr_score.min())

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

### Node2Vec (8 Dimensions)

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

print("Calculating node2vec features.")

# Create walks (this is parallelized)
node2vec = Node2Vec(
    G,
    dimensions = 8,
    walk_length = 40,
    num_walks = 5,
    p = 1.0,
    q = 1.0,
    workers = 8
)

model = node2vec.fit(window=10, min_count=1, batch_words=4)

# Ordered embedding matrix (same order as maze CSV)
nodes = list(G.nodes())
node_index = {n: i for i, n in enumerate(nodes)}
embedding = np.zeros((len(nodes), 8), dtype = np.float32)
for n in nodes:
    emb[node_index[n]] = model.wv[str(n)]

print("Node2vec embedding shape:", embedding.shape)

# (optional) save to disk
np.savetxt("node2vec_8d.csv", embedding, delimiter = ",")

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

### Centrality Score Displays

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

# 1st score (closeness display)
cmap_cl = LinearSegmentedColormap.from_list(
    "black_to_red",
    [(0.2, 0.2, 0.2), (1, 0.2, 0.1)]
)

cl_colors = [cmap_cl(v) for v in cl_norm]

plt.figure(figsize = (16, 16))
nx.draw(
    G, pos,
    node_color = cl_colors,
    with_labels = False,
    node_size = 8,
    edge_color = "black",
    node_shape = "s"
)
plt.title(
    "256x256 map closeness centrality (~32k nodes)",
    family = "monospace",
    color = "red",
    fontsize = 32,
    y = 0.95
)
plt.gca().set_aspect("equal", "box")

plt.savefig(
    "maze_closeness.png",
    dpi = 256,
    bbox_inches = "tight",
    facecolor = "black"
)

plt.show()

# 2nd score (betweenness display)
cmap_bw = LinearSegmentedColormap.from_list(
    "black_to_green",
    [(0.2, 0.2, 0.2), (0, 0.9, 0.8)]
)

bw_colors = [cmap_bw(v) for v in bw_norm]

plt.figure(figsize = (16, 16))
nx.draw(
    G, pos,
    node_color = bw_colors,
    with_labels = False,
    node_size = 8,
    edge_color = "black",
    node_shape = "s"
)
plt.title(
    "256x256 map betweenness centrality (~32k nodes)",
    family = "monospace",
    color = "darkcyan",
    fontsize = 32,
    y = 0.95
)
plt.gca().set_aspect("equal", "box")

plt.savefig(
    "maze_betweenness.png",
    dpi = 256,
    bbox_inches = "tight",
    facecolor = "black"
)

plt.show()

# 3rd score (eccentricity display)
cmap_ev = LinearSegmentedColormap.from_list(
    "black_to_blue",
    [(0.2, 0.2, 0.2), (0, 0.4, 1.2)]
)

ev_colors = [cmap_ev(v) for v in ev_norm]

plt.figure(figsize = (16, 16))
nx.draw(
    G, pos,
    node_color = ev_colors,
    with_labels = False,
    node_size = 8,
    edge_color = "black",
    node_shape = "s",
)
plt.title(
    "256x256 map eccentricity (~32k nodes)",
    family = "monospace",
    color = "royalblue",
    fontsize = 32,
    y = 0.95
)
plt.gca().set_aspect("equal", "box")

plt.savefig(
    "maze_eccentricity.png",
    dpi = 256,
    bbox_inches = "tight",
    facecolor = "black"
)

plt.show()

# 4th score (harmonic display)
cmap_pr = LinearSegmentedColormap.from_list(
    "black_to_yellow",
    [(0.2, 0.2, 0.2), (0.7, 0.7, 0.2)]
)

pr_colors = [cmap_pr(v) for v in pr_norm]

plt.figure(figsize = (16, 16))
nx.draw(
    G, pos,
    node_color = pr_colors,
    with_labels = False,
    node_size = 8,
    edge_color = "black",
    node_shape = "s"
)
plt.title(
    "256x256 map harmonic centrality (~32k nodes)",
    family = "monospace",
    color = "goldenrod",
    fontsize = 32,
    y = 0.95
)
plt.gca().set_aspect("equal", "box")

plt.savefig(
    "maze_harmonic.png",
    dpi = 256,
    bbox_inches = "tight",
    facecolor = "black"
)

plt.show()
