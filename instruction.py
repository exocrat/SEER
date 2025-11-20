"""Creation of path data to act as "instructions" for an MLP."""

from numpy.typing import NDArray

import csv
import heapq
import networkx as nx
import numpy as np
import random

from graph_converters import array_to_graph


def normalize(x: list) -> list:
    """Normalize the given distribution."""
    return (x - x.min()) / (x.max() - x.min())


def dijkstra_from_goal(G: nx.Graph, goal: tuple[int, int]) -> dict:
    """Compute Dijkstra map from a node."""
    dist = {goal: 0.0}
    pq = [(0.0, goal)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue

        ux, uy = u
        for v in G.neighbors(u):
            vx, vy = v
            w = np.hypot(vx - ux, vy - uy)
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    return dist


# Loading data
cl = np.loadtxt("closeness_scores.csv", delimiter=",")
bw = np.loadtxt("betweenness_scores.csv", delimiter=",")
ev = np.loadtxt("eccentricity_scores.csv", delimiter=",")
pr = np.loadtxt("harmonic_scores.csv", delimiter=",")
emb = np.loadtxt("node2vec_8d.csv", delimiter=",")

centralities = np.stack(
    [normalize(cl), normalize(bw), normalize(ev), normalize(pr)], axis = 1
)
features = np.concatenate([centralities, emb], axis = 1)

maze = np.loadtxt("maze_256x256.csv", delimiter = ",", dtype = int)
G = array_to_graph(maze)

nodes = list(G.nodes())
node_index = {n: i for i, n in enumerate(nodes)}


# Setting parameters for shortest path data computation
NUM_GOALS = 32  # normal: 16 # small: 16
NODES_PER_GOAL = 1024  # normal: 256 # small: 64

# Non-diversity sampled important nodes
##important_nodes = [n for n in nodes if G.degree[n] >= 3]

# Diversity sampling of important nodes
junctions = [n for n in nodes if G.degree[n] >= 3]
important_nodes = []
MIN_DIST = 4  # small & normal: 16

def far_from_all(n):
    return all(abs(n[0]-m[0]) + abs(n[1]-m[1]) >= MIN_DIST  
               for m in important_nodes)

for n in junctions:
    if far_from_all(n):
        important_nodes.append(n)

print("No. of important nodes:", len(important_nodes))

dataset = []

# Randomly sampled nodes
for gi in range(NUM_GOALS):
    goal = random.choice(nodes)
    print(f"[{gi+1}/{NUM_GOALS}] Dijkstra computation: start node {goal}")

    dist = dijkstra_from_goal(G, goal)

    gx, gy = goal
    fG = features[node_index[goal]]

    sampled_nodes = random.sample(nodes, NODES_PER_GOAL)

    for u in sampled_nodes:
        ux, uy = u
        idx = node_index[u]
        fU = features[idx]

        dx = gx - ux
        dy = gy - uy

        dataset.append([
            ux, uy, gx, gy,
            *fU.tolist(), *fG.tolist(),
            dx, dy,
            dist[u]
        ])

# Important nodes
for u in important_nodes:
    goal = random.choice(nodes)
    dist = dijkstra_from_goal(G, goal)

    gx, gy = goal
    fG = features[node_index[goal]]

    ux, uy = u
    fU = features[node_index[u]]

    dx = gx - ux
    dy = gy - uy

    dataset.append([
        ux, uy, gx, gy,
        *fU.tolist(), *fG.tolist(),
        dx, dy,
        dist[u]
    ])

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

### Shortest Path Dataset CSV

# >>> --- ~ --- ~ --- ~ --- ~ --- ~ << || >> ~ --- ~ --- ~ --- ~ --- ~ --- <<< #

header = (
    ["ux", "uy", "gx", "gy"] +
    [f"u_f{i}" for i in range(12)] +
    [f"g_f{i}" for i in range(12)] +
    ["dx", "dy", "label"]
)

with open("training_data_large.csv", "w", newline = "") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(dataset)

print("Saved as: training_data_large.csv.")

print("Number of node pairs:", len(dataset))
