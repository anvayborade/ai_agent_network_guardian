from pathlib import Path
import numpy as np
import pandas as pd

IN_FILE = Path("data/raw/public/time_series.csv")
OUT_FILE = Path("data/raw/public/topology.csv")

df = pd.read_csv(IN_FILE)
df["node_id"] = df["node_id"].astype(int)

pivot = df.pivot_table(
    index="timestamp",
    columns="node_id",
    values="throughput",
    fill_value=0.0
)

nodes = list(pivot.columns)
X = pivot.values

corr = np.corrcoef(X.T)
corr = np.nan_to_num(corr)

k = 3

# top-k neighbors for each node
topk = {}
for i, node in enumerate(nodes):
    ranked = np.argsort(-corr[i])
    neighbors = [j for j in ranked if j != i][:k]
    topk[i] = set(neighbors)

edges = set()

# mutual kNN only
for i in range(len(nodes)):
    for j in topk[i]:
        if i in topk[j]:
            a, b = sorted([int(nodes[i]), int(nodes[j])])
            edges.add((a, b))

# add ring edges so graph stays connected
for i in range(len(nodes)):
    a = int(nodes[i])
    b = int(nodes[(i + 1) % len(nodes)])
    edges.add(tuple(sorted([a, b])))

topology = pd.DataFrame(sorted(edges), columns=["source", "target"])
topology.to_csv(OUT_FILE, index=False)

print(f"Saved topology to: {OUT_FILE}")
print(topology.head(20))
print("Shape:", topology.shape)

# optional degree check
degree_count = pd.concat([
    topology["source"],
    topology["target"]
]).value_counts().sort_index()

print("\nTop 10 highest-degree nodes:")
print(degree_count.sort_values(ascending=False).head(10))
print("\nAverage degree:", degree_count.mean())