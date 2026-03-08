# scripts/check_topology_stats.py
import pandas as pd
import networkx as nx

topo = pd.read_csv("data/raw/public/topology.csv")

G = nx.Graph()
G.add_edges_from(topo[["source", "target"]].itertuples(index=False, name=None))

degrees = dict(G.degree())

print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Connected components:", nx.number_connected_components(G))
print("Average degree:", sum(degrees.values()) / len(degrees))
print("Max degree:", max(degrees.values()))
print("Top 10 highest-degree nodes:")
print(sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10])