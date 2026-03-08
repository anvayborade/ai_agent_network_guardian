import pandas as pd

df = pd.read_csv("data/raw/public/time_series.csv")
topo = pd.read_csv("data/raw/public/topology.csv")

df["node_id"] = df["node_id"].astype(int)

keep_nodes = sorted(df["node_id"].unique())[:50]

df_small = df[df["node_id"].isin(keep_nodes)].copy()
topo_small = topo[
    topo["source"].isin(keep_nodes) & topo["target"].isin(keep_nodes)
].copy()

df_small.to_csv("data/raw/public/time_series_small.csv", index=False)
topo_small.to_csv("data/raw/public/topology_small.csv", index=False)

print("time_series_small:", df_small.shape)
print("topology_small:", topo_small.shape)