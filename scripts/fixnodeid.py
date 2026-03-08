import pandas as pd

df = pd.read_csv("data/raw/public/time_series.csv")
df["node_id"] = df["node_id"].astype(int)
df = df.sort_values(["timestamp", "node_id"]).reset_index(drop=True)
df.to_csv("data/raw/public/time_series.csv", index=False)

print(df.head())
print(df.dtypes)