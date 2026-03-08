from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.netguardian.models.graphdiffusion import diffusion_postprocess


def build_adjacency_from_topology(topology_csv: Path, node_ids: list[int]) -> np.ndarray:
    topo = pd.read_csv(topology_csv)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)
    node_to_idx = {n: i for i, n in enumerate(node_ids)}
    adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    for s, t in topo[["source", "target"]].itertuples(index=False):
        if s in node_to_idx and t in node_to_idx:
            i, j = node_to_idx[s], node_to_idx[t]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/sim/time_series_sim.csv")
    parser.add_argument("--topology", type=str, default="data/raw/sim/topology_sim.csv")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--out", type=str, default="artifacts/diffusion_params_sim.json")
    args = parser.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["timestamp"])
    df["node_id"] = df["node_id"].astype(int)
    node_ids = sorted(df["node_id"].unique())
    times = np.sort(df["timestamp"].unique())

    seed_mat = df.pivot_table(index="timestamp", columns="node_id", values="root_cause_label", fill_value=0.0)
    seed_mat = seed_mat.reindex(index=times, columns=node_ids, fill_value=0.0).to_numpy(dtype=np.float32)
    target_mat = df.pivot_table(index="timestamp", columns="node_id", values="future_affected_label", fill_value=0.0)
    target_mat = target_mat.reindex(index=times, columns=node_ids, fill_value=0.0).to_numpy(dtype=np.int32)

    # fit only on validation-ish last 30% of time to mimic model selection
    start_idx = int(0.7 * len(times))
    seed_mat = seed_mat[start_idx:]
    target_mat = target_mat[start_idx:]

    adj = build_adjacency_from_topology(Path(args.topology), node_ids)

    alpha_grid = [0.2, 0.35, 0.5, 0.65]
    beta_grid = [0.25, 0.4, 0.55, 0.7, 0.9]
    steps_grid = [2, 3, 4, 5, 6]
    thr_grid = [0.30, 0.35, 0.40, 0.45, 0.50]
    self_loop_grid = [0.1, 0.2, 0.5]

    best = None
    best_score = -1.0

    for alpha in alpha_grid:
        for beta in beta_grid:
            for steps in steps_grid:
                for thr in thr_grid:
                    for self_loop in self_loop_grid:
                        preds, ys = [], []
                        for i in range(len(seed_mat)):
                            out = diffusion_postprocess(
                                current_risk=seed_mat[i],
                                adj=adj,
                                node_ids=node_ids,
                                alpha=alpha,
                                beta=beta,
                                num_steps=steps,
                                blast_threshold=thr
                            )
                            pred = (out.final_risk >= thr).astype(np.int32)
                            preds.append(pred)
                            ys.append(target_mat[i])
                        y_pred = np.concatenate(preds)
                        y_true = np.concatenate(ys)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        if f1 > best_score:
                            best_score = f1
                            best = {
                                "alpha": alpha,
                                "beta": beta,
                                "steps": steps,
                                "blast_threshold": thr,
                                "self_loop_weight": self_loop,
                                "f1": float(f1),
                                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                            }
                            print("New best:", best)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print("Saved:", out)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()