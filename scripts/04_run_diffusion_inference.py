from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.netguardian.models.graphdiffusion import diffusion_postprocess


def load_gnn_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt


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
    parser.add_argument("--gnn-risk-json", type=str, required=True,
                        help="JSON file containing current node risk scores from GNN")
    parser.add_argument("--topology", type=str, required=True)
    parser.add_argument("--out", type=str, default="artifacts/diffusion_output.json")
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--blast-threshold", type=float, default=0.6)
    args = parser.parse_args()

    with open(args.gnn_risk_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    node_ids = [int(x) for x in payload["node_ids"]]
    current_risk = np.array(payload["risk_scores"], dtype=np.float32)

    adj = build_adjacency_from_topology(Path(args.topology), node_ids)

    out = diffusion_postprocess(
        current_risk=current_risk,
        adj=adj,
        node_ids=node_ids,
        alpha=args.alpha,
        beta=args.beta,
        num_steps=args.steps,
        blast_threshold=args.blast_threshold,
    )

    result = {
        "node_ids": node_ids,
        "current_risk": out.current_risk.tolist(),
        "future_risk_steps": out.future_risk_steps.tolist(),
        "final_risk": out.final_risk.tolist(),
        "blast_radius": out.blast_radius,
        "cascade_probability": out.cascade_probability,
        "top_future_nodes": out.top_future_nodes,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Saved:", out_path)
    print(json.dumps({
        "blast_radius": result["blast_radius"],
        "cascade_probability": result["cascade_probability"],
        "top_future_nodes": result["top_future_nodes"][:5],
    }, indent=2))


if __name__ == "__main__":
    main()