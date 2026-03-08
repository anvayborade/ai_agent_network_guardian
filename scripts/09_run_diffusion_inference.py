from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd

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
    parser.add_argument("--gnn-risk-json", type=str, required=True)
    parser.add_argument("--topology", type=str, required=True)
    parser.add_argument("--params-json", type=str, default="")
    parser.add_argument("--out", type=str, default="artifacts/diffusion_output.json")
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--beta", type=float, default=0.45)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--blast-threshold", type=float, default=0.45)
    parser.add_argument("--self-loop-weight", type=float, default=0.2)
    args = parser.parse_args()

    if args.params_json:
        with open(args.params_json, "r", encoding="utf-8") as f:
            p = json.load(f)
        args.alpha = p.get("alpha", args.alpha)
        args.beta = p.get("beta", args.beta)
        args.steps = p.get("steps", args.steps)
        args.blast_threshold = p.get("blast_threshold", args.blast_threshold)
        args.self_loop_weight = p.get("self_loop_weight", args.self_loop_weight)

    with open(args.gnn_risk_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    node_ids = [int(x) for x in payload["node_ids"]]
    current_risk = np.array(payload["risk_scores"], dtype=np.float32)
    adj = build_adjacency_from_topology(Path(args.topology), node_ids)

    out = diffusion_postprocess(
        current_risk=current_risk,
        adj=adj,
        node_ids=node_ids,
        alpha=float(args.alpha),
        beta=float(args.beta),
        num_steps=int(args.steps),
        blast_threshold=float(args.blast_threshold)
    )

    result = {
        "node_ids": node_ids,
        "current_risk": out.current_risk.tolist(),
        "future_risk_steps": out.future_risk_steps.tolist(),
        "final_risk": out.final_risk.tolist(),
        "blast_radius": out.blast_radius,
        "cascade_probability": out.cascade_probability,
        "top_future_nodes": out.top_future_nodes,
        "alpha": args.alpha,
        "beta": args.beta,
        "steps": args.steps,
        "blast_threshold": args.blast_threshold,
        "self_loop_weight": args.self_loop_weight,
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
        "alpha": result["alpha"],
        "beta": result["beta"],
        "steps": result["steps"],
    }, indent=2))


if __name__ == "__main__":
    main()