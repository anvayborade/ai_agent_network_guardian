from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.netguardian.agent.engine import AgentEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-csv", type=str, required=True)
    parser.add_argument("--topology", type=str, required=True)
    parser.add_argument("--gnn-risk-json", type=str, required=True)
    parser.add_argument("--diffusion-params", type=str, required=True)
    parser.add_argument("--memory", type=str, default="artifacts/agent_memory.json")
    parser.add_argument("--out", type=str, default="artifacts/agent_run.json")
    parser.add_argument("--snapshot-mode", type=str, default="last", choices=["last", "worst"])
    parser.add_argument("--ollama-model", type=str, default="gpt-oss:20b")
    parser.add_argument("--ollama-host", type=str, default="http://localhost:11434")
    args = parser.parse_args()

    engine = AgentEngine(memory_path=args.memory, ollama_model=args.ollama_model, ollama_host=args.ollama_host)
    episode = engine.run_once(
        sim_csv=args.sim_csv,
        topology_csv=args.topology,
        gnn_risk_json=args.gnn_risk_json,
        diffusion_params_json=args.diffusion_params,
        snapshot_mode=args.snapshot_mode,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(episode, indent=2), encoding="utf-8")
    print("Saved:", out)
    print(json.dumps({
        "incident_type": episode["hypothesis"]["incident_type"],
        "severity": episode["hypothesis"]["severity"],
        "selected_action": episode["decision"]["selected_action"]["action_type"],
        "planner_source": episode["decision"]["planner_source"],
        "guardrail_status": episode["decision"]["guardrail_status"],
        "improved": episode["outcome"]["improved"],
        "rollback_triggered": episode["outcome"]["rollback_triggered"],
    }, indent=2))


if __name__ == "__main__":
    main()
