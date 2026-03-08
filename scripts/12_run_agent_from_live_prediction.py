from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.netguardian.agent.actions import generate_candidate_actions
from src.netguardian.agent.action_simulator import simulate_action
from src.netguardian.agent.memory import AgentMemory
from src.netguardian.agent.planner_ollama import plan_with_ollama_or_fallback
from src.netguardian.agent.reasoner import classify_incident
from src.netguardian.agent.types import Observation
from src.netguardian.agent.financials import estimate_financial_impact


def _safe_mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _safe_max(vals):
    vals = [float(v) for v in vals if v is not None]
    return max(vals) if vals else 0.0


def upgrade_observation_payload(obs: dict) -> dict:
    """
    Backfill newer Observation fields if the JSON was produced by an older script.
    """
    node_metrics = obs.get("node_metrics", {}) or {}
    root_nodes = obs.get("root_nodes", []) or []

    # keys may be strings in JSON
    root_metric_rows = []
    for n in root_nodes[:5]:
        row = node_metrics.get(str(n), node_metrics.get(n, {}))
        if row:
            root_metric_rows.append(row)

    def avg_key(k):
        return _safe_mean([r.get(k, 0.0) for r in root_metric_rows])

    def max_key(k):
        return _safe_max([r.get(k, 0.0) for r in root_metric_rows])

    all_rows = list(node_metrics.values())

    def count_where(fn):
        return int(sum(1 for r in all_rows if fn(r)))

    obs.setdefault("root_avg_latency", avg_key("latency"))
    obs.setdefault("root_avg_packet_loss", avg_key("packet_loss"))
    obs.setdefault("root_avg_utilization", avg_key("utilization"))
    obs.setdefault("root_avg_route_flaps", avg_key("route_flaps"))
    obs.setdefault("root_max_cpu", max_key("cpu"))
    obs.setdefault("root_max_temperature", max_key("temperature"))

    obs.setdefault("num_high_latency_nodes", count_where(lambda r: float(r.get("latency", 0.0)) >= 60))
    obs.setdefault("num_high_loss_nodes", count_where(lambda r: float(r.get("packet_loss", 0.0)) >= 0.02))
    obs.setdefault("num_high_util_nodes", count_where(lambda r: float(r.get("utilization", 0.0)) >= 75))
    obs.setdefault("num_high_flap_nodes", count_where(lambda r: float(r.get("route_flaps", 0.0)) >= 2.0))
    obs.setdefault(
        "num_hot_nodes",
        count_where(
            lambda r: (
                float(r.get("latency", 0.0)) >= 60
                or float(r.get("packet_loss", 0.0)) >= 0.02
                or float(r.get("utilization", 0.0)) >= 75
                or float(r.get("cpu", 0.0)) >= 85
                or float(r.get("temperature", 0.0)) >= 72
            )
        ),
    )

    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-json", type=str, default="artifacts/live_prediction.json")
    parser.add_argument("--memory", type=str, default="artifacts/agent_memory.json")
    parser.add_argument("--out", type=str, default="artifacts/agent_run.json")
    parser.add_argument("--ollama-model", type=str, default="gpt-oss:20b")
    parser.add_argument("--ollama-host", type=str, default="http://localhost:11434")
    args = parser.parse_args()

    payload = json.loads(Path(args.prediction_json).read_text(encoding="utf-8"))

    raw_obs = payload["observation"]
    raw_obs = upgrade_observation_payload(raw_obs)
    obs = Observation(**raw_obs)

    hyp = classify_incident(obs)

    memory = AgentMemory(args.memory)
    candidates = generate_candidate_actions(hyp, memory)

    decision = plan_with_ollama_or_fallback(
        obs=obs,
        hyp=hyp,
        actions=candidates,
        model=args.ollama_model,
        host=args.ollama_host,
    )

    outcome = simulate_action(obs, hyp, decision)

    financial_impact = estimate_financial_impact(
    obs=obs,
    hyp=hyp,
    outcome=outcome,
    assumptions_path="config/financial_assumptions.json",
    )

    episode = {
        "observation": obs.to_dict(),
        "hypothesis": hyp.to_dict(),
        "decision": decision.to_dict(),
        "outcome": outcome.to_dict(),
        "financial_impact": financial_impact,
    }

    memory.record_outcome(
        incident_type=hyp.incident_type,
        action_type=decision.selected_action.action_type,
        improved=outcome.improved,
        episode=episode,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(episode, indent=2), encoding="utf-8")

    print("Saved:", out_path)
    print(json.dumps({
        "incident_type": hyp.incident_type,
        "selected_action": decision.selected_action.action_type,
        "improved": outcome.improved,
    }, indent=2))

    financial_path = Path("artifacts/financial_impact.json")
    financial_path.write_text(json.dumps(financial_impact, indent=2), encoding="utf-8")
    print("Saved:", financial_path)


if __name__ == "__main__":
    main()