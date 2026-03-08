from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .types import ActionOutcome, IncidentHypothesis, Observation


DEFAULT_ASSUMPTIONS = {
    "currency": "INR",
    "total_customers": 1_000_000,
    "baseline_network_capacity_gbps": 800.0,
    "baseline_hourly_revenue_inr": 600_000.0,
    "enterprise_revenue_share": 0.55,
    "avg_customers_per_node": 15_000,
    "sla_penalty_rate_by_severity": {
        "low": 0.01,
        "medium": 0.03,
        "high": 0.07,
        "critical": 0.15,
    },
    "expected_repair_hours_by_severity": {
        "low": 1.5,
        "medium": 4.0,
        "high": 8.0,
        "critical": 16.0,
    },
}


def load_financial_assumptions(path: str | Path | None = None) -> Dict[str, Any]:
    if path is None:
        return DEFAULT_ASSUMPTIONS.copy()

    p = Path(path)
    if not p.exists():
        return DEFAULT_ASSUMPTIONS.copy()

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        merged = DEFAULT_ASSUMPTIONS.copy()
        merged.update(data)
        return merged
    except Exception:
        return DEFAULT_ASSUMPTIONS.copy()


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def estimate_traffic_loss_pct(obs: Observation, hyp: IncidentHypothesis) -> float:
    util = clamp(obs.root_avg_utilization / 100.0, 0.0, 1.0)
    lat = clamp(obs.root_avg_latency / 120.0, 0.0, 1.0)
    loss = clamp(obs.root_avg_packet_loss / 0.05, 0.0, 1.0)
    flaps = clamp(obs.root_avg_route_flaps / 5.0, 0.0, 1.0)
    cpu_temp = clamp(max(obs.root_max_cpu / 100.0, obs.root_max_temperature / 90.0), 0.0, 1.0)
    hot = clamp(obs.num_hot_nodes / max(obs.num_nodes, 1), 0.0, 1.0)
    cascade = clamp(obs.cascade_probability, 0.0, 1.0)

    if hyp.incident_type == "congestion":
        pct = 0.10 + 0.30 * util + 0.20 * lat + 0.15 * loss + 0.10 * cascade
    elif hyp.incident_type == "packet_loss":
        pct = 0.08 + 0.45 * loss + 0.10 * lat + 0.08 * cascade
    elif hyp.incident_type == "routing_instability":
        pct = 0.10 + 0.35 * flaps + 0.10 * loss + 0.10 * cascade
    elif hyp.incident_type == "latency_spike":
        pct = 0.07 + 0.35 * lat + 0.10 * util + 0.08 * cascade
    elif hyp.incident_type == "hardware_degradation":
        pct = 0.08 + 0.30 * cpu_temp + 0.08 * util + 0.08 * cascade
    else:
        pct = 0.05 + 0.20 * hot + 0.15 * util + 0.10 * loss + 0.08 * cascade

    return clamp(pct, 0.01, 0.75)


def estimate_impacted_node_share(obs: Observation) -> float:
    root_share = len(obs.root_nodes[:5]) / max(obs.num_nodes, 1)
    blast_share = obs.blast_radius / max(obs.num_nodes, 1)
    hot_share = obs.num_hot_nodes / max(obs.num_nodes, 1)

    share = max(root_share, blast_share, hot_share)

    if obs.cascade_probability > 0.40:
        share = max(share, 0.18)
    elif obs.cascade_probability > 0.25:
        share = max(share, 0.12)
    else:
        share = max(share, 0.06)

    return clamp(share, 0.02, 0.90)


def estimate_financial_impact(
    obs: Observation,
    hyp: IncidentHypothesis,
    outcome: ActionOutcome | None = None,
    assumptions_path: str | Path | None = None,
) -> Dict[str, Any]:
    a = load_financial_assumptions(assumptions_path)

    currency = a["currency"]
    total_customers = float(a["total_customers"])
    capacity_gbps = float(a["baseline_network_capacity_gbps"])
    hourly_revenue = float(a["baseline_hourly_revenue_inr"])
    enterprise_share = float(a["enterprise_revenue_share"])

    sla_penalty_rate = float(a["sla_penalty_rate_by_severity"].get(hyp.severity, 0.03))
    expected_hours = float(a["expected_repair_hours_by_severity"].get(hyp.severity, 4.0))

    impacted_share = estimate_impacted_node_share(obs)
    traffic_loss_pct = estimate_traffic_loss_pct(obs, hyp)

    # If action already improved, reduce residual financial exposure
    residual_factor = 1.0
    if outcome is not None and outcome.improved:
        residual_factor = 0.55
    elif outcome is not None and not outcome.improved:
        residual_factor = 1.0

    affected_customers = int(total_customers * impacted_share)
    lost_traffic_gbps = capacity_gbps * impacted_share * traffic_loss_pct * residual_factor

    revenue_at_risk_per_hour = hourly_revenue * impacted_share * traffic_loss_pct * residual_factor
    sla_penalty_per_hour = hourly_revenue * enterprise_share * impacted_share * sla_penalty_rate * residual_factor
    total_financial_risk_per_hour = revenue_at_risk_per_hour + sla_penalty_per_hour
    estimated_total_risk_for_incident = total_financial_risk_per_hour * expected_hours

    severity_band = {
        "low": "Localized / Limited revenue risk",
        "medium": "Noticeable service and revenue risk",
        "high": "Significant operational and SLA exposure",
        "critical": "Major outage / severe financial exposure",
    }.get(hyp.severity, "Estimated financial exposure")

    notes = [
        "These are estimated business-impact values based on configurable assumptions.",
        "Traffic loss and revenue risk are derived from model outputs, hotspot spread, and incident severity.",
        "Use real ISP billing / SLA values later for production-grade estimates."
    ]

    return {
        "currency": currency,
        "incident_type": hyp.incident_type,
        "severity": hyp.severity,
        "severity_band": severity_band,
        "assumptions_used": {
            "total_customers": total_customers,
            "baseline_network_capacity_gbps": capacity_gbps,
            "baseline_hourly_revenue_inr": hourly_revenue,
            "enterprise_revenue_share": enterprise_share,
            "sla_penalty_rate": sla_penalty_rate,
            "expected_repair_hours": expected_hours,
        },
        "estimated_impacted_node_share": round(impacted_share, 4),
        "estimated_impacted_customers": affected_customers,
        "estimated_traffic_loss_pct": round(traffic_loss_pct, 4),
        "estimated_lost_traffic_gbps": round(lost_traffic_gbps, 3),
        "estimated_revenue_at_risk_per_hour": round(revenue_at_risk_per_hour, 2),
        "estimated_sla_penalty_per_hour": round(sla_penalty_per_hour, 2),
        "estimated_total_financial_risk_per_hour": round(total_financial_risk_per_hour, 2),
        "estimated_total_risk_for_incident": round(estimated_total_risk_for_incident, 2),
        "notes": notes,
    }