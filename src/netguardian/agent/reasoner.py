from __future__ import annotations

from typing import List

from .types import IncidentHypothesis, Observation


def classify_incident(obs: Observation) -> IncidentHypothesis:
    evidence: List[str] = []

    # Root-focused signals are much more informative than whole-network averages
    root_util = obs.root_avg_utilization
    root_lat = obs.root_avg_latency
    root_loss = obs.root_avg_packet_loss
    root_flaps = obs.root_avg_route_flaps
    root_cpu = obs.root_max_cpu
    root_temp = obs.root_max_temperature

    hot = obs.num_hot_nodes
    conf = 0.55
    incident_type = "degradation"

    if root_util >= 75:
        evidence.append(f"root utilization elevated at {root_util:.1f}%")
    if root_lat >= 60:
        evidence.append(f"root latency elevated at {root_lat:.1f} ms")
    if root_loss >= 0.02:
        evidence.append(f"root packet loss elevated at {root_loss:.3f}")
    if root_flaps >= 2.0:
        evidence.append(f"root routing churn elevated at {root_flaps:.2f}")
    if root_cpu >= 88 or root_temp >= 72:
        evidence.append(f"root device stress high: cpu {root_cpu:.1f}, temp {root_temp:.1f}")
    if obs.cascade_probability >= 0.35:
        evidence.append(f"cascade probability {obs.cascade_probability:.2f}")
    if obs.tcn_alert_ratio >= 0.15:
        evidence.append(f"TCN alert ratio {obs.tcn_alert_ratio:.2f}")

    # More specific classification
    if root_util >= 68 and (root_lat >= 35 or root_loss >= 0.006):
        incident_type = "congestion"
        conf = 0.84
    elif root_loss >= 0.012 and root_util < 75 and root_flaps < 1.5:
        incident_type = "packet_loss"
        conf = 0.78
    elif root_flaps >= 1.5:
        incident_type = "routing_instability"
        conf = 0.80
    elif root_lat >= 55 and root_util < 70:
        incident_type = "latency_spike"
        conf = 0.76
    elif root_cpu >= 85 or root_temp >= 68:
        incident_type = "hardware_degradation"
        conf = 0.77
    elif hot >= 2 or obs.tcn_alert_ratio >= 0.10:
        incident_type = "localized_degradation"
        conf = 0.65
    else:
        incident_type = "localized_degradation"
        conf = 0.55

    # Severity
    if obs.blast_radius >= 8 or obs.cascade_probability >= 0.60 or hot >= 8:
        severity = "critical"
    elif obs.blast_radius >= 4 or obs.cascade_probability >= 0.35 or hot >= 5:
        severity = "high"
    elif obs.blast_radius >= 1 or hot >= 2 or root_lat >= 45 or root_loss >= 0.01:
        severity = "medium"
    else:
        severity = "low"

    if severity == "critical":
        customer_impact = "regional"
    elif severity == "high":
        customer_impact = "multi-segment"
    else:
        customer_impact = "localized"

    if not evidence:
        evidence = ["risk scores elevated on root nodes"]

    return IncidentHypothesis(
        incident_type=incident_type,
        confidence=conf,
        severity=severity,
        suspected_root_nodes=obs.root_nodes[:5],
        likely_affected_nodes=obs.top_future_nodes[:10],
        evidence=evidence,
        blast_radius=obs.blast_radius,
        cascade_probability=obs.cascade_probability,
        customer_impact=customer_impact,
    )