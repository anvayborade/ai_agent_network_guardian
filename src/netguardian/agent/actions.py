from __future__ import annotations

from typing import List

from .memory import AgentMemory
from .types import CandidateAction, IncidentHypothesis


def generate_candidate_actions(h: IncidentHypothesis, memory: AgentMemory) -> List[CandidateAction]:
    acts: List[CandidateAction] = []

    def add(action_type: str, rationale: str, benefit: float, reversibility: str = "high", risk: str = "low", params=None):
        params = params or {}
        penalty = memory.get_penalty(h.incident_type, action_type)
        avoid = memory.should_avoid(h.incident_type, action_type)

        # stronger learning effect
        adjusted = benefit - 0.45 * penalty
        if avoid:
            adjusted -= 0.25

        acts.append(
            CandidateAction(
                action_type=action_type,
                params=params,
                rationale=rationale,
                reversibility=reversibility,
                operational_risk=risk,
                estimated_blast_radius=h.blast_radius,
                memory_penalty=penalty,
                expected_benefit=max(0.0, adjusted),
            )
        )

    if h.incident_type == "congestion":
        add("reroute_low_priority_traffic", "Shift low-priority traffic away from overloaded roots.", 0.88, params={"target_nodes": h.suspected_root_nodes[:3], "traffic_pct": 20})
        add("rate_limit_bulk_backup", "Throttle bulk flows to reduce queue pressure.", 0.82, params={"target_nodes": h.suspected_root_nodes[:3], "limit_pct": 15})
        add("collect_diagnostics", "Gather queue and interface evidence while stabilizing.", 0.58)
        add("capacity_reallocation", "Move spare capacity toward hotspot region.", 0.84, reversibility="medium", risk="medium", params={"target_nodes": h.likely_affected_nodes[:5]})

    elif h.incident_type == "packet_loss":
        add("collect_diagnostics", "Capture interface drops and queue counters.", 0.60)
        add("reroute_low_priority_traffic", "Bypass lossy path segments.", 0.74, params={"target_nodes": h.suspected_root_nodes[:3], "traffic_pct": 15})
        add("rollback_config", "Rollback likely recent path or interface config.", 0.82, reversibility="medium", risk="medium", params={"target_nodes": h.suspected_root_nodes[:3]})

    elif h.incident_type == "latency_spike":
        add("reroute_low_priority_traffic", "Reduce queueing on delayed paths.", 0.76, params={"target_nodes": h.suspected_root_nodes[:3], "traffic_pct": 10})
        add("collect_diagnostics", "Increase active probing and queue inspection.", 0.56)
        add("increase_monitoring", "Track whether the spike is transient.", 0.42)

    elif h.incident_type == "routing_instability":
        add("collect_diagnostics", "Gather route update counts and neighbor state.", 0.55)
        add("rollback_config", "Rollback recent routing/policy changes.", 0.86, reversibility="medium", risk="medium", params={"target_nodes": h.suspected_root_nodes[:3]})
        add("create_incident_ticket", "Escalate control-plane instability quickly.", 0.62)

    elif h.incident_type == "hardware_degradation":
        add("capacity_reallocation", "Move load away from stressed devices.", 0.80, reversibility="medium", risk="medium", params={"target_nodes": h.suspected_root_nodes[:3]})
        add("increase_monitoring", "Track thermal/CPU trend more closely.", 0.48)
        add("create_incident_ticket", "Request hardware / field engineer review.", 0.72)

    else:
        # localized_degradation / uncertain cases: do something useful, not just ticket
        add("collect_diagnostics", "Gather more evidence on affected roots.", 0.62)
        add("reroute_low_priority_traffic", "Small reversible reroute around suspicious roots.", 0.70, params={"target_nodes": h.suspected_root_nodes[:3], "traffic_pct": 10})
        add("increase_monitoring", "Watch whether degradation spreads.", 0.48)
        add("create_incident_ticket", "Escalate if repeated or not improved.", 0.52)

    return sorted(acts, key=lambda a: (a.expected_benefit, -a.memory_penalty), reverse=True)