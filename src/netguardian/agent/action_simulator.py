from __future__ import annotations

from .types import ActionDecision, ActionOutcome, IncidentHypothesis, Observation


def base_risk_score(obs: Observation) -> float:
    # Simple normalized composite pressure score
    score = 0.0
    score += min(obs.root_avg_utilization / 100.0, 1.0) * 0.30
    score += min(obs.root_avg_latency / 100.0, 1.0) * 0.20
    score += min(obs.root_avg_packet_loss / 0.05, 1.0) * 0.20
    score += min(obs.root_avg_route_flaps / 5.0, 1.0) * 0.10
    score += min(obs.cascade_probability, 1.0) * 0.20
    return float(min(max(score, 0.0), 1.0))


def simulate_action(obs: Observation, hyp: IncidentHypothesis, decision: ActionDecision) -> ActionOutcome:
    action = decision.selected_action.action_type
    before = base_risk_score(obs)

    delta = 0.0
    note = ""
    rollback = False
    escalate = False

    # Congestion
    if hyp.incident_type == "congestion":
        if action == "reroute_low_priority_traffic":
            delta = -0.22
            note = "Reroute relieved hotspot queues."
        elif action == "rate_limit_bulk_backup":
            delta = -0.18
            note = "Rate limiting reduced queue pressure."
        elif action == "capacity_reallocation":
            delta = -0.20
            note = "Extra capacity reduced local saturation."
        elif action == "collect_diagnostics":
            delta = -0.03
            note = "Diagnostics gathered; little immediate improvement."
        elif action == "create_incident_ticket":
            delta = 0.00
            note = "Ticket created; no immediate technical relief."

    # Packet loss
    elif hyp.incident_type == "packet_loss":
        if action == "reroute_low_priority_traffic":
            delta = -0.18
            note = "Traffic shifted away from lossy path."
        elif action == "rollback_config":
            delta = -0.20
            note = "Rollback corrected likely misconfiguration."
        elif action == "collect_diagnostics":
            delta = -0.02
            note = "Diagnostics collected; no major immediate reduction."

    # Routing instability
    elif hyp.incident_type == "routing_instability":
        if action == "rollback_config":
            delta = -0.24
            note = "Rollback stabilized routing behavior."
        elif action == "collect_diagnostics":
            delta = -0.04
            note = "Routing evidence collected."
        elif action == "create_incident_ticket":
            delta = -0.01
            note = "Escalated to network engineering; minimal immediate effect."

    # Latency spike
    elif hyp.incident_type == "latency_spike":
        if action == "reroute_low_priority_traffic":
            delta = -0.16
            note = "Latency improved after reroute."
        elif action == "collect_diagnostics":
            delta = -0.02
            note = "Monitored spike; little immediate relief."
        elif action == "increase_monitoring":
            delta = 0.00
            note = "Monitoring increased; no direct mitigation."

    # Hardware degradation
    elif hyp.incident_type == "hardware_degradation":
        if action == "capacity_reallocation":
            delta = -0.17
            note = "Load shifted away from stressed device."
        elif action == "create_incident_ticket":
            delta = -0.03
            note = "Hardware escalation initiated."
        elif action == "increase_monitoring":
            delta = -0.01
            note = "Stress monitored more closely."

    # Localized degradation / uncertain
    else:
        if action == "collect_diagnostics":
            delta = -0.05
            note = "Additional evidence narrowed down the issue."
        elif action == "reroute_low_priority_traffic":
            delta = -0.10
            note = "Small reroute partially reduced localized symptoms."
        elif action == "increase_monitoring":
            delta = -0.01
            note = "Monitoring increased."
        elif action == "create_incident_ticket":
            delta = 0.00
            note = "Ticket created; no immediate operational improvement."

    # Penalty if action is risky in a critical scenario
    if hyp.severity == "critical" and action in {"increase_monitoring", "create_incident_ticket"}:
        delta += 0.06
        note += " Response too passive for severity."
        escalate = True

    after = max(0.0, min(1.0, before + delta))
    improved = after < before - 0.03

    # If harmful, rollback
    if after > before + 0.05:
        rollback = True
        note += " Triggered rollback due to worsening."

    # If no real improvement, escalate
    if not improved and action in {"create_incident_ticket", "increase_monitoring", "collect_diagnostics"}:
        escalate = True

    return ActionOutcome(
        executed=True,
        improved=improved,
        rollback_triggered=rollback,
        requires_escalation=escalate,
        before_score=before,
        after_score=after,
        sla_delta=before - after,
        note=note,
        action_type=action,
    )