from __future__ import annotations

from typing import Dict

from .types import CandidateAction, IncidentHypothesis


AUTO_ALLOWED = {
    "reroute_low_priority_traffic",
    "rate_limit_bulk_backup",
    "collect_diagnostics",
    "create_incident_ticket",
    "increase_monitoring",
}

HUMAN_REQUIRED = {
    "rollback_config",
    "capacity_reallocation",
    "disable_link",
    "change_core_routing_policy",
}

NEVER_AUTO = {
    "firmware_upgrade",
    "shutdown_core_link",
}


def apply_guardrails(action: CandidateAction, hypothesis: IncidentHypothesis) -> CandidateAction:
    action = CandidateAction(**action.to_dict())
    if action.action_type in NEVER_AUTO:
        action.requires_human_approval = True
        action.operational_risk = "critical"
        return action

    if action.action_type in HUMAN_REQUIRED:
        action.requires_human_approval = True

    if hypothesis.blast_radius >= 8 or hypothesis.severity == "critical":
        if action.action_type not in {"collect_diagnostics", "create_incident_ticket", "increase_monitoring"}:
            action.requires_human_approval = True

    if hypothesis.cascade_probability >= 0.6 and action.action_type == "reroute_low_priority_traffic":
        action.estimated_blast_radius = max(action.estimated_blast_radius, hypothesis.blast_radius)

    return action


def autonomy_boundary(action: CandidateAction) -> str:
    if action.action_type in NEVER_AUTO:
        return "blocked"
    if action.requires_human_approval:
        return "approval_required"
    if action.action_type in AUTO_ALLOWED:
        return "auto_allowed"
    return "approval_required"
