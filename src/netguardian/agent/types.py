from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class Observation:
    timestamp: str
    snapshot_index: int
    num_nodes: int

    avg_latency: float
    avg_packet_loss: float
    avg_utilization: float
    avg_throughput: float
    avg_route_flaps: float
    max_temperature: float
    max_cpu: float
    tcn_alert_ratio: float

    root_nodes: List[int]
    root_risk_scores: List[float]

    # NEW: root-focused summaries
    root_avg_latency: float
    root_avg_packet_loss: float
    root_avg_utilization: float
    root_avg_route_flaps: float
    root_max_cpu: float
    root_max_temperature: float

    # NEW: hotspot counts
    num_high_latency_nodes: int
    num_high_loss_nodes: int
    num_high_util_nodes: int
    num_high_flap_nodes: int
    num_hot_nodes: int

    blast_radius: int
    cascade_probability: float
    top_future_nodes: List[int]
    top_future_scores: List[float]
    node_metrics: Dict[int, Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IncidentHypothesis:
    incident_type: str
    confidence: float
    severity: str
    suspected_root_nodes: List[int]
    likely_affected_nodes: List[int]
    evidence: List[str]
    blast_radius: int
    cascade_probability: float
    customer_impact: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateAction:
    action_type: str
    params: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    reversibility: str = "high"
    requires_human_approval: bool = False
    estimated_blast_radius: int = 0
    operational_risk: str = "low"
    memory_penalty: float = 0.0
    expected_benefit: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ActionDecision:
    selected_action: CandidateAction
    considered_actions: List[CandidateAction]
    planner_source: str
    explanation: str
    guardrail_status: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ActionOutcome:
    executed: bool
    improved: bool
    rollback_triggered: bool
    requires_escalation: bool
    before_score: float
    after_score: float
    sla_delta: float
    note: str
    action_type: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)