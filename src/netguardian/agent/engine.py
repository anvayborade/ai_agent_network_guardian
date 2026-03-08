from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .action_simulator import simulate_action
from .actions import generate_candidate_actions
from .memory import AgentMemory
from .observe import build_observation
from .planner_ollama import plan_with_ollama_or_fallback
from .policies import autonomy_boundary
from .reasoner import classify_incident
from .types import ActionDecision

from .financials import estimate_financial_impact


class AgentEngine:
    def __init__(
        self,
        memory_path: str | Path,
        ollama_model: str = "gpt-oss:20b",
        ollama_host: str = "http://localhost:11434",
    ):
        self.memory = AgentMemory(memory_path)
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host

    def _should_use_llm(self, hypothesis, candidates) -> bool:
        """
        Use Ollama only when the case is ambiguous.
        This makes the demo much faster.
        """
        if len(candidates) == 0:
            return False

        if hypothesis.confidence < 0.75:
            return True

        if len(candidates) >= 2:
            gap = abs(candidates[0].expected_benefit - candidates[1].expected_benefit)
            if gap < 0.08:
                return True

        if hypothesis.severity in {"high", "critical"}:
            return True

        return False

    def _best_safe_action(self, candidates, already_tried: List[str] | None = None):
        already_tried = already_tried or []

        for action in candidates:
            if action.action_type in already_tried:
                continue
            if autonomy_boundary(action) == "auto_allowed":
                return action
        return None

    def _make_fast_decision(self, hypothesis, candidates) -> ActionDecision:
        """
        Fast heuristic path when confidence is high and one action is clearly best.
        """
        best = self._best_safe_action(candidates)
        if best is None:
            best = candidates[0]

        return ActionDecision(
            selected_action=best,
            considered_actions=candidates,
            planner_source="heuristic_fastpath",
            explanation=f"High-confidence case; selected top safe action: {best.action_type}",
            guardrail_status=autonomy_boundary(best),
        )

    def _choose_decision(self, obs, hyp, candidates) -> ActionDecision:
        if self._should_use_llm(hyp, candidates):
            return plan_with_ollama_or_fallback(
                obs=obs,
                hyp=hyp,
                actions=candidates,
                model=self.ollama_model,
                host=self.ollama_host,
            )
        return self._make_fast_decision(hyp, candidates)

    def run_once(
        self,
        sim_csv: str | Path,
        topology_csv: str | Path,
        gnn_risk_json: str | Path,
        diffusion_params_json: str | Path,
        snapshot_mode: str = "last",
    ) -> Dict[str, Any]:
        # -----------------------------
        # Observe
        # -----------------------------
        obs = build_observation(
            sim_csv=sim_csv,
            topology_csv=topology_csv,
            gnn_risk_json=gnn_risk_json,
            diffusion_params_json=diffusion_params_json,
            snapshot_mode=snapshot_mode,
        )

        # -----------------------------
        # Reason
        # -----------------------------
        hyp = classify_incident(obs)

        # -----------------------------
        # Decide
        # -----------------------------
        candidates = generate_candidate_actions(hyp, self.memory)
        decision = self._choose_decision(obs, hyp, candidates)

        # -----------------------------
        # Act
        # -----------------------------
        outcome = simulate_action(obs, hyp, decision)

        # -----------------------------
        # Retry logic:
        # if first auto action fails, try next safe one
        # -----------------------------
        retry_decision = None
        retry_outcome = None
        tried_actions = [decision.selected_action.action_type]

        if (
            decision.guardrail_status == "auto_allowed"
            and not outcome.improved
            and hyp.severity in {"low", "medium"}
        ):
            alt = self._best_safe_action(decision.considered_actions, already_tried=tried_actions)
            if alt is not None:
                retry_decision = ActionDecision(
                    selected_action=alt,
                    considered_actions=decision.considered_actions,
                    planner_source="auto_retry",
                    explanation=f"Primary action failed; trying next safe candidate: {alt.action_type}",
                    guardrail_status=autonomy_boundary(alt),
                )
                retry_outcome = simulate_action(obs, hyp, retry_decision)

                # keep whichever action produced the better score
                if retry_outcome.after_score < outcome.after_score:
                    decision = retry_decision
                    outcome = retry_outcome

        # -----------------------------
        # Learn
        # -----------------------------
        episode: Dict[str, Any] = {
            "observation": obs.to_dict(),
            "hypothesis": hyp.to_dict(),
            "decision": decision.to_dict(),
            "outcome": outcome.to_dict(),
            "financial_impact": financial_impact,
        }

        if retry_decision is not None and retry_outcome is not None:
            episode["retry_decision"] = retry_decision.to_dict()
            episode["retry_outcome"] = retry_outcome.to_dict()

        self.memory.record_outcome(
            incident_type=hyp.incident_type,
            action_type=decision.selected_action.action_type,
            improved=outcome.improved,
            episode=episode,
        )

        financial_impact = estimate_financial_impact(
        obs=obs,
        hyp=hyp,
        outcome=outcome,
        assumptions_path="config/financial_assumptions.json",
        )

        return episode