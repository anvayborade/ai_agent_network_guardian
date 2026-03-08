from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Dict, List, Optional

from .policies import apply_guardrails, autonomy_boundary
from .types import ActionDecision, CandidateAction, IncidentHypothesis, Observation


def _json_schema() -> Dict:
    return {
        "type": "object",
        "properties": {
            "selected_action_type": {"type": "string"},
            "explanation": {"type": "string"},
        },
        "required": ["selected_action_type", "explanation"],
    }


def _build_prompt(obs: Observation, hyp: IncidentHypothesis, actions: List[CandidateAction]) -> str:
    return json.dumps({
        "task": "Choose the safest effective action for this network incident. Prefer reversible low-blast-radius actions. If risk is high, choose escalation or diagnostics.",
        "observation": obs.to_dict(),
        "hypothesis": hyp.to_dict(),
        "actions": [a.to_dict() for a in actions],
        "output_schema": _json_schema(),
    }, indent=2)


def call_ollama(model: str, prompt: str, host: str = "http://localhost:11434") -> Optional[Dict]:
    url = f"{host}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "format": _json_schema(),
        "messages": [
            {"role": "system", "content": "You are a cautious network operations planner. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body.get("message", {}).get("content", "")
        if not content:
            return None
        return json.loads(content)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
        return None


def heuristic_select(hyp: IncidentHypothesis, actions: List[CandidateAction]) -> ActionDecision:
    guarded = [apply_guardrails(a, hyp) for a in actions]
    guarded.sort(key=lambda a: (autonomy_boundary(a) != "auto_allowed", -a.expected_benefit, a.memory_penalty))
    chosen = guarded[0]
    return ActionDecision(
        selected_action=chosen,
        considered_actions=guarded,
        planner_source="heuristic",
        explanation="Selected the highest expected-benefit action after applying safety guardrails and memory penalties.",
        guardrail_status=autonomy_boundary(chosen),
    )


def plan_with_ollama_or_fallback(
    obs: Observation,
    hyp: IncidentHypothesis,
    actions: List[CandidateAction],
    model: str = "gpt-oss:20b",
    host: str = "http://localhost:11434",
) -> ActionDecision:
    guarded = [apply_guardrails(a, hyp) for a in actions]
    prompt = _build_prompt(obs, hyp, guarded)
    result = call_ollama(model=model, prompt=prompt, host=host)
    if result is None:
        return heuristic_select(hyp, guarded)

    action_type = result.get("selected_action_type")
    chosen = next((a for a in guarded if a.action_type == action_type), None)
    if chosen is None:
        return heuristic_select(hyp, guarded)

    return ActionDecision(
        selected_action=chosen,
        considered_actions=guarded,
        planner_source="ollama",
        explanation=result.get("explanation", "Structured planner response."),
        guardrail_status=autonomy_boundary(chosen),
    )
