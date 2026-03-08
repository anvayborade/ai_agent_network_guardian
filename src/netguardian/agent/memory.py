from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def _default_memory() -> Dict[str, Any]:
    return {
        "action_stats": {},
        "episodes": [],
    }


class AgentMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = _default_memory()
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self.data = _default_memory()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def _key(self, incident_type: str, action_type: str) -> str:
        return f"{incident_type}__{action_type}"

    def get_stats(self, incident_type: str, action_type: str) -> Dict[str, int]:
        return self.data.get("action_stats", {}).get(self._key(incident_type, action_type), {})

    def get_penalty(self, incident_type: str, action_type: str) -> float:
        stats = self.get_stats(incident_type, action_type)
        attempts = int(stats.get("attempts", 0))
        failures = int(stats.get("failures", 0))
        streak = int(stats.get("failure_streak", 0))

        if attempts == 0:
            return 0.0

        base = failures / max(attempts, 1)
        # stronger penalty for repeated recent failure
        return min(1.0, 0.7 * base + 0.15 * streak)

    def get_success_rate(self, incident_type: str, action_type: str) -> float:
        stats = self.get_stats(incident_type, action_type)
        attempts = int(stats.get("attempts", 0))
        successes = int(stats.get("successes", 0))
        if attempts == 0:
            return 0.5
        return successes / max(attempts, 1)

    def should_avoid(self, incident_type: str, action_type: str) -> bool:
        stats = self.get_stats(incident_type, action_type)
        attempts = int(stats.get("attempts", 0))
        failures = int(stats.get("failures", 0))
        streak = int(stats.get("failure_streak", 0))
        return attempts >= 2 and failures >= 2 and streak >= 2

    def record_outcome(self, incident_type: str, action_type: str, improved: bool, episode: Dict[str, Any]) -> None:
        k = self._key(incident_type, action_type)
        stats = self.data.setdefault("action_stats", {}).setdefault(
            k,
            {"attempts": 0, "successes": 0, "failures": 0, "failure_streak": 0},
        )

        stats["attempts"] += 1
        if improved:
            stats["successes"] += 1
            stats["failure_streak"] = 0
        else:
            stats["failures"] += 1
            stats["failure_streak"] += 1

        self.data.setdefault("episodes", []).append(episode)
        self.data["episodes"] = self.data["episodes"][-500:]
        self.save()