from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def safe_mean(xs):
    return float(mean(xs)) if xs else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--memory', default='artifacts/agent_memory.json')
    p.add_argument('--out', default='artifacts/memory_report.json')
    args = p.parse_args()
    data = json.loads(Path(args.memory).read_text(encoding='utf-8'))
    episodes = data.get('episodes', [])
    action_stats = data.get('action_stats', {})
    incident_counter = Counter()
    per_incident = defaultdict(list)
    adaptations = []
    for ep in episodes:
        inc = ep.get('hypothesis', {}).get('incident_type', 'unknown')
        incident_counter[inc] += 1
        per_incident[inc].append(ep)
    incident_summaries = {}
    for inc, eps in per_incident.items():
        before = [float(e.get('outcome', {}).get('before_score', 0.0)) for e in eps]
        after = [float(e.get('outcome', {}).get('after_score', 0.0)) for e in eps]
        delta = [float(e.get('outcome', {}).get('sla_delta', 0.0)) for e in eps]
        improved = [bool(e.get('outcome', {}).get('improved', False)) for e in eps]
        actions = [e.get('decision', {}).get('selected_action', {}).get('action_type', 'unknown') for e in eps]
        first_half = eps[:max(1, len(eps)//2)]
        second_half = eps[max(1, len(eps)//2):]
        first_imp = safe_mean([1.0 if e.get('outcome', {}).get('improved', False) else 0.0 for e in first_half])
        second_imp = safe_mean([1.0 if e.get('outcome', {}).get('improved', False) else 0.0 for e in second_half]) if second_half else first_imp
        trend = 'improving' if second_imp > first_imp else ('declining' if second_imp < first_imp else 'stable')
        adapted = False
        for i in range(len(eps)-1):
            a1 = actions[i]
            if not eps[i].get('outcome', {}).get('improved', False):
                for j in range(i+1, len(eps)):
                    a2 = actions[j]
                    if a2 != a1:
                        adapted = True
                        adaptations.append({'incident_type': inc, 'failed_action': a1, 'next_action': a2, 'next_improved': bool(eps[j].get('outcome', {}).get('improved', False))})
                        break
                if adapted:
                    break
        incident_summaries[inc] = {'occurrences': len(eps), 'repeat_detected': len(eps) >= 2, 'avg_before_score': safe_mean(before), 'avg_after_score': safe_mean(after), 'avg_sla_delta': safe_mean(delta), 'improvement_rate': safe_mean([1.0 if x else 0.0 for x in improved]), 'unique_actions_tried': sorted(set(actions)), 'trend': trend, 'adaptation_detected': adapted}
    top_failed=[]
    for key, stats in action_stats.items():
        attempts=int(stats.get('attempts',0)); failures=int(stats.get('failures',0)); successes=int(stats.get('successes',0))
        inc, act = key.split('__',1) if '__' in key else ('unknown', key)
        top_failed.append({'incident_type': inc, 'action_type': act, 'attempts': attempts, 'failures': failures, 'successes': successes, 'success_rate': successes/attempts if attempts else 0.0})
    top_failed.sort(key=lambda x: (x['failures'], -x['attempts']), reverse=True)
    report = {'total_episodes': len(episodes), 'repeated_incident_types': {k:v for k,v in incident_counter.items() if v >= 2}, 'incident_summaries': incident_summaries, 'top_failed_actions': top_failed[:10], 'adaptation_examples': adaptations[:10]}
    outp=Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True); outp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Saved:', outp)
    print(json.dumps({'total_episodes': report['total_episodes'], 'repeated_incident_types': report['repeated_incident_types'], 'top_failed_actions': report['top_failed_actions'][:5]}, indent=2))

if __name__ == '__main__':
    main()
