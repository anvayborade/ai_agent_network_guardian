from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch

from netguardian.utils.io import load_config
from netguardian.data.simulator import load_npz_split
from netguardian.models.tcn import TCNAnomalyNet
from netguardian.models.gcn import GNNRootCauseNet
from netguardian.training.inference import infer_tcn_scores, infer_gnn_logits
from netguardian.agent.ollama_client import OllamaPlanner
from netguardian.agent.memory import MemoryStore
from netguardian.agent.planner import run_planning_loop


def main():
    config = load_config(ROOT / 'config.yaml')
    split = load_npz_split(ROOT / 'data/processed/sim_test.npz')
    series = split['series']
    adjacency = split['adjacency']
    window_size = int(config['window_size'])
    t = len(series) - 1

    raw_dim = series.shape[-1]
    engineered_dim = raw_dim * 11
    tcn = TCNAnomalyNet(raw_dim=raw_dim, engineered_dim=engineered_dim, channels=tuple(config['training']['tcn']['hidden_channels']), dropout=float(config['training']['tcn']['dropout']))
    tcn.load_state_dict(torch.load(ROOT / 'checkpoints/tcn_best.pt', map_location='cpu'))

    gnn = GNNRootCauseNet(in_dim=raw_dim + 1, hidden_dim=int(config['training']['gnn']['hidden_dim']), dropout=float(config['training']['gnn']['dropout']))
    gnn.load_state_dict(torch.load(ROOT / 'checkpoints/gnn_best.pt', map_location='cpu'))

    scores = infer_tcn_scores(tcn, series[: t + 1], window_size=window_size, device='cpu')
    current_scores = scores[t]
    node_x = np.concatenate([series[t], current_scores[:, None]], axis=1)
    root_probs = infer_gnn_logits(gnn, node_x, adjacency, device='cpu')
    root_idx = int(np.argmax(root_probs))

    feat_names = ['utilization', 'cpu', 'temperature', 'route_flaps', 'latency', 'packet_loss', 'throughput']
    telemetry = {name: float(series[t, root_idx, i]) for i, name in enumerate(feat_names)}
    incident_type = 'congestion' if telemetry['utilization'] > 75 else ('route_flap' if telemetry['route_flaps'] > 1.5 else 'hardware_degradation')

    state = {
        'incident_type': incident_type,
        'severity': float(max(current_scores[root_idx], root_probs[root_idx])),
        'root_cause_node': root_idx,
        **telemetry,
    }

    planner = OllamaPlanner(url=config['agent']['ollama_url'], model=config['agent']['model'])
    memory = MemoryStore(ROOT / 'artifacts/incident_memory.jsonl')
    result = run_planning_loop(
        state=state,
        planner=planner,
        memory_store=memory,
        auto_allowed=config['agent']['auto_execute_allowed'],
        approval_required=config['agent']['approval_required'],
    )
    print('--- Current state ---')
    print(state)
    print('--- Agent result ---')
    print(result)


if __name__ == '__main__':
    main()
