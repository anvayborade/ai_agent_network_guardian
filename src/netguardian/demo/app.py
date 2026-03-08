from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import torch

from netguardian.utils.io import load_config, load_json
from netguardian.data.simulator import load_npz_split
from netguardian.models.tcn import TCNAnomalyNet
from netguardian.models.gcn import GNNRootCauseNet
from netguardian.training.inference import infer_tcn_scores, infer_gnn_logits
from netguardian.agent.ollama_client import OllamaPlanner
from netguardian.agent.memory import MemoryStore
from netguardian.agent.planner import run_planning_loop


st.set_page_config(page_title='NetGuardian Demo', layout='wide')
config = load_config(ROOT / 'config.yaml')
window_size = int(config['window_size'])
device = 'cpu'


@st.cache_resource
def load_models_and_data():
    split = load_npz_split(ROOT / 'data/processed/sim_test.npz')
    series = split['series']
    raw_dim = series.shape[-1]
    engineered_dim = raw_dim * 11

    tcn = TCNAnomalyNet(raw_dim=raw_dim, engineered_dim=engineered_dim,
                        channels=tuple(config['training']['tcn']['hidden_channels']),
                        dropout=float(config['training']['tcn']['dropout']))
    tcn_ckpt = ROOT / 'checkpoints/tcn_best.pt'
    if tcn_ckpt.exists():
        tcn.load_state_dict(torch.load(tcn_ckpt, map_location='cpu'))

    gnn = GNNRootCauseNet(in_dim=raw_dim + 1,
                          hidden_dim=int(config['training']['gnn']['hidden_dim']),
                          dropout=float(config['training']['gnn']['dropout']))
    gnn_ckpt = ROOT / 'checkpoints/gnn_best.pt'
    if gnn_ckpt.exists():
        gnn.load_state_dict(torch.load(gnn_ckpt, map_location='cpu'))
    return split, tcn, gnn


split, tcn_model, gnn_model = load_models_and_data()
series = split['series']
root_cause = split['root_cause']
adjacency = split['adjacency']

st.title('NetGuardian — Agentic AI for Autonomous Network Operations')
st.caption('TCN anomaly detection + GNN root-cause localization + Ollama safety-gated planner')

with st.sidebar:
    st.header('Controls')
    t = st.slider('Time index', min_value=window_size - 1, max_value=series.shape[0] - 1, value=series.shape[0] - 1)
    run_agent = st.button('Run agent on current state')

scores = infer_tcn_scores(tcn_model, series[: t + 1], window_size=window_size, device=device)
current_scores = scores[t]
node_x = np.concatenate([series[t], current_scores[:, None]], axis=1)
root_probs = infer_gnn_logits(gnn_model, node_x, adjacency, device=device)
root_rank = np.argsort(-root_probs)

col1, col2 = st.columns([1.2, 1])
with col1:
    st.subheader('Network graph')
    G = nx.from_numpy_array(adjacency)
    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=current_scores, cmap='YlOrRd', node_size=450)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    ax.set_axis_off()
    st.pyplot(fig)

with col2:
    st.subheader('Current model outputs')
    st.write({'top_anomaly_nodes': root_rank[:5].tolist(), 'highest_tcn_scores': np.sort(current_scores)[-5:][::-1].round(3).tolist()})
    st.write({'gnn_top3_root_cause_nodes': root_rank[:3].tolist(), 'gnn_top3_probabilities': root_probs[root_rank[:3]].round(3).tolist()})
    st.write({'true_root_cause_if_known': int(root_cause[t])})

st.subheader('Telemetry at current likely root cause')
root_idx = int(root_rank[0])
feature_names = ['utilization', 'cpu', 'temperature', 'route_flaps', 'latency', 'packet_loss', 'throughput']
telemetry = {name: float(series[t, root_idx, i]) for i, name in enumerate(feature_names)}
st.json(telemetry)

met1, met2 = st.columns(2)
with met1:
    st.subheader('TCN training metrics')
    tcn_metrics = load_json(ROOT / 'artifacts/tcn_metrics.json', default={})
    st.json(tcn_metrics['val_metrics'][-1] if tcn_metrics else {'status': 'not trained yet'})
with met2:
    st.subheader('GNN training metrics')
    gnn_metrics = load_json(ROOT / 'artifacts/gnn_metrics.json', default={})
    st.json(gnn_metrics['val_metrics'][-1] if gnn_metrics else {'status': 'not trained yet'})

if run_agent:
    planner = OllamaPlanner(url=config['agent']['ollama_url'], model=config['agent']['model'])
    memory = MemoryStore(ROOT / 'artifacts/incident_memory.jsonl')
    incident_type = 'congestion' if telemetry['utilization'] > 75 else ('route_flap' if telemetry['route_flaps'] > 1.5 else 'hardware_degradation')
    severity = float(min(1.0, max(current_scores[root_idx], root_probs[root_idx])))
    state = {
        'incident_type': incident_type,
        'severity': severity,
        'root_cause_node': root_idx,
        **telemetry,
    }
    result = run_planning_loop(
        state=state,
        planner=planner,
        memory_store=memory,
        auto_allowed=config['agent']['auto_execute_allowed'],
        approval_required=config['agent']['approval_required'],
    )
    st.subheader('Agent decision')
    st.json(result)
