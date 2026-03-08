from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st


# =========================
# Page config + styling
# =========================
st.set_page_config(page_title="NetGuardian Demo", page_icon="🛰️", layout="wide")

st.markdown(
    """
    <style>
    .main { padding-top: 1rem; }
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a 0%, #111827 40%, #1f2937 100%);
        color: white; margin-bottom: 1rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 10px 24px rgba(0,0,0,0.18);
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: 0.35rem 0 0 0; color: #d1d5db; font-size: 0.98rem; }
    .section-box {
        border: 1px solid rgba(148,163,184,0.2); border-radius: 16px;
        padding: 1rem 1rem 0.7rem 1rem; background: rgba(15,23,42,0.03); margin-bottom: 1rem;
    }
    .small-muted { color: #64748b; font-size: 0.9rem; }
    .pill {
        display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
        font-size: 0.82rem; font-weight: 600; margin-right: 0.35rem; margin-bottom: 0.25rem;
    }
    .pill-low { background: #dcfce7; color: #166534; }
    .pill-medium { background: #fef3c7; color: #92400e; }
    .pill-high { background: #fee2e2; color: #991b1b; }
    .pill-critical { background: #fecaca; color: #7f1d1d; }
    .pill-auto { background: #dbeafe; color: #1d4ed8; }
    .pill-human { background: #fde68a; color: #92400e; }
    .pill-blocked { background: #fee2e2; color: #991b1b; }
    .metric-card {
        border-radius: 16px; padding: 0.85rem 1rem; background: white;
        border: 1px solid rgba(148,163,184,0.18); box-shadow: 0 4px 10px rgba(0,0,0,0.04); margin-bottom: 0.75rem;
    }
    .metric-title { color: #64748b; font-size: 0.88rem; }
    .metric-value { font-size: 1.45rem; font-weight: 700; color: #0f172a; }
    .metric-sub { color: #475569; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(title: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_pill(severity: str) -> str:
    sev = (severity or "low").lower()
    css = {
        "low": "pill-low",
        "medium": "pill-medium",
        "high": "pill-high",
        "critical": "pill-critical",
    }.get(sev, "pill-low")
    return f'<span class="pill {css}">{severity.title()}</span>'


def guardrail_pill(status: str) -> str:
    css = {
        "auto_allowed": "pill-auto",
        "approval_required": "pill-human",
        "blocked": "pill-blocked",
    }.get(status, "pill-auto")
    label = status.replace("_", " ").title()
    return f'<span class="pill {css}">{label}</span>'


# =========================
# Utility helpers
# =========================
def load_json(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_sim_df(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"])


@st.cache_data(show_spinner=False)
def load_topology_df(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def build_adjacency(topology_df: pd.DataFrame, node_ids: List[int]) -> np.ndarray:
    node_to_idx = {n: i for i, n in enumerate(node_ids)}
    adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    topo = topology_df.copy()
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)
    for s, t in topo[["source", "target"]].itertuples(index=False):
        if s in node_to_idx and t in node_to_idx:
            i, j = node_to_idx[s], node_to_idx[t]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    return adj


def normalize_adjacency(adj: np.ndarray, self_loop_weight: float = 0.1) -> np.ndarray:
    adj = adj.astype(np.float32).copy()
    np.fill_diagonal(adj, self_loop_weight)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.clip(deg, 1.0, None), -0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


def diffusion_postprocess(
    current_risk: np.ndarray,
    adj: np.ndarray,
    node_ids: List[int],
    alpha: float = 0.2,
    beta: float = 0.9,
    num_steps: int = 2,
    blast_threshold: float = 0.3,
    self_loop_weight: float = 0.1,
) -> Dict[str, Any]:
    A = normalize_adjacency(adj, self_loop_weight=self_loop_weight)
    r = np.clip(current_risk.astype(np.float32).copy(), 0.0, 1.0)
    steps = []
    for _ in range(num_steps):
        propagated = A @ r
        r = np.clip(alpha * r + beta * propagated, 0.0, 1.0)
        steps.append(r.copy())
    future_steps = np.stack(steps, axis=0)
    final_risk = future_steps[-1]
    blast_radius = int((final_risk >= blast_threshold).sum())
    cascade_probability = float(np.clip(final_risk.mean(), 0.0, 1.0))
    top_idx = np.argsort(-final_risk)[:10]
    top_future_nodes = [int(node_ids[i]) for i in top_idx]
    top_future_scores = [float(final_risk[i]) for i in top_idx]
    return {
        "future_steps": future_steps,
        "final_risk": final_risk,
        "blast_radius": blast_radius,
        "cascade_probability": cascade_probability,
        "top_future_nodes": top_future_nodes,
        "top_future_scores": top_future_scores,
    }


def choose_snapshot(sim_df: pd.DataFrame, mode: str = "random") -> Tuple[int, pd.DataFrame]:
    sim_df = sim_df.sort_values(["timestamp", "node_id"]).reset_index(drop=True)
    unique_ts = sim_df["timestamp"].drop_duplicates().tolist()
    if mode == "last":
        ts = unique_ts[-1]
        return len(unique_ts) - 1, sim_df[sim_df["timestamp"] == ts].copy()
    if mode == "worst":
        grouped = sim_df.groupby("timestamp").agg(
            anomaly_ratio=("anomaly_label", "mean"),
            avg_latency=("latency", "mean"),
            avg_utilization=("utilization", "mean"),
            avg_packet_loss=("packet_loss", "mean"),
        )
        score = grouped["anomaly_ratio"] + grouped["avg_latency"] / 100.0 + grouped["avg_utilization"] / 100.0 + grouped["avg_packet_loss"] / 0.05
        ts = score.idxmax()
        return unique_ts.index(ts), sim_df[sim_df["timestamp"] == ts].copy()
    ts = random.choice(unique_ts)
    return unique_ts.index(ts), sim_df[sim_df["timestamp"] == ts].copy()


def build_prediction_observation(sim_csv: str, topology_csv: str, gnn_risk_json: str, diffusion_params_json: str, mode: str) -> Dict[str, Any]:
    sim_df = load_sim_df(sim_csv)
    topology_df = load_topology_df(topology_csv)
    idx, snap = choose_snapshot(sim_df, mode=mode)
    risk_payload = load_json(gnn_risk_json) or {}
    node_ids = [int(x) for x in risk_payload.get("node_ids", [])]
    current_risk = np.array(risk_payload.get("risk_scores", []), dtype=np.float32)
    if len(node_ids) == 0 or len(current_risk) == 0:
        raise ValueError("GNN risk JSON is missing node_ids or risk_scores.")
    diff_params = load_json(diffusion_params_json) or {}
    adj = build_adjacency(topology_df, node_ids)
    diff = diffusion_postprocess(
        current_risk=current_risk, adj=adj, node_ids=node_ids,
        alpha=float(diff_params.get("alpha", 0.2)), beta=float(diff_params.get("beta", 0.9)),
        num_steps=int(diff_params.get("steps", 2)), blast_threshold=float(diff_params.get("blast_threshold", 0.3)),
        self_loop_weight=float(diff_params.get("self_loop_weight", 0.1)),
    )
    snap = snap.copy(); snap["node_id"] = snap["node_id"].astype(int)
    node_metric_map = {}
    for n in node_ids:
        row = snap[snap["node_id"] == n]
        if row.empty:
            continue
        r = row.iloc[0]
        node_metric_map[int(n)] = {
            "latency": float(r.get("latency", 0.0)), "packet_loss": float(r.get("packet_loss", 0.0)),
            "utilization": float(r.get("utilization", 0.0)), "throughput": float(r.get("throughput", 0.0)),
            "route_flaps": float(r.get("route_flaps", 0.0)), "cpu": float(r.get("cpu", 0.0)),
            "temperature": float(r.get("temperature", 0.0)), "anomaly_label": float(r.get("anomaly_label", 0.0)),
        }
    top_root_idx = np.argsort(-current_risk)[:10]
    root_nodes = [int(node_ids[i]) for i in top_root_idx]
    root_scores = [float(current_risk[i]) for i in top_root_idx]
    return {
        "timestamp": str(snap["timestamp"].iloc[0]), "snapshot_index": idx, "num_nodes": len(node_ids),
        "avg_latency": float(snap["latency"].mean()), "avg_packet_loss": float(snap["packet_loss"].mean()),
        "avg_utilization": float(snap["utilization"].mean()), "avg_throughput": float(snap["throughput"].mean()),
        "avg_route_flaps": float(snap["route_flaps"].mean()), "max_temperature": float(snap["temperature"].max()),
        "max_cpu": float(snap["cpu"].max()), "tcn_alert_ratio": float(snap.get("anomaly_label", pd.Series([0])).mean()),
        "root_nodes": root_nodes, "root_risk_scores": root_scores,
        "blast_radius": diff["blast_radius"], "cascade_probability": diff["cascade_probability"],
        "top_future_nodes": diff["top_future_nodes"], "top_future_scores": diff["top_future_scores"],
        "node_metrics": node_metric_map,
    }


def make_root_table(obs: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for node, score in zip(obs.get("root_nodes", []), obs.get("root_risk_scores", [])):
        metrics = obs.get("node_metrics", {}).get(int(node), {})
        rows.append({"Node": int(node), "Risk Score": round(float(score), 4), "Latency": round(float(metrics.get("latency", 0.0)), 3), "Packet Loss": round(float(metrics.get("packet_loss", 0.0)), 4), "Utilization": round(float(metrics.get("utilization", 0.0)), 2), "CPU": round(float(metrics.get("cpu", 0.0)), 2), "Temperature": round(float(metrics.get("temperature", 0.0)), 2)})
    return pd.DataFrame(rows)


def make_future_table(obs: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for node, score in zip(obs.get("top_future_nodes", []), obs.get("top_future_scores", [])):
        metrics = obs.get("node_metrics", {}).get(int(node), {})
        rows.append({"Future Affected Node": int(node), "Future Risk": round(float(score), 4), "Latency": round(float(metrics.get("latency", 0.0)), 3), "Packet Loss": round(float(metrics.get("packet_loss", 0.0)), 4), "Utilization": round(float(metrics.get("utilization", 0.0)), 2)})
    return pd.DataFrame(rows)


def beautify_observation_text(obs: Dict[str, Any]) -> str:
    return (
        f"At snapshot <b>{obs['snapshot_index']}</b> ({obs['timestamp']}), the network shows average latency of <b>{obs['avg_latency']:.2f}</b>, "
        f"packet loss of <b>{obs['avg_packet_loss']:.4f}</b>, and utilization of <b>{obs['avg_utilization']:.2f}%</b>. "
        f"The TCN alert ratio is <b>{obs['tcn_alert_ratio']:.2f}</b>. The GNN identifies the main risky nodes as <b>{', '.join(map(str, obs['root_nodes'][:5]))}</b>. "
        f"Diffusion predicts a blast radius of <b>{obs['blast_radius']}</b> with cascade probability <b>{obs['cascade_probability']:.2f}</b>."
    )


def render_action_cards(actions: List[Dict[str, Any]]) -> None:
    if not actions:
        st.info("No considered actions available.")
        return
    for i, action in enumerate(actions, start=1):
        cols = st.columns([2.2, 1, 1, 1, 1])
        cols[0].markdown(f"**{i}. {action.get('action_type', 'Unknown')}**  \n{action.get('rationale', '')}")
        cols[1].markdown(f"**Benefit**  \n{action.get('expected_benefit', 0):.2f}")
        cols[2].markdown(f"**Risk**  \n{action.get('operational_risk', 'low')}")
        cols[3].markdown(f"**Reversible**  \n{action.get('reversibility', 'high')}")
        cols[4].markdown(f"**Memory Penalty**  \n{action.get('memory_penalty', 0):.2f}")
        if action.get("params"):
            st.caption(f"Parameters: {action['params']}")
        st.divider()


def run_agent_cli(sim_csv: str, topology_csv: str, gnn_risk_json: str, diffusion_params_json: str, memory_json: str, out_json: str, snapshot_mode: str) -> Tuple[bool, str]:
    script = Path("scripts/10_run_agent_loop.py")
    if not script.exists():
        return False, f"Could not find {script}. Put the agent patch files into your repo first."
    cmd = [
        sys.executable,
        str(script),
        "--sim-csv", sim_csv,
        "--topology", topology_csv,
        "--gnn-risk-json", gnn_risk_json,
        "--diffusion-params", diffusion_params_json,
        "--memory", memory_json,
        "--out", out_json,
        "--snapshot-mode", snapshot_mode,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as e:
        return False, str(e)
    msg = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, msg.strip()


# Header
st.markdown("""
<div class="hero">
    <h1>NetGuardian: Agentic NOC Demo</h1>
    <p>Observe → Predict → Run Agent Now → AI Agent Decision using simulated ISP telemetry, TCN, GNN, diffusion, and structured action reasoning.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Inputs")
    sim_csv = st.text_input("Simulated telemetry CSV", "data/raw/sim/time_series_sim.csv")
    topology_csv = st.text_input("Topology CSV", "data/raw/sim/topology_sim.csv")
    gnn_risk_json = st.text_input("GNN risk JSON", "artifacts/gnn_sim_last_snapshot_risk.json")
    diffusion_params_json = st.text_input("Diffusion params JSON", "artifacts/diffusion_params_sim.json")
    agent_run_json = st.text_input("Agent run JSON", "artifacts/agent_run.json")
    memory_json = st.text_input("Agent memory JSON", "artifacts/agent_memory.json")
    snapshot_mode = st.selectbox("Snapshot mode for prediction / agent", ["random", "worst", "last"], index=1)
    st.markdown("---")
    st.caption("Suggested demo flow: Simulate → Predict → Run Agent Now → AI Agent Decision")

b1, b2, b3, b4 = st.columns(4)
with b1:
    simulate_clicked = st.button("① Simulate", use_container_width=True, type="primary")
with b2:
    predict_clicked = st.button("② Predict", use_container_width=True)
with b3:
    run_agent_clicked = st.button("③ Run Agent Now", use_container_width=True)
with b4:
    agent_clicked = st.button("④ AI Agent Decision", use_container_width=True)

if simulate_clicked:
    try:
        df = load_sim_df(sim_csv)
        idx, snap = choose_snapshot(df, mode="random")
        st.session_state["sim_snapshot_index"] = idx
        st.session_state["sim_snapshot_df"] = snap
    except Exception as e:
        st.error(f"Simulation failed: {e}")

if predict_clicked:
    try:
        obs = build_prediction_observation(sim_csv, topology_csv, gnn_risk_json, diffusion_params_json, snapshot_mode)
        st.session_state["prediction_observation"] = obs
    except Exception as e:
        st.error(f"Prediction failed: {e}")

if run_agent_clicked:
    with st.spinner("Running end-to-end agent loop using saved TCN/GNN/diffusion artifacts..."):
        ok, msg = run_agent_cli(sim_csv, topology_csv, gnn_risk_json, diffusion_params_json, memory_json, agent_run_json, snapshot_mode)
        st.session_state["agent_cli_message"] = msg
        if ok:
            st.success("Agent loop completed. Structured output and memory updated.")
            agent_run = load_json(agent_run_json)
            if agent_run is not None:
                st.session_state["agent_run"] = agent_run
            mem = load_json(memory_json)
            if mem is not None:
                st.session_state["agent_memory"] = mem
        else:
            st.error("Agent loop failed. Check the logs below.")

if agent_clicked:
    agent_run = load_json(agent_run_json)
    if agent_run is None:
        st.warning("Could not load agent_run.json. Click Run Agent Now first.")
    else:
        st.session_state["agent_run"] = agent_run
        mem = load_json(memory_json)
        if mem is not None:
            st.session_state["agent_memory"] = mem

# Section 1
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("1) Simulate")
st.markdown("<div class='small-muted'>Selects a random simulated network snapshot and shows the raw network state before any model reasoning.</div>", unsafe_allow_html=True)
sim_snapshot = st.session_state.get("sim_snapshot_df")
sim_idx = st.session_state.get("sim_snapshot_index")
if sim_snapshot is not None and len(sim_snapshot) > 0:
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Snapshot", str(sim_idx), "Random simulated snapshot")
    with c2: metric_card("Avg Latency", f"{sim_snapshot['latency'].mean():.2f}", "Raw telemetry")
    with c3: metric_card("Avg Packet Loss", f"{sim_snapshot['packet_loss'].mean():.4f}", "Raw telemetry")
    with c4: metric_card("Avg Utilization", f"{sim_snapshot['utilization'].mean():.2f}%", "Raw telemetry")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Top raw hotspots in this simulated snapshot**")
        hotspot = sim_snapshot[["node_id", "latency", "packet_loss", "utilization", "throughput", "cpu", "temperature", "anomaly_label"]].copy()
        hotspot = hotspot.sort_values(["utilization", "latency", "packet_loss"], ascending=[False, False, False]).head(10)
        hotspot = hotspot.rename(columns={"node_id": "Node", "anomaly_label": "TCN Label Proxy"})
        st.dataframe(hotspot, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Simulation summary**")
        st.markdown(f"""
        - Timestamp: **{sim_snapshot['timestamp'].iloc[0]}**
        - Nodes in snapshot: **{sim_snapshot['node_id'].nunique()}**
        - Avg throughput: **{sim_snapshot['throughput'].mean():.2f}**
        - Avg route flaps: **{sim_snapshot['route_flaps'].mean():.3f}**
        - Max CPU: **{sim_snapshot['cpu'].max():.2f}**
        - Max temperature: **{sim_snapshot['temperature'].max():.2f}**
        """)
else:
    st.info("Click Simulate to load a random simulated network snapshot.")
st.markdown("</div>", unsafe_allow_html=True)

# Section 2
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("2) Predict")
st.markdown("<div class='small-muted'>Uses the saved TCN/GNN/diffusion artifacts to build a clean prediction summary for the chosen snapshot mode.</div>", unsafe_allow_html=True)
obs = st.session_state.get("prediction_observation")
if obs is not None:
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    with p1: metric_card("TCN Alert Ratio", f"{obs['tcn_alert_ratio']:.2f}", "Anomaly pressure")
    with p2: metric_card("Blast Radius", str(obs["blast_radius"]), "Diffusion estimate")
    with p3: metric_card("Cascade Prob.", f"{obs['cascade_probability']:.2f}", "Future spread")
    with p4: metric_card("Avg Latency", f"{obs['avg_latency']:.2f}", "Selected snapshot")
    with p5: metric_card("Avg Packet Loss", f"{obs['avg_packet_loss']:.4f}", "Selected snapshot")
    with p6: metric_card("Avg Utilization", f"{obs['avg_utilization']:.2f}%", "Selected snapshot")
    st.markdown("**Prediction summary**")
    st.markdown(beautify_observation_text(obs), unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Top risky nodes from GNN**")
        st.dataframe(make_root_table(obs), use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Future affected nodes from diffusion**")
        st.dataframe(make_future_table(obs), use_container_width=True, hide_index=True)
else:
    st.info("Click Predict to generate a structured TCN + GNN + diffusion prediction view.")
st.markdown("</div>", unsafe_allow_html=True)

# Section 3: run agent
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("3) Run Agent Now")
st.markdown("<div class='small-muted'>Executes the end-to-end decision loop on top of the saved model artifacts: observe → reason → decide → act → learn.</div>", unsafe_allow_html=True)
st.markdown(
    """
    - Uses the selected snapshot mode and the latest **saved TCN / GNN / diffusion artifacts**.
    - Runs the **agent loop CLI** and updates both **agent_run.json** and **agent_memory.json**.
    - This is the full decision layer, not just a static display.
    """
)
if st.session_state.get("agent_cli_message"):
    with st.expander("Latest agent run logs"):
        st.code(st.session_state["agent_cli_message"], language="bash")
st.markdown("</div>", unsafe_allow_html=True)

# Section 4: AI agent decision
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("4) AI Agent Decision")
st.markdown("<div class='small-muted'>Beautified view of the agent output from agent_run.json. It shows observation, hypothesis, action reasoning, outcome, and learning — without dumping raw JSON.</div>", unsafe_allow_html=True)
run = st.session_state.get("agent_run")
if run is not None:
    observation = run.get("observation", {})
    hypothesis = run.get("hypothesis", {})
    decision = run.get("decision", {})
    outcome = run.get("outcome", {})
    a1, a2, a3, a4 = st.columns(4)
    with a1: metric_card("Incident Type", hypothesis.get("incident_type", "Unknown").replace("_", " ").title(), "Reasoning output")
    with a2:
        st.markdown(severity_pill(hypothesis.get("severity", "low")), unsafe_allow_html=True)
        metric_card("Confidence", f"{hypothesis.get('confidence', 0):.2f}", "Model + rules")
    with a3:
        st.markdown(guardrail_pill(decision.get("guardrail_status", "auto_allowed")), unsafe_allow_html=True)
        metric_card("Planner", str(decision.get("planner_source", "heuristic")).title(), "Decision source")
    with a4: metric_card("Selected Action", decision.get("selected_action", {}).get("action_type", "N/A").replace("_", " ").title(), "Chosen response")

    c_obs, c_hyp = st.columns(2)
    with c_obs:
        st.markdown("### Observations")
        st.markdown(f"""
        - Snapshot: **{observation.get('snapshot_index', 'N/A')}**
        - Timestamp: **{observation.get('timestamp', 'N/A')}**
        - Avg latency: **{observation.get('avg_latency', 0):.2f}**
        - Avg packet loss: **{observation.get('avg_packet_loss', 0):.4f}**
        - Avg utilization: **{observation.get('avg_utilization', 0):.2f}%**
        - TCN alert ratio: **{observation.get('tcn_alert_ratio', 0):.2f}**
        - Blast radius: **{observation.get('blast_radius', 0)}**
        - Cascade probability: **{observation.get('cascade_probability', 0):.2f}**
        - Root nodes: **{', '.join(map(str, observation.get('root_nodes', [])[:5])) or 'None'}**
        """)
    with c_hyp:
        st.markdown("### Hypothesis")
        st.markdown(f"""
        - Incident type: **{hypothesis.get('incident_type', 'unknown').replace('_', ' ').title()}**
        - Severity: **{hypothesis.get('severity', 'low').title()}**
        - Customer impact: **{hypothesis.get('customer_impact', 'localized').title()}**
        - Suspected root nodes: **{', '.join(map(str, hypothesis.get('suspected_root_nodes', []))) or 'None'}**
        - Likely affected nodes: **{', '.join(map(str, hypothesis.get('likely_affected_nodes', [])[:8])) or 'None'}**
        """)
        st.markdown("**Evidence used by the agent**")
        for ev in hypothesis.get("evidence", []):
            st.markdown(f"- {ev}")

    st.markdown("### Decision")
    selected = decision.get("selected_action", {})
    st.markdown(f"""
        The agent selected **{selected.get('action_type', 'unknown').replace('_', ' ')}** because:
        
        **{decision.get('explanation', 'No explanation available.')}**
        """)
    st.markdown("**Selected action details**")
    d1, d2, d3, d4 = st.columns(4)
    with d1: metric_card("Expected Benefit", f"{selected.get('expected_benefit', 0):.2f}", "Higher is better")
    with d2: metric_card("Operational Risk", str(selected.get('operational_risk', 'low')).title(), "Guardrails")
    with d3: metric_card("Reversibility", str(selected.get('reversibility', 'high')).title(), "Rollback readiness")
    with d4: metric_card("Memory Penalty", f"{selected.get('memory_penalty', 0):.2f}", "Past failed actions")
    st.markdown("### Considered Actions")
    render_action_cards(decision.get("considered_actions", []))
    st.markdown("### Outcome and Learning")
    o1, o2, o3, o4 = st.columns(4)
    with o1: metric_card("Executed", "Yes" if outcome.get("executed") else "No", "Guardrail result")
    with o2: metric_card("Improved", "Yes" if outcome.get("improved") else "No", "Did the action help?")
    with o3: metric_card("Rollback", "Yes" if outcome.get("rollback_triggered") else "No", "Automatic reversal")
    with o4: metric_card("Escalation", "Yes" if outcome.get("requires_escalation") else "No", "Human handoff")
    st.markdown(f"""
        - Before score: **{outcome.get('before_score', 0):.3f}**
        - After score: **{outcome.get('after_score', 0):.3f}**
        - SLA delta: **{outcome.get('sla_delta', 0):.3f}**
        - Action outcome note: **{outcome.get('note', 'No note available.')}**
        """)
    memory = st.session_state.get("agent_memory")
    if memory:
        st.markdown("### Memory")
        action_stats = memory.get("action_stats", {})
        if action_stats:
            mem_rows = []
            for k, v in action_stats.items():
                incident_type, action_type = k.split("__", 1)
                mem_rows.append({"Incident Type": incident_type, "Action": action_type, "Attempts": v.get("attempts", 0), "Successes": v.get("successes", 0), "Failures": v.get("failures", 0)})
            mem_df = pd.DataFrame(mem_rows).sort_values(["Incident Type", "Action"])
            st.dataframe(mem_df, use_container_width=True, hide_index=True)
        else:
            st.info("No memory stats recorded yet.")
else:
    st.info("Click Run Agent Now, then AI Agent Decision, to render the beautified decision output.")
st.markdown("</div>", unsafe_allow_html=True)