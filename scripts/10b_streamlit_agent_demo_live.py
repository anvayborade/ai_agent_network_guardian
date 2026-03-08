from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title='NetGuardian Agent Demo', layout='wide')
st.title('NetGuardian Agentic NOC Demo')
st.caption('Observe → Reason → Decide → Act → Learn')

# -----------------------------
# Helpers
# -----------------------------
def run_cmd(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr

def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception as e:
        st.error(f'Failed to read {path}: {e}')
        return None

def format_inr(x):
    try:
        return f"₹{float(x):,.0f}"
    except Exception:
        return "₹0"

def show_logs(title, out, err):
    with st.expander(title):
        text = ""
        if out:
            text += out
        if err:
            if text:
                text += "\n\n"
            text += err
        st.code(text or "No logs")

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header('Paths')
    sim_csv = st.text_input('Simulated telemetry CSV', 'data/raw/sim/time_series_sim.csv')
    topology_csv = st.text_input('Topology CSV', 'data/raw/sim/topology_sim.csv')
    tcn_ckpt = st.text_input('TCN checkpoint', 'artifacts/tcn_sim_ft.pt')
    gnn_ckpt = st.text_input('GNN checkpoint', 'artifacts/gnn_sim_root.pt')
    diffusion_params = st.text_input('Diffusion params JSON', 'artifacts/diffusion_params_sim.json')
    live_pred_json = st.text_input('Live prediction JSON', 'artifacts/live_prediction.json')
    live_gnn_risk_json = st.text_input('Live GNN risk JSON', 'artifacts/live_gnn_risk.json')
    agent_run_json = st.text_input('Agent run JSON', 'artifacts/agent_run.json')
    memory_json = st.text_input('Memory JSON', 'artifacts/agent_memory.json')
    memory_report_json = st.text_input('Memory report JSON', 'artifacts/memory_report.json')
    gnn_hidden = st.number_input('GNN hidden size', min_value=16, max_value=512, value=96, step=16)
    snapshot_mode = st.selectbox('Default snapshot mode', ['random', 'worst', 'last'], index=0)

# -----------------------------
# Session state
# -----------------------------
if 'selected_snapshot_index' not in st.session_state:
    st.session_state.selected_snapshot_index = None

# -----------------------------
# ① Simulate
# -----------------------------
st.markdown('---')
st.subheader('① Simulate')
st.write('Pick a random or high-risk simulated snapshot to demo the pipeline.')

col1, col2 = st.columns([1, 2])

with col1:
    if st.button('Simulate Random Snapshot', use_container_width=True):
        if not Path(sim_csv).exists():
            st.error('Simulated CSV not found.')
        else:
            df = pd.read_csv(sim_csv, parse_dates=['timestamp'])
            ts = df['timestamp'].drop_duplicates().tolist()
            idx = random.randint(0, len(ts) - 1)
            st.session_state.selected_snapshot_index = idx
            st.success(f'Selected snapshot index {idx}')

    if st.button('Use Worst Snapshot', use_container_width=True):
        st.session_state.selected_snapshot_index = None
        st.info('Predict will use the worst snapshot.')

with col2:
    if Path(sim_csv).exists() and st.session_state.selected_snapshot_index is not None:
        df = pd.read_csv(sim_csv, parse_dates=['timestamp'])
        ts_list = df['timestamp'].drop_duplicates().tolist()
        idx = min(st.session_state.selected_snapshot_index, len(ts_list) - 1)
        ts = ts_list[idx]
        snap = df[df['timestamp'] == ts].copy()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Snapshot Index', idx)
        c2.metric('Timestamp', str(ts))
        c3.metric('Avg Latency', f"{snap['latency'].mean():.2f}")
        c4.metric('Avg Utilization', f"{snap['utilization'].mean():.2f}%")

        st.dataframe(
            snap.sort_values('utilization', ascending=False).head(10),
            use_container_width=True
        )
    else:
        st.info('No specific snapshot selected. Predict will use the mode from the sidebar.')

# -----------------------------
# ② Predict
# -----------------------------
st.markdown('---')
st.subheader('② Predict')
st.write('Run fresh live inference from the saved TCN, GNN, and diffusion artifacts.')

if st.button('Predict Live From Saved Models', use_container_width=True):
    cmd = [
        sys.executable,
        'scripts/11_live_predict_from_artifacts.py',
        '--sim-csv', sim_csv,
        '--topology', topology_csv,
        '--tcn-ckpt', tcn_ckpt,
        '--gnn-ckpt', gnn_ckpt,
        '--diffusion-params', diffusion_params,
        '--out', live_pred_json,
        '--gnn-risk-out', live_gnn_risk_json,
        '--gnn-hidden', str(gnn_hidden),
    ]

    if st.session_state.selected_snapshot_index is not None:
        cmd += ['--snapshot-index', str(st.session_state.selected_snapshot_index)]
    else:
        cmd += ['--snapshot-mode', snapshot_mode]

    code, out, err = run_cmd(cmd)

    if code == 0:
        st.success('Live prediction completed.')
        show_logs('Prediction logs', out, err)
    else:
        st.error('Prediction failed.')
        show_logs('Prediction error logs', out, err)

pred = load_json(live_pred_json)

if pred:
    obs = pred.get('observation', {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('TCN Alert Ratio', f"{obs.get('tcn_alert_ratio', 0):.2f}")
    c2.metric('Blast Radius', obs.get('blast_radius', 0))
    c3.metric('Cascade Probability', f"{obs.get('cascade_probability', 0):.2f}")
    c4.metric('Nodes', obs.get('num_nodes', 0))

    left, right = st.columns(2)

    with left:
        st.markdown('**Current Hotspots**')
        st.dataframe(
            pd.DataFrame({
                'node_id': obs.get('root_nodes', []),
                'risk': obs.get('root_risk_scores', [])
            }),
            use_container_width=True
        )

    with right:
        st.markdown('**Future Affected Nodes**')
        st.dataframe(
            pd.DataFrame({
                'node_id': obs.get('top_future_nodes', []),
                'future_risk': obs.get('top_future_scores', [])
            }),
            use_container_width=True
        )

# -----------------------------
# ③ Run Agent Now
# -----------------------------
st.markdown('---')
st.subheader('③ Run Agent Now')
st.write('Use the live prediction outputs to reason, decide, act with guardrails, and learn into memory.')

if st.button('Run Agent Now', use_container_width=True):
    cmd = [
        sys.executable,
        'scripts/12_run_agent_from_live_prediction.py',
        '--prediction-json', live_pred_json,
        '--memory', memory_json,
        '--out', agent_run_json
    ]
    code, out, err = run_cmd(cmd)

    if code == 0:
        st.success('Agent loop completed.')
        show_logs('Agent logs', out, err)
    else:
        st.error('Agent loop failed.')
        show_logs('Agent error logs', out, err)

# -----------------------------
# Load agent output once
# -----------------------------
agent_run = load_json(agent_run_json)

# -----------------------------
# ④ AI Agent Decision
# -----------------------------
st.markdown('---')
st.subheader('④ AI Agent Decision')

if agent_run:
    obs = agent_run.get('observation', {})
    hyp = agent_run.get('hypothesis', {})
    dec = agent_run.get('decision', {})
    outc = agent_run.get('outcome', {})

    selected_action = dec.get('selected_action', {}) if isinstance(dec.get('selected_action', {}), dict) else {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Incident Type', hyp.get('incident_type', 'N/A'))
    c2.metric('Severity', hyp.get('severity', 'N/A'))
    c3.metric('Selected Action', selected_action.get('action_type', 'N/A'))
    c4.metric('Improved', 'Yes' if outc.get('improved', False) else 'No')

    st.markdown('**Observations**')
    st.write(
        f"At snapshot **{obs.get('snapshot_index', 'N/A')}** ({obs.get('timestamp', 'N/A')}), "
        f"the network had average latency **{obs.get('avg_latency', 0):.2f}**, "
        f"average utilization **{obs.get('avg_utilization', 0):.2f}%**, and "
        f"cascade probability **{obs.get('cascade_probability', 0):.2f}**."
    )

    st.markdown('**Hypothesis**')
    st.write(
        f"The agent classified this as **{hyp.get('incident_type', 'N/A')}** with "
        f"**{hyp.get('confidence', 0):.2f}** confidence and "
        f"**{hyp.get('severity', 'N/A')}** severity."
    )

    for ev in hyp.get('evidence', []):
        st.write(f"- {ev}")

    st.markdown('**Decision**')
    st.write(dec.get('explanation', 'N/A'))
    st.write(
        f"Planner source: **{dec.get('planner_source', 'N/A')}** | "
        f"Guardrail status: **{dec.get('guardrail_status', 'N/A')}**"
    )

    acts = pd.DataFrame(dec.get('considered_actions', []))
    if not acts.empty:
        cols = [
            c for c in [
                'action_type',
                'expected_benefit',
                'memory_penalty',
                'reversibility',
                'operational_risk',
                'requires_human_approval'
            ] if c in acts.columns
        ]
        st.dataframe(acts[cols], use_container_width=True)

    st.markdown('**Outcome**')
    st.write(
        f"Executed: **{outc.get('executed', False)}** | "
        f"Improved: **{outc.get('improved', False)}** | "
        f"Rollback: **{outc.get('rollback_triggered', False)}** | "
        f"Escalation: **{outc.get('requires_escalation', False)}**"
    )
    st.write(
        f"Before score: **{outc.get('before_score', 0):.3f}** | "
        f"After score: **{outc.get('after_score', 0):.3f}** | "
        f"SLA delta: **{outc.get('sla_delta', 0):.3f}**"
    )
    st.write(outc.get('note', ''))

else:
    st.info('Run Predict and then Run Agent Now to populate this section.')

# -----------------------------
# ⑤ Estimated Financial Risk
# -----------------------------
st.markdown('---')
st.subheader('⑤ Estimated Financial Risk')

if agent_run is None:
    st.info('No agent_run.json found yet. Run the agent first.')
else:
    financial = agent_run.get('financial_impact', {})

    if not financial:
        st.info('No financial impact block found in agent_run.json yet.')
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Impacted Customers', f"{financial.get('estimated_impacted_customers', 0):,}")
        c2.metric('Traffic Loss', f"{100 * financial.get('estimated_traffic_loss_pct', 0):.1f}%")
        c3.metric('Lost Traffic (Gbps)', f"{financial.get('estimated_lost_traffic_gbps', 0):.2f}")
        c4.metric('Risk / Hour', format_inr(financial.get('estimated_total_financial_risk_per_hour', 0)))

        d1, d2, d3 = st.columns(3)
        d1.metric('Revenue at Risk / Hour', format_inr(financial.get('estimated_revenue_at_risk_per_hour', 0)))
        d2.metric('SLA Penalty / Hour', format_inr(financial.get('estimated_sla_penalty_per_hour', 0)))
        d3.metric('Incident Total Risk', format_inr(financial.get('estimated_total_risk_for_incident', 0)))

        st.markdown(f"**Severity Band:** {financial.get('severity_band', 'N/A')}")
        st.markdown(f"**Incident Type:** {financial.get('incident_type', 'N/A')}")

        with st.expander('Assumptions Used'):
            st.json(financial.get('assumptions_used', {}))

        with st.expander('Notes'):
            for note in financial.get('notes', []):
                st.write(f"- {note}")

# -----------------------------
# ⑥ Learning & Repeated Errors
# -----------------------------
st.markdown('---')
st.subheader('⑥ Learning & Repeated Errors')
st.write('Check whether the system is seeing repeated incident types, changing actions after failures, and improving over time.')

if st.button('Analyze Memory / Repeated Errors', use_container_width=True):
    cmd = [
        sys.executable,
        'scripts/13_memory_effectiveness_report.py',
        '--memory', memory_json,
        '--out', memory_report_json
    ]
    code, out, err = run_cmd(cmd)

    if code == 0:
        st.success('Memory report generated.')
        show_logs('Memory analysis logs', out, err)
    else:
        st.error('Memory analysis failed.')
        show_logs('Memory analysis error logs', out, err)

report = load_json(memory_report_json)

if report:
    c1, c2 = st.columns(2)
    c1.metric('Total Episodes', report.get('total_episodes', 0))
    c2.metric('Repeated Incident Types', len(report.get('repeated_incident_types', {})))

    rep = report.get('repeated_incident_types', {})
    if rep:
        st.dataframe(
            pd.DataFrame([{'incident_type': k, 'count': v} for k, v in rep.items()]),
            use_container_width=True
        )

    summaries = report.get('incident_summaries', {})
    if summaries:
        st.dataframe(
            pd.DataFrame([{'incident_type': k, **v} for k, v in summaries.items()]),
            use_container_width=True
        )

    if report.get('top_failed_actions'):
        st.markdown('**Top Failed Actions**')
        st.dataframe(pd.DataFrame(report['top_failed_actions']), use_container_width=True)

    if report.get('adaptation_examples'):
        st.markdown('**Adaptation Examples**')
        st.dataframe(pd.DataFrame(report['adaptation_examples']), use_container_width=True)
    else:
        st.info('No adaptation example yet. Run more episodes to build memory.')

st.markdown('---')
st.caption(
    'Tip: run Simulate → Predict → Run Agent Now several times. '
    'Then use Learning & Repeated Errors to show that the system remembers what failed, '
    'tries different actions later, and now also estimates business impact.'
)