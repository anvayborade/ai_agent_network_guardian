# NetGuardian: Agentic AI for Autonomous Network Operations

**NetGuardian** is an agentic AI system for proactive telecom / ISP network operations.  
It is designed to move beyond static monitoring and alerts by implementing a complete:

**Observe → Reason → Decide → Act → Learn**

loop over network telemetry, topology, risk propagation, and action outcomes.

This project was built around the hackathon problem of creating an autonomous network operations layer that can understand network health, reason under uncertainty, intervene safely, and improve from experience.

---

## Problem Statement

Modern ISP networks generate massive telemetry streams from:

- core routers
- aggregation switches
- edge devices
- fiber links
- backhaul paths
- routing systems
- device health monitors

These systems continuously emit signals such as:

- latency
- packet loss
- throughput
- link utilization
- routing flaps
- CPU / temperature
- regional traffic patterns

However, major outages rarely appear as a single obvious failure.  
Instead, **small anomalies accumulate across time and network layers**, eventually causing customer-visible degradation or SLA breaches.

The challenge is to build a system that can:

- detect early signals before large outages occur
- reason across both **time** and **network topology**
- estimate how problems may **spread**
- choose safe corrective actions
- operate with **guardrails and human oversight**
- learn from previous interventions

This is not just a dashboard or alerting tool.  
It is an **agentic AI system** that demonstrates real state, memory, decision-making, tool usage, and feedback loops.

---

## Project Goal

The goal of NetGuardian is to build an AI-driven Network Operations Center (NOC) layer that can:

1. **Observe** simulated or real telemetry
2. **Reason** about emerging risks and probable fault type
3. **Decide** the safest next action
4. **Act** with operational guardrails
5. **Learn** from whether the action improved the network

---

## High-Level Architecture

NetGuardian combines four major intelligence layers:

### 1. Temporal Perception — TCN
A **Temporal Convolutional Network (TCN)** analyzes node/link telemetry over time and detects temporal anomalies.

It answers:

- Is something unusual happening over time?
- Is the issue building gradually or suddenly?
- Which nodes show early warning signals?

### 2. Topology-Aware Perception — GNN
A **Graph Neural Network (GNN)** reasons over the network topology using node features and graph edges.

It answers:

- Which nodes are most at risk right now?
- Which nodes are probable root causes?
- Which nodes are affected because of neighbors?

### 3. Propagation Layer — Graph Diffusion
A **graph diffusion / fault propagation model** estimates how current node risk may spread through the topology.

It answers:

- Which nodes may be affected next?
- What is the potential blast radius?
- What is the cascade probability?

### 4. Agentic Control Layer — Ollama + Policy Engine
An **Ollama-based reasoning agent** sits on top of the perception stack and uses structured outputs, memory, and guardrails.

It answers:

- What kind of problem is this?
- What actions are possible?
- Which action is safest and most useful?
- Did the chosen action work?
- What should be remembered for future similar incidents?

---

## End-to-End Pipeline

The complete NetGuardian pipeline is:

### Observe
- ingest network telemetry from simulated or replayed data
- read:
  - latency
  - packet loss
  - throughput
  - utilization
  - route flaps
  - device health
  - topology graph

### Perceive
- TCN produces **temporal anomaly scores**
- GNN produces **topology-aware node risk**
- Diffusion estimates **future spread and blast radius**

### Reason
- the agent builds a structured observation
- classifies the incident type:
  - congestion
  - packet loss
  - latency spike
  - routing instability
  - hardware degradation
  - localized degradation

### Decide
- generate candidate actions
- score them using:
  - expected benefit
  - reversibility
  - operational risk
  - blast radius
  - memory penalty from prior failures

### Act
- allow only safe automatic actions
- escalate riskier actions for human approval
- simulate action outcomes
- rollback harmful actions

### Learn
- record success/failure history
- penalize repeated failed actions
- encourage alternative actions for repeated incident types

---

## Why This Approach Is Novel

Many network AI demos stop at:

- anomaly detection
- dashboards
- LLM summaries
- chatbots for logs

NetGuardian is different because it combines:

### 1. Temporal + Topological Intelligence
Most solutions model either:
- time-series anomalies, or
- topology structure

NetGuardian does both:
- **TCN** for temporal behavior
- **GNN** for topology-aware reasoning

### 2. Propagation Modeling
We do not only detect current risk.  
We also model **how faults propagate** across the network using graph diffusion.

This provides:
- blast radius estimation
- future affected nodes
- cascade probability

### 3. Agentic Reasoning with Guardrails
The system does not just classify faults.  
It proposes actions, checks operational boundaries, explains decisions, and learns from outcomes.

### 4. Public Pretraining + Simulated Fine-Tuning
Instead of relying only on synthetic data, NetGuardian first learns from public ISP-scale traffic behavior and then adapts to a realistic simulated environment.

### 5. Learning from Interventions
Repeated failed actions are remembered and penalized, so the system can attempt a different solution the next time a similar problem appears.

---

## Data Strategy

NetGuardian uses a two-stage data approach:

## Stage 1: Public Data Pretraining

We use public telecom/network traffic datasets to learn realistic temporal and traffic behavior before simulation-specific fine-tuning.

### Public Dataset Used
**CESNET-TimeSeries24**

This dataset provides ISP-scale traffic time series and is used for public pretraining of the perception stack.

We normalize CESNET data into a working schema such as:

- timestamp
- node_id
- utilization
- cpu
- temperature
- route_flaps
- latency
- packet_loss
- throughput
- anomaly_label
- is_weekend

Because public data does not always directly provide all ISP device-level fields, some variables are mapped through reasonable proxies during pretraining.

### Why CESNET?
CESNET offers:
- realistic network-scale behavior
- temporal variation
- abnormal events
- ISP traffic dynamics

This helps the TCN and GNN learn network behavior before moving into the simulator.

---

## Stage 2: Simulated ISP Fine-Tuning

After public pretraining, we generate a simulated ISP environment with:

- routers
- switches
- links
- topology graph
- node health signals
- fault injection

### Simulated incident types include:
- congestion
- route flap
- packet loss event
- latency spike
- hardware degradation
- fiber/backhaul disruption

Fine-tuning on simulated data gives us:
- cleaner labels
- root-cause supervision
- propagation ground truth
- action-outcome feedback

This is essential for:
- GNN root-cause reasoning
- diffusion fitting
- agent policy learning

---

## Model Components

# 1. Temporal Convolutional Network (TCN)

The TCN is used for anomaly detection over telemetry sequences.

### Input
Per-node rolling window of features such as:
- utilization
- cpu
- temperature
- route_flaps
- latency
- packet_loss
- throughput
- is_weekend

### Role
The TCN learns:
- abnormal temporal patterns
- gradual degradation
- spikes
- bursty failures
- early warning signals

### Why TCN?
TCNs are efficient and strong for sequence modeling, especially when:
- multiple telemetry variables evolve over time
- causality matters
- long context windows are useful

### Output
- anomaly score
- anomaly probability
- temporal suspicion signal for each node

---

# 2. Graph Neural Network (GNN)

The GNN uses network topology to contextualize node risk.

### Input
- graph structure from `topology.csv`
- raw telemetry features
- rolling statistical features
- FFT features
- wavelet features
- TCN anomaly score

### Role
The GNN learns:
- current node risk
- topology-aware risk propagation
- likely root-cause nodes
- neighborhood influence

### Why GNN?
Because network failures are not isolated.  
A single overloaded upstream router can create symptoms across many downstream devices.

The GNN allows the model to reason over:
- spatial relationships
- neighborhood effects
- graph propagation

### Output
- node-level risk scores
- suspected root nodes
- graph-aware incident context

---

# 3. Signal Enrichment: FFT + Wavelets

To make node features richer, NetGuardian augments raw telemetry with signal-processing features.

### Added features include:
- rolling mean
- rolling std
- slope
- min/max
- change rate
- FFT dominant frequency
- spectral entropy
- wavelet detail energies

### Why include these?
Because network telemetry often contains:
- periodic behavior
- burst patterns
- oscillations
- transient spikes

These features help the GNN and TCN distinguish:
- steady background load
- real emerging instability
- high-frequency burst anomalies

---

# 4. Graph Diffusion / Fault Propagation Model

After the GNN estimates current node risk, a graph diffusion layer models how that risk may spread.

### Intuition
This behaves like:
- heat spreading through a metal mesh
- pressure moving through connected pipes
- fault propagation over connected network paths

### Role
The diffusion layer estimates:
- future affected nodes
- blast radius
- cascade probability

### Why this matters
This makes the system safer and more useful for action planning.

A network operator does not only want to know:
- what is risky now

but also:
- what may fail next if nothing is done

---

## Agentic AI Layer

The final control layer uses:

- policy rules
- guardrails
- memory
- Ollama local LLM reasoning

This turns the perception stack into a real agent.

### The agent receives:
- observation
- TCN anomaly signal
- GNN node risk
- diffusion spread estimate
- node metrics
- past intervention memory

### The agent produces:
- incident type hypothesis
- evidence summary
- candidate actions
- chosen action
- explanation
- outcome assessment

---

## Candidate Actions

The agent can generate and choose actions such as:

- reroute low-priority traffic
- rate limit bulk backup traffic
- collect diagnostics
- increase monitoring
- rollback suspected configuration
- capacity reallocation
- create incident ticket
- escalate to engineers

---

## Guardrails and Autonomy Boundaries

NetGuardian explicitly separates actions into categories.

### Automatically allowed
Low-risk and reversible actions:
- collect diagnostics
- increase monitoring
- small reroute
- small rate limiting
- incident ticket creation

### Human approval required
Medium/high-risk actions:
- configuration rollback
- routing-policy changes
- capacity reallocation
- broader remediation across multiple segments

### Blocked
Unsafe autonomous actions such as:
- firmware updates
- hard shutdown of critical links
- irreversible core actions

This satisfies the requirement that the agent must clearly define:
- what it may do automatically
- when approval is required
- how actions are audited and reversed

---

## Learning Mechanism

The system maintains persistent memory of:

- incident type
- chosen action
- whether the action improved the situation
- repeated failures
- action failure streak
- success rate

### Learning behavior
If the same action repeatedly fails for the same incident type:
- its memory penalty increases
- it becomes less preferred later
- the agent tries alternative safe actions

This is how NetGuardian implements the **Learn** stage of the loop.

---

## Business / Financial Impact Estimation

To make the system more practical and demo-friendly, NetGuardian also estimates:

- impacted customers
- traffic at risk
- lost traffic in Gbps
- revenue at risk per hour
- SLA penalty per hour
- total estimated financial risk per incident

This allows the agent not only to reason technically, but also to quantify:
- business exposure
- urgency
- operational importance

---

## Streamlit Demo

The Streamlit UI is organized into clear sections:

### ① Simulate
- choose a random or worst-case simulated snapshot

### ② Predict
- run live prediction from saved TCN, GNN, and diffusion artifacts

### ③ Run Agent Now
- execute the observe → reason → decide → act → learn loop

### ④ AI Agent Decision
- display beautified structured output:
  - observations
  - hypothesis
  - decision
  - considered actions
  - outcome

### ⑤ Estimated Financial Risk
- display customer impact and financial risk

### ⑥ Learning & Repeated Errors
- analyze:
  - repeated incident types
  - failed actions
  - adaptation examples
  - improvement trends

This makes the full system easy to demonstrate to judges.

---

## Repository Workflow

A typical workflow is:

### 1. Prepare public data
- normalize CESNET data
- create topology
- pretrain TCN
- pretrain GNN baseline

### 2. Fine-tune on simulation
- generate simulated ISP incidents
- fine-tune TCN on simulated anomalies
- fine-tune GNN on root-cause labels
- fit diffusion parameters

### 3. Run agent loop
- generate live prediction
- run agent reasoning
- simulate action outcome
- update memory

### 4. Demo in Streamlit
- show prediction
- show decision
- show financial impact
- show learning behavior

---

## Why This Project Stands Out

NetGuardian is stronger than a typical hackathon anomaly detector because it combines:

- **multi-stage perception**
- **topology-aware reasoning**
- **fault propagation**
- **guardrailed action planning**
- **LLM-based structured reasoning**
- **memory-driven adaptation**
- **financial impact estimation**
- **clean demo UI**

This makes it not just an ML model, but a true **agentic network operations system**.

---

## Current Capabilities

- public-data pretraining on CESNET-style traffic
- simulated-data fine-tuning
- TCN anomaly detection
- GNN topology-aware risk
- graph diffusion propagation
- incident classification
- candidate action generation
- safe action selection
- memory-based learning
- Streamlit demo
- business impact estimation

---

## Future Improvements

Possible future extensions include:

- real streaming ingestion from network telemetry buses
- temporal GNN / spatio-temporal graph models
- incident-type-specific diffusion parameters
- action-specific counterfactual digital twin simulation
- richer enterprise/customer impact modeling
- live API integration with network controllers
- stronger policy learning using contextual bandits or RL
- multi-agent decomposition for observer / planner / executor / auditor roles

---

## Summary

NetGuardian demonstrates a complete and realistic autonomous network operations loop:

- **Observe** network telemetry
- **Reason** with temporal, topological, and propagation models
- **Decide** the best action with guardrails and memory
- **Act** safely and reversibly
- **Learn** from success and failure

By combining **TCN + GNN + graph diffusion + Ollama reasoning + memory**, NetGuardian offers a novel, practical, and hackathon-ready approach to autonomous ISP operations.

---

## Team Note

This project is intended as a code-first demonstration of agentic AI for network operations.  
It emphasizes:
- explainability
- modularity
- safety
- operational usefulness
- real agent behavior over static dashboards