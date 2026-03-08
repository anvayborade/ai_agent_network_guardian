Place normalized public CSVs here.

Expected files:
- time_series.csv
- topology.csv

Required columns for time_series.csv:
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

Optional columns:
- incident_id
- root_cause_node

Required columns for topology.csv:
- source
- target
