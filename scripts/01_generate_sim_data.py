from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from netguardian.utils.io import load_config
from netguardian.utils.seeds import set_seed
from netguardian.data.simulator import SimulatorConfig, SyntheticISPGenerator, save_simulation_split, save_topology_json


def main():
    config = load_config(ROOT / 'config.yaml')
    set_seed(int(config['seed']))
    sim_cfg = config['simulator']
    gen = SyntheticISPGenerator(
        SimulatorConfig(
            num_core=int(sim_cfg['num_core']),
            num_aggregation=int(sim_cfg['num_aggregation']),
            num_edge=int(sim_cfg['num_edge']),
            incident_probability=float(sim_cfg['incident_probability']),
            min_incident_duration=int(sim_cfg['min_incident_duration']),
            max_incident_duration=int(sim_cfg['max_incident_duration']),
        ),
        seed=int(config['seed']),
    )
    train = gen.generate_sequence(int(sim_cfg['timesteps_train']))
    val = gen.generate_sequence(int(sim_cfg['timesteps_val']))
    test = gen.generate_sequence(int(sim_cfg['timesteps_test']))

    save_simulation_split(ROOT / 'data/processed/sim_train.npz', train)
    save_simulation_split(ROOT / 'data/processed/sim_val.npz', val)
    save_simulation_split(ROOT / 'data/processed/sim_test.npz', test)
    save_topology_json(ROOT / 'data/processed/topology.json', train['node_names'], train['adjacency'])
    print('Saved simulation splits to data/processed/')


if __name__ == '__main__':
    main()
