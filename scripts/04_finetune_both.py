from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from netguardian.utils.io import load_json, save_json


def main():
    summary = {
        'message': 'For this starter, fine-tuning means optionally pretraining on normalized public data and then rerunning the same training scripts on simulation data.',
        'recommended_order': [
            'python scripts/02_pretrain_tcn.py --source public  # optional',
            'python scripts/03_pretrain_gnn.py --source public  # optional',
            'python scripts/02_pretrain_tcn.py --source sim',
            'python scripts/03_pretrain_gnn.py --source sim',
        ],
        'latest_tcn_metrics': load_json(ROOT / 'artifacts/tcn_metrics.json', default={}),
        'latest_gnn_metrics': load_json(ROOT / 'artifacts/gnn_metrics.json', default={}),
    }
    save_json(summary, ROOT / 'artifacts/finetune_metrics.json')
    print('Saved fine-tuning summary to artifacts/finetune_metrics.json')


if __name__ == '__main__':
    main()