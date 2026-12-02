from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "experiment.yaml"
    with open(path) as fh:
        return yaml.safe_load(fh)
