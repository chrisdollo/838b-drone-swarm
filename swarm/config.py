"""Load configs/default.yaml into attribute-style objects (cfg.sim.dt)."""

from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    return obj


def load_config(path: str | Path = DEFAULT_CONFIG, **overrides) -> SimpleNamespace:
    """Read a YAML config. Overrides use dotted keys: load_config(**{"sim.dt": 0.02})."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    for key, value in overrides.items():
        node = raw
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = value
    return _to_namespace(raw)
