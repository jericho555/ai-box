import yaml
from pathlib import Path

def load_model_config(config_path=None):
    """Load model config YAML and return as dict."""
    if config_path is None:
        # Default path relative to project root
        config_path = Path(__file__).resolve().parents[2] / "configs/model_config.yaml"
    else:
        config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

