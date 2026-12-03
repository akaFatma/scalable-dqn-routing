from pathlib import Path

import yaml

import scalable_routing

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_package_imports() -> None:
    assert scalable_routing.__version__


def test_config_is_valid_yaml() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(config, dict)
