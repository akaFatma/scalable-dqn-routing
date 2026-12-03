from pathlib import Path

import yaml

import scalable_routing


ROOT = Path(__file__).resolve().parents[1]


def test_package_metadata_is_accessible() -> None:
    assert scalable_routing.__version__ == "0.1.0"


def test_required_configurations_exist_and_parse() -> None:
    paths = [
        ROOT / "configs" / "default.yaml",
        *(ROOT / "configs" / "agents" / f"{name}.yaml" for name in (
            "dqn", "masked_dqn", "dueling_dqn", "masked_dueling"
        )),
        *(ROOT / "configs" / "topologies" / f"network_{size}.yaml" for size in (10, 20, 50)),
    ]
    for path in paths:
        assert path.is_file(), path
        assert isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict), path


def test_agent_configs_define_expected_architecture_and_masking() -> None:
    expected = {
        "dqn": ("mlp", False),
        "masked_dqn": ("mlp", True),
        "dueling_dqn": ("dueling", False),
        "masked_dueling": ("dueling", True),
    }
    for name, (architecture, masking) in expected.items():
        data = yaml.safe_load((ROOT / "configs" / "agents" / f"{name}.yaml").read_text())
        assert data["agent"] == {"architecture": architecture, "action_masking": masking}


def test_topology_configs_have_required_sizes() -> None:
    for size in (10, 20, 50):
        path = ROOT / "configs" / "topologies" / f"network_{size}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["environment"]["num_nodes"] == size
