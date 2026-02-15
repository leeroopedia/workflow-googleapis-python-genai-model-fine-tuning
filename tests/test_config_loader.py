"""Tests for YAML config loader."""

import tempfile

import pytest

from src.utils.config_loader import load_config


def test_load_valid_yaml():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("base_model: gemini-2.0-flash-001\nepoch_count: 3\n")
        f.flush()
        config = load_config(f.name)
    assert config["base_model"] == "gemini-2.0-flash-001"
    assert config["epoch_count"] == 3


def test_load_empty_yaml():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("")
        f.flush()
        config = load_config(f.name)
    assert config == {}


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")
