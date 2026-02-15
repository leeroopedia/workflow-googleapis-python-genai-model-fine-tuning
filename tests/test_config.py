"""Tests for tuning job configuration."""

import pytest

from src.tuning.config import TuningJobConfigurator


@pytest.fixture
def configurator():
    return TuningJobConfigurator()


class TestCreateConfig:
    def test_default_config(self, configurator):
        config = configurator.create_config()
        assert config is not None

    def test_with_all_parameters(self, configurator):
        config = configurator.create_config(
            tuned_model_display_name="test-model",
            epoch_count=5,
            learning_rate_multiplier=0.5,
            description="A test tuning job",
        )
        assert config.tuned_model_display_name == "test-model"
        assert config.epoch_count == 5
        assert config.learning_rate_multiplier == 0.5
        assert config.description == "A test tuning job"

    def test_invalid_epoch_count(self, configurator):
        with pytest.raises(ValueError, match="epoch_count must be >= 1"):
            configurator.create_config(epoch_count=0)

    def test_invalid_learning_rate(self, configurator):
        with pytest.raises(ValueError, match="learning_rate_multiplier must be > 0"):
            configurator.create_config(learning_rate_multiplier=-1.0)


class TestValidateBaseModel:
    def test_supported_model(self, configurator, caplog):
        configurator.validate_base_model("gemini-2.0-flash-001")
        assert "not in known supported models" not in caplog.text

    def test_unknown_model_warns(self, configurator, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            configurator.validate_base_model("some-future-model")
        assert "not in known supported models" in caplog.text
