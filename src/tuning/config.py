"""Tuning job configuration builder.

Constructs CreateTuningJobConfig objects with validated hyperparameters.
"""

import logging
from typing import Optional

from google.genai import types

logger = logging.getLogger(__name__)

# Supported base models for fine-tuning
SUPPORTED_BASE_MODELS = [
    "gemini-1.5-flash-002",
    "gemini-1.5-pro-002",
    "gemini-2.0-flash-001",
    "gemini-2.5-flash",
]


class TuningJobConfigurator:
    """Builds CreateTuningJobConfig objects for fine-tuning jobs.

    Example:
        >>> configurator = TuningJobConfigurator()
        >>> config = configurator.create_config(
        ...     tuned_model_display_name="my-tuned-model",
        ...     epoch_count=3,
        ...     learning_rate_multiplier=1.0,
        ... )
    """

    def create_config(
        self,
        *,
        tuned_model_display_name: Optional[str] = None,
        epoch_count: Optional[int] = None,
        learning_rate_multiplier: Optional[float] = None,
        adapter_size: Optional[str] = None,
        validation_dataset: Optional[types.TuningValidationDataset] = None,
        description: Optional[str] = None,
    ) -> types.CreateTuningJobConfig:
        """Create a tuning job configuration.

        Args:
            tuned_model_display_name: Display name for the resulting tuned model.
                Up to 128 characters.
            epoch_count: Number of complete passes over the training dataset.
                Fewer epochs reduce cost but may underfit; more epochs risk
                overfitting.
            learning_rate_multiplier: Multiplier for adjusting the default
                learning rate.
            adapter_size: LoRA adapter size. One of: ADAPTER_SIZE_ONE,
                ADAPTER_SIZE_FOUR, ADAPTER_SIZE_EIGHT, ADAPTER_SIZE_SIXTEEN.
            validation_dataset: Optional validation dataset for evaluation
                during training.
            description: Optional description of the tuning job.

        Returns:
            Configured CreateTuningJobConfig object.
        """
        config_kwargs: dict = {}

        if tuned_model_display_name is not None:
            config_kwargs["tuned_model_display_name"] = tuned_model_display_name

        if epoch_count is not None:
            if epoch_count < 1:
                raise ValueError("epoch_count must be >= 1")
            config_kwargs["epoch_count"] = epoch_count

        if learning_rate_multiplier is not None:
            if learning_rate_multiplier <= 0:
                raise ValueError("learning_rate_multiplier must be > 0")
            config_kwargs["learning_rate_multiplier"] = learning_rate_multiplier

        if adapter_size is not None:
            config_kwargs["adapter_size"] = types.AdapterSize(adapter_size)

        if validation_dataset is not None:
            config_kwargs["validation_dataset"] = validation_dataset

        if description is not None:
            config_kwargs["description"] = description

        config = types.CreateTuningJobConfig(**config_kwargs)

        logger.info(
            "Created tuning config: epochs=%s, lr_mult=%s, adapter=%s",
            epoch_count,
            learning_rate_multiplier,
            adapter_size,
        )
        return config

    def validate_base_model(self, base_model: str) -> None:
        """Log a warning if the base model is not in the known supported list.

        Args:
            base_model: The base model identifier to validate.
        """
        if base_model not in SUPPORTED_BASE_MODELS:
            logger.warning(
                "Base model %r not in known supported models: %s. "
                "It may still work if Google has added support for it.",
                base_model,
                SUPPORTED_BASE_MODELS,
            )
