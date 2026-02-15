"""Tuning job launcher.

Submits fine-tuning jobs to the Google GenAI API and returns
TuningJob objects for tracking.
"""

import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class TuningJobLauncher:
    """Launches supervised fine-tuning jobs via the GenAI SDK.

    Example:
        >>> launcher = TuningJobLauncher(client)
        >>> job = launcher.launch(
        ...     base_model="gemini-2.0-flash-001",
        ...     training_dataset=dataset,
        ...     config=config,
        ... )
        >>> print(f"Job started: {job.name}")
    """

    def __init__(self, client: genai.Client) -> None:
        """Initialize with a GenAI client.

        Args:
            client: An authenticated genai.Client instance.
        """
        self._client = client

    def launch(
        self,
        *,
        base_model: str,
        training_dataset: types.TuningDataset,
        config: Optional[types.CreateTuningJobConfig] = None,
    ) -> types.TuningJob:
        """Launch a fine-tuning job.

        This method submits the tuning job and returns immediately with a
        TuningJob reference. The job runs asynchronously on Google Cloud.

        Args:
            base_model: Base model to fine-tune
                (e.g., "gemini-2.0-flash-001").
            training_dataset: Training dataset configuration.
            config: Optional tuning job configuration with hyperparameters.

        Returns:
            TuningJob object with job name, state, and metadata.
        """
        logger.info("Launching tuning job with base model: %s", base_model)

        tuning_job = self._client.tunings.tune(
            base_model=base_model,
            training_dataset=training_dataset,
            config=config,
        )

        logger.info(
            "Tuning job launched: name=%s, state=%s",
            tuning_job.name,
            tuning_job.state,
        )
        return tuning_job
