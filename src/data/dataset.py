"""Training dataset preparation for Gemini fine-tuning.

Supports three dataset sources:
  1. JSONL file on Google Cloud Storage (GCS URI)
  2. Vertex AI Multimodal Dataset resource
  3. Inline examples (Gemini Developer API only, not Vertex AI)
"""

import json
import logging
from pathlib import Path
from typing import Optional

from google.genai import types

logger = logging.getLogger(__name__)


class TuningDatasetBuilder:
    """Builds TuningDataset objects for fine-tuning jobs.

    Example:
        >>> builder = TuningDatasetBuilder()
        >>> dataset = builder.from_gcs("gs://my-bucket/training_data.jsonl")
        >>> # or
        >>> dataset = builder.from_examples([
        ...     {"text_input": "Translate to French: Hello", "output": "Bonjour"},
        ... ])
    """

    def from_gcs(
        self,
        gcs_uri: str,
        validation_gcs_uri: Optional[str] = None,
    ) -> tuple[types.TuningDataset, Optional[types.TuningValidationDataset]]:
        """Create a TuningDataset from a GCS URI pointing to a JSONL file.

        The JSONL file should contain one training example per line in the
        Gemini tuning data schema.

        Args:
            gcs_uri: GCS URI of the training JSONL file
                (e.g., "gs://my-bucket/train.jsonl").
            validation_gcs_uri: Optional GCS URI of validation JSONL file.

        Returns:
            Tuple of (training_dataset, validation_dataset). The validation
            dataset is None if validation_gcs_uri is not provided.

        Raises:
            ValueError: If the GCS URI does not start with "gs://".
        """
        if not gcs_uri.startswith("gs://"):
            raise ValueError(
                f"Invalid GCS URI: {gcs_uri!r}. Must start with 'gs://'."
            )

        logger.info("Creating TuningDataset from GCS: %s", gcs_uri)
        training_dataset = types.TuningDataset(gcs_uri=gcs_uri)

        validation_dataset = None
        if validation_gcs_uri:
            if not validation_gcs_uri.startswith("gs://"):
                raise ValueError(
                    f"Invalid validation GCS URI: {validation_gcs_uri!r}. "
                    "Must start with 'gs://'."
                )
            logger.info("Using validation dataset: %s", validation_gcs_uri)
            validation_dataset = types.TuningValidationDataset(
                gcs_uri=validation_gcs_uri
            )

        return training_dataset, validation_dataset

    def from_vertex_dataset(
        self,
        resource_name: str,
    ) -> tuple[types.TuningDataset, None]:
        """Create a TuningDataset from a Vertex AI Multimodal Dataset resource.

        Args:
            resource_name: Full resource name of the Vertex Multimodal Dataset
                (e.g., "projects/my-project/locations/us-central1/datasets/123").

        Returns:
            Tuple of (training_dataset, None).
        """
        logger.info("Creating TuningDataset from Vertex Dataset: %s", resource_name)
        training_dataset = types.TuningDataset(
            vertex_dataset_resource=resource_name
        )
        return training_dataset, None

    def from_examples(
        self,
        examples: list[dict[str, str]],
    ) -> tuple[types.TuningDataset, None]:
        """Create a TuningDataset from inline examples.

        Note: Inline examples are only supported with the Gemini Developer API,
        not with Vertex AI.

        Args:
            examples: List of dicts with "text_input" and "output" keys.

        Returns:
            Tuple of (training_dataset, None).

        Raises:
            ValueError: If examples list is empty or missing required keys.
        """
        if not examples:
            raise ValueError("Examples list must not be empty.")

        tuning_examples = []
        for i, ex in enumerate(examples):
            if "output" not in ex:
                raise ValueError(
                    f"Example at index {i} is missing required 'output' key."
                )
            tuning_examples.append(
                types.TuningExample(
                    text_input=ex.get("text_input"),
                    output=ex["output"],
                )
            )

        logger.info("Created TuningDataset with %d inline examples", len(examples))
        training_dataset = types.TuningDataset(examples=tuning_examples)
        return training_dataset, None

    def from_jsonl_file(
        self,
        file_path: str,
    ) -> list[dict[str, str]]:
        """Load and validate examples from a local JSONL file.

        This is a helper for loading examples locally before passing them
        to from_examples(). For Vertex AI workflows, upload the JSONL file
        to GCS and use from_gcs() instead.

        Args:
            file_path: Path to a local JSONL file.

        Returns:
            List of example dicts loaded from the file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is empty or contains invalid JSON.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSONL file not found: {file_path}")

        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    example = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Invalid JSON at line {line_num} in {file_path}: {e}"
                    ) from e
                examples.append(example)

        if not examples:
            raise ValueError(f"No examples found in {file_path}")

        logger.info("Loaded %d examples from %s", len(examples), file_path)
        return examples
