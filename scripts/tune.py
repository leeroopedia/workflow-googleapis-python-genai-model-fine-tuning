#!/usr/bin/env python3
"""Fine-tune a Gemini model end-to-end.

Runs the complete fine-tuning workflow: client initialization, dataset
preparation, tuning job launch, monitoring, and (optionally) inference
with the resulting tuned model.

Usage:
    python scripts/tune.py --config config/default.yaml
    python scripts/tune.py --config config/default.yaml --skip-inference
    python scripts/tune.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.data import TuningDatasetBuilder
from src.inference import TunedModelPredictor
from src.tuning import TuningJobConfigurator, TuningJobLauncher, TuningJobMonitor
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip inference step after tuning completes",
    )
    parser.add_argument(
        "--test-prompt",
        type=str,
        default=None,
        help="Custom prompt to test the tuned model with",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = load_config(args.config)

    # ── Step 1: Client Initialization ─────────────────────────────
    logger.info("Step 1: Initializing client")
    client_cfg = config.get("client", {})
    client = create_client(
        vertexai=client_cfg.get("vertexai"),
        project=client_cfg.get("project"),
        location=client_cfg.get("location"),
    )

    # ── Step 2: Dataset Preparation ───────────────────────────────
    logger.info("Step 2: Preparing training dataset")
    dataset_cfg = config.get("dataset", {})
    builder = TuningDatasetBuilder()

    if dataset_cfg.get("gcs_uri"):
        training_dataset, validation_dataset = builder.from_gcs(
            gcs_uri=dataset_cfg["gcs_uri"],
            validation_gcs_uri=dataset_cfg.get("validation_gcs_uri"),
        )
    elif dataset_cfg.get("vertex_dataset_resource"):
        training_dataset, validation_dataset = builder.from_vertex_dataset(
            resource_name=dataset_cfg["vertex_dataset_resource"],
        )
    elif dataset_cfg.get("examples_file"):
        examples = builder.from_jsonl_file(dataset_cfg["examples_file"])
        training_dataset, validation_dataset = builder.from_examples(examples)
    else:
        logger.error(
            "No dataset source configured. Set one of: "
            "dataset.gcs_uri, dataset.vertex_dataset_resource, "
            "or dataset.examples_file in your config."
        )
        sys.exit(1)

    # ── Step 3: Tuning Job Configuration ──────────────────────────
    logger.info("Step 3: Configuring tuning job")
    tuning_cfg = config.get("tuning", {})
    configurator = TuningJobConfigurator()

    base_model = config.get("base_model", "gemini-2.0-flash-001")
    configurator.validate_base_model(base_model)

    tuning_config = configurator.create_config(
        tuned_model_display_name=tuning_cfg.get("tuned_model_display_name"),
        epoch_count=tuning_cfg.get("epoch_count"),
        learning_rate_multiplier=tuning_cfg.get("learning_rate_multiplier"),
        adapter_size=tuning_cfg.get("adapter_size"),
        validation_dataset=validation_dataset,
        description=tuning_cfg.get("description"),
    )

    # ── Step 4: Launch Tuning Job ─────────────────────────────────
    logger.info("Step 4: Launching tuning job")
    launcher = TuningJobLauncher(client)
    tuning_job = launcher.launch(
        base_model=base_model,
        training_dataset=training_dataset,
        config=tuning_config,
    )
    logger.info("Tuning job name: %s", tuning_job.name)

    # ── Step 5: Monitor Job ───────────────────────────────────────
    logger.info("Step 5: Monitoring tuning job")
    monitoring_cfg = config.get("monitoring", {})
    monitor = TuningJobMonitor(client)
    completed_job = monitor.wait_for_completion(
        job_name=tuning_job.name,
        poll_interval=monitoring_cfg.get("poll_interval", 30),
        timeout=monitoring_cfg.get("timeout"),
    )

    if completed_job.state.value != "JOB_STATE_SUCCEEDED":
        logger.error("Tuning job did not succeed: %s", completed_job.state)
        sys.exit(1)

    # ── Step 6: Inference with Tuned Model ────────────────────────
    if args.skip_inference:
        logger.info("Skipping inference (--skip-inference flag set)")
    else:
        logger.info("Step 6: Running inference with tuned model")

        if not completed_job.tuned_model or not completed_job.tuned_model.endpoint:
            logger.error("No tuned model endpoint found on completed job")
            sys.exit(1)

        inference_cfg = config.get("inference", {})
        predictor = TunedModelPredictor(
            client=client,
            model_endpoint=completed_job.tuned_model.endpoint,
        )

        prompt = args.test_prompt or "Hello, this is a test of the tuned model."
        logger.info("Test prompt: %s", prompt)

        response = predictor.predict(
            prompt,
            temperature=inference_cfg.get("temperature"),
            max_output_tokens=inference_cfg.get("max_output_tokens"),
        )
        logger.info("Model response: %s", response)

    logger.info("Fine-tuning workflow completed successfully!")


if __name__ == "__main__":
    main()
