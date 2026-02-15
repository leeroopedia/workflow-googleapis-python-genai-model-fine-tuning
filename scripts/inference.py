#!/usr/bin/env python3
"""Run inference against a tuned Gemini model.

Usage:
    python scripts/inference.py --endpoint "projects/.../endpoints/..." --prompt "Hello"
    python scripts/inference.py --endpoint "projects/.../endpoints/..." --prompt "Hello" --stream
    python scripts/inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.inference import TunedModelPredictor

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
        "--endpoint",
        type=str,
        required=True,
        help="Tuned model endpoint (from tuning job output)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Prompt text to send to the tuned model",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the response token by token",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0 - 2.0)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Maximum number of output tokens",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="GCP project ID (or set GOOGLE_CLOUD_PROJECT)",
    )
    parser.add_argument(
        "--location",
        type=str,
        default=None,
        help="GCP location (or set GOOGLE_CLOUD_LOCATION)",
    )
    args = parser.parse_args()

    client = create_client(
        vertexai=True,
        project=args.project,
        location=args.location,
    )

    predictor = TunedModelPredictor(client=client, model_endpoint=args.endpoint)

    if args.stream:
        for chunk in predictor.predict_stream(
            args.prompt,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        ):
            print(chunk, end="", flush=True)
        print()  # Final newline
    else:
        response = predictor.predict(
            args.prompt,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
        print(response)


if __name__ == "__main__":
    main()
