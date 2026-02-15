#!/usr/bin/env python3
"""Check the status of an existing tuning job.

Usage:
    python scripts/check_status.py --job-name projects/my-project/locations/us-central1/tuningJobs/123
    python scripts/check_status.py --job-name projects/my-project/locations/us-central1/tuningJobs/123 --wait
    python scripts/check_status.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.tuning import TuningJobMonitor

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
        "--job-name",
        type=str,
        required=True,
        help="Resource name of the tuning job to check",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the job to complete (polls until terminal state)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between polls when using --wait (default: 30)",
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

    monitor = TuningJobMonitor(client)

    if args.wait:
        job = monitor.wait_for_completion(
            job_name=args.job_name,
            poll_interval=args.poll_interval,
        )
    else:
        job = monitor.get_status(args.job_name)

    print(f"Job:       {job.name}")
    print(f"State:     {job.state}")
    print(f"Base:      {job.base_model}")
    if job.create_time:
        print(f"Created:   {job.create_time}")
    if job.start_time:
        print(f"Started:   {job.start_time}")
    if job.end_time:
        print(f"Ended:     {job.end_time}")
    if job.tuned_model and job.tuned_model.endpoint:
        print(f"Endpoint:  {job.tuned_model.endpoint}")
    if job.error:
        print(f"Error:     {job.error}")


if __name__ == "__main__":
    main()
