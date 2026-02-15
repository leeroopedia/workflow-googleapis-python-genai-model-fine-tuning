"""Tuning job monitoring.

Polls tuning job status until completion or failure.
"""

import logging
import time
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Terminal states for a tuning job
_TERMINAL_STATES = {
    types.JobState.JOB_STATE_SUCCEEDED,
    types.JobState.JOB_STATE_FAILED,
    types.JobState.JOB_STATE_CANCELLED,
}


class TuningJobMonitor:
    """Monitors the progress of a fine-tuning job by polling its status.

    Example:
        >>> monitor = TuningJobMonitor(client)
        >>> completed_job = monitor.wait_for_completion(
        ...     job_name=job.name,
        ...     poll_interval=30,
        ... )
        >>> print(f"Job finished with state: {completed_job.state}")
    """

    def __init__(self, client: genai.Client) -> None:
        """Initialize with a GenAI client.

        Args:
            client: An authenticated genai.Client instance.
        """
        self._client = client

    def get_status(self, job_name: str) -> types.TuningJob:
        """Get the current status of a tuning job.

        Args:
            job_name: Resource name of the tuning job.

        Returns:
            Updated TuningJob object with current state.
        """
        return self._client.tunings.get(name=job_name)

    def wait_for_completion(
        self,
        job_name: str,
        *,
        poll_interval: int = 30,
        timeout: Optional[int] = None,
    ) -> types.TuningJob:
        """Poll a tuning job until it reaches a terminal state.

        Args:
            job_name: Resource name of the tuning job.
            poll_interval: Seconds between status checks. Default: 30.
            timeout: Maximum total seconds to wait. None means wait
                indefinitely.

        Returns:
            TuningJob in a terminal state (SUCCEEDED, FAILED, or CANCELLED).

        Raises:
            TimeoutError: If the timeout is exceeded before the job completes.
        """
        logger.info("Monitoring tuning job: %s (poll every %ds)", job_name, poll_interval)
        start_time = time.time()

        while True:
            job = self.get_status(job_name)
            elapsed = time.time() - start_time

            logger.info(
                "Job %s: state=%s (elapsed: %.0fs)",
                job_name,
                job.state,
                elapsed,
            )

            if job.state in _TERMINAL_STATES:
                if job.state == types.JobState.JOB_STATE_SUCCEEDED:
                    logger.info("Tuning job succeeded!")
                    if job.tuned_model:
                        logger.info(
                            "Tuned model endpoint: %s", job.tuned_model.endpoint
                        )
                elif job.state == types.JobState.JOB_STATE_FAILED:
                    logger.error("Tuning job failed. Error: %s", job.error)
                else:
                    logger.warning("Tuning job was cancelled.")
                return job

            if timeout is not None and elapsed >= timeout:
                raise TimeoutError(
                    f"Tuning job {job_name} did not complete within "
                    f"{timeout}s (current state: {job.state})"
                )

            time.sleep(poll_interval)

    def cancel(self, job_name: str) -> None:
        """Cancel a running tuning job.

        Args:
            job_name: Resource name of the tuning job to cancel.
        """
        logger.info("Cancelling tuning job: %s", job_name)
        # The SDK doesn't expose a direct cancel on Tunings in all versions;
        # use the operations API or the tunings API depending on availability.
        try:
            self._client.tunings.cancel(name=job_name)
            logger.info("Cancel request sent for: %s", job_name)
        except AttributeError:
            logger.warning(
                "Cancel not available in this SDK version. "
                "Use the Google Cloud Console to cancel the job."
            )
