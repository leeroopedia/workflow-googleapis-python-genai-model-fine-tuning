"""Client factory for creating Google GenAI clients.

Handles initialization for both Vertex AI and Gemini Developer API backends.
Tuning workflows require Vertex AI (vertexai=True).
"""

import logging
import os
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


def create_client(
    *,
    vertexai: Optional[bool] = None,
    api_key: Optional[str] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
) -> genai.Client:
    """Create and return a configured GenAI client.

    For fine-tuning workflows, Vertex AI mode is required. The client can be
    configured via explicit arguments or environment variables:
        - GOOGLE_API_KEY: API key for Gemini Developer API
        - GOOGLE_GENAI_USE_VERTEXAI: Set to "true" for Vertex AI
        - GOOGLE_CLOUD_PROJECT: GCP project ID
        - GOOGLE_CLOUD_LOCATION: GCP location (e.g., "us-central1")

    Args:
        vertexai: Whether to use Vertex AI endpoints. Required for tuning.
        api_key: API key for Gemini Developer API (non-tuning use only).
        project: GCP project ID (Vertex AI only).
        location: GCP location (Vertex AI only).

    Returns:
        Configured genai.Client instance.

    Raises:
        ValueError: If vertexai=True but project or location is missing
            and not set via environment variables.
    """
    # Resolve from environment if not provided
    if vertexai is None:
        vertexai = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"

    if api_key is None:
        api_key = os.environ.get("GOOGLE_API_KEY")

    if project is None:
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")

    if location is None:
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

    if vertexai:
        if not project:
            raise ValueError(
                "GCP project is required for Vertex AI. "
                "Set the 'project' parameter or GOOGLE_CLOUD_PROJECT env var."
            )
        logger.info(
            "Initializing Vertex AI client (project=%s, location=%s)",
            project,
            location,
        )
        client = genai.Client(vertexai=True, project=project, location=location)
    else:
        if not api_key:
            raise ValueError(
                "API key is required for Gemini Developer API. "
                "Set the 'api_key' parameter or GOOGLE_API_KEY env var."
            )
        logger.info("Initializing Gemini Developer API client")
        client = genai.Client(api_key=api_key)

    logger.info("Client initialized successfully")
    return client
