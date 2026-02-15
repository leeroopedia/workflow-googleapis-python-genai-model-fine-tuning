"""Inference with tuned Gemini models.

Provides a simple interface for generating content using fine-tuned model
endpoints.
"""

import logging
from typing import Iterator, Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class TunedModelPredictor:
    """Generates content using a fine-tuned Gemini model.

    Example:
        >>> predictor = TunedModelPredictor(client, model_endpoint)
        >>> response = predictor.predict("Translate to French: Good morning")
        >>> print(response)
    """

    def __init__(
        self,
        client: genai.Client,
        model_endpoint: str,
    ) -> None:
        """Initialize with a client and tuned model endpoint.

        Args:
            client: An authenticated genai.Client instance.
            model_endpoint: The tuned model endpoint string, typically from
                tuning_job.tuned_model.endpoint.
        """
        self._client = client
        self._model_endpoint = model_endpoint
        logger.info("Predictor initialized for model: %s", model_endpoint)

    @property
    def model_endpoint(self) -> str:
        """The tuned model endpoint being used for inference."""
        return self._model_endpoint

    def predict(
        self,
        content: str,
        *,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[float] = None,
    ) -> str:
        """Generate content using the tuned model.

        Args:
            content: Input text to send to the model.
            temperature: Sampling temperature (0.0 to 2.0).
            max_output_tokens: Maximum number of tokens to generate.
            top_p: Nucleus sampling parameter.
            top_k: Top-k sampling parameter.

        Returns:
            Generated text from the tuned model.
        """
        config = self._build_config(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
        )

        logger.info("Generating content with tuned model")
        response = self._client.models.generate_content(
            model=self._model_endpoint,
            contents=content,
            config=config,
        )

        result = response.text or ""
        logger.debug("Generated %d characters", len(result))
        return result

    def predict_stream(
        self,
        content: str,
        *,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[float] = None,
    ) -> Iterator[str]:
        """Generate content using the tuned model with streaming.

        Args:
            content: Input text to send to the model.
            temperature: Sampling temperature (0.0 to 2.0).
            max_output_tokens: Maximum number of tokens to generate.
            top_p: Nucleus sampling parameter.
            top_k: Top-k sampling parameter.

        Yields:
            Text chunks as they are generated.
        """
        config = self._build_config(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
        )

        logger.info("Streaming content from tuned model")
        for chunk in self._client.models.generate_content_stream(
            model=self._model_endpoint,
            contents=content,
            config=config,
        ):
            if chunk.text:
                yield chunk.text

    def _build_config(
        self,
        *,
        temperature: Optional[float],
        max_output_tokens: Optional[int],
        top_p: Optional[float],
        top_k: Optional[float],
    ) -> Optional[types.GenerateContentConfig]:
        """Build a GenerateContentConfig if any parameters are set."""
        kwargs: dict = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        if top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k

        if kwargs:
            return types.GenerateContentConfig(**kwargs)
        return None
