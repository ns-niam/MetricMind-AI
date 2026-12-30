
import json

from pydantic import ValidationError as PydanticValidationError

from metricmind.core.schemas import MetricRequest
from metricmind.core.exceptions import (
    LLMResponseError,
    ValidationError,
)
from metricmind.core.logging import get_logger

from metricmind.llm.client import OllamaClient
from metricmind.llm.prompts import (
    INTENT_EXTRACTION_SYSTEM_PROMPT,
    build_intent_prompt,
)


logger = get_logger("metricmind.parser")


class IntentParser:

    def __init__(self, client=None):
        self.client = client or OllamaClient()

    def parse(self, user_message: str) -> MetricRequest:

        if not isinstance(user_message, str):
            raise ValidationError(
                "User message must be a string."
            )

        user_message = user_message.strip()

        if not user_message:
            raise ValidationError(
                "User message cannot be empty."
            )

        messages = [
            {
                "role": "system",
                "content": INTENT_EXTRACTION_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": build_intent_prompt(user_message),
            },
        ]

        response = self.client.generate(
            messages=messages,
            json_mode=True,
            max_tokens=512,
        )

        try:
            raw_data = json.loads(response.content)

        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                "LLM returned invalid JSON."
            ) from exc

        if not isinstance(raw_data, dict):
            raise LLMResponseError(
                "LLM response must be a JSON object."
            )

        if raw_data.get("metrics") is None:
            raw_data["metrics"] = []

        try:
            request = MetricRequest.model_validate(raw_data)

        except PydanticValidationError as exc:
            raise LLMResponseError(
                f"LLM response schema validation failed: {exc}"
            ) from exc

        logger.info(
            "Intent extracted | task=%s | intent=%s | metrics=%s",
            request.task_type.value,
            request.intent.value,
            request.metrics,
        )

        return request
