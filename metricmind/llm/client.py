import json
import time
import urllib.error
import urllib.request

from metricmind.core.config import settings
from metricmind.core.exceptions import (
    LLMConnectionError,
    LLMResponseError,
)
from metricmind.core.logging import get_logger
from metricmind.core.schemas import LLMResponse


logger = get_logger("metricmind.llm")


class OllamaClient:
    def __init__(self):

        self.host = settings.OLLAMA_HOST.rstrip("/")
        self.model = settings.MODEL_NAME
        self.timeout = settings.REQUEST_TIMEOUT

    def health_check(self) -> dict:

        url = f"{self.host}/api/version"

        try:
            request = urllib.request.Request(url)

            with urllib.request.urlopen(
                request,
                timeout=10
            ) as response:

                return json.loads(
                    response.read().decode("utf-8")
                )

        except Exception as exc:

            raise LLMConnectionError(
                f"Ollama health check failed: {exc}"
            ) from exc

    def generate(
        self,
        messages: list[dict],
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": settings.TEMPERATURE,
                "top_p": settings.TOP_P,
                "seed": settings.SEED,
                "num_ctx": settings.CONTEXT_LENGTH,
                "num_predict": (
                    max_tokens
                    if max_tokens is not None
                    else settings.MAX_OUTPUT_TOKENS
                ),
            },
        }

        if json_mode:
            payload["format"] = "json"

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()

        try:

            with urllib.request.urlopen(
                request,
                timeout=self.timeout
            ) as response:

                raw = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.URLError as exc:

            raise LLMConnectionError(
                f"Unable to reach Ollama: {exc}"
            ) from exc

        except Exception as exc:

            raise LLMResponseError(
                f"Ollama request failed: {exc}"
            ) from exc

        elapsed = time.perf_counter() - start

        message = raw.get("message", {})

        content = message.get("content", "")

        if not isinstance(content, str) or not content.strip():

            raise LLMResponseError(
                "Model returned empty response content."
            )

        if not raw.get("done", False):

            raise LLMResponseError(
                "Model response was not completed."
            )

        result = LLMResponse(
            content=content,
            model=raw.get("model", self.model),
            done=raw.get("done", False),
            done_reason=raw.get("done_reason"),
            prompt_tokens=raw.get("prompt_eval_count"),
            generated_tokens=raw.get("eval_count"),
            total_duration_ns=raw.get("total_duration"),
            generation_duration_ns=raw.get("eval_duration"),
        )

        logger.info(
            "Inference completed | model=%s | "
            "tokens=%s | latency=%.3fs",
            self.model,
            result.generated_tokens,
            elapsed,
        )

        return result
