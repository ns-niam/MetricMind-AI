
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = "MetricMind AI"
    VERSION: str = "2.0.0"
    ENVIRONMENT: str = "development"

    OLLAMA_HOST: str = "http://127.0.0.1:11434"
    MODEL_NAME: str = "qwen3.5:9b-q4_K_M"

    CONTEXT_LENGTH: int = 4096
    TEMPERATURE: float = 0.0
    TOP_P: float = 0.9
    SEED: int = 42
    MAX_OUTPUT_TOKENS: int = 1024
    REQUEST_TIMEOUT: int = 300

    LOG_LEVEL: str = "INFO"

    @classmethod
    def from_environment(cls):
        return cls(
            OLLAMA_HOST=os.getenv(
                "METRICMIND_OLLAMA_HOST",
                "http://127.0.0.1:11434"
            ),
            MODEL_NAME=os.getenv(
                "METRICMIND_MODEL",
                "qwen3.5:9b-q4_K_M"
            ),
            CONTEXT_LENGTH=int(
                os.getenv("METRICMIND_CONTEXT_LENGTH", "4096")
            ),
            TEMPERATURE=float(
                os.getenv("METRICMIND_TEMPERATURE", "0.0")
            ),
            REQUEST_TIMEOUT=int(
                os.getenv("METRICMIND_TIMEOUT", "300")
            ),
            LOG_LEVEL=os.getenv("METRICMIND_LOG_LEVEL", "INFO"),
        )


settings = Settings.from_environment()
