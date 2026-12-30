
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ConfigDict


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    MULTILABEL = "multilabel"
    CLUSTERING = "clustering"
    RANKING = "ranking"
    NLP = "nlp"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    CALCULATE = "calculate"
    COMPARE = "compare"
    EXPLAIN = "explain"
    DIAGNOSE = "diagnose"
    CLARIFY = "clarify"


class MetricRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    intent: IntentType

    metrics: list[str] = Field(default_factory=list)

    dataset_reference: str | None = None

    averaging: str | None = None

    requires_ground_truth: bool = True

    additional_parameters: dict[str, Any] = Field(
        default_factory=dict
    )


class MetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_name: str
    value: float | None

    status: str = "success"

    explanation: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    content: str

    model: str

    done: bool

    done_reason: str | None = None

    prompt_tokens: int | None = None

    generated_tokens: int | None = None

    total_duration_ns: int | None = None

    generation_duration_ns: int | None = None
