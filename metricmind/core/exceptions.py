

class MetricMindError(Exception):
    pass


class ConfigurationError(MetricMindError):
    pass


class LLMConnectionError(MetricMindError):
    pass


class LLMResponseError(MetricMindError):
    pass


class ValidationError(MetricMindError):
    pass


class MetricCalculationError(MetricMindError):
    pass


class UnsupportedTaskError(MetricMindError):
    pass
