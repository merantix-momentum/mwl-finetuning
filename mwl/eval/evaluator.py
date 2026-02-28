"""Base evaluator interface for model evaluation."""

from typing import Any

from transformers import PreTrainedModel


class ModelEvaluator:
    """Base evaluator that takes a model and returns metrics dict.

    Also serves as a dummy evaluator that returns an empty results dict.
    """

    def __call__(
        self,
        model: PreTrainedModel,
        prefix: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Evaluate model and return metrics.

        Args:
            model: The model to evaluate
            prefix: Optional prefix for metric keys
            **kwargs: Additional arguments

        Returns:
            Dictionary of metric name -> value
        """
        return {}
