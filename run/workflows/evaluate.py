"""Evaluation workflow for model evaluation."""

import logging
from typing import Any

from transformers import PreTrainedModel

from mwl.eval.evaluator import ModelEvaluator
from run.hydra_zen import register_workflow

logger = logging.getLogger(__name__)


@register_workflow("evaluate")
def evaluate_model(
    model: PreTrainedModel,
    evaluator: ModelEvaluator = "${cfg.evaluator}",
) -> dict[str, Any]:
    """Evaluate model using configured evaluator.

    Args:
        model: The model to evaluate (from build workflow).
        evaluator: Fully instantiated ModelEvaluator.

    Returns:
        Dictionary of evaluation metrics.
    """
    logger.info("=" * 60)
    logger.info("Starting Evaluation Workflow")
    logger.info("=" * 60)

    # Run evaluation
    results = evaluator(model)

    # Log results
    logger.info("Evaluation Results:")
    for key, value in results.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")

    logger.info("=" * 60)
    logger.info("Evaluation Workflow Completed")
    logger.info("=" * 60)

    return results
