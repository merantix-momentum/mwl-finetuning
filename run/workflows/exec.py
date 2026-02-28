"""Main execution dispatcher for build → evaluate workflows."""

from run import setup_env

setup_env()

import importlib
import logging
import os
from typing import Any

from hydra_zen import store, to_yaml, zen
from transformers import PreTrainedModel

# Import conf to trigger store registrations
importlib.import_module("run.workflows.conf")

logger = logging.getLogger(__name__)


@store(
    name=lambda fn: fn.__name__,
    hydra_defaults=[
        {"workflow": "default"},
        {"cfg": "default"},
        {"run": "default"},
        "_self_",
    ],
    zen_dataclass={"kw_only": True},
)
def exec_workflow(
    zen_cfg: Any,
    workflow: Any,
    run: Any,
    cfg: Any,
) -> tuple[PreTrainedModel, dict[str, Any]]:
    """
    Main dispatcher: build model, then evaluate.

    This is the standard two-step execution pattern:
    1. Build: Fine-tune or load a model
    2. Evaluate: Run evaluation with configured evaluator
    """
    logger.info("=" * 60)
    logger.info("Starting Execution Workflow")
    logger.info("=" * 60)

    # Step 1: Build model
    logger.info("Step 1: Building model...")
    model, results_build = workflow.build()

    # Step 2: Evaluate model
    logger.info("Step 2: Evaluating model...")
    results_eval = workflow.evaluate(model)

    # Combine results
    results = {
        "zen_cfg": zen_cfg,
        "results_build": results_build,
        "results_eval": results_eval,
    }

    # Save results
    if run.save_results:
        os.makedirs(run.path, exist_ok=True)
        results_path = os.path.join(run.path, "results.yaml")
        with open(results_path, "w") as f:
            f.write(to_yaml(results))
        logger.info(f"Results saved to {run.path}")

    logger.info("=" * 60)
    logger.info("Execution Workflow Completed")
    logger.info("=" * 60)

    return model, results


if __name__ == "__main__":
    store.add_to_hydra_store()
    zen(exec_workflow).hydra_main(
        config_name=exec_workflow.__name__,
        config_path=".",
        version_base="1.3",
    )
