"""Training callbacks for mid-training evaluation."""

import logging
import os
from typing import Any, TYPE_CHECKING

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from mwl.eval.utils import eval_mode

if TYPE_CHECKING:
    from mwl.eval.evaluator import ModelEvaluator

logger = logging.getLogger(__name__)


class MidTrainingEvalCallback(TrainerCallback):
    """Runs a ModelEvaluator during Trainer's eval steps.

    Hooks into ``on_evaluate`` to inject custom (generate-based) metrics
    into the Trainer's metrics dict.  This enables best-model checkpoint
    tracking via ``metric_for_best_model`` in ``TrainingArguments``.

    Also patches ``state.best_model_checkpoint`` in ``on_save`` to work
    around a Trainer bug with ``SaveStrategy.BEST``
    (https://github.com/huggingface/transformers/issues/35609).
    """

    def __init__(self, evaluator: "ModelEvaluator", eval_at_start: bool = True):
        self.evaluator = evaluator
        self.eval_at_start = eval_at_start

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Run a baseline evaluation before training starts."""
        if not self.eval_at_start:
            return control
        model = kwargs.get("model")
        if model is None:
            return control

        logger.info("Running baseline evaluation at step 0")
        with torch.no_grad(), eval_mode(model):
            results = self.evaluator(model, prefix="eval")

        try:
            import wandb

            if wandb.run is not None:
                wandb.log(
                    {f"mid_train/{k}": v for k, v in results.items()},
                    step=0,
                )
        except ImportError:
            pass

        key_metrics = {
            k: v for k, v in results.items() if any(m in k for m in ["accuracy", "f1", "parse_error", "hallucination"])
        }
        logger.info(f"Baseline eval (step 0): {key_metrics}")
        return control

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Run generate-based evaluation and inject metrics."""
        model = kwargs.get("model")
        if model is None:
            logger.warning("Model not provided to callback, skipping evaluation")
            return control

        step = state.global_step
        logger.info(f"Running mid-training evaluation at step {step}")

        with torch.no_grad(), eval_mode(model):
            results = self.evaluator(model, prefix="eval")

        # Log to wandb under a separate prefix so these don't collide
        # with the Trainer's own eval/* metrics.
        try:
            import wandb

            if wandb.run is not None:
                wandb.log(
                    {f"mid_train/{k}": v for k, v in results.items()},
                    step=step,
                )
        except ImportError:
            pass

        # Inject into Trainer's metrics dict for best-model tracking.
        # Trainer expects the eval_ prefix (underscore), whereas the
        # evaluator uses eval/ (slash).
        metrics = kwargs.get("metrics")
        if metrics is not None:
            for k, v in results.items():
                trainer_key = k.replace("/", "_") if "/" in k else f"eval_{k}"
                metrics[trainer_key] = v

        # Log summary to console
        key_metrics = {
            k: v for k, v in results.items() if any(m in k for m in ["accuracy", "f1", "parse_error", "hallucination"])
        }
        logger.info(f"Mid-training eval at step {step}: {key_metrics}")
        return control

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Patch best_model_checkpoint for SaveStrategy.BEST.

        With save_strategy="best", Trainer saves a checkpoint when a new
        best metric is found, but never sets ``state.best_model_checkpoint``
        (needed by ``load_best_model_at_end``).  We fix that here.
        """
        if args.save_strategy == "best":
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            state.best_model_checkpoint = checkpoint_dir
        return control
