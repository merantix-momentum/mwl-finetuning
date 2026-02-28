"""Build workflows - fine-tune or load models."""

import logging
import math
from typing import Any

from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizer

from mwl.data.base import DatasetGenerator
from mwl.eval.evaluator import ModelEvaluator
from mwl.model.factory import load_model, ModelConfig
from mwl.training.callbacks import MidTrainingEvalCallback
from mwl.training.trainer import run_training, TrainingConfig
from run.conf.run import RunConfig
from run.hydra_zen import register_workflow

logger = logging.getLogger(__name__)


@register_workflow("build")
def build_finetune(
    model: ModelConfig = "${cfg.model}",
    tokenizer: PreTrainedTokenizer = "${cfg.tokenizer}",
    data: DatasetGenerator = "${cfg.data}",
    training: TrainingConfig = "${cfg.training}",
    evaluator_midtrain: ModelEvaluator = "${cfg.evaluator_midtrain}",
    run: RunConfig = "${run}",
) -> tuple[PeftModel, dict[str, Any]]:
    """Fine-tune a model with LoRA and return model with training metrics.

    Parameters are resolved from the hydra-zen config store via interpolation.

    Args:
        model: Base model configuration (name, dtype, attention impl).
        tokenizer: Pre-loaded tokenizer (from config store).
        data: Dataset generator providing train/val splits (streaming).
        training: Training configuration (LoRA + hyperparameters).
        evaluator_midtrain: Evaluator for mid-training evaluation.
        run: Run configuration (output dirs, WandB settings).

    Returns:
        Tuple of the fine-tuned model and a dict with training metrics
        (including ``lora_path`` and ``status``).
    """
    logger.info("=" * 60)
    logger.info("Starting Build (Fine-tune) Workflow")
    logger.info("=" * 60)

    logger.info(f"Model: {model.model_name_or_path}")
    logger.info(f"LoRA r={training.lora_r}, alpha={training.lora_alpha}")
    logger.info(f"Training epochs: {training.num_epochs}")
    logger.info(f"Dataset: {data.dataset_id}")
    logger.info(f"WandB enabled: {run.wandb.enabled}")

    # Load datasets from generator (streaming)
    train_ds = data.train_dataset()
    val_ds = data.val_dataset()
    logger.info("Datasets loaded (streaming mode)")

    # Auto-compute training parameters from data config when not set
    data_config = getattr(data, "config", None)
    max_samples = getattr(data_config, "max_samples", None)
    train_ratio = getattr(data_config, "train_ratio", 1.0)

    if training.max_steps is None:
        assert max_samples is not None, (
            "max_steps is required for streaming datasets. Set it in the "
            "training config or ensure the data generator has "
            "config.max_samples."
        )
        n_train = int(max_samples * train_ratio)
        effective_batch = training.per_device_train_batch_size * training.gradient_accumulation_steps
        training.max_steps = math.ceil(n_train / effective_batch) * training.num_epochs
        logger.info(
            f"Auto-computed max_steps={training.max_steps} "
            f"({n_train} samples, batch {effective_batch}, "
            f"{training.num_epochs} epochs)"
        )

    if training.max_val_samples is None and max_samples is not None:
        training.max_val_samples = max_samples - int(max_samples * train_ratio)
        logger.info(f"Auto-computed max_val_samples={training.max_val_samples}")

    # Create eval callback if mid-training evaluator is configured
    eval_callback = None
    if evaluator_midtrain is not None:
        eval_callback = MidTrainingEvalCallback(evaluator=evaluator_midtrain)
        logger.info(f"Mid-training evaluation enabled " f"(every {training.eval_steps} steps)")

    # Load base model for training
    base_model = load_model(model)

    # Run training (applies LoRA internally)
    trained_model, result = run_training(
        model=base_model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=training,
        tokenizer=tokenizer,
        wandb_config=run.wandb,
        eval_callback=eval_callback,
    )

    logger.info("=" * 60)
    logger.info("Build (Fine-tune) Workflow Completed")
    logger.info("=" * 60)

    return trained_model, result


@register_workflow("build")
def build_load(
    model: ModelConfig = "${cfg.model}",
    lora_path: str | None = None,
) -> tuple[PreTrainedModel, dict[str, Any]]:
    """Load existing model (base or fine-tuned checkpoint).

    Args:
        model: Base model configuration
        lora_path: Optional path to LoRA weights to merge
    """
    logger.info("=" * 60)
    logger.info("Starting Build (Load) Workflow")
    logger.info("=" * 60)

    logger.info(f"Model: {model.model_name_or_path}")
    if lora_path:
        logger.info(f"LoRA weights: {lora_path}")
    else:
        logger.info("Loading base model (no LoRA)")

    loaded_model = load_model(model, lora_path)

    logger.info("=" * 60)
    logger.info("Build (Load) Workflow Completed")
    logger.info("=" * 60)

    return loaded_model, {
        "source": lora_path or model.model_name_or_path,
        "model_identifier": model.identifier,
    }
