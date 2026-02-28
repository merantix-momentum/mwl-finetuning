"""Training pipeline with HuggingFace Trainer + LoRA."""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from datasets import Dataset, IterableDataset
from peft import get_peft_model, LoraConfig, PeftModel, TaskType
from transformers import default_data_collator, PreTrainedModel, PreTrainedTokenizer, Trainer, TrainingArguments

from mwl.data.formatting import PromptFormatter

logger = logging.getLogger(__name__)


@dataclass
class WandBConfig:
    """Weights & Biases logging configuration."""

    enabled: bool = True
    project: str | None = None  # Falls back to WANDB_PROJECT env
    entity: str | None = None  # Falls back to WANDB_ENTITY env
    run_name: str | None = None  # Falls back to run.identifier
    tags: list[str] = field(default_factory=list)
    log_model: bool = False
    dir: str | None = None  # Local wandb log directory


@dataclass
class TrainingConfig:
    """Configuration for the training pipeline."""

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"
    lora_modules_to_save: list[str] | None = None

    # Training
    num_epochs: int = 1
    max_steps: int | None = None
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_seq_length: int = 2048
    gradient_checkpointing: bool = False
    bf16: bool = True
    fp16: bool = False

    # Paths
    output_dir: str = "artifacts/runs"
    run_name: str = "default"

    # Logging & Saving
    logging_steps: int = 10
    eval_steps: int | None = 100
    save_strategy: str = "no"
    save_steps: int = 500
    save_total_limit: int = 2

    # Validation
    max_val_samples: int | None = None

    # Best-model checkpoint tracking (requires eval dataset + callback)
    metric_for_best_model: str | None = None
    greater_is_better: bool = True


def _tokenize_streaming(
    iterable_ds: IterableDataset,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
) -> IterableDataset:
    """Apply tokenization lazily to a streaming dataset via ``.map()``.

    Returns an IterableDataset whose elements contain ``input_ids``,
    ``attention_mask``, and ``labels`` (all lists of ints).
    """
    formatter = PromptFormatter()

    def tokenize_fn(example: dict) -> dict:
        return formatter.format_for_tokenizer(
            example["input_text"],
            example["labels"],
            tokenizer,
            max_length=max_seq_length,
            system_prompt=example["system_prompt"],
        )

    # Drop all source columns so only tokenizer outputs remain.
    return iterable_ds.map(tokenize_fn, remove_columns=iterable_ds.column_names)


def _materialize_dataset(
    iterable_ds: IterableDataset,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
    max_samples: int | None = None,
) -> Dataset:
    """Materialize an IterableDataset to a regular Dataset with tokenization.

    Used for the (small) eval split where HF Trainer needs a sized dataset.
    """
    formatter = PromptFormatter()

    all_input_ids = []
    all_attention_mask = []
    all_labels = []

    count = 0
    for example in iterable_ds:
        encoded = formatter.format_for_tokenizer(
            example["input_text"],
            example["labels"],
            tokenizer,
            max_length=max_seq_length,
            system_prompt=example["system_prompt"],
        )
        all_input_ids.append(encoded["input_ids"])
        all_attention_mask.append(encoded["attention_mask"])
        all_labels.append(encoded["labels"])

        count += 1
        if max_samples and count >= max_samples:
            break

        if count % 1000 == 0:
            logger.info(f"Processed {count} examples...")

    logger.info(f"Materialized {count} examples")
    return Dataset.from_dict(
        {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        }
    )


def _log_tokenization_sanity_check(
    dataset: IterableDataset,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
    n_detail: int = 3,
    n_scan: int = 500,
) -> None:
    """Log token counts and check for truncation issues.

    Prints per-example details for the first *n_detail* examples and
    scans up to *n_scan* examples to report aggregate statistics on
    prompt truncation and missing EOS tokens.
    """
    formatter = PromptFormatter()
    ds = dataset

    n_truncated = 0
    n_missing_eos = 0
    n_total_scanned = 0

    for i, example in enumerate(ds):
        if i >= n_scan:
            break
        n_total_scanned += 1

        enc = formatter.format_for_tokenizer(
            example["input_text"],
            example["labels"],
            tokenizer,
            max_length=max_seq_length,
            system_prompt=example["system_prompt"],
        )
        ids = enc["input_ids"]
        labs = enc["labels"]
        mask = enc["attention_mask"]

        n_pad = sum(1 for m in mask if m == 0)
        n_response = sum(1 for lab in labs if lab != -100)
        n_tok = len(ids)
        n_prompt = n_tok - n_response - n_pad

        response_ids = [t for t, lab in zip(ids, labs) if lab != -100]
        has_eos = bool(response_ids) and response_ids[-1] == tokenizer.eos_token_id

        is_truncated = n_pad == 0  # no padding = sequence fills max_length

        if i < n_detail:
            logger.info(
                "Sanity [%d]: total=%d  prompt=%d  response=%d  pad=%d  " "eos=%s  truncated=%s",
                i,
                n_tok,
                n_prompt,
                n_response,
                n_pad,
                has_eos,
                is_truncated,
            )

        if not has_eos:
            n_missing_eos += 1
            if i < n_detail:
                logger.warning("Sanity [%d]: EOS token NOT found!", i)

        if is_truncated:
            n_truncated += 1

    logger.info(
        "Sanity check (%d samples): %d truncated (%.1f%%), " "%d missing EOS (%.1f%%)",
        n_total_scanned,
        n_truncated,
        100 * n_truncated / max(n_total_scanned, 1),
        n_missing_eos,
        100 * n_missing_eos / max(n_total_scanned, 1),
    )
    if n_missing_eos > 0:
        logger.warning(
            "%d/%d samples have no EOS token — the model cannot learn " "to stop generating for these examples!",
            n_missing_eos,
            n_total_scanned,
        )
    if n_truncated > 0:
        logger.warning(
            "%d/%d samples are truncated (prompt was shortened to fit "
            "max_seq_length=%d). Input text is partially lost.",
            n_truncated,
            n_total_scanned,
            max_seq_length,
        )


def run_training(
    model: PreTrainedModel,
    train_dataset: IterableDataset,
    val_dataset: IterableDataset | None,
    config: TrainingConfig,
    tokenizer: PreTrainedTokenizer,
    wandb_config: WandBConfig | None = None,
    eval_callback: Callable | None = None,
) -> tuple[PeftModel, dict[str, Any]]:
    """Run training with HuggingFace Trainer.

    Training data is consumed as a streaming ``IterableDataset`` (tokenized
    lazily via ``.map()``).  The optional validation split is materialized
    into a regular ``Dataset`` because HF Trainer requires a sized dataset
    for eval-loss computation.

    When ``config.max_steps`` is set it takes precedence over
    ``config.num_epochs``.

    Args:
        model: Pre-loaded base model (LoRA will be applied here).
        train_dataset: Training IterableDataset (raw, pre-tokenization).
        val_dataset: Optional validation IterableDataset.
        config: Training configuration.
        tokenizer: Tokenizer (already loaded).
        wandb_config: Optional WandB configuration.
        eval_callback: Optional callback for mid-training evaluation.

    Returns:
        Tuple of the trained model (with LoRA applied) and a results dict.
    """
    logger.info("Starting training...")

    # Initialize WandB if configured (rank 0 only in distributed mode)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    report_to = []
    if wandb_config and wandb_config.enabled:
        if local_rank == 0:
            import wandb

            wandb.init(
                project=wandb_config.project or os.environ.get("WANDB_PROJECT"),
                entity=wandb_config.entity or os.environ.get("WANDB_ENTITY"),
                name=wandb_config.run_name or config.run_name,
                tags=wandb_config.tags,
                dir=wandb_config.dir,
            )
            logger.info("WandB logging enabled")
        report_to = ["wandb"]
    elif os.environ.get("WANDB_API_KEY"):
        report_to = ["wandb"]

    # Tokenization sanity check (runs before training consumes the iterator)
    _log_tokenization_sanity_check(train_dataset, tokenizer, config.max_seq_length)

    # Streaming training dataset (lazy tokenization)
    logger.info("Preparing streaming training dataset...")
    train_hf_dataset = _tokenize_streaming(train_dataset, tokenizer, config.max_seq_length)

    # Materialize eval split (small, Trainer needs sized dataset)
    eval_hf_dataset = None
    if val_dataset is not None:
        logger.info("Materializing validation dataset...")
        eval_hf_dataset = _materialize_dataset(val_dataset, tokenizer, config.max_seq_length, config.max_val_samples)
        logger.info(f"Validation dataset: {len(eval_hf_dataset)} samples")

    # Enable gradient checkpointing before LoRA
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Apply LoRA
    lora_config = LoraConfig(
        task_type=TaskType[config.lora_task_type],
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias=config.lora_bias,
        modules_to_save=config.lora_modules_to_save,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Use default collator to preserve pre-computed label masks
    data_collator = default_data_collator

    # Training arguments
    output_dir = Path(config.output_dir)

    # Best-model tracking: when a metric is specified and an eval split
    # exists, automatically use save_strategy="best" so that only
    # improving checkpoints are kept on disk.
    has_eval = eval_hf_dataset is not None
    use_best_model = config.metric_for_best_model is not None and has_eval
    if config.metric_for_best_model and not has_eval:
        logger.warning(
            "metric_for_best_model is set but no validation dataset " "provided — best-model tracking disabled."
        )

    # Determine epoch vs. step-based training
    use_max_steps = config.max_steps is not None
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=config.max_steps if use_max_steps else -1,
        num_train_epochs=(config.num_epochs if not use_max_steps else 1),
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        fp16=config.fp16,
        logging_steps=config.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=config.eval_steps if has_eval else None,
        save_strategy="best" if use_best_model else config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=use_best_model,
        metric_for_best_model=(config.metric_for_best_model if use_best_model else None),
        greater_is_better=(config.greater_is_better if use_best_model else None),
        report_to=report_to,
        run_name=config.run_name,
        ddp_find_unused_parameters=False,
    )

    # Create HF Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_hf_dataset,
        eval_dataset=eval_hf_dataset,
        data_collator=data_collator,
    )

    # Add evaluation callback if provided
    if eval_callback is not None:
        trainer.add_callback(eval_callback)
        logger.info("Mid-training evaluation callback added")

    # Train
    logger.info("Starting training loop...")
    trainer.train()
    logger.info("Training completed!")

    # With load_best_model_at_end, Trainer reloads the best checkpoint
    # weights in-place (via model.load_adapter), so `model` already
    # holds the best weights at this point.
    best_metric = trainer.state.best_metric
    best_ckpt = trainer.state.best_model_checkpoint
    if use_best_model and best_ckpt:
        logger.info(f"Best model loaded from {best_ckpt} " f"({config.metric_for_best_model}={best_metric:.4f})")

    # Save LoRA weights
    lora_output_dir = output_dir / "lora_weights"
    model.save_pretrained(str(lora_output_dir))
    tokenizer.save_pretrained(str(lora_output_dir))
    logger.info(f"LoRA weights saved to {lora_output_dir}")

    # Finalize WandB run (must match the init guard above)
    if "wandb" in report_to and local_rank == 0:
        import wandb

        wandb.finish()
        logger.info("WandB run finished")

    result = {
        "status": "completed",
        "lora_path": str(lora_output_dir),
    }
    if best_metric is not None:
        result["best_metric"] = best_metric
        result["best_checkpoint"] = best_ckpt
    return model, result
