"""Evaluation configuration for model evaluation."""

from hydra_zen import store

from mwl.eval.evaluator import ModelEvaluator
from mwl.eval.legal_metadata import LegalMetadataEvaluator
from run.hydra_zen import fbuilds

# -------- Final evaluator configurations --------

store(
    fbuilds(
        LegalMetadataEvaluator,
        tokenizer="${cfg.tokenizer}",
        dataset_generator="${cfg.data}",
        max_samples=150,
        max_new_tokens=1024,
        normalize_references=True,
        max_prompt_length="${cfg.training.max_seq_length}",
    ),
    group="cfg/evaluator",
    name="openlegaldata",
)

store(fbuilds(ModelEvaluator), group="cfg/evaluator", name="none")

# -------- Mid-training evaluator configurations --------

store(
    fbuilds(
        LegalMetadataEvaluator,
        tokenizer="${cfg.tokenizer}",
        dataset_generator="${cfg.data}",
        max_samples=20,
        max_new_tokens=1024,
        normalize_references=True,
        max_prompt_length="${cfg.training.max_seq_length}",
    ),
    group="cfg/evaluator_midtrain",
    name="openlegaldata",
)

store(fbuilds(ModelEvaluator), group="cfg/evaluator_midtrain", name="none")
