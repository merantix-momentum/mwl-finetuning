"""Legal metadata extraction: evaluator, metrics, and result dataclass."""

import json
import logging
from dataclasses import dataclass
from typing import Any

import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer

from mwl.data.base import DatasetGenerator
from mwl.data.formatting import PromptFormatter
from mwl.data.openlegaldata import DUMMY_REFERENCE
from mwl.eval.evaluator import ModelEvaluator
from mwl.eval.utils import eval_mode
from mwl.utils import parse_json_output

logger = logging.getLogger(__name__)


@dataclass
class LegalMetadataResult:
    """Results from evaluating legal metadata extraction."""

    num_samples: int = 0
    num_parse_errors: int = 0

    # Single-label metrics (exact and soft accuracy)
    decision_type_accuracy: float = 0.0
    decision_type_soft_accuracy: float = 0.0
    jurisdiction_accuracy: float = 0.0
    jurisdiction_soft_accuracy: float = 0.0

    # Multi-label metrics (P/R/F1 and hallucination rate for references)
    law_references_precision: float = 0.0
    law_references_recall: float = 0.0
    law_references_f1: float = 0.0
    law_references_hallucination_rate: float = 0.0

    case_references_precision: float = 0.0
    case_references_recall: float = 0.0
    case_references_f1: float = 0.0
    case_references_hallucination_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "decision_type_accuracy": self.decision_type_accuracy,
            "decision_type_soft_accuracy": self.decision_type_soft_accuracy,
            "jurisdiction_accuracy": self.jurisdiction_accuracy,
            "jurisdiction_soft_accuracy": self.jurisdiction_soft_accuracy,
            "law_references_precision": self.law_references_precision,
            "law_references_recall": self.law_references_recall,
            "law_references_f1": self.law_references_f1,
            "law_references_hallucination_rate": self.law_references_hallucination_rate,
            "case_references_precision": self.case_references_precision,
            "case_references_recall": self.case_references_recall,
            "case_references_f1": self.case_references_f1,
            "case_references_hallucination_rate": self.case_references_hallucination_rate,
            "num_samples": self.num_samples,
            "num_parse_errors": self.num_parse_errors,
            "parse_error_rate": self.num_parse_errors / max(self.num_samples, 1),
        }

    def __str__(self) -> str:
        """Pretty print results."""
        lines = [
            "=" * 50,
            "Legal Metadata Extraction Evaluation Results",
            "=" * 50,
            f"Samples evaluated: {self.num_samples}",
            f"Parse errors: {self.num_parse_errors} "
            f"({100 * self.num_parse_errors / max(self.num_samples, 1):.1f}%)",
            "",
            "Single-Label Metrics:",
            f"  decision_type:  {100 * self.decision_type_accuracy:.1f}% exact"
            f"  /  {100 * self.decision_type_soft_accuracy:.1f}% soft",
            f"  jurisdiction:   {100 * self.jurisdiction_accuracy:.1f}% exact"
            f"  /  {100 * self.jurisdiction_soft_accuracy:.1f}% soft",
            "",
            "Multi-Label Metrics (law_references):",
            f"  Precision:         {100 * self.law_references_precision:.1f}%",
            f"  Recall:            {100 * self.law_references_recall:.1f}%",
            f"  F1:                {100 * self.law_references_f1:.1f}%",
            f"  Hallucination:     {100 * self.law_references_hallucination_rate:.1f}%",
            "",
            "Multi-Label Metrics (case_references):",
            f"  Precision:         {100 * self.case_references_precision:.1f}%",
            f"  Recall:            {100 * self.case_references_recall:.1f}%",
            f"  F1:                {100 * self.case_references_f1:.1f}%",
            f"  Hallucination:     {100 * self.case_references_hallucination_rate:.1f}%",
            "=" * 50,
        ]
        return "\n".join(lines)


def _normalize_refs(refs: list[str] | None, normalize: bool = True) -> list[str]:
    """Normalize a list of references, stripping dummy placeholders."""
    if not refs:
        return []

    if not normalize:
        return [str(r) for r in refs if r and str(r).strip() != DUMMY_REFERENCE]

    normalized = []
    for ref in refs:
        if not ref:
            continue
        ref_str = " ".join(str(ref).split())
        if ref_str == DUMMY_REFERENCE:
            continue
        ref_str = ref_str.replace("§§", "§").replace("  ", " ")
        normalized.append(ref_str.strip())

    return normalized


def _match_single(pred: str | None, gt: str | None) -> tuple[bool, bool]:
    """Match single-label values. Returns (exact_match, soft_match).

    Soft match: one value is a substring of the other (case-insensitive),
    e.g. "Beschluss" soft-matches "Nichtannahmebeschluss".
    """
    if pred is None and gt is None:
        return True, True
    if pred is None or gt is None:
        return False, False
    p, g = str(pred).lower().strip(), str(gt).lower().strip()
    exact = p == g
    soft = exact or p in g or g in p
    return exact, soft


def _compute_set_metrics(pred_set: set, gt_set: set) -> tuple[int, int, int]:
    """Compute TP, FP, FN for set comparison."""
    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    return tp, fp, fn


def compute_legal_metadata_metrics(
    predictions: list[str | dict],
    ground_truths: list[str | dict],
    normalize_references: bool = True,
) -> LegalMetadataResult:
    """
    Compute legal metadata extraction metrics from predictions and ground truths.

    Args:
        predictions: List of model outputs (JSON strings or dicts)
        ground_truths: List of ground truth labels (JSON strings or dicts)
        normalize_references: Whether to normalize reference strings

    Returns:
        LegalMetadataResult with computed metrics
    """
    assert len(predictions) == len(ground_truths)

    result = LegalMetadataResult(num_samples=len(predictions))

    # Accumulators
    dt_exact, dt_soft = 0, 0
    jur_exact, jur_soft = 0, 0
    law_ref_tp, law_ref_fp, law_ref_fn = 0, 0, 0
    case_ref_tp, case_ref_fp, case_ref_fn = 0, 0, 0

    for pred, gt in zip(predictions, ground_truths):
        pred_dict = parse_json_output(pred)
        gt_dict = parse_json_output(gt)

        if pred_dict is None:
            result.num_parse_errors += 1
            law_ref_fn += len(gt_dict.get("law_references", []) if gt_dict else [])
            case_ref_fn += len(gt_dict.get("case_references", []) if gt_dict else [])
            continue

        if gt_dict is None:
            logger.warning("Failed to parse ground truth, skipping sample")
            continue

        # Single-label accuracy (exact + soft)
        exact, soft = _match_single(pred_dict.get("decision_type"), gt_dict.get("decision_type"))
        dt_exact += exact
        dt_soft += soft

        exact, soft = _match_single(pred_dict.get("jurisdiction"), gt_dict.get("jurisdiction"))
        jur_exact += exact
        jur_soft += soft

        # Multi-label metrics
        pred_law = set(_normalize_refs(pred_dict.get("law_references", []), normalize_references))
        gt_law = set(_normalize_refs(gt_dict.get("law_references", []), normalize_references))
        tp, fp, fn = _compute_set_metrics(pred_law, gt_law)
        law_ref_tp += tp
        law_ref_fp += fp
        law_ref_fn += fn

        pred_case = set(_normalize_refs(pred_dict.get("case_references", []), normalize_references))
        gt_case = set(_normalize_refs(gt_dict.get("case_references", []), normalize_references))
        tp, fp, fn = _compute_set_metrics(pred_case, gt_case)
        case_ref_tp += tp
        case_ref_fp += fp
        case_ref_fn += fn

    # Compute final metrics
    valid_samples = result.num_samples - result.num_parse_errors
    if valid_samples > 0:
        result.decision_type_accuracy = dt_exact / valid_samples
        result.decision_type_soft_accuracy = dt_soft / valid_samples
        result.jurisdiction_accuracy = jur_exact / valid_samples
        result.jurisdiction_soft_accuracy = jur_soft / valid_samples

    # Law references P/R/F1 + hallucination rate
    if law_ref_tp + law_ref_fp > 0:
        result.law_references_precision = law_ref_tp / (law_ref_tp + law_ref_fp)
        result.law_references_hallucination_rate = law_ref_fp / (law_ref_tp + law_ref_fp)
    if law_ref_tp + law_ref_fn > 0:
        result.law_references_recall = law_ref_tp / (law_ref_tp + law_ref_fn)
    if result.law_references_precision + result.law_references_recall > 0:
        result.law_references_f1 = (
            2
            * result.law_references_precision
            * result.law_references_recall
            / (result.law_references_precision + result.law_references_recall)
        )

    # Case references P/R/F1 + hallucination rate
    if case_ref_tp + case_ref_fp > 0:
        result.case_references_precision = case_ref_tp / (case_ref_tp + case_ref_fp)
        result.case_references_hallucination_rate = case_ref_fp / (case_ref_tp + case_ref_fp)
    if case_ref_tp + case_ref_fn > 0:
        result.case_references_recall = case_ref_tp / (case_ref_tp + case_ref_fn)
    if result.case_references_precision + result.case_references_recall > 0:
        result.case_references_f1 = (
            2
            * result.case_references_precision
            * result.case_references_recall
            / (result.case_references_precision + result.case_references_recall)
        )

    return result


class LegalMetadataEvaluator(ModelEvaluator):
    """
    Evaluator for legal metadata extraction task.

    Generates predictions using model.generate() and computes:
    - Accuracy for decision_type and jurisdiction
    - Precision/Recall/F1/Hallucination Rate for law_references and case_references
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        dataset_generator: DatasetGenerator,
        max_samples: int = 100,
        max_new_tokens: int = 512,
        normalize_references: bool = True,
        max_prompt_length: int = 4096,
    ):
        self.tokenizer = tokenizer
        self.dataset_generator = dataset_generator
        self.max_samples = max_samples
        self.max_new_tokens = max_new_tokens
        self.normalize_references = normalize_references
        self.max_prompt_length = max_prompt_length
        self.formatter = PromptFormatter()

    def __call__(
        self,
        model: PreTrainedModel,
        prefix: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Evaluate model on legal metadata extraction task."""
        # Load validation data
        val_ds = self.dataset_generator.val_dataset()
        assert val_ds is not None, "No validation dataset available"

        examples = list(val_ds.take(self.max_samples))
        logger.info(f"Evaluating on {len(examples)} samples")

        with torch.no_grad(), eval_mode(model):  # no_grad + eval_mode for safety
            predictions = self._generate_predictions(model, examples)

        # Build ground truths using uncapped reference lists so that
        # predictions beyond the training cap are not penalized as
        # hallucinations.
        ground_truths = []
        for ex in examples:
            gt = parse_json_output(ex["labels"])
            if gt is not None:
                # Prefer uncapped reference fields produced by the data
                # pipeline; fall back to (capped) labels if unavailable.
                if ex.get("all_law_references"):
                    gt["law_references"] = json.loads(ex["all_law_references"])
                if ex.get("all_case_references"):
                    gt["case_references"] = json.loads(ex["all_case_references"])
            ground_truths.append(gt)

        # Compute metrics using standalone function
        result = compute_legal_metadata_metrics(predictions, ground_truths, self.normalize_references)
        logger.info("\n%s", result)

        # Format results with optional prefix
        return self._format_results(result, prefix)

    def _generate_predictions(
        self,
        model: PreTrainedModel,
        examples: list[dict[str, Any]],
    ) -> list[str]:
        """Generate predictions for all examples."""
        predictions = []
        device = next(model.parameters()).device

        for ex in tqdm(examples, desc="Generating predictions"):
            # Format prompt for inference
            prompt = self.formatter.format_for_inference(
                ex["input_text"],
                self.tokenizer,
                system_prompt=ex["system_prompt"],
            )

            # Tokenize (must match training max_seq_length to avoid
            # truncating the response-trigger at the end of the prompt)
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_prompt_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Generate (use_cache=True: PEFT disables KV cache for training)
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            # Decode (only new tokens)
            input_len = inputs["input_ids"].shape[1]
            generated = self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
            if len(predictions) < 5:
                logger.info("Sample %d prediction:\n%s", len(predictions), generated)
                logger.info(
                    "Sample %d ground truth:\n%s",
                    len(predictions),
                    ex["labels"],
                )
            predictions.append(generated)

        return predictions

    def _format_results(
        self,
        result: LegalMetadataResult,
        prefix: str | None,
    ) -> dict[str, Any]:
        """Format results dict with optional prefix."""
        metrics = result.to_dict()
        if prefix:
            return {f"{prefix}/{k}": v for k, v in metrics.items()}
        return metrics
