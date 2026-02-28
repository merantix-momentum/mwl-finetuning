# Legal Tech Demonstrator: German Court Decision Metadata Extraction

This document describes the Legal Tech demonstrator included in the MWL
fine-tuning library. The demonstrator fine-tunes an LLM to extract structured
metadata from German court decisions, serving as a concrete example of how to
use the framework for a domain-specific NLP task.

## Task Definition

**Input:** Raw text from a German court decision, constructed by concatenating
the sections *Tenor*, *Tatbestand*, and *Entscheidungsgründe*.

**Output:** A compact JSON object with four metadata fields:

```json
{
  "decision_type": "Urteil",
  "jurisdiction": "Zivilrecht",
  "law_references": ["§ 823 BGB", "§ 242 BGB"],
  "case_references": ["I ZR 124/06", "XII ZR 123/22", "N/A", "N/A", "N/A"]
}
```

| Field | Type | Description |
|---|---|---|
| `decision_type` | single-label | Type of decision (e.g., Urteil, Beschluss). Inferred from language patterns and content. |
| `jurisdiction` | single-label | Area of law (e.g., Zivilrecht, Strafrecht). Inferred from content and court metadata. |
| `law_references` | multi-label | Statutory citations (§ references) explicitly present in the text. Capped at a configurable maximum. |
| `case_references` | multi-label | Case file numbers (Aktenzeichen) explicitly present in the text. Padded to fixed length with `"N/A"` placeholders. |

Note that court name, date, and file number appear only in document headers,
not in the decision text body, and are therefore not part of the extraction
task.

## Dataset

The demonstrator uses the publicly available
[`harshildarji/openlegaldata`](https://huggingface.co/datasets/harshildarji/openlegaldata)
dataset on HuggingFace, containing 251,038 German court decisions with
associated metadata labels.

**Available dataset configurations** (see `run/conf/data.py`):

| Config name | Samples | Reference caps (law / case) |
|---|---|---|
| `openlegaldata` (default) | 5,500 | 5 / 5 |
| `openlegaldata_full` | full dataset (streaming) | None |

Both configs use a 90/10 train/val split (`train_ratio=0.9`).

### Reference Filtering

Ground-truth reference labels are **filtered to those actually present in the
(possibly truncated) input text**, sorted by order of first appearance, and
capped at a configurable maximum (`max_law_references`, `max_case_references`
in `OpenLegalDataConfig`). This serves three purposes:

1. **Eliminates impossible targets** — the model is only trained to predict
   references it can see in the input.
2. **Bounds output length** — prevents the model from generating unbounded
   lists that cause repetition loops.
3. **Deterministic ordering** — references are sorted by appearance, so the
   model learns to extract them in reading order.

Case references are additionally **padded to fixed length** with `"N/A"`
dummy placeholders (see `DUMMY_REFERENCE` in `mwl/data/openlegaldata.py`),
producing a constant-size output list that stabilizes training.

The system prompt is dynamically generated to inform the model of the reference
limit (e.g., *"Liste der ersten 5 zitierten Gesetzesstellen"*).

## Prompt Formatting

Two modes are supported, handled by `PromptFormatter` in
`mwl/data/formatting.py`:

- **Chat models** (tokenizer has `chat_template`): Uses
  `tokenizer.apply_chat_template()` with system/user/assistant messages.
- **Base models** (no `chat_template`): Alpaca-style template with
  `### Instruction:` / `### Input:` / `### Response:` markers.

The German-language system prompt (`build_system_prompt()` in
`mwl/data/openlegaldata.py`) instructs the model to extract the four metadata
fields, output compact JSON, and only cite references verbatim from the text.

## Loss Masking

Only response tokens contribute to the training loss. Prompt and response are
tokenized **separately** and concatenated — this avoids BPE boundary issues
that arise from joint tokenization. The response always ends with
`eos_token_id`; if truncation is needed, the *prompt* is truncated (never the
response). Padding is masked via `attention_mask` (not `pad_token_id`) to avoid
suppressing the EOS learning signal when `pad_token == eos_token`.

## Evaluation

The `LegalMetadataEvaluator` (see `mwl/eval/legal_metadata.py`) generates
predictions using greedy decoding (`do_sample=False`), parses the JSON output,
and compares against ground truth.

**Single-label fields** — exact and soft accuracy:

- `decision_type`: Accuracy, soft accuracy (substring match)
- `jurisdiction`: Accuracy, soft accuracy (substring match)

Soft accuracy means a prediction matches if one string is a substring of the
other (case-insensitive), e.g., *"Beschluss"* soft-matches
*"Nichtannahmebeschluss"*.

**Multi-label fields** — set-based precision, recall, F1, and hallucination
rate:

- `law_references`: Precision, Recall, F1, hallucination rate
- `case_references`: Precision, Recall, F1, hallucination rate

The hallucination rate measures how often the model generates references not
actually present in the input text.

**Parse error rate:** Fraction of outputs that could not be parsed as valid
JSON.

**Evaluation uses uncapped ground truth:** The evaluator filters references to
those present in the text but does *not* apply the training cap. Predictions
beyond the training cap are not penalized as hallucinations.

**Evaluator configurations** (see `run/conf/eval.py`):

| Config name | Group | Samples | Max new tokens |
|---|---|---|---|
| `openlegaldata` | `cfg/evaluator` | 150 | 1,024 |
| `openlegaldata` | `cfg/evaluator_midtrain` | 20 | 1,024 |
| `none` | both | — | — (dummy, skips evaluation) |

## Training Configurations

Two training presets are provided in `run/conf/training.py`:

| Config name | Key parameters |
|---|---|
| `default` | lr=1e-4, r=16, 7 LoRA modules, seq_len=2048 |
| `openlegaldata` | lr=2e-5, batch size 1, seq_len=4096, eval every 250 steps, best-model tracking on `law_references_precision` |

See `TrainingConfig` in `mwl/training/trainer.py` for all available parameters.

## Evaluation Baselines

The framework supports the following evaluation modes to demonstrate the benefit of
fine-tuning:

1. **Zero-shot** — the base model prompted to extract metadata without any
   task-specific training.
2. **LoRA fine-tuned** — the base model after domain-specific fine-tuning.

## Example Usage

Fine-tune and evaluate on the legal metadata extraction task:

```bash
uv run python -m run.workflows.exec workflow=default \
    run=openlegaldata \
    cfg=openlegaldata
```

Override individual config groups as needed:

```bash
uv run python -m run.workflows.exec workflow=default \
    run=openlegaldata \
    cfg=openlegaldata \
    cfg/model=llama31_8b_base
```

Evaluate a zero-shot baseline (no fine-tuning):

```bash
uv run python -m run.workflows.exec workflow=eval_only \
    run=openlegaldata \
    cfg=openlegaldata
```

Launch the interactive Gradio demo:

```bash
uv run python -m scripts.gradio_demo \
    --model Qwen/Qwen3-8B \
    --lora-path artifacts/runs/.../lora_weights
```
