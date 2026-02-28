"""Model and tokenizer loading utilities."""

from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from mwl.utils import str_to_dtype


@dataclass
class ModelConfig:
    """Configuration for a base model."""

    identifier: str
    model_name_or_path: str
    dtype: torch.dtype | str = "bfloat16"
    attn_implementation: str | None = None
    trust_remote_code: bool = True
    ctx_length: int = 4096
    device_map: str | None = "auto"
    # When False, the tokenizer's chat_template is cleared so that
    # the Alpaca-style prompt format is used instead. Useful for
    # base models that ship with a chat_template they weren't
    # trained on (e.g. Qwen2.5-7B).
    use_chat_template: bool = True

    def __post_init__(self):
        """Convert string dtype to torch.dtype."""
        if isinstance(self.dtype, str):
            self.dtype = str_to_dtype(self.dtype)


def load_tokenizer(
    model_name_or_path: str,
    use_chat_template: bool = True,
    tokenizer_kwargs: dict[str, Any] | None = None,
) -> PreTrainedTokenizer:
    """Load and configure tokenizer for a given model.

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        use_chat_template: If False, clear the tokenizer's chat_template
            to force the Alpaca-style prompt format.
        tokenizer_kwargs: Additional kwargs passed to
            ``AutoTokenizer.from_pretrained``.

    Returns:
        Configured tokenizer with pad_token set.
    """
    if tokenizer_kwargs is None:
        tokenizer_kwargs = {}
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        **tokenizer_kwargs,
    )
    if not use_chat_template:
        tokenizer.chat_template = None
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    config: ModelConfig,
    lora_path: str | None = None,
) -> PreTrainedModel:
    """Load base model and optionally apply LoRA weights.

    The caller is responsible for setting the execution mode (eval/train)
    via context managers such as ``mwl.eval.utils.eval_mode``.

    Device placement is controlled by ``config.device_map``. Set to
    ``None`` when the HF Trainer handles device placement (training).

    Args:
        config: Model configuration.
        lora_path: Optional path to LoRA weights to merge.

    Returns:
        Loaded model.
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        dtype=config.dtype,
        attn_implementation=config.attn_implementation,
        trust_remote_code=config.trust_remote_code,
        **({"device_map": config.device_map} if config.device_map else {}),
    )

    if lora_path:
        model = PeftModel.from_pretrained(base_model, lora_path)
    else:
        model = base_model

    return model
