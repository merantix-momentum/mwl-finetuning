"""Generic prompt formatting utilities for training and inference."""

import json
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PromptConfig:
    """Configuration for prompt formatting."""

    # Coarse character-level pre-filter for the input text.
    # Real truncation happens at the token level in format_for_tokenizer.
    max_input_length: int = 4096


class PromptFormatter:
    """Task-agnostic formatter for training and inference prompts.

    Supports two formatting paths:
    - **Chat models** (tokenizer has ``chat_template``): uses
      ``apply_chat_template`` with system/user/assistant messages.
    - **Base models** (no chat template): Alpaca-style
      Instruction/Input/Response format.

    The formatter is intentionally generic — all task-specific content
    (system prompts, user message templates) is provided by the caller.
    """

    def __init__(self, config: PromptConfig | None = None):
        self.config = config or PromptConfig()

    def format_chat_messages(
        self,
        system_prompt: str,
        user_message: str,
        assistant_response: str | None = None,
    ) -> list[dict[str, str]]:
        """
        Format as chat messages for use with
        tokenizer.apply_chat_template().

        Args:
            system_prompt: System instructions
            user_message: User input
            assistant_response: Optional assistant response for training

        Returns:
            List of message dicts with 'role' and 'content' keys
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        if assistant_response is not None:
            messages.append({"role": "assistant", "content": assistant_response})

        return messages

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_texts(
        self,
        user_message: str,
        assistant_response: str,
        system_prompt: str,
        tokenizer,
    ) -> tuple[str, str]:
        """Build prompt and response text strings.

        Returns:
            (prompt_text, response_text) — the response text does NOT
            include a leading space; the split is exact.
        """
        if getattr(tokenizer, "chat_template", None) is not None:
            # --- Chat model path ---
            full_messages = self.format_chat_messages(system_prompt, user_message, assistant_response)
            full_text = tokenizer.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_messages = self.format_chat_messages(system_prompt, user_message)
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            response_text = full_text[len(prompt_text) :]
        else:
            # --- Alpaca-style base model path ---
            prompt_text = f"### Instruction:\n{system_prompt}\n\n" f"### Input:\n{user_message}\n\n" f"### Response:\n"
            response_text = assistant_response + tokenizer.eos_token

        return prompt_text, response_text

    # ------------------------------------------------------------------
    # Public API — training
    # ------------------------------------------------------------------

    def format_for_tokenizer(
        self,
        input_text: str,
        labels: str | dict,
        tokenizer,
        max_length: int = 2048,
        *,
        system_prompt: str,
    ) -> dict[str, list[int]]:
        """
        Format and tokenize a training example.

        Prompt and response are tokenized *separately* so that the label
        mask boundary is exact (no BPE boundary issues).  The response
        always ends with ``eos_token_id``; if truncation is needed the
        *prompt* is truncated (never the response).
        """
        user_message = input_text[: self.config.max_input_length]

        if isinstance(labels, dict):
            assistant_response = json.dumps(labels, ensure_ascii=False, indent=2)
        else:
            assistant_response = labels

        prompt_text, response_text = self._build_texts(user_message, assistant_response, system_prompt, tokenizer)

        # --- Tokenize separately ---
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        response_ids = tokenizer.encode(response_text, add_special_tokens=False)

        # Guarantee that response ends with eos_token_id
        if not response_ids or response_ids[-1] != tokenizer.eos_token_id:
            response_ids.append(tokenizer.eos_token_id)

        # --- Truncate prompt if total exceeds max_length ---
        total = len(prompt_ids) + len(response_ids)
        if total > max_length:
            allowed_prompt = max_length - len(response_ids)
            assert allowed_prompt > 0, (
                f"Response alone ({len(response_ids)} tokens) exceeds "
                f"max_length ({max_length}). Increase max_length or "
                f"shorten the response."
            )
            logger.warning(
                "Prompt truncated: %d -> %d tokens " "(response=%d, max_length=%d, lost=%d prompt tokens)",
                len(prompt_ids),
                allowed_prompt,
                len(response_ids),
                max_length,
                len(prompt_ids) - allowed_prompt,
            )
            prompt_ids = prompt_ids[:allowed_prompt]

        # --- Assemble ---
        input_ids = prompt_ids + response_ids
        label_ids = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        # --- Right-pad to max_length ---
        pad_len = max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [tokenizer.pad_token_id] * pad_len
            label_ids += [-100] * pad_len
            attention_mask += [0] * pad_len

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_ids,
        }

    # ------------------------------------------------------------------
    # Public API — inference
    # ------------------------------------------------------------------

    def format_for_inference(
        self,
        input_text: str,
        tokenizer,
        *,
        system_prompt: str,
    ) -> str:
        """
        Format text for inference (no labels).

        Returns the formatted prompt string ready for generation.
        """
        user_message = input_text[: self.config.max_input_length]

        messages = self.format_chat_messages(system_prompt, user_message)

        if getattr(tokenizer, "chat_template", None) is not None:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        else:
            return f"### Instruction:\n{system_prompt}\n\n" f"### Input:\n{user_message}\n\n" f"### Response:\n"
