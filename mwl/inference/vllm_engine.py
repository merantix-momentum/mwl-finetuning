"""Inference engines for text generation with vLLM and HuggingFace."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mwl.data.formatting import PromptFormatter
from mwl.utils import parse_json_output, str_to_dtype

logger = logging.getLogger(__name__)


def _parse_generation(text: str) -> dict[str, Any]:
    """Parse generated text and annotate with raw output and success flag."""
    parsed = parse_json_output(text)
    if parsed is not None:
        parsed["raw_output"] = text
        parsed["parse_success"] = True
        return parsed
    return {"raw_output": text, "parse_success": False}


@dataclass
class InferenceConfig:
    """Shared configuration for inference engines.

    Controls model loading (identity, dtype, LoRA) and generation
    parameters (temperature, top-p/k, max tokens).
    """

    model_name_or_path: str = "Qwen/Qwen3-8B"
    lora_weights_path: str | None = None
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    dtype: str = "bfloat16"
    trust_remote_code: bool = True

    # Generation settings
    max_new_tokens: int = 512
    temperature: float = 0.0  # 0.0 = greedy decoding
    top_p: float = 1.0
    top_k: int = -1  # -1 = disabled


class VLLMInferenceEngine:
    """vLLM-based inference engine with batched generation.

    Formats prompts via ``PromptFormatter``, runs vLLM generation, and
    parses JSON from the generated text.  Supports optional LoRA weights.
    """

    def __init__(self, config: InferenceConfig | None = None, system_prompt: str = ""):
        self.config = config or InferenceConfig()
        self.system_prompt = system_prompt
        self.formatter = PromptFormatter()
        self._llm = None
        self._tokenizer = None

    def load(self) -> None:
        """Load the model and tokenizer."""
        try:
            from vllm import LLM
        except ImportError as e:
            raise ImportError("vLLM is required for inference. " "Install with: pip install vllm") from e

        logger.info(f"Loading model: {self.config.model_name_or_path}")

        engine_args = {
            "model": self.config.model_name_or_path,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "max_model_len": self.config.max_model_len,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "dtype": self.config.dtype,
            "trust_remote_code": self.config.trust_remote_code,
        }

        if self.config.lora_weights_path:
            engine_args["enable_lora"] = True
            logger.info(f"LoRA weights will be loaded from: {self.config.lora_weights_path}")

        self._llm = LLM(**engine_args)
        self._tokenizer = self._llm.get_tokenizer()

        logger.info("Model loaded successfully")

    def generate(self, text: str) -> dict[str, Any]:
        """Generate structured output from a single input text."""
        results = self.generate_batch([text])
        return results[0]

    def generate_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Generate structured output from multiple input texts."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        if self._llm is None:
            self.load()

        # Format prompts using the formatter
        prompts = []
        for text in texts:
            prompt = self.formatter.format_for_inference(text, self._tokenizer, system_prompt=self.system_prompt)
            prompts.append(prompt)

        sampling_params = SamplingParams(
            max_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k if self.config.top_k > 0 else -1,
        )

        if self.config.lora_weights_path:
            adapter_name = Path(self.config.lora_weights_path).stem
            lora_request = LoRARequest(adapter_name, 1, self.config.lora_weights_path)
            outputs = self._llm.generate(prompts, sampling_params, lora_request=lora_request)
        else:
            outputs = self._llm.generate(prompts, sampling_params)

        results = []
        for output in outputs:
            generated_text = output.outputs[0].text
            results.append(_parse_generation(generated_text))

        return results


class HFInferenceEngine:
    """
    Fallback inference engine using HuggingFace transformers.

    Use this when vLLM is not available.
    """

    def __init__(self, config: InferenceConfig | None = None, system_prompt: str = ""):
        self.config = config or InferenceConfig()
        self.system_prompt = system_prompt
        self.formatter = PromptFormatter()
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        """Load model and tokenizer."""
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading model: {self.config.model_name_or_path}")

        dtype = str_to_dtype(self.config.dtype)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name_or_path, trust_remote_code=self.config.trust_remote_code
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name_or_path,
            dtype=dtype,
            device_map="auto",
            trust_remote_code=self.config.trust_remote_code,
        )

        if self.config.lora_weights_path:
            logger.info(f"Loading LoRA weights from: {self.config.lora_weights_path}")
            self._model = PeftModel.from_pretrained(self._model, self.config.lora_weights_path)

        self._model.eval()
        logger.info("Model loaded successfully")

    def generate(self, text: str) -> dict[str, Any]:
        """Generate structured output from a single input text."""
        import torch

        if self._model is None:
            self.load()

        prompt = self.formatter.format_for_inference(text, self._tokenizer, system_prompt=self.system_prompt)

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_model_len,
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=max(self.config.temperature, 0.01),
                top_p=self.config.top_p,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated = self._tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

        return _parse_generation(generated)
