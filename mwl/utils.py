"""Shared utilities for the MWL package."""

import json
import logging
import re
from typing import Any

import torch

logger = logging.getLogger(__name__)


def str_to_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string to a torch.dtype.

    Raises ``ValueError`` for unknown dtype strings.
    """
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float64": torch.float64,
        "int32": torch.int32,
        "int64": torch.int64,
        "int16": torch.int16,
        "int8": torch.int8,
        "uint8": torch.uint8,
        "bool": torch.bool,
        "auto": "auto",
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unknown dtype: {dtype_str}. " f"Available: {list(dtype_map.keys())}")
    return dtype_map[dtype_str]


def parse_json_output(output: str | dict | None) -> dict[str, Any] | None:
    """Extract a JSON object from model output text.

    Tries three strategies in order:
    1. Direct ``json.loads`` on the full string.
    2. Regex for a flat ``{...}`` block (no nested braces).
    3. Outermost brace pair (first ``{`` to last ``}``).

    Returns ``None`` when all strategies fail.
    """
    if output is None:
        return None
    if isinstance(output, dict):
        return output

    # Strategy 1: direct parse
    try:
        return json.loads(output)
    except (json.JSONDecodeError, TypeError):
        pass

    # Strategy 2: flat JSON block
    json_match = re.search(r"\{[^{}]*\}", output, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    # Strategy 3: outermost brace pair
    start = output.find("{")
    end = output.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(output[start : end + 1])
        except json.JSONDecodeError:
            pass

    logger.debug("Failed to parse JSON from output: %.200s...", output)
    return None
