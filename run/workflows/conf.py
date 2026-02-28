"""Workflow composition configuration."""

import importlib
import logging

from hydra_zen import make_config, store

logger = logging.getLogger(__name__)

# Import config modules to trigger store registrations
for module in ["data", "eval", "model", "run", "training"]:
    importlib.import_module(f"run.conf.{module}")

# Import workflow modules to trigger store registrations
for module in ["build", "evaluate"]:
    importlib.import_module(f"run.workflows.{module}")

# -------- Combined workflow presets --------

# Default workflow: finetune + evaluate
store(
    make_config(
        hydra_defaults=[
            {"build": "build_finetune"},
            {"evaluate": "evaluate_model"},
            "_self_",
        ],
    ),
    group="workflow",
    name="default",
)

# Eval-only workflow: load + evaluate
store(
    make_config(
        hydra_defaults=[
            {"build": "build_load"},
            {"evaluate": "evaluate_model"},
            "_self_",
        ],
    ),
    group="workflow",
    name="eval_only",
)


# -------- Main config with defaults --------

store(
    make_config(
        hydra_defaults=[
            {"model": "default"},
            {"tokenizer": "default"},
            {"data": "default"},
            {"training": "default"},
            {"evaluator": "none"},
            {"evaluator_midtrain": "none"},
            "_self_",
        ],
        hydra_convert="all",
    ),
    group="cfg",
    name="default",
)

store(
    make_config(
        hydra_defaults=[
            {"model": "qwen3_8b"},
            {"tokenizer": "default"},
            {"data": "openlegaldata"},
            {"training": "openlegaldata"},
            {"evaluator": "openlegaldata"},
            {"evaluator_midtrain": "openlegaldata"},
            "_self_",
        ],
        hydra_convert="all",
    ),
    group="cfg",
    name="openlegaldata",
)
