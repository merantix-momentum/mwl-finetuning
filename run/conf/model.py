"""Model configurations for the MWL demonstrator."""

from hydra_zen import store

from mwl.model.factory import load_tokenizer, ModelConfig
from run.hydra_zen import fbuilds

# Create fbuilds for ModelConfig (hydra_convert="all" needed for union types)
model_config = fbuilds(ModelConfig, hydra_convert="all")

# -------- Default (small model for testing) --------

qwen3_0_6b = model_config(
    identifier="qwen3_0_6b",
    model_name_or_path="Qwen/Qwen3-0.6B",
)
store(qwen3_0_6b, group="cfg/model", name="default")

# -------- Qwen 3 (not a base model) --------

qwen3_8b = model_config(
    identifier="qwen3_8b_base",
    model_name_or_path="Qwen/Qwen3-8B",
)
store(qwen3_8b, group="cfg/model", name="qwen3_8b")

# -------- LLaMA 3.1 (Base) --------

llama31_8b_base = model_config(
    identifier="llama31_8b_base",
    model_name_or_path="meta-llama/Llama-3.1-8B",
)
store(llama31_8b_base, group="cfg/model", name="llama31_8b_base")

# -------- LLaMA 3.1 (Instruct) --------

llama31_8b_instruct = model_config(
    identifier="llama31_8b_instruct",
    model_name_or_path="meta-llama/Llama-3.1-8B-Instruct",
)
store(llama31_8b_instruct, group="cfg/model", name="llama31_8b_instruct")

# -------- Tokenizer (shares model_name_or_path with model config) --------

store(
    fbuilds(
        load_tokenizer,
        model_name_or_path="${cfg.model.model_name_or_path}",
        use_chat_template="${cfg.model.use_chat_template}",
    ),
    group="cfg/tokenizer",
    name="default",
)
