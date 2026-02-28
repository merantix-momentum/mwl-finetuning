"""Training configurations (including LoRA) for the MWL demonstrator."""

from hydra_zen import store

from mwl.training.trainer import TrainingConfig
from run.hydra_zen import fbuilds

training_config = fbuilds(
    TrainingConfig,
    output_dir="${run.path}",
    run_name="${run.identifier}",
    hydra_convert="all",
)

# -------- Default training config --------

store(training_config(), group="cfg/training", name="default")

# -------- OpenLegalData training config --------

store(
    training_config(
        per_device_train_batch_size=1,
        learning_rate=2e-5,
        eval_steps=250,
        max_seq_length=4096,
        metric_for_best_model="law_references_precision",
        max_val_samples=100,
    ),
    group="cfg/training",
    name="openlegaldata",
)
