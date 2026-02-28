"""Run configuration - paths, identifiers, and run settings."""

from dataclasses import dataclass, field

from hydra.conf import HydraConf
from hydra_zen import store
from omegaconf import OmegaConf

from mwl.training.trainer import WandBConfig
from run.hydra_zen import fbuilds

# Resolver to concatenate two lists in OmegaConf interpolations,
# e.g. "${merge:['__main__'],${run.verbose}}" -> ['__main__', 'hydra', ...].
OmegaConf.register_new_resolver("merge", lambda x, y: x + y, replace=True)

# -------- Hydra configuration --------

hydra = HydraConf()
hydra.run.dir = "${run.path}/hydra/runs/${run.timestamp}"
hydra.verbose = "${merge:['__main__'],${run.verbose}}"
hydra.job.name = "${run.identifier}"
store(hydra)

# -------- Run configuration --------


@dataclass
class RunConfig:
    """Run settings and paths."""

    identifier: str = "${cfg.model.identifier}"
    series: str = "default"
    timestamp: str = "${now:%Y-%m-%d_%H-%M-%S}"
    root_dir: str = "${oc.env:PROJECT_ROOT}"
    artifact_dir: str = "${run.root_dir}/artifacts"
    path: str = "${run.artifact_dir}/runs/${run.series}/${run.identifier}_${run.timestamp}"
    save_results: bool = True
    verbose: list = field(default_factory=lambda: ["hydra", "run", "mwl"])
    wandb: WandBConfig = field(default_factory=WandBConfig)


wandb_config = fbuilds(
    WandBConfig,
    dir="${run.artifact_dir}/wandb",
    run_name="${run.identifier}",
    hydra_convert="all",
)
run_config = fbuilds(RunConfig, wandb=wandb_config, hydra_convert="all")

store(run_config(), group="run", name="default")
store(run_config(series="openlegaldata"), group="run", name="openlegaldata")
