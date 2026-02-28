"""Dataset configurations."""

from hydra_zen import store

from mwl.data.openlegaldata import OpenLegalDataConfig, OpenLegalDataGenerator
from run.hydra_zen import fbuilds

# -------- OpenLegalData configs --------

openlegaldata_config = fbuilds(OpenLegalDataConfig, hydra_convert="all")
openlegaldata_generator = fbuilds(OpenLegalDataGenerator, hydra_convert="all")

openlegaldata_default = openlegaldata_generator(
    config=openlegaldata_config(
        max_samples=5500,
        max_law_references=5,
        max_case_references=5,
    )
)
openlegaldata_full = openlegaldata_generator(config=openlegaldata_config())

store(openlegaldata_default, group="cfg/data", name="default")
store(openlegaldata_default, group="cfg/data", name="openlegaldata")
store(openlegaldata_full, group="cfg/data", name="openlegaldata_full")
