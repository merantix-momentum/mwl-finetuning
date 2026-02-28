"""Custom hydra-zen utilities for MWL workflows.

Key exports:

- ``pbuilds``: Partial builds — creates a config that produces a
  ``functools.partial`` at instantiation time.  Use for objects that
  need additional arguments at call-time (e.g. workflow functions).
- ``fbuilds``: Full builds — creates a config that fully instantiates
  the target.  Use for self-contained objects (configs, evaluators).
- ``register_workflow``: Decorator to register a function as a
  hydra-zen workflow under ``workflow/{subgroup}``.
"""

from functools import wraps
from typing import Any, Callable, TypeVar

import torch
from hydra_zen import BuildsFn, make_custom_builds_fn, store
from hydra_zen.typing import CustomConfigType, HydraSupportedType

from mwl.utils import str_to_dtype

SupportedCustomTypes = torch.dtype


class CustomBuilds(BuildsFn[CustomConfigType[SupportedCustomTypes]]):
    """Custom BuildsFn that handles torch.dtype instances."""

    @classmethod
    def _make_hydra_compatible(cls, value: Any, **kwargs) -> HydraSupportedType:
        if isinstance(value, torch.dtype):
            dtype_name = str(value).replace("torch.", "")
            return cls.builds(str_to_dtype, dtype_str=dtype_name)
        else:
            return super()._make_hydra_compatible(value, **kwargs)


builds = CustomBuilds.builds
just = CustomBuilds.just
kwargs_of = CustomBuilds.kwargs_of
make_config = CustomBuilds.make_config

# pbuilds: partial builds with full signature population
pbuilds = make_custom_builds_fn(zen_partial=True, populate_full_signature=True, builds_fn=CustomBuilds)

# fbuilds: full builds with full signature population
fbuilds = make_custom_builds_fn(zen_partial=False, populate_full_signature=True, builds_fn=CustomBuilds)


F = TypeVar("F", bound=Callable)


def register_workflow(subgroup: str, **store_kwargs) -> Callable[[F], F]:
    """
    Decorator to register a workflow function with hydra-zen store.

    Usage:
        @register_workflow("train")
        def train_workflow(cfg: TrainConfig) -> None:
            ...

    This registers the workflow under "workflow/{subgroup}" in the hydra store.
    """

    def decorator(fn: F) -> F:
        store(pbuilds(fn), group=f"workflow/{subgroup}", name=fn.__name__, **store_kwargs)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    return decorator
