"""Evaluation utilities."""

from contextlib import contextmanager

from torch import nn


@contextmanager
def eval_mode(model: nn.Module):
    """Temporarily switch a model to eval mode, restoring original state on exit.

    Useful when evaluating during training to ensure dropout/batchnorm
    behave correctly without permanently altering the model's training flag.
    """
    was_training = model.training
    if was_training:
        model.eval()
    try:
        yield model
    finally:
        if was_training:
            model.train()
