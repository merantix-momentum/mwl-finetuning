"""Base classes for dataset generators."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from datasets import IterableDataset

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Base configuration for datasets."""

    max_text_length: int = 8192
    min_text_length: int = 100


class DatasetGenerator(ABC):
    """
    Abstract base class for generating HuggingFace streaming datasets.

    Subclasses must implement:
    - dataset_id: Unique identifier for the dataset
    - train_dataset(): Returns training data as IterableDataset
    - val_dataset(): Returns validation data as IterableDataset (or None)
    - format_example(): Formats a single example for training

    The returned datasets should have at minimum:
    - 'input_text': The input text for the model
    - 'labels': The expected output (as JSON string or dict)
    """

    dataset_id: str = "base"

    @abstractmethod
    def train_dataset(self) -> IterableDataset:
        """Generate training dataset as HuggingFace IterableDataset."""
        pass

    @abstractmethod
    def val_dataset(self) -> IterableDataset | None:
        """Generate validation dataset as IterableDataset. May return None."""
        pass

    @abstractmethod
    def format_example(self, example: dict[str, Any]) -> dict[str, str]:
        """
        Format a single example for training.

        Args:
            example: Raw example from the dataset

        Returns:
            Dict with 'input_text' and 'labels' keys
        """
        pass

    def get_system_prompt(self) -> str:
        """Return the system prompt for this task. Override in subclasses."""
        return "You are a helpful assistant."
