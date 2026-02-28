"""Shared fixtures for the MWL test suite."""

import pytest


@pytest.fixture(scope="module")
def tokenizer_chat():
    """Qwen3 tokenizer with chat template."""
    from mwl.model.factory import load_tokenizer

    return load_tokenizer("Qwen/Qwen3-0.6B")


@pytest.fixture(scope="module")
def tokenizer_base():
    """Qwen3 tokenizer without chat template (simulating base model)."""
    from mwl.model.factory import load_tokenizer

    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    tok.chat_template = None
    return tok


@pytest.fixture(scope="module")
def legal_generator():
    """OpenLegalData generator with a small subset for testing."""
    from mwl.data.openlegaldata import OpenLegalDataConfig, OpenLegalDataGenerator

    config = OpenLegalDataConfig(max_samples=20, train_ratio=0.8)
    return OpenLegalDataGenerator(config=config)


@pytest.fixture
def legal_sample(legal_generator):
    """A single training sample from the legal dataset."""
    return list(legal_generator.train_dataset().take(1))[0]
