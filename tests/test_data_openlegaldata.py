"""Tests for the OpenLegalData dataset generator and data pipeline."""

import json

import pytest

from mwl.data.openlegaldata import filter_references

EXPECTED_LABEL_KEYS = {
    "decision_type",
    "jurisdiction",
    "law_references",
    "case_references",
}


class TestFilterReferences:
    """Tests for reference filtering and sorting."""

    def test_basic_filtering(self):
        text = "Der Anspruch folgt aus § 823 BGB und § 242 BGB."
        refs = ["§ 823 BGB", "§ 242 BGB", "§ 999 BGB"]
        assert filter_references(refs, text) == ["§ 823 BGB", "§ 242 BGB"]

    def test_sorted_by_appearance(self):
        text = "Gemäß § 242 BGB hat der Kläger nach § 823 BGB Anspruch."
        refs = ["§ 823 BGB", "§ 242 BGB"]
        # § 242 appears first in the text
        assert filter_references(refs, text) == ["§ 242 BGB", "§ 823 BGB"]

    def test_max_refs_cap(self):
        text = "§ 1 BGB, § 2 BGB, § 3 BGB, § 4 BGB, § 5 BGB"
        refs = ["§ 1 BGB", "§ 2 BGB", "§ 3 BGB", "§ 4 BGB", "§ 5 BGB"]
        result = filter_references(refs, text, max_refs=3)
        assert result == ["§ 1 BGB", "§ 2 BGB", "§ 3 BGB"]

    def test_max_refs_none_no_limit(self):
        text = "§ 1 BGB, § 2 BGB, § 3 BGB"
        refs = ["§ 1 BGB", "§ 2 BGB", "§ 3 BGB"]
        assert filter_references(refs, text, max_refs=None) == refs

    def test_fuzzy_whitespace(self):
        text = "nach §  823  BGB hat der Kläger"
        refs = ["§ 823 BGB"]
        assert filter_references(refs, text) == ["§ 823 BGB"]

    def test_deduplication(self):
        text = "Gemäß § 823 BGB und erneut § 823 BGB."
        refs = ["§ 823 BGB", "§ 823 BGB"]
        assert filter_references(refs, text) == ["§ 823 BGB"]

    def test_empty_refs(self):
        assert filter_references([], "some text") == []

    def test_none_found(self):
        text = "Ein Text ohne jegliche Referenzen."
        refs = ["§ 823 BGB", "I ZR 124/06"]
        assert filter_references(refs, text) == []

    def test_case_references(self):
        text = "BGH I ZR 124/06 und XII ZR 123/22 sowie III ZR 1/20"
        refs = ["XII ZR 123/22", "I ZR 124/06", "III ZR 1/20"]
        # Sorted by appearance: I ZR, XII ZR, III ZR
        assert filter_references(refs, text) == [
            "I ZR 124/06",
            "XII ZR 123/22",
            "III ZR 1/20",
        ]


class TestOpenLegalDataGenerator:
    """Test suite for OpenLegalDataGenerator."""

    def test_dataset_id(self, legal_generator):
        assert legal_generator.dataset_id == "openlegaldata"

    def test_train_dataset_loads(self, legal_generator):
        train_ds = legal_generator.train_dataset()
        assert train_ds is not None
        samples = list(train_ds.take(3))
        assert len(samples) > 0

    def test_val_dataset_loads(self, legal_generator):
        val_ds = legal_generator.val_dataset()
        assert val_ds is not None
        samples = list(val_ds.take(3))
        assert len(samples) > 0

    def test_sample_structure(self, legal_generator):
        train_ds = legal_generator.train_dataset()
        sample = list(train_ds.take(1))[0]

        assert "input_text" in sample
        assert "labels" in sample
        assert isinstance(sample["input_text"], str)
        assert len(sample["input_text"]) > 0

        labels = json.loads(sample["labels"])
        assert isinstance(labels, dict)

    def test_labels_structure(self, legal_generator):
        train_ds = legal_generator.train_dataset()
        sample = list(train_ds.take(1))[0]
        labels = json.loads(sample["labels"])

        assert "decision_type" in labels
        assert "jurisdiction" in labels
        assert "law_references" in labels
        assert "case_references" in labels

        assert labels["law_references"] is None or isinstance(labels["law_references"], list)
        assert labels["case_references"] is None or isinstance(labels["case_references"], list)

    def test_system_prompt(self, legal_generator):
        prompt = legal_generator.get_system_prompt()
        assert isinstance(prompt, str)
        assert len(prompt) > 100, "System prompt should be substantial"
        assert "JSON" in prompt, "System prompt should mention JSON format"


class TestDataPipeline:
    """End-to-end verification of the streaming data pipeline."""

    @pytest.fixture
    def generator(self):
        from mwl.data.openlegaldata import OpenLegalDataConfig, OpenLegalDataGenerator

        config = OpenLegalDataConfig(max_samples=10, train_ratio=0.8)
        return OpenLegalDataGenerator(config=config)

    @pytest.fixture
    def sample(self, generator):
        """A single training sample."""
        return list(generator.train_dataset().take(1))[0]

    def _encode(self, sample, tokenizer, max_length=1024, max_input=200):
        from mwl.data.formatting import PromptConfig, PromptFormatter

        formatter = PromptFormatter(PromptConfig(max_input_length=max_input))
        return formatter.format_for_tokenizer(
            sample["input_text"],
            sample["labels"],
            tokenizer,
            max_length=max_length,
            system_prompt=sample["system_prompt"],
        )

    def test_format_example_produces_valid_output(self, generator):
        """Verify that format_example yields non-empty text and valid JSON."""
        train_ds = generator.train_dataset()
        samples = list(train_ds.take(5))
        assert len(samples) > 0

        for s in samples:
            assert s["input_text"], "input_text must be non-empty"
            labels = json.loads(s["labels"])
            assert isinstance(labels, dict)
            assert EXPECTED_LABEL_KEYS <= labels.keys()

    def test_labels_contain_expected_types(self, generator):
        """Verify label value types across multiple samples."""
        train_ds = generator.train_dataset()
        for s in train_ds.take(5):
            labels = json.loads(s["labels"])
            assert isinstance(labels["law_references"], list)
            assert isinstance(labels["case_references"], list)
            if labels["decision_type"] is not None:
                assert isinstance(labels["decision_type"], str)
            if labels["jurisdiction"] is not None:
                assert isinstance(labels["jurisdiction"], str)

    def test_references_present_in_text(self, generator):
        """Verify that all label references actually appear in the input."""
        from mwl.data.openlegaldata import _normalize_ws

        train_ds = generator.train_dataset()
        for s in train_ds.take(5):
            labels = json.loads(s["labels"])
            text_norm = _normalize_ws(s["input_text"])
            for ref in labels.get("law_references", []):
                assert _normalize_ws(ref) in text_norm, f"law ref '{ref}' not in input text"
            for ref in labels.get("case_references", []):
                assert _normalize_ws(ref) in text_norm, f"case ref '{ref}' not in input text"

    def test_chat_template_tokenization(self, sample, tokenizer_chat):
        """Verify chat-template formatting produces valid tokenized output."""
        encoded = self._encode(sample, tokenizer_chat)

        assert "input_ids" in encoded
        assert "attention_mask" in encoded
        assert "labels" in encoded
        assert len(encoded["input_ids"]) > 0
        assert len(encoded["input_ids"]) <= 1024

        labels = encoded["labels"]
        assert len(labels) == len(encoded["input_ids"])
        assert any(lab == -100 for lab in labels)
        assert any(lab != -100 for lab in labels)
        for mask, lab in zip(encoded["attention_mask"], labels):
            if mask == 0:
                assert lab == -100

    def test_base_model_tokenization(self, sample, tokenizer_base):
        """Verify Alpaca-style formatting and label masking for base models."""
        encoded = self._encode(sample, tokenizer_base)

        full_text = tokenizer_base.decode(encoded["input_ids"], skip_special_tokens=True)
        assert "### Instruction:" in full_text
        assert "### Input:" in full_text
        assert "### Response:" in full_text

        labels = encoded["labels"]
        assert any(lab == -100 for lab in labels), "Prompt must be masked"
        assert any(lab != -100 for lab in labels), "Response must be unmasked"

        response_ids = [t for t, lab in zip(encoded["input_ids"], labels) if lab != -100]
        assert response_ids[-1] == tokenizer_base.eos_token_id

    def test_eos_always_present_chat(self, sample, tokenizer_chat):
        """EOS is the last content token with chat template."""
        encoded = self._encode(sample, tokenizer_chat)
        response_ids = [t for t, lab in zip(encoded["input_ids"], encoded["labels"]) if lab != -100]
        assert response_ids, "Response must not be empty"
        assert response_ids[-1] == tokenizer_chat.eos_token_id

    def test_eos_always_present_base(self, sample, tokenizer_base):
        """EOS is the last content token with Alpaca template."""
        encoded = self._encode(sample, tokenizer_base)
        response_ids = [t for t, lab in zip(encoded["input_ids"], encoded["labels"]) if lab != -100]
        assert response_ids, "Response must not be empty"
        assert response_ids[-1] == tokenizer_base.eos_token_id

    def test_eos_survives_truncation(self, sample, tokenizer_chat):
        """EOS is preserved even when truncation is forced."""
        encoded = self._encode(sample, tokenizer_chat, max_length=256, max_input=200)
        response_ids = [t for t, lab in zip(encoded["input_ids"], encoded["labels"]) if lab != -100]
        assert response_ids, "Response must not be empty after truncation"
        assert response_ids[-1] == tokenizer_chat.eos_token_id

    def test_exact_mask_boundary(self, sample, tokenizer_chat):
        """Labels transition from -100 to real IDs exactly once."""
        encoded = self._encode(sample, tokenizer_chat)
        labels = encoded["labels"]
        input_ids = encoded["input_ids"]
        mask = encoded["attention_mask"]

        transitions = 0
        for i in range(1, len(labels)):
            if mask[i] == 0:
                continue
            if labels[i - 1] == -100 and labels[i] != -100:
                transitions += 1

        assert transitions == 1, f"Expected exactly 1 prompt->response boundary, " f"got {transitions}"

        # Response labels must match response input_ids
        for tok, lab in zip(input_ids, labels):
            if lab != -100:
                assert lab == tok
