"""Tests for the PromptFormatter and related formatting utilities."""

import pytest


class TestPromptFormatter:
    """Test suite for PromptFormatter."""

    @pytest.fixture
    def formatter(self):
        from mwl.data.formatting import PromptFormatter

        return PromptFormatter()

    def test_format_chat_messages(self, formatter):
        """Test chat message formatting."""
        messages = formatter.format_chat_messages(
            system_prompt="You are helpful.",
            user_message="Hello!",
            assistant_response="Hi there!",
        )

        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

    def test_format_chat_messages_no_response(self, formatter):
        """Test chat message formatting without assistant response."""
        messages = formatter.format_chat_messages(
            system_prompt="You are helpful.",
            user_message="Hello!",
        )

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_formatter_requires_system_prompt(self, formatter):
        """Verify that format_for_tokenizer and format_for_inference
        reject calls without a system_prompt argument."""
        from mwl.model.factory import load_tokenizer

        tok = load_tokenizer("Qwen/Qwen3-0.6B")
        with pytest.raises(TypeError):
            formatter.format_for_tokenizer("some text", '{"key": "val"}', tok)
        with pytest.raises(TypeError):
            formatter.format_for_inference("some text", tok)

    def test_format_for_tokenizer_output_keys(self, formatter):
        """Verify output dict has the expected tokenizer keys."""
        from mwl.model.factory import load_tokenizer

        tok = load_tokenizer("Qwen/Qwen3-0.6B")
        result = formatter.format_for_tokenizer(
            "Ein kurzer Text.",
            '{"decision_type": "Urteil"}',
            tok,
            system_prompt="Du bist ein Assistent.",
        )

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result

    def test_format_for_inference_returns_string(self, formatter):
        """Verify format_for_inference returns a non-empty string."""
        from mwl.model.factory import load_tokenizer

        tok = load_tokenizer("Qwen/Qwen3-0.6B")
        result = formatter.format_for_inference(
            "Ein kurzer Text.",
            tok,
            system_prompt="Du bist ein Assistent.",
        )

        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_input_text(self, formatter):
        """Verify formatter handles empty string input_text without error."""
        from mwl.model.factory import load_tokenizer

        tok = load_tokenizer("Qwen/Qwen3-0.6B")

        # format_for_tokenizer should not raise
        result = formatter.format_for_tokenizer(
            "",
            '{"key": "value"}',
            tok,
            system_prompt="System prompt.",
        )
        assert "input_ids" in result
        assert len(result["input_ids"]) > 0

        # format_for_inference should not raise
        prompt = formatter.format_for_inference(
            "",
            tok,
            system_prompt="System prompt.",
        )
        assert isinstance(prompt, str)
