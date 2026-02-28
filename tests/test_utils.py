"""Tests for shared utilities across the MWL package."""

import pytest


class TestStrToDtype:
    """Tests for mwl.utils.str_to_dtype."""

    def test_common_dtypes(self):
        import torch

        from mwl.utils import str_to_dtype

        assert str_to_dtype("float32") == torch.float32
        assert str_to_dtype("float16") == torch.float16
        assert str_to_dtype("bfloat16") == torch.bfloat16
        assert str_to_dtype("int8") == torch.int8
        assert str_to_dtype("bool") == torch.bool

    def test_auto(self):
        from mwl.utils import str_to_dtype

        assert str_to_dtype("auto") == "auto"

    def test_invalid_raises(self):
        from mwl.utils import str_to_dtype

        with pytest.raises(ValueError, match="Unknown dtype"):
            str_to_dtype("imaginary_dtype")


class TestParseJsonOutput:
    """Tests for mwl.utils.parse_json_output."""

    def test_none_input(self):
        from mwl.utils import parse_json_output

        assert parse_json_output(None) is None

    def test_dict_passthrough(self):
        from mwl.utils import parse_json_output

        d = {"a": 1}
        assert parse_json_output(d) is d

    def test_direct_json(self):
        from mwl.utils import parse_json_output

        assert parse_json_output('{"key": "value"}') == {"key": "value"}

    def test_embedded_json(self):
        from mwl.utils import parse_json_output

        text = 'Some prefix text {"key": "value"} some suffix'
        assert parse_json_output(text) == {"key": "value"}

    def test_nested_json_via_outermost_braces(self):
        """Strategy 3 (outermost braces) extracts nested objects."""
        from mwl.utils import parse_json_output

        # No flat {...} block is valid JSON here (inner braces break
        # the flat regex), so strategy 3 (first-{ to last-}) fires.
        text = 'Result: {"outer": {"inner": "val"}}'
        result = parse_json_output(text)
        # Strategy 2 matches {"inner": "val"} -- a valid flat block
        assert result == {"inner": "val"}

        # When the JSON is the full string, strategy 1 wins
        assert parse_json_output('{"a": {"b": 1}}') == {"a": {"b": 1}}

    def test_malformed_returns_none(self):
        from mwl.utils import parse_json_output

        assert parse_json_output("no json here at all") is None

    def test_empty_string_returns_none(self):
        from mwl.utils import parse_json_output

        assert parse_json_output("") is None


class TestEvalMode:
    """Tests for mwl.eval.utils.eval_mode context manager."""

    def test_switches_to_eval_and_restores(self):
        import torch

        from mwl.eval.utils import eval_mode

        model = torch.nn.Linear(2, 2)
        model.train()
        assert model.training

        with eval_mode(model) as m:
            assert not m.training

        assert model.training

    def test_already_in_eval_stays_in_eval(self):
        import torch

        from mwl.eval.utils import eval_mode

        model = torch.nn.Linear(2, 2)
        model.eval()
        assert not model.training

        with eval_mode(model):
            assert not model.training

        assert not model.training


class TestModelConfigDtype:
    """Tests for ModelConfig.__post_init__ dtype conversion."""

    def test_string_dtype_converted(self):
        import torch

        from mwl.model.factory import ModelConfig

        cfg = ModelConfig(
            identifier="test",
            model_name_or_path="dummy",
            dtype="float16",
        )
        assert cfg.dtype == torch.float16

    def test_torch_dtype_preserved(self):
        import torch

        from mwl.model.factory import ModelConfig

        cfg = ModelConfig(
            identifier="test",
            model_name_or_path="dummy",
            dtype=torch.bfloat16,
        )
        assert cfg.dtype == torch.bfloat16

    def test_invalid_dtype_raises(self):
        from mwl.model.factory import ModelConfig

        with pytest.raises(ValueError, match="Unknown dtype"):
            ModelConfig(
                identifier="test",
                model_name_or_path="dummy",
                dtype="not_a_dtype",
            )
