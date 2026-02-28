"""Tests for inference engines (no GPU required, all mocked)."""


class TestParseGeneration:
    """Test _parse_generation from mwl.inference.vllm_engine."""

    def test_valid_json(self):
        from mwl.inference.vllm_engine import _parse_generation

        result = _parse_generation('{"key": "val"}')
        assert isinstance(result, dict)
        assert result["parse_success"] is True
        assert result["raw_output"] == '{"key": "val"}'
        assert result["key"] == "val"

    def test_invalid_json(self):
        from mwl.inference.vllm_engine import _parse_generation

        result = _parse_generation("not json")
        assert isinstance(result, dict)
        assert result["parse_success"] is False
        assert result["raw_output"] == "not json"


class TestInferenceConfig:
    """Test InferenceConfig defaults are sensible."""

    def test_defaults(self):
        from mwl.inference.vllm_engine import InferenceConfig

        cfg = InferenceConfig()
        assert cfg.max_new_tokens > 0
        assert cfg.max_model_len > 0
        assert 0.0 <= cfg.gpu_memory_utilization <= 1.0
        assert cfg.temperature >= 0.0
        assert isinstance(cfg.model_name_or_path, str)
        assert len(cfg.model_name_or_path) > 0


class TestHFInferenceEngine:
    """Test HFInferenceEngine initialisation (no model loading)."""

    def test_init_sets_config_and_system_prompt(self):
        from mwl.inference.vllm_engine import HFInferenceEngine, InferenceConfig

        cfg = InferenceConfig(model_name_or_path="test-model")
        engine = HFInferenceEngine(config=cfg, system_prompt="Be helpful.")

        assert engine.config is cfg
        assert engine.system_prompt == "Be helpful."
        assert engine.config.model_name_or_path == "test-model"

    def test_init_defaults(self):
        from mwl.inference.vllm_engine import HFInferenceEngine

        engine = HFInferenceEngine()
        assert engine.system_prompt == ""
        assert engine.config is not None


class TestVLLMInferenceEngine:
    """Test VLLMInferenceEngine initialisation (no model loading)."""

    def test_init_sets_config(self):
        from mwl.inference.vllm_engine import InferenceConfig, VLLMInferenceEngine

        cfg = InferenceConfig(model_name_or_path="my-model", max_new_tokens=256)
        engine = VLLMInferenceEngine(config=cfg, system_prompt="Test.")

        assert engine.config is cfg
        assert engine.config.max_new_tokens == 256
        assert engine.system_prompt == "Test."

    def test_init_defaults(self):
        from mwl.inference.vllm_engine import VLLMInferenceEngine

        engine = VLLMInferenceEngine()
        assert engine.system_prompt == ""
        assert engine.config is not None
        assert engine._llm is None
