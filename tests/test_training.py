"""Tests for the training pipeline (no GPU / model loading required)."""

import os
from unittest.mock import MagicMock


class TestTokenizeStreaming:
    """Verify that _tokenize_streaming drops all non-standard columns."""

    def test_only_tokenizer_columns_remain(self):
        from datasets import Features, IterableDataset, Value

        from mwl.model.factory import load_tokenizer
        from mwl.training.trainer import _tokenize_streaming

        tok = load_tokenizer("Qwen/Qwen3-0.6B")

        features = Features(
            {
                "input_text": Value("string"),
                "labels": Value("string"),
                "system_prompt": Value("string"),
                "extra_col_1": Value("string"),
                "extra_col_2": Value("int64"),
            }
        )

        def gen():
            yield {
                "input_text": "Hello world",
                "labels": '{"key": "value"}',
                "system_prompt": "You are helpful.",
                "extra_col_1": "should be dropped",
                "extra_col_2": 42,
            }

        ds = IterableDataset.from_generator(gen, features=features)
        result = _tokenize_streaming(ds, tok, max_seq_length=256)
        sample = next(iter(result))
        assert set(sample.keys()) == {
            "input_ids",
            "attention_mask",
            "labels",
        }


class TestMaterializeDataset:
    """Test _materialize_dataset produces a regular Dataset."""

    def test_basic_materialization(self, tokenizer_chat):
        from datasets import Dataset, Features, IterableDataset, Value

        from mwl.training.trainer import _materialize_dataset

        features = Features(
            {
                "input_text": Value("string"),
                "labels": Value("string"),
                "system_prompt": Value("string"),
            }
        )

        rows = [
            {
                "input_text": f"Example text {i}",
                "labels": f'{{"key": "val{i}"}}',
                "system_prompt": "You are helpful.",
            }
            for i in range(5)
        ]

        def gen():
            yield from rows

        ds = IterableDataset.from_generator(gen, features=features)
        result = _materialize_dataset(ds, tokenizer_chat, max_seq_length=256)

        assert isinstance(result, Dataset)
        assert set(result.column_names) == {
            "input_ids",
            "attention_mask",
            "labels",
        }
        assert len(result) == 5

    def test_max_samples_respected(self, tokenizer_chat):
        from datasets import Dataset, Features, IterableDataset, Value

        from mwl.training.trainer import _materialize_dataset

        features = Features(
            {
                "input_text": Value("string"),
                "labels": Value("string"),
                "system_prompt": Value("string"),
            }
        )

        rows = [
            {
                "input_text": f"Example text {i}",
                "labels": f'{{"k": "v{i}"}}',
                "system_prompt": "Prompt.",
            }
            for i in range(10)
        ]

        def gen():
            yield from rows

        ds = IterableDataset.from_generator(gen, features=features)
        result = _materialize_dataset(ds, tokenizer_chat, max_seq_length=256, max_samples=3)

        assert isinstance(result, Dataset)
        assert len(result) == 3


class TestTrainingConfig:
    """Test that TrainingConfig defaults are sensible."""

    def test_defaults(self):
        from mwl.training.trainer import TrainingConfig

        cfg = TrainingConfig()
        assert cfg.lora_r > 0, "LoRA rank must be positive"
        assert cfg.learning_rate > 0, "Learning rate must be positive"
        assert cfg.per_device_train_batch_size > 0
        assert cfg.max_seq_length > 0
        assert cfg.num_epochs >= 1
        assert isinstance(cfg.lora_target_modules, list)
        assert len(cfg.lora_target_modules) > 0


class TestWandBConfig:
    """Test that WandBConfig defaults are sensible."""

    def test_defaults(self):
        from mwl.training.trainer import WandBConfig

        cfg = WandBConfig()
        assert cfg.enabled is True
        assert cfg.project is None
        assert cfg.entity is None
        assert cfg.log_model is False
        assert isinstance(cfg.tags, list)


class TestMidTrainingEvalCallback:
    """Test MidTrainingEvalCallback behaviour using mocks."""

    def _make_callback(self, evaluator=None):
        from mwl.training.callbacks import MidTrainingEvalCallback

        evaluator = evaluator or MagicMock(return_value={"eval/acc": 0.9})
        return MidTrainingEvalCallback(evaluator=evaluator), evaluator

    def _make_state(self, global_step=100):
        from transformers import TrainerState

        state = TrainerState()
        state.global_step = global_step
        return state

    def _make_args(self, save_strategy="no", output_dir="/tmp/test"):
        from transformers import TrainingArguments

        return TrainingArguments(
            output_dir=output_dir,
            save_strategy=save_strategy,
            # Disable wandb for test
            report_to=[],
        )

    def test_on_evaluate_calls_evaluator(self):
        """Mock a model and evaluator, call on_evaluate, assert called."""
        from transformers import TrainerControl

        callback, evaluator = self._make_callback()
        model = MagicMock()
        # Provide a parameters method so eval_mode works
        model.training = True
        model.eval = MagicMock()
        model.train = MagicMock()

        state = self._make_state()
        args = self._make_args()
        control = TrainerControl()
        metrics = {}

        callback.on_evaluate(args, state, control, model=model, metrics=metrics)
        evaluator.assert_called_once()

    def test_on_evaluate_injects_metrics(self):
        """Verify metrics dict gets populated."""
        from transformers import TrainerControl

        eval_results = {"eval/decision_type_accuracy": 0.85}
        callback, _ = self._make_callback(evaluator=MagicMock(return_value=eval_results))
        model = MagicMock()
        model.training = True
        model.eval = MagicMock()
        model.train = MagicMock()

        state = self._make_state()
        args = self._make_args()
        control = TrainerControl()
        metrics = {}

        callback.on_evaluate(args, state, control, model=model, metrics=metrics)

        assert len(metrics) > 0, "Evaluator results should be injected"
        assert "eval_decision_type_accuracy" in metrics

    def test_on_save_patches_best_checkpoint(self):
        """Verify state.best_model_checkpoint is set for save_strategy='best'."""
        from transformers import TrainerControl

        callback, _ = self._make_callback()
        state = self._make_state(global_step=200)
        args = self._make_args(save_strategy="best", output_dir="/tmp/test_save")
        control = TrainerControl()

        callback.on_save(args, state, control)

        expected = os.path.join("/tmp/test_save", "checkpoint-200")
        assert state.best_model_checkpoint == expected
