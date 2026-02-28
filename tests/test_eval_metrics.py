"""Tests for legal metadata metric computation."""


class TestLegalMetadataMetrics:
    """Test suite for legal metadata metric computation."""

    def test_perfect_predictions(self):
        """Test evaluation with perfect predictions."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": ["§ 823 BGB"],
                "case_references": [],
            }
        ]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": ["§ 823 BGB"],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)

        assert result.decision_type_accuracy == 1.0
        assert result.jurisdiction_accuracy == 1.0
        assert result.law_references_precision == 1.0
        assert result.law_references_recall == 1.0

    def test_json_string_parsing(self):
        """Test that JSON strings are parsed correctly."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            '{"decision_type": "Urteil", "jurisdiction": "Zivilrecht",' ' "law_references": [], "case_references": []}'
        ]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        assert result.num_parse_errors == 0
        assert result.decision_type_accuracy == 1.0

    def test_parse_error_handling(self):
        """Test that parse errors are tracked."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = ["not valid json at all"]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        assert result.num_parse_errors == 1

    def test_result_to_dict(self):
        """Test that results can be converted to dict."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert "decision_type_accuracy" in result_dict
        assert "num_samples" in result_dict

    def test_soft_match_substring(self):
        """Test that 'Beschluss' soft-matches 'Nichtannahmebeschluss'."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            {
                "decision_type": "Beschluss",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]
        ground_truths = [
            {
                "decision_type": "Nichtannahmebeschluss",
                "jurisdiction": "Zivilrecht",
                "law_references": [],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        assert result.decision_type_accuracy == 0.0, "Exact match should fail"
        assert result.decision_type_soft_accuracy == 1.0, "Soft match should succeed (substring)"

    def test_empty_predictions_list(self):
        """compute_legal_metadata_metrics with empty lists returns all zeros."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        result = compute_legal_metadata_metrics([], [])

        assert result.num_samples == 0
        assert result.decision_type_accuracy == 0.0
        assert result.jurisdiction_accuracy == 0.0
        assert result.law_references_precision == 0.0
        assert result.law_references_recall == 0.0
        assert result.case_references_precision == 0.0
        assert result.case_references_recall == 0.0

    def test_multiple_samples(self):
        """Test with 3+ samples with mixed results."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": ["§ 823 BGB"],
                "case_references": [],
            },
            {
                "decision_type": "Beschluss",
                "jurisdiction": "Strafrecht",
                "law_references": ["§ 242 StGB"],
                "case_references": ["I ZR 124/06"],
            },
            {
                "decision_type": "WRONG",
                "jurisdiction": "WRONG",
                "law_references": [],
                "case_references": [],
            },
        ]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": ["§ 823 BGB"],
                "case_references": [],
            },
            {
                "decision_type": "Beschluss",
                "jurisdiction": "Strafrecht",
                "law_references": ["§ 242 StGB"],
                "case_references": ["I ZR 124/06"],
            },
            {
                "decision_type": "Urteil",
                "jurisdiction": "Arbeitsrecht",
                "law_references": ["§ 1 KSchG"],
                "case_references": ["II ZR 5/18"],
            },
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        assert result.num_samples == 3
        # 2 out of 3 correct for decision_type
        assert abs(result.decision_type_accuracy - 2 / 3) < 1e-9
        assert abs(result.jurisdiction_accuracy - 2 / 3) < 1e-9
        # law_references: TP=2, FP=0, FN=1 -> precision=1.0, recall=2/3
        assert result.law_references_precision == 1.0
        assert abs(result.law_references_recall - 2 / 3) < 1e-9

    def test_hallucination_rate(self):
        """Test that extra predicted references count as hallucinations."""
        from mwl.eval.legal_metadata import compute_legal_metadata_metrics

        predictions = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": [
                    "§ 823 BGB",
                    "§ 999 BGB",  # hallucinated
                ],
                "case_references": [],
            }
        ]
        ground_truths = [
            {
                "decision_type": "Urteil",
                "jurisdiction": "Zivilrecht",
                "law_references": ["§ 823 BGB"],
                "case_references": [],
            }
        ]

        result = compute_legal_metadata_metrics(predictions, ground_truths)
        # TP=1, FP=1 -> hallucination_rate = FP/(TP+FP) = 0.5
        assert abs(result.law_references_hallucination_rate - 0.5) < 1e-9
        assert abs(result.law_references_precision - 0.5) < 1e-9
        assert result.law_references_recall == 1.0

    def test_result_str(self):
        """Test that str(LegalMetadataResult()) produces a non-empty string."""
        from mwl.eval.legal_metadata import LegalMetadataResult

        result = LegalMetadataResult(num_samples=5, num_parse_errors=1)
        text = str(result)
        assert isinstance(text, str)
        assert len(text) > 0
        assert "5" in text, "Should contain num_samples"
