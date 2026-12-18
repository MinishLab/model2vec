import numpy as np
import pytest
from model2vec.inference.evaluation import evaluate_single_or_multi_label


def test_mismatch_predictions_more():
    predictions = np.array(["a", "b"])
    targets = ["a"]
    with pytest.raises(ValueError, match="Number of predictions"):
        evaluate_single_or_multi_label(predictions, targets)


def test_mismatch_targets_more():
    predictions = np.array(["a"])
    targets = ["a", "b"]
    with pytest.raises(ValueError, match="Number of predictions"):
        evaluate_single_or_multi_label(predictions, targets)
