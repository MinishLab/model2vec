from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from model2vec import StaticModel
from model2vec.base import BaseStaticModel
from model2vec.sparse import SparseStaticModel


@pytest.fixture(params=["dense", "sparse"])
def model(request: pytest.FixtureRequest, mock_vectors: np.ndarray, mock_tokenizer: Tokenizer) -> BaseStaticModel:
    """Create a dense or a sparse model."""
    if request.param == "dense":
        return StaticModel(vectors=mock_vectors, tokenizer=mock_tokenizer)
    return SparseStaticModel(
        vectors=csr_matrix(np.eye(len(mock_vectors))),
        tokenizer=mock_tokenizer,
        k1=1.2,
        norm_coefficient=0.75,
        length_exponent=0.3,
    )


def test_push_to_hub(model: BaseStaticModel) -> None:
    """Test that push_to_hub saves the model to a temporary folder and pushes that folder."""
    captured: dict[str, Any] = {}

    def _capture_upload(
        folder_path: Path, subfolder: str | None, repo_id: str, private: bool, token: str | None
    ) -> None:
        captured["folder"] = folder_path
        captured["files"] = {path.name for path in folder_path.iterdir()}
        captured["readme"] = (folder_path / "README.md").read_text()
        captured["arguments"] = (subfolder, repo_id, private, token)

    with patch("model2vec.persistence.push_folder_to_hub", side_effect=_capture_upload) as mock_push:
        model.push_to_hub("fake/repo-id", private=True, token="secret", subfolder="sub")

    mock_push.assert_called_once()
    assert captured["arguments"] == ("sub", "fake/repo-id", True, "secret")
    assert {"model.safetensors", "tokenizer.json", "config.json", "README.md"} <= captured["files"]
    assert "fake/repo-id" in captured["readme"]
    assert not captured["folder"].exists()
