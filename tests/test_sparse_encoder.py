import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from model2vec.sparse import SparseStaticModel
from model2vec.sparse.model import _SENTENCE_TRANSFORMERS_MODULE_FILE

pytest.importorskip("sentence_transformers")

from sentence_transformers import SparseEncoder  # noqa: E402


def _load_module_class() -> Any:
    """Load SparseStaticEmbedding from the source file that is copied into saved models."""
    spec = importlib.util.spec_from_file_location("sparse_encoder", _SENTENCE_TRANSFORMERS_MODULE_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SparseStaticEmbedding


SparseStaticEmbedding = _load_module_class()

QUERIES = ["word1 word1 word3", "word2", ""]
DOCUMENTS = ["word1 word2", "word3 word3 word1", "word2", ""]


@pytest.fixture
def sparse_model(mock_tokenizer: Tokenizer) -> SparseStaticModel:
    """Create a sparse model over the mock vocabulary: [PAD], word1, word2, word3, [UNK]."""
    codes = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.5, 0.0, 0.0],
            [0.0, 0.5, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return SparseStaticModel(
        vectors=csr_matrix(codes), tokenizer=mock_tokenizer, k1=1.2, norm_coefficient=0.75, length_exponent=0.3
    )


@pytest.fixture
def encoder(sparse_model: SparseStaticModel) -> SparseEncoder:
    """Create a SparseEncoder from the module in the model2vec package."""
    return SparseEncoder(modules=[SparseStaticEmbedding(sparse_model)], similarity_fn_name="dot")


@pytest.fixture
def remote_encoder(sparse_model: SparseStaticModel, tmp_path: Path) -> SparseEncoder:
    """Save the sparse model and load it as a SparseEncoder, with the module from the saved source file."""
    sparse_model.save_pretrained(tmp_path / "model")
    return SparseEncoder(str(tmp_path / "model"), trust_remote_code=True)


def _tensor(value: object) -> torch.Tensor:
    """Check that an encoded value is a single tensor."""
    assert isinstance(value, torch.Tensor)
    return value


def _dense(value: object) -> np.ndarray:
    """Convert an encoded sparse or dense tensor to a numpy array."""
    return _tensor(value).to_dense().numpy()


def test_module_is_not_importable_from_model2vec() -> None:
    """Test that the module source is not part of the model2vec API."""
    for name in ("model2vec.sparse_encoder", "model2vec.sentence_transformers.sparse_encoder"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_save_copies_module_source(sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that saving puts the module's source file next to modules.json, also in a subfolder."""
    for subfolder in (None, "sub"):
        sparse_model.save_pretrained(tmp_path, subfolder=subfolder)
        folder = tmp_path / subfolder if subfolder else tmp_path
        assert (folder / "sparse_encoder.py").read_bytes() == _SENTENCE_TRANSFORMERS_MODULE_FILE.read_bytes()


def test_load_from_saved_source(remote_encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test that a saved sparse model loads as a SparseEncoder with the module from its own source file."""
    module = remote_encoder[0]
    assert type(module).__name__ == "SparseStaticEmbedding"
    assert type(module).__module__.startswith("transformers_modules.")
    assert len(remote_encoder) == 1
    assert remote_encoder.similarity_fn_name == "dot"
    assert remote_encoder.get_embedding_dimension() == sparse_model.dim
    assert np.allclose(_dense(remote_encoder.encode_query(QUERIES)), sparse_model.encode_query(QUERIES).toarray())
    assert np.allclose(
        _dense(remote_encoder.encode_document(DOCUMENTS)), sparse_model.encode_document(DOCUMENTS).toarray()
    )


def test_save_and_load(remote_encoder: SparseEncoder, sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that a SparseEncoder saved by Sentence Transformers keeps the source file, and loads in both libraries."""
    remote_encoder.save(str(tmp_path / "saved"))
    assert (tmp_path / "saved" / "sparse_encoder.py").exists()
    reloaded = SparseEncoder(str(tmp_path / "saved"), trust_remote_code=True)
    assert np.allclose(_dense(reloaded.encode_query(QUERIES)), _dense(remote_encoder.encode_query(QUERIES)))

    model = SparseStaticModel.from_pretrained(tmp_path / "saved")
    assert np.array_equal(model.embedding.toarray(), sparse_model.embedding.toarray())
    assert model.k1 == sparse_model.k1


def test_encode_matches_sparse_model(encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test that the SparseEncoder gives the vectors of encode_query and encode_document."""
    queries = _tensor(encoder.encode_query(QUERIES))
    documents = _tensor(encoder.encode_document(DOCUMENTS))
    assert queries.is_sparse
    assert np.allclose(_dense(queries), sparse_model.encode_query(QUERIES).toarray())
    assert np.allclose(_dense(documents), sparse_model.encode_document(DOCUMENTS).toarray())
    assert np.allclose(_dense(encoder.encode(DOCUMENTS)), _dense(documents))

    expected_scores = (sparse_model.encode_query(QUERIES) @ sparse_model.encode_document(DOCUMENTS).T).toarray()
    assert np.allclose(encoder.similarity(queries, documents).numpy(), expected_scores)


def test_encode_single(encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test encoding a single text."""
    single = _tensor(encoder.encode_query("word1 word3"))
    assert single.shape == (sparse_model.dim,)
    assert np.allclose(_dense(single), sparse_model.encode_query("word1 word3").toarray()[0])


def test_forward_stays_sparse(sparse_model: SparseStaticModel) -> None:
    """Test that forward returns a sparse tensor, also when a dense tensor is requested from encode."""
    module = SparseStaticEmbedding(sparse_model)
    out = module(module.preprocess(DOCUMENTS, task="document"))["sentence_embedding"]
    assert out.is_sparse
    assert out.is_coalesced()
    assert out._nnz() == sparse_model.encode_document(DOCUMENTS).nnz

    encoder = SparseEncoder(modules=[module], similarity_fn_name="dot")
    encoded = _tensor(encoder.encode_document(DOCUMENTS, convert_to_sparse_tensor=False))
    assert encoded.is_sparse
    assert np.allclose(_dense(encoded), sparse_model.encode_document(DOCUMENTS).toarray())


def test_encode_max_active_dims(encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test that max_active_dims keeps the largest values of each vector."""
    out = _dense(encoder.encode_document(DOCUMENTS, max_active_dims=1))
    expected = sparse_model.encode_document(DOCUMENTS).toarray()
    assert ((out != 0).sum(axis=1) <= 1).all()
    assert np.allclose(out.max(axis=1), expected.max(axis=1))


def test_encode_with_prompt(encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test that a prompt is prepended to each text."""
    out = encoder.encode_query(["word3"], prompt="word1 ")
    assert np.allclose(_dense(out), sparse_model.encode_query(["word1 word3"]).toarray())


def test_unknown_task_raises(encoder: SparseEncoder) -> None:
    """Test that a task other than query or document raises."""
    with pytest.raises(ValueError, match="Unknown task"):
        encoder.encode(DOCUMENTS, task="classification")


def test_max_seq_length(encoder: SparseEncoder, sparse_model: SparseStaticModel) -> None:
    """Test that max_seq_length reads and sets the sparse model's max_length."""
    assert encoder.max_seq_length is None
    assert encoder.get_embedding_dimension() == sparse_model.dim
    encoder.max_seq_length = 1
    assert sparse_model.max_length == 1
    assert np.allclose(_dense(encoder.encode_document(["word3 word1"])), _dense(encoder.encode_document(["word3"])))


def test_decode(encoder: SparseEncoder) -> None:
    """Test that decode maps dimensions to tokens."""
    decoded = encoder.decode(_tensor(encoder.encode_query("word3 word1")))
    assert {token for token, _ in decoded} == {"word1", "word3"}


def test_module_save_writes_only_model_files(sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that the module saves the model2vec files, and leaves the other files to Sentence Transformers."""
    SparseStaticEmbedding(sparse_model).save(str(tmp_path))
    assert {path.name for path in tmp_path.iterdir()} == {"model.safetensors", "tokenizer.json", "config.json"}


def test_load_missing_folder_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that loading raises when the model folder cannot be found."""
    monkeypatch.setattr(SparseStaticEmbedding, "load_dir_path", staticmethod(lambda *args, **kwargs: None))
    with pytest.raises(ValueError, match="Could not find a sparse model"):
        SparseStaticEmbedding.load("missing-model")


def test_load(sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that the module in the model2vec package loads a saved sparse model."""
    sparse_model.save_pretrained(tmp_path)
    module = SparseStaticEmbedding.load(str(tmp_path))
    assert np.array_equal(module.model.embedding.toarray(), sparse_model.embedding.toarray())
