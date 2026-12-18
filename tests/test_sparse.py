import copy
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors
import scipy.sparse
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from model2vec import StaticModel
from model2vec.sparse import SparseStaticModel
from model2vec.sparse.model import _POOL_EXPONENT

K1 = 1.2
LENGTH_EXPONENT = 0.3

# Vocabulary: [PAD], word1, word2, word3, [UNK]
_CODES = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.5, 0.0, 0.0],
        [0.0, 0.5, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)
NORM_COEFFICIENT = 0.75


@pytest.fixture
def mock_sparse_vectors() -> csr_matrix:
    """Create mock sparse codes, one latent per token."""
    return csr_matrix(_CODES)


@pytest.fixture
def mock_sparse_model(mock_sparse_vectors: csr_matrix, mock_tokenizer: Tokenizer) -> SparseStaticModel:
    """Create a mock sparse model."""
    return SparseStaticModel(
        vectors=mock_sparse_vectors,
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )


def _expected_document(token_ids: list[int]) -> np.ndarray:
    """Compute the expected document encoding densely."""
    summed = _CODES[token_ids].sum(axis=0)
    length = np.diag(_CODES)[token_ids].sum()
    pooled = summed**0.7 / max(length, 1) ** LENGTH_EXPONENT
    return pooled * (K1 + 1) / (pooled + K1)


def _expected_query(token_ids: list[int]) -> np.ndarray:
    """Compute the expected query encoding densely."""
    counts = np.bincount(token_ids, minlength=len(_CODES)).astype(float)
    return np.sqrt(counts) * np.diag(_CODES) ** NORM_COEFFICIENT


def _word_query_weights(model: SparseStaticModel) -> np.ndarray:
    """Get the query weights of word1, word2 and word3 from their encodings as one-token queries."""
    return model.encode_query(["word1", "word2", "word3"]).toarray()[[0, 1, 2], [1, 2, 3]]


def test_initialization(
    mock_sparse_vectors: csr_matrix, mock_tokenizer: Tokenizer, mock_config: dict[str, Any]
) -> None:
    """Test successful initialization of SparseStaticModel."""
    original_config = dict(mock_config)
    model = SparseStaticModel(
        vectors=mock_sparse_vectors,
        tokenizer=mock_tokenizer,
        config=mock_config,  # type: ignore[arg-type]
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    assert isinstance(model.embedding, csr_matrix)
    assert model.embedding.shape == (5, 5)
    assert model.dim == 5
    assert len(model.tokens) == 5
    assert not isinstance(model, StaticModel)
    assert np.allclose(_word_query_weights(model), np.diag(_CODES)[1:4] ** NORM_COEFFICIENT)
    assert model.k1 == K1
    assert model.norm_coefficient == NORM_COEFFICIENT
    assert model.length_exponent == LENGTH_EXPONENT
    assert model.config == {
        **original_config,
        "max_length": None,
        "k1": K1,
        "norm_coefficient": NORM_COEFFICIENT,
        "length_exponent": LENGTH_EXPONENT,
    }
    assert mock_config == original_config


def test_initialization_converts_to_csr(mock_tokenizer: Tokenizer) -> None:
    """Test that non-CSR input is stored as a CSR matrix."""
    model = SparseStaticModel(
        vectors=_CODES,
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    assert isinstance(model.embedding, csr_matrix)
    assert np.array_equal(model.embedding.toarray(), _CODES)


def test_initialization_non_square_raises(mock_tokenizer: Tokenizer) -> None:
    """Test that codes that are not square raise."""
    with pytest.raises(ValueError, match="square"):
        SparseStaticModel(
            vectors=csr_matrix(np.ones((5, 2))),
            tokenizer=mock_tokenizer,
            norm_coefficient=NORM_COEFFICIENT,
            k1=K1,
            length_exponent=LENGTH_EXPONENT,
        )


def test_initialization_token_vector_mismatch(mock_tokenizer: Tokenizer) -> None:
    """Test if error is raised when number of tokens and vectors don't match."""
    with pytest.raises(ValueError, match="Number of tokens"):
        SparseStaticModel(
            vectors=csr_matrix(np.eye(2)),
            tokenizer=mock_tokenizer,
            norm_coefficient=NORM_COEFFICIENT,
            k1=K1,
            length_exponent=LENGTH_EXPONENT,
        )


def test_initialization_negative_codes_raises(mock_tokenizer: Tokenizer) -> None:
    """Test that negative codes raise."""
    with pytest.raises(ValueError, match="codes must be non-negative"):
        SparseStaticModel(
            vectors=csr_matrix(-np.eye(5)),
            tokenizer=mock_tokenizer,
            norm_coefficient=NORM_COEFFICIENT,
            k1=K1,
            length_exponent=LENGTH_EXPONENT,
        )


def test_initialization_non_finite_codes_raises(mock_tokenizer: Tokenizer) -> None:
    """Test that NaN or infinite codes raise."""
    for value in (np.nan, np.inf):
        codes = _CODES.copy()
        codes[1, 1] = value
        with pytest.raises(ValueError, match="codes must be finite"):
            SparseStaticModel(
                vectors=codes,
                tokenizer=mock_tokenizer,
                norm_coefficient=NORM_COEFFICIENT,
                k1=K1,
                length_exponent=LENGTH_EXPONENT,
            )


def test_set_embedding_validates_and_updates_query_weights(mock_sparse_model: SparseStaticModel) -> None:
    """Test that assigning new codes validates them and changes the query weights."""
    mock_sparse_model.embedding = csr_matrix(_CODES * 2)
    assert np.allclose(_word_query_weights(mock_sparse_model), np.diag(_CODES * 2)[1:4] ** NORM_COEFFICIENT)
    with pytest.raises(ValueError, match="non-negative"):
        mock_sparse_model.embedding = csr_matrix(-np.eye(5))


@pytest.mark.parametrize("norm_coefficient", [0.0, -0.5])
def test_query_weights_zero_for_zero_codes(mock_tokenizer: Tokenizer, norm_coefficient: float) -> None:
    """Test that tokens without a code value of their own get query weight 0 for any norm coefficient."""
    codes = _CODES.copy()
    codes[2, 2] = 0.0
    model = SparseStaticModel(
        vectors=codes,
        tokenizer=mock_tokenizer,
        norm_coefficient=norm_coefficient,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    weights = _word_query_weights(model)
    assert np.allclose(weights[[0, 2]], np.diag(codes)[[1, 3]] ** norm_coefficient)
    assert weights[1] == 0
    assert model.encode_query("word2").nnz == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("method", ["encode", "encode_query", "encode_document"])
def test_encode_returns_float32(mock_tokenizer: Tokenizer, dtype: type, method: str) -> None:
    """Test that encoding returns float32 for any dtype of the codes, also when encoding nothing."""
    model = SparseStaticModel(
        vectors=_CODES.astype(dtype),
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    encode = getattr(model, method)
    assert encode(["word1 word2"]).dtype == np.float32
    assert encode([]).dtype == np.float32


def test_integer_codes_give_float_query_weights(mock_tokenizer: Tokenizer) -> None:
    """Test that integer codes do not truncate the query weights."""
    model = SparseStaticModel(
        vectors=(_CODES * 2).astype(np.int32),
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    assert np.allclose(_word_query_weights(model), np.diag(_CODES * 2)[1:4] ** NORM_COEFFICIENT)


def test_conflicting_config_warns(
    mock_sparse_vectors: csr_matrix, mock_tokenizer: Tokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    """Test that a parameter that conflicts with the config warns and overrides the config."""
    model = SparseStaticModel(
        vectors=mock_sparse_vectors,
        tokenizer=mock_tokenizer,
        config={"k1": 9.0, "norm_coefficient": NORM_COEFFICIENT},
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    assert model.config["k1"] == K1
    assert "Set k1 to" in caplog.text
    assert "Set norm_coefficient" not in caplog.text


def test_initialization_requires_parameters(mock_sparse_vectors: csr_matrix, mock_tokenizer: Tokenizer) -> None:
    """Test that k1, norm_coefficient and length_exponent are required."""
    with pytest.raises(TypeError):
        SparseStaticModel(vectors=mock_sparse_vectors, tokenizer=mock_tokenizer)  # type: ignore[call-arg]


def test_setters_update_config(mock_sparse_model: SparseStaticModel) -> None:
    """Test that setting the parameters updates the config."""
    mock_sparse_model.k1 = 2.0
    mock_sparse_model.norm_coefficient = 0.5
    mock_sparse_model.length_exponent = 0.1
    assert mock_sparse_model.config["k1"] == 2.0
    assert mock_sparse_model.config["norm_coefficient"] == 0.5
    assert mock_sparse_model.config["length_exponent"] == 0.1


@pytest.mark.parametrize("method", ["encode", "encode_document"])
def test_encode_document(mock_sparse_model: SparseStaticModel, method: str) -> None:
    """Test document encoding against a dense computation."""
    out = getattr(mock_sparse_model, method)(["word1 word2", "word3 word3 word1", "word2"])
    assert isinstance(out, csr_matrix)
    assert out.shape == (3, 5)
    expected = np.stack([_expected_document([1, 2]), _expected_document([3, 3, 1]), _expected_document([2])])
    assert np.allclose(out.toarray(), expected)


def test_encode_query(mock_sparse_model: SparseStaticModel) -> None:
    """Test query encoding against a dense computation."""
    out = mock_sparse_model.encode_query(["word1 word1 word3", "word2"])
    assert isinstance(out, csr_matrix)
    assert out.shape == (2, 5)
    expected = np.stack([_expected_query([1, 1, 3]), _expected_query([2])])
    assert np.allclose(out.toarray(), expected)


def test_query_only_activates_its_own_tokens(mock_sparse_model: SparseStaticModel) -> None:
    """Test that a query token does not activate its neighbours, unlike a document token."""
    query = mock_sparse_model.encode_query("word1").toarray()[0]
    document = mock_sparse_model.encode_document("word1").toarray()[0]
    assert np.flatnonzero(query).tolist() == [1]
    assert np.flatnonzero(document).tolist() == [1, 2]


def test_norm_coefficient_setter_updates_query_encoding(mock_sparse_model: SparseStaticModel) -> None:
    """Test that changing norm_coefficient changes query weights."""
    mock_sparse_model.norm_coefficient = 1.0
    out = mock_sparse_model.encode_query("word3").toarray()[0]
    assert np.isclose(out[3], 3.0)


def test_query_tokens_with_zero_weight_are_dropped(mock_tokenizer: Tokenizer) -> None:
    """Test that query tokens with a zero code value are not stored."""
    codes = _CODES.copy()
    codes[2, 2] = 0.0
    model = SparseStaticModel(
        vectors=codes,
        tokenizer=mock_tokenizer,
        k1=K1,
        norm_coefficient=NORM_COEFFICIENT,
        length_exponent=LENGTH_EXPONENT,
    )
    out = model.encode_query("word1 word2")
    assert out.indices.tolist() == [1]


@pytest.mark.parametrize("k1", [0.0, -1.0])
def test_non_positive_k1_raises(mock_sparse_model: SparseStaticModel, k1: float) -> None:
    """Test that k1 must be positive."""
    with pytest.raises(ValueError, match="k1 must be positive"):
        mock_sparse_model.k1 = k1
    assert mock_sparse_model.k1 == K1


@pytest.mark.parametrize("name", ["k1", "norm_coefficient", "length_exponent"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_parameters_raise(mock_sparse_model: SparseStaticModel, name: str, value: float) -> None:
    """Test that the parameters must be finite, and that a rejected value leaves the model and config unchanged."""
    old_value = getattr(mock_sparse_model, name)
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        setattr(mock_sparse_model, name, value)
    assert getattr(mock_sparse_model, name) == old_value
    assert mock_sparse_model.config[name] == old_value


def test_non_finite_parameter_in_config_raises(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that loading a config with a non-finite parameter raises."""
    mock_sparse_model.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["k1"] = float("inf")
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="k1 must be finite"):
        SparseStaticModel.from_pretrained(tmp_path)


def test_codes_are_read_only(mock_sparse_model: SparseStaticModel) -> None:
    """Test that the stored codes cannot be changed in place."""
    for array in (
        mock_sparse_model.embedding.data,
        mock_sparse_model.embedding.indices,
        mock_sparse_model.embedding.indptr,
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1


def test_pickle_and_copy(mock_sparse_model: SparseStaticModel) -> None:
    """Test that a sparse model can be pickled and copied, and stays read-only."""
    expected = mock_sparse_model.encode_query(["word1 word3"]).toarray()
    for clone in (pickle.loads(pickle.dumps(mock_sparse_model)), copy.deepcopy(mock_sparse_model)):
        assert isinstance(clone.embedding, csr_matrix)
        assert not clone.embedding.data.flags.writeable
        assert np.allclose(clone.encode_query(["word1 word3"]).toarray(), expected)
        assert clone.k1 == K1


@pytest.mark.parametrize("method", ["encode", "encode_query", "encode_document"])
def test_encode_empty_sentence(mock_sparse_model: SparseStaticModel, method: str) -> None:
    """Test that an empty sentence gives an all-zero row."""
    out = getattr(mock_sparse_model, method)(["", "word1"])
    assert out.shape == (2, 5)
    assert out[0].nnz == 0
    assert not np.isnan(out.toarray()).any()


@pytest.mark.parametrize("argument", ["normalize", "batch_size"])
@pytest.mark.parametrize("method", ["encode", "encode_query", "encode_document"])
def test_encode_rejects_unknown_arguments(mock_sparse_model: SparseStaticModel, method: str, argument: str) -> None:
    """Test that encoding raises on arguments it does not take."""
    with pytest.raises(TypeError, match=argument):
        getattr(mock_sparse_model, method)(["word1"], **{argument: True})


@pytest.mark.parametrize("method", ["encode", "encode_query", "encode_document"])
def test_encode_empty_input(mock_sparse_model: SparseStaticModel, method: str) -> None:
    """Test that encoding no sentences gives an empty matrix."""
    out = getattr(mock_sparse_model, method)([])
    assert isinstance(out, csr_matrix)
    assert out.shape == (0, 5)


@pytest.mark.parametrize("method", ["encode", "encode_query", "encode_document"])
def test_encode_batches_match_single_batch(mock_sparse_model: SparseStaticModel, method: str) -> None:
    """Test that batching does not change the output, and a single sentence gives one row."""
    sentences = ["word1", "word2 word3", "word3", "word1 word1"]
    encode = getattr(mock_sparse_model, method)
    unbatched = encode(sentences)
    separately = [encode(sentence) for sentence in sentences]
    assert np.allclose(np.vstack([row.toarray() for row in separately]), unbatched.toarray())

    single = encode("word1")
    assert isinstance(single, csr_matrix)
    assert single.shape == (1, 5)
    assert np.allclose(single.toarray(), unbatched[0].toarray())


def test_save_and_load_roundtrip(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that saving and loading a sparse model preserves the matrix, query weights and config."""
    mock_sparse_model.save_pretrained(tmp_path)
    loaded = SparseStaticModel.from_pretrained(tmp_path)

    assert isinstance(loaded.embedding, csr_matrix)
    assert loaded.embedding.shape == mock_sparse_model.embedding.shape
    assert loaded.embedding.dtype == mock_sparse_model.embedding.dtype
    assert np.array_equal(loaded.embedding.toarray(), mock_sparse_model.embedding.toarray())
    assert np.array_equal(_word_query_weights(loaded), _word_query_weights(mock_sparse_model))
    assert loaded.k1 == mock_sparse_model.k1
    assert loaded.norm_coefficient == mock_sparse_model.norm_coefficient
    assert loaded.length_exponent == mock_sparse_model.length_exponent
    assert loaded.max_length == mock_sparse_model.max_length
    assert loaded.tokens == mock_sparse_model.tokens


def test_save_stores_csr_arrays(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test the on-disk format: CSR arrays, shape in the header, and the Sentence Transformers files."""
    mock_sparse_model.save_pretrained(tmp_path)

    with safetensors.safe_open(tmp_path / "model.safetensors", framework="numpy") as f:
        assert set(f.keys()) == {"embeddings.indptr", "embeddings.indices", "embeddings.data"}
        nnz = mock_sparse_model.embedding.nnz
        rows = mock_sparse_model.embedding.shape[0]
        indptr = f.get_tensor("embeddings.indptr")
        indices = f.get_tensor("embeddings.indices")
        assert indptr.shape == (rows + 1,)
        assert indptr.dtype == np.int64
        assert indices.shape == (nnz,)
        assert indices.dtype == np.int32
        assert f.get_tensor("embeddings.data").shape == (nnz,)
        assert json.loads(f.metadata()["embeddings.shape"]) == list(mock_sparse_model.embedding.shape)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["k1"] == mock_sparse_model.k1
    assert config["norm_coefficient"] == mock_sparse_model.norm_coefficient
    assert config["length_exponent"] == mock_sparse_model.length_exponent
    assert config["embedding_dtype"] == "float64"
    assert "sparse" not in config

    modules = json.loads((tmp_path / "modules.json").read_text())
    assert modules == [{"idx": 0, "name": "0", "path": "", "type": "sparse_encoder.SparseStaticEmbedding"}]
    assert (tmp_path / "sparse_encoder.py").exists()
    st_config = json.loads((tmp_path / "config_sentence_transformers.json").read_text())
    assert st_config == {"model_type": "SparseEncoder", "similarity_fn_name": "dot"}


def test_save_model_card(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that the model card shows how to load the model as a sparse model and as a SparseEncoder."""
    mock_sparse_model.save_pretrained(tmp_path, model_name="sparse-model")
    readme = (tmp_path / "README.md").read_text()
    assert 'SparseStaticModel.from_pretrained("sparse-model")' in readme
    assert 'SparseEncoder("sparse-model", trust_remote_code=True)' in readme
    assert "from model2vec import StaticModel" not in readme


def test_load_sparse_model_as_dense_raises(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that loading a sparse model as a dense model gives an informative error."""
    mock_sparse_model.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="SparseStaticModel"):
        StaticModel.from_pretrained(tmp_path)


def test_save_and_load_non_canonical_matrix(mock_tokenizer: Tokenizer, tmp_path: Path) -> None:
    """Test that a matrix with unsorted and duplicate entries is stored canonically, and round-trips."""
    rows = np.array([1, 1, 1, 3])
    cols = np.array([2, 1, 2, 3])
    data = np.array([0.25, 2.0, 0.25, 3.0])
    codes = csr_matrix((data, cols, np.array([0, 0, 3, 3, 4, 4])), shape=(5, 5))
    assert not codes.has_canonical_format
    model = SparseStaticModel(
        vectors=codes,
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    model.save_pretrained(tmp_path)
    loaded = SparseStaticModel.from_pretrained(tmp_path)

    expected = np.zeros((5, 5))
    np.add.at(expected, (rows, cols), data)
    assert np.allclose(model.embedding.toarray(), expected)
    assert np.allclose(loaded.embedding.toarray(), expected)
    assert model.embedding.has_canonical_format
    assert loaded.embedding.has_canonical_format
    assert not codes.has_canonical_format


def test_save_and_load_subfolder(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test saving and loading a sparse model in a subfolder."""
    mock_sparse_model.save_pretrained(tmp_path, subfolder="sparse")
    loaded = SparseStaticModel.from_pretrained(tmp_path, subfolder="sparse")
    assert np.array_equal(loaded.embedding.toarray(), mock_sparse_model.embedding.toarray())


def test_load_overrides(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that arguments to from_pretrained override the config."""
    mock_sparse_model.save_pretrained(tmp_path)
    loaded = SparseStaticModel.from_pretrained(
        tmp_path, k1=2.0, norm_coefficient=0.5, length_exponent=0.1, max_length=None
    )
    assert loaded.k1 == 2.0
    assert loaded.norm_coefficient == 0.5
    assert np.allclose(_word_query_weights(loaded), np.diag(_CODES)[1:4] ** 0.5)
    assert loaded.length_exponent == 0.1
    assert loaded.max_length is None


def test_load_missing_k1_raises(mock_sparse_model: SparseStaticModel, tmp_path: Path) -> None:
    """Test that loading without k1 in the config or as an argument raises."""
    mock_sparse_model.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    del config["k1"]
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="k1"):
        SparseStaticModel.from_pretrained(tmp_path)
    assert SparseStaticModel.from_pretrained(tmp_path, k1=3.0).k1 == 3.0


def test_load_dense_model_raises(mock_vectors: np.ndarray, mock_tokenizer: Tokenizer, tmp_path: Path) -> None:
    """Test that loading a dense model as a sparse model gives an informative error."""
    StaticModel(vectors=mock_vectors, tokenizer=mock_tokenizer).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="Is this a dense model"):
        SparseStaticModel.from_pretrained(
            tmp_path, k1=K1, norm_coefficient=NORM_COEFFICIENT, length_exponent=LENGTH_EXPONENT
        )


def _reference_tokenize(model: SparseStaticModel, sentences: list[str], max_length: int | None) -> list[list[int]]:
    """Tokenize with the `tokenizers` tokenizer, cut and truncated as the Rust tokenizer does."""
    tokenizer = copy.deepcopy(model.tokenizer)
    tokenizer.no_padding()
    if max_length is None:
        tokenizer.no_truncation()
    else:
        tokenizer.enable_truncation(max_length)
        sentences = [sentence[: max_length * model.median_token_length] for sentence in sentences]
    encodings = tokenizer.encode_batch_fast(sentences, add_special_tokens=False)
    return [[token_id for token_id in encoding.ids if token_id != model.unk_token_id] for encoding in encodings]


def _reference_encoding(
    model: SparseStaticModel, sentences: list[str], max_length: int | None, query: bool
) -> np.ndarray:
    """Encode densely from the token ids of the `tokenizers` tokenizer."""
    vocab_size = model.embedding.shape[0]
    query_weights = model.embedding.diagonal() ** model.norm_coefficient
    rows = []
    for ids in _reference_tokenize(model, sentences, max_length):
        counts = np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size).astype(np.float64)
        if query:
            rows.append(np.sqrt(counts) * query_weights)
        else:
            summed = np.asarray(model.embedding.T @ counts).ravel()
            length = model.embedding.diagonal() @ counts
            pooled = summed**0.7 / max(length, 1) ** model.length_exponent
            rows.append(pooled * (model.k1 + 1) / (pooled + model.k1))
    return np.vstack(rows)


@pytest.mark.parametrize("max_length", [None, 512, 4])
@pytest.mark.parametrize("method", ["encode_query", "encode_document"])
def test_encode_matches_tokenizers_tokenization(max_length: int | None, method: str) -> None:
    """Test that encoding with the Rust tokenizer matches encoding from the `tokenizers` token ids."""
    tokenizer = Tokenizer.from_file("tests/data/test_tokenizer/tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()
    rng = np.random.default_rng(0)
    codes = scipy.sparse.random(vocab_size, vocab_size, density=5 / vocab_size, format="csr", random_state=rng)
    codes = (codes + scipy.sparse.diags(rng.random(vocab_size) + 0.1)).tocsr()
    model = SparseStaticModel(codes, tokenizer, k1=K1, norm_coefficient=NORM_COEFFICIENT, length_exponent=0.3)
    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "",
        "Héllo wörld, ünïcode and 日本語 and emoji 🙂",
        "repeated repeated repeated words words",
        "a much longer sentence " * 100,
    ]
    out = getattr(model, method)(sentences, max_length=max_length)
    expected = _reference_encoding(model, sentences, max_length, query=method == "encode_query")
    assert np.allclose(out.toarray(), expected, atol=1e-5)


def test_assigning_tokenizer_updates_encoding(mock_sparse_model: SparseStaticModel) -> None:
    """Test that assigning a new tokenizer is used by the next encode."""
    model = copy.deepcopy(mock_sparse_model)
    before = model.encode_query(["word1 word3"]).toarray()
    swapped = json.loads(model.tokenizer.to_str())
    vocab = swapped["model"]["vocab"]
    if isinstance(vocab, dict):
        vocab["word1"], vocab["word3"] = vocab["word3"], vocab["word1"]
    else:
        vocab[1], vocab[3] = [vocab[3][0], vocab[1][1]], [vocab[1][0], vocab[3][1]]
    model.tokenizer = Tokenizer.from_str(json.dumps(swapped))
    after = model.encode_query(["word1 word3"]).toarray()
    assert np.allclose(after, before)
    assert np.allclose(model.encode_query(["word1"]).toarray(), mock_sparse_model.encode_query(["word3"]).toarray())


def test_pickle_drops_rust_backend(mock_sparse_model: SparseStaticModel) -> None:
    """Test that the Rust backend is not pickled and is rebuilt after unpickling."""
    mock_sparse_model.encode_query(["word1"])
    assert mock_sparse_model._rust_backend is not None
    clone = pickle.loads(pickle.dumps(mock_sparse_model))
    assert clone._rust_backend is None
    assert np.allclose(clone.encode_query(["word1"]).toarray(), mock_sparse_model.encode_query(["word1"]).toarray())


def test_unpickling_old_state_drops_removed_caches(mock_sparse_model: SparseStaticModel) -> None:
    """Test that unpickling a state with the caches of older versions drops them."""
    state = mock_sparse_model.__getstate__()
    state.update(_rust_tokenizer=None, _diagonal=np.ones(5), _query_weights=None)
    model = SparseStaticModel.__new__(SparseStaticModel)
    model.__setstate__(state)
    for name in ("_rust_tokenizer", "_diagonal", "_query_weights"):
        assert not hasattr(model, name)
    assert np.allclose(model.encode_query(["word1"]).toarray(), mock_sparse_model.encode_query(["word1"]).toarray())


def test_rust_backend_rebuilds(mock_sparse_model: SparseStaticModel) -> None:
    """Test that the Rust backend is reused, and rebuilt when the codes or the tokenizer are assigned."""
    model = copy.deepcopy(mock_sparse_model)
    backend = model._get_rust_backend()
    assert model._get_rust_backend() is backend
    model.embedding = model.embedding * 2
    assert model._get_rust_backend() is not backend
    backend = model._get_rust_backend()
    model.tokenizer = model.tokenizer
    assert model._get_rust_backend() is not backend


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_encode_shares_codes_with_rust_backend(mock_tokenizer: Tokenizer, dtype: type) -> None:
    """Test that encoding swaps the codes for views of the Rust backend's memory when they are float32."""
    original = csr_matrix(_CODES.astype(dtype))
    model = SparseStaticModel(
        vectors=original,
        tokenizer=mock_tokenizer,
        norm_coefficient=NORM_COEFFICIENT,
        k1=K1,
        length_exponent=LENGTH_EXPONENT,
    )
    expected = model.encode_document(["word1 word2"]).toarray()
    backend = model._get_rust_backend()

    shared = dtype == np.float32
    assert np.shares_memory(model.embedding.data, backend.data) == shared
    assert np.shares_memory(model.embedding.indices, backend.indices) == shared
    assert np.shares_memory(model.embedding.data, original.data) != shared
    assert model.embedding.dtype == dtype
    np.testing.assert_array_equal(model.embedding.toarray(), original.toarray())
    assert model._get_rust_backend() is backend
    np.testing.assert_array_equal(model.encode_document(["word1 word2"]).toarray(), expected)
    with pytest.raises(ValueError, match="read-only"):
        model.embedding.data[0] = 0

    model.tokenizer = model.tokenizer
    rebuilt = model._get_rust_backend()
    assert rebuilt is not backend
    assert np.shares_memory(rebuilt.data, backend.data) == shared
    assert np.shares_memory(rebuilt.indices, backend.indices) == shared


def test_encode_matches_scipy(mock_sparse_model: SparseStaticModel) -> None:
    """Test that the Rust backend encodes as the formula does with scipy."""
    model = mock_sparse_model
    sentences = ["word1 word2 word1", "word3", "", "word2 word2 word2 word4"]
    ids, offsets = model.rust_tokenizer.tokenize(sentences, max_length=model.max_length)
    bag = csr_matrix((np.ones(len(ids), dtype=np.float32), ids, offsets), shape=(len(sentences), model.dim))
    bag.sum_duplicates()

    diagonal = model.embedding.diagonal()
    lengths = np.asarray(bag @ diagonal).ravel()
    norm = np.maximum(lengths, 1) ** -model.length_exponent
    pooled = csr_matrix(bag @ model.embedding).toarray() ** _POOL_EXPONENT * norm[:, None]
    documents = pooled * (model.k1 + 1) / (pooled + model.k1)
    query_weights = np.where(diagonal > 0, diagonal, 1) ** model.norm_coefficient * (diagonal > 0)
    queries = np.sqrt(bag.toarray()) * query_weights

    encoded_documents = model.encode_document(sentences)
    encoded_queries = model.encode_query(sentences)
    assert encoded_documents.has_canonical_format
    assert encoded_queries.has_canonical_format
    assert np.allclose(encoded_documents.toarray(), documents, rtol=1e-6)
    assert np.allclose(encoded_queries.toarray(), queries, rtol=1e-6)


@pytest.mark.parametrize("n_neighbours", [1, 2, 10])
def test_from_static_model(mock_tokenizer: Tokenizer, n_neighbours: int) -> None:
    """Test that each token's code holds itself and its nearest neighbours, weighted by norm."""
    vectors = np.array([[1.0, 0.0], [2.0, 0.2], [0.0, 1.0], [0.3, 3.0], [1.0, 1.2]], dtype=np.float32)
    static = StaticModel(vectors=vectors, tokenizer=mock_tokenizer, base_model_name="base", language=["en"])
    min_similarity, neighbour_weight = 0.4, 0.5
    model = SparseStaticModel.from_static_model(
        static,
        n_neighbours=n_neighbours,
        neighbour_weight=neighbour_weight,
        min_similarity=min_similarity,
        k1=K1,
        norm_coefficient=NORM_COEFFICIENT,
        length_exponent=LENGTH_EXPONENT,
        max_length=7,
    )

    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / norms[:, None]
    cosine = unit @ unit.T
    expected = np.zeros_like(cosine)
    for token in range(len(vectors)):
        others = [other for other in np.argsort(-cosine[token]) if other != token][:n_neighbours]
        expected[token, token] = 1.0
        expected[token, others] = (
            np.maximum(cosine[token, others] - min_similarity, 0) / (1 - min_similarity) * neighbour_weight
        )
    expected *= (norms / np.median(norms))[:, None]

    assert np.allclose(model.embedding.toarray(), expected, atol=1e-6)
    assert model.config.get("codebook") == {
        "n_neighbours": n_neighbours,
        "neighbour_weight": neighbour_weight,
        "min_similarity": min_similarity,
        "norm_scale": pytest.approx(float(np.median(norms))),
    }
    assert (model.k1, model.norm_coefficient, model.length_exponent) == (K1, NORM_COEFFICIENT, LENGTH_EXPONENT)
    assert model.max_length == 7
    assert model.base_model_name == "base"
    assert model.language == ["en"]
    assert model.tokenizer.to_str() == static.tokenizer.to_str()


def test_from_static_model_without_neighbours(mock_tokenizer: Tokenizer) -> None:
    """Test that a minimum similarity of 1 gives each token only itself."""
    vectors = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.3, 3.0], [1.0, 1.2]], dtype=np.float32)
    static = StaticModel(vectors=vectors, tokenizer=mock_tokenizer)
    model = SparseStaticModel.from_static_model(
        static,
        min_similarity=1.0,
        k1=K1,
        norm_coefficient=NORM_COEFFICIENT,
        length_exponent=LENGTH_EXPONENT,
    )

    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(model.embedding.toarray(), np.diag(norms / np.median(norms)))


def test_from_static_model_min_similarity_above_one_raises(mock_tokenizer: Tokenizer) -> None:
    """Test that a minimum similarity above 1 raises."""
    static = StaticModel(vectors=np.eye(5, dtype=np.float32), tokenizer=mock_tokenizer)
    with pytest.raises(ValueError, match="min_similarity must be at most 1"):
        SparseStaticModel.from_static_model(
            static, min_similarity=1.5, k1=K1, norm_coefficient=NORM_COEFFICIENT, length_exponent=LENGTH_EXPONENT
        )


def test_from_static_model_applies_token_mapping_and_weights(mock_tokenizer: Tokenizer) -> None:
    """Test that the codes are built from per-token vectors with the token mapping and weights applied."""
    clusters = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.2]], dtype=np.float32)
    token_mapping = np.array([0, 0, 1, 2, 1])
    weights = np.array([1.0, 2.0, 0.5, 3.0, 1.5], dtype=np.float32)
    mapped = StaticModel(vectors=clusters, tokenizer=mock_tokenizer, token_mapping=token_mapping, weights=weights)
    plain = StaticModel(vectors=clusters[token_mapping] * weights[:, None], tokenizer=mock_tokenizer)
    kwargs: dict[str, Any] = {"k1": K1, "norm_coefficient": NORM_COEFFICIENT, "length_exponent": LENGTH_EXPONENT}

    from_mapped = SparseStaticModel.from_static_model(mapped, **kwargs)
    from_plain = SparseStaticModel.from_static_model(plain, **kwargs)

    assert from_mapped.embedding.shape == (len(mock_tokenizer.get_vocab()),) * 2
    assert np.allclose(from_mapped.embedding.toarray(), from_plain.embedding.toarray())


def test_from_static_model_save_and_load_roundtrip(mock_tokenizer: Tokenizer, tmp_path: Path) -> None:
    """Test that a model built from a static model keeps its codes, codebook config and encodings when saved."""
    vectors = np.array([[1.0, 0.0], [2.0, 0.2], [0.0, 1.0], [0.3, 3.0], [1.0, 1.2]], dtype=np.float32)
    static = StaticModel(vectors=vectors, tokenizer=mock_tokenizer)
    model = SparseStaticModel.from_static_model(
        static, n_neighbours=2, k1=K1, norm_coefficient=NORM_COEFFICIENT, length_exponent=LENGTH_EXPONENT
    )
    model.save_pretrained(tmp_path)
    loaded = SparseStaticModel.from_pretrained(tmp_path)

    sentences = ["word1 word2", "word3 word1 word1"]
    assert np.array_equal(loaded.embedding.toarray(), model.embedding.toarray())
    assert loaded.config.get("codebook") == model.config.get("codebook")
    assert np.array_equal(loaded.encode_document(sentences).toarray(), model.encode_document(sentences).toarray())
    assert np.array_equal(loaded.encode_query(sentences).toarray(), model.encode_query(sentences).toarray())
