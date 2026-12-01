from __future__ import annotations

from model2vec.utils import get_package_extras, importable

_REQUIRED_EXTRA = "sparse"

for extra_dependency in get_package_extras("model2vec", _REQUIRED_EXTRA):
    importable(extra_dependency, _REQUIRED_EXTRA)

import json
import math
import shutil
from collections.abc import Callable, Sequence
from logging import getLogger
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.sparse import csr_matrix, diags
from tokenizers import Tokenizer

from model2vec.base import _DEFAULT_NORMALIZE, DEFAULT_MAX_LENGTH, BaseStaticModel, PathLike
from model2vec.model import _read_only, _warn_removed_arguments
from model2vec.persistence.persistence import (
    SPARSE_DATA_KEY,
    SPARSE_INDICES_KEY,
    SPARSE_INDPTR_KEY,
    SPARSE_SHAPE_KEY,
)
from model2vec.types import _UNSET, SparseStaticModelConfig, _UnsetType
from model2vec.utils import SafeOpenProtocol

logger = getLogger(__name__)

_SENTENCE_TRANSFORMERS_MODULE_FILE = Path(__file__).parent / "sentence-transformers" / "sparse_encoder.py"
_SENTENCE_TRANSFORMERS_MODULE_TYPE = f"{_SENTENCE_TRANSFORMERS_MODULE_FILE.stem}.SparseStaticEmbedding"
_SENTENCE_TRANSFORMERS_MODULES = [{"idx": 0, "name": "0", "path": "", "type": _SENTENCE_TRANSFORMERS_MODULE_TYPE}]
_SENTENCE_TRANSFORMERS_CONFIG = {"model_type": "SparseEncoder", "similarity_fn_name": "dot"}


class SparseStaticModel(BaseStaticModel[SparseStaticModelConfig]):
    _embedding: csr_matrix
    _query_weights: np.ndarray | None

    def __init__(
        self,
        vectors: csr_matrix | np.ndarray,
        tokenizer: Tokenizer,
        config: SparseStaticModelConfig | None = None,
        normalize: bool = _DEFAULT_NORMALIZE,
        base_model_name: str | None = None,
        language: list[str] | None = None,
        max_length: int | None = DEFAULT_MAX_LENGTH,
        *,
        k1: float,
        norm_coefficient: float,
        length_exponent: float,
    ) -> None:
        """Initialize the SparseStaticModel.

        Each token has a sparse code over the tokens of the vocabulary. A document is the square root of the summed
        codes of its tokens, divided by its token count to the length exponent, and saturated as BM25 does with b = 0.
        A query token only activates itself: a query is the square root of its token counts, multiplied by the query
        weight of each token, which is its own code value to the power norm_coefficient.
        Scoring is the dot product of `encode_query` and `encode_document`.

        :param vectors: The sparse code of each token, as a matrix of shape (vocabulary size, vocabulary size).
            The model stores it as a read-only CSR matrix; assign a new matrix to `embedding` to change it.
        :param tokenizer: The tokenizer to use. Stored as a copy.
        :param config: Any metadata config. Stored as a copy, so mutating it afterwards does not affect
            the model, and vice versa.
        :param normalize: Whether to normalize the embeddings. Defaults to False. This value is authoritative:
            it is written to `config["normalize"]`, and any conflicting value already in `config` is overridden.
        :param base_model_name: The used base model name. Used for creating a model card.
        :param language: The language of the model. Used for creating a model card.
        :param max_length: The default maximum sequence length (in tokens) used by `encode` when its own
            `max_length` argument is not passed. Defaults to 512; pass None to disable truncation.
        :param k1: The BM25 term frequency saturation of the document weights. Must be positive.
            Written to `config["k1"]`.
        :param norm_coefficient: The power of its own code value that weights a query token.
            Written to `config["norm_coefficient"]`.
        :param length_exponent: The power of the token count each document is divided by.
            Written to `config["length_exponent"]`.
        """
        super().__init__(
            tokenizer=tokenizer,
            config=config,
            normalize=normalize,
            base_model_name=base_model_name,
            language=language,
            max_length=max_length,
        )
        self.embedding = vectors
        self.k1 = k1
        self.norm_coefficient = norm_coefficient
        self.length_exponent = length_exponent

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the state from pickling, keeping the sparse codes read-only."""
        vars(self).update(state)
        self._embedding = _read_only_csr(self._embedding)
        self._query_weights = None

    @property
    def embedding(self) -> csr_matrix:
        """The read-only sparse code of each token."""
        return self._embedding

    @embedding.setter
    def embedding(self, value: csr_matrix | np.ndarray) -> None:
        """Validate and store the sparse codes, and reset the query weights.

        :param value: The sparse code of each token.
        :raises ValueError: If the matrix is not square, does not have a row per token, or contains negative or
            non-finite values.
        """
        codes = csr_matrix(value)
        n_rows, n_cols = _csr_shape(codes)
        if n_rows != n_cols:
            raise ValueError(
                f"The sparse codes must be square, with one latent per token, but got shape {(n_rows, n_cols)}."
            )
        if n_rows != len(self.tokens):
            raise ValueError(f"Number of tokens ({len(self.tokens)}) does not match number of vectors ({n_rows}).")
        if not np.isfinite(codes.data).all():
            raise ValueError("The sparse codes must be finite.")
        if codes.nnz and codes.data.min() < 0:
            raise ValueError("The sparse codes must be non-negative.")
        if not codes.has_canonical_format:
            codes = codes.copy()
            codes.sum_duplicates()
        self._embedding = _read_only_csr(codes)
        self._query_weights = None

    @property
    def dim(self) -> int:
        """Get the dimension of the model."""
        return _csr_shape(self.embedding)[1]

    @property
    def embedding_dtype(self) -> str:
        """Get the dtype (precision) of the sparse codes."""
        return np.dtype(self.embedding.dtype).name

    @property
    def _dtype(self) -> np.dtype:
        """Get the floating point dtype of the encoded vectors."""
        return np.result_type(self.embedding.dtype, np.float32)

    @property
    def query_weights(self) -> np.ndarray:
        """Get the query weight of each token: its own code value to the power norm_coefficient, or 0 if that is 0."""
        if self._query_weights is None:
            diagonal = self.embedding.diagonal().astype(self._dtype)
            weights = np.zeros_like(diagonal)
            positive = diagonal > 0
            weights[positive] = diagonal[positive] ** self.norm_coefficient
            weights.setflags(write=False)
            self._query_weights = weights
        return self._query_weights

    @property
    def k1(self) -> float:
        """Get the k1 value."""
        return self._k1

    @k1.setter
    def k1(self, value: float) -> None:
        """Validate k1 and update the config.

        :param value: The new k1 value.
        :raises ValueError: If k1 is not positive and finite.
        """
        _check_finite("k1", value)
        if not value > 0:
            raise ValueError(f"k1 must be positive, but got {value}.")
        self._k1 = value
        self._update_config("k1", value)

    @property
    def norm_coefficient(self) -> float:
        """Get the norm coefficient."""
        return self._norm_coefficient

    @norm_coefficient.setter
    def norm_coefficient(self, value: float) -> None:
        """Validate the norm coefficient, update the config and reset the query weights.

        :param value: The new norm coefficient.
        """
        _check_finite("norm_coefficient", value)
        self._norm_coefficient = value
        self._query_weights = None
        self._update_config("norm_coefficient", value)

    @property
    def length_exponent(self) -> float:
        """Get the length exponent."""
        return self._length_exponent

    @length_exponent.setter
    def length_exponent(self, value: float) -> None:
        """Validate the length exponent and update the config.

        :param value: The new length exponent.
        """
        _check_finite("length_exponent", value)
        self._length_exponent = value
        self._update_config("length_exponent", value)

    def save_pretrained(self, path: PathLike, model_name: str | None = None, subfolder: str | None = None) -> None:
        """Save the pretrained sparse model.

        The sparse matrix is stored in `model.safetensors` as CSR arrays: `embeddings.indptr`, an int64 array of
        shape (rows + 1,), `embeddings.indices`, an int32 array of column indices of shape (nnz,), and
        `embeddings.data`, an array of values of shape (nnz,). The shape of the matrix is stored in the
        safetensors header as `embeddings.shape`.
        The folder also contains `modules.json` and `config_sentence_transformers.json`, so that it can be loaded
        as a Sentence Transformers `SparseEncoder`.

        :param path: The path to save to.
        :param model_name: The model name to use in the Model Card.
        :param subfolder: The subfolder to save to.
        """
        self._save(Path(path), model_name=model_name, subfolder=subfolder, sentence_transformers_files=True)

    def _save(
        self,
        path: Path,
        *,
        model_name: str | None = None,
        subfolder: str | None = None,
        sentence_transformers_files: bool,
    ) -> None:
        """Save the sparse model, with or without the model card and the Sentence Transformers files.

        :param path: The path to save to.
        :param model_name: The model name to use in the Model Card.
        :param subfolder: The subfolder to save to.
        :param sentence_transformers_files: Whether to write the model card, `modules.json`,
            `config_sentence_transformers.json` and the source file of the Sentence Transformers module.
        """
        from model2vec.persistence import save_folder

        tensors, tensor_metadata = _sparse_to_tensors(self.embedding)
        config = {**self.config, "embedding_dtype": self.embedding_dtype}

        save_folder(
            folder_path=path,
            tensors=tensors,
            tokenizer=self.tokenizer,
            config=config,
            modules=_SENTENCE_TRANSFORMERS_MODULES if sentence_transformers_files else None,
            create_model_card=sentence_transformers_files,
            subfolder=subfolder,
            tensor_metadata=tensor_metadata,
            sentence_transformers_config=_SENTENCE_TRANSFORMERS_CONFIG if sentence_transformers_files else None,
            base_model_name=self.base_model_name,
            language=self.language,
            model_name=model_name,
            template_path="sparse_model_card_template.md",
            tags=["embeddings", "static-embeddings", "sparse", "sentence-transformers", "sparse-encoder"],
        )
        if sentence_transformers_files:
            folder = path / subfolder if subfolder else path
            shutil.copyfile(_SENTENCE_TRANSFORMERS_MODULE_FILE, folder / _SENTENCE_TRANSFORMERS_MODULE_FILE.name)

    @classmethod
    def from_pretrained(
        cls,
        path: PathLike,
        token: str | None = None,
        normalize: bool | None = None,
        subfolder: str | None = None,
        max_length: int | None | _UnsetType = _UNSET,
        force_download: bool = True,
        k1: float | None = None,
        norm_coefficient: float | None = None,
        length_exponent: float | None = None,
    ) -> SparseStaticModel:
        """Load a SparseStaticModel from a local path or huggingface hub path.

        NOTE: if you load a private model from the huggingface hub, you need to pass a token.

        :param path: The path to load your sparse model from.
        :param token: The huggingface token to use.
        :param normalize: Whether to normalize the embeddings. If not passed, the value from the model's config
            is used, falling back to False if the config does not specify one.
        :param subfolder: The subfolder to load from.
        :param max_length: The default maximum sequence length (in tokens) for `encode`. If not passed, the
            value from the model's config is used, falling back to 512 if the config does not specify one.
            Pass None to disable truncation.
        :param force_download: Whether to force the download of the model. If False, the model is only downloaded if it is not
            already present in the cache.
        :param k1: The k1 parameter. If not passed, the value from the model's config is used.
        :param norm_coefficient: The norm coefficient. If not passed, the value from the model's config is used.
        :param length_exponent: The length exponent. If not passed, the value from the model's config is used.
        :return: A SparseStaticModel.
        :raises ValueError: If `k1`, `norm_coefficient` or `length_exponent` is neither passed nor present in the
            config.
        """
        from model2vec.persistence import load_folder

        tensor_file, _, tokenizer, config, metadata = load_folder(
            folder_or_repo_path=path, subfolder=subfolder, token=token, force_download=force_download
        )
        embeddings = _tensors_to_sparse(tensor_file)

        k1 = k1 if k1 is not None else config.get("k1")
        norm_coefficient = norm_coefficient if norm_coefficient is not None else config.get("norm_coefficient")
        length_exponent = length_exponent if length_exponent is not None else config.get("length_exponent")
        if k1 is None or norm_coefficient is None or length_exponent is None:
            raise ValueError(
                "`k1`, `norm_coefficient` and `length_exponent` must be present in the model's config, or passed to "
                "`from_pretrained`."
            )

        return cls(
            vectors=embeddings,
            tokenizer=tokenizer,
            config=cast(SparseStaticModelConfig, config),
            normalize=normalize if normalize is not None else config.get("normalize", _DEFAULT_NORMALIZE),
            base_model_name=metadata.get("base_model"),
            language=metadata.get("language"),
            max_length=config.get("max_length", DEFAULT_MAX_LENGTH)
            if isinstance(max_length, _UnsetType)
            else max_length,
            k1=k1,
            norm_coefficient=norm_coefficient,
            length_exponent=length_exponent,
        )

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of documents into sparse vectors. This is the same as `encode_document`.

        :param sentences: The list of documents to encode. You can also pass a single document.
        :param max_length: The maximum length of the documents. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param **kwargs: Any additional arguments. These are ignored. The removed `batch_size`,
            `show_progress_bar`, `use_multiprocessing` and `multiprocessing_threshold` raise a DeprecationWarning.
        :return: The encoded documents as a CSR matrix. If a single document was passed, a 1-row matrix is returned.
        """
        _warn_removed_arguments(kwargs)
        return self._encode_sparse(
            sentences, batch_fn=self._encode_document_batch, max_length=max_length, normalize=normalize
        )

    def encode_query(
        self,
        sentences: str | Sequence[str],
        *,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of queries into sparse vectors.

        Query tokens with a query weight of 0, which are tokens whose own code value is 0, are left out.

        :param sentences: The list of queries to encode. You can also pass a single query.
        :param max_length: The maximum length of the queries. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param **kwargs: Any additional arguments. These are ignored. The removed `batch_size`,
            `show_progress_bar`, `use_multiprocessing` and `multiprocessing_threshold` raise a DeprecationWarning.
        :return: The encoded queries as a CSR matrix. If a single query was passed, a 1-row matrix is returned.
        """
        _warn_removed_arguments(kwargs)
        return self._encode_sparse(
            sentences, batch_fn=self._encode_query_batch, max_length=max_length, normalize=normalize
        )

    def encode_document(
        self,
        sentences: str | Sequence[str],
        *,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of documents into sparse vectors.

        :param sentences: The list of documents to encode. You can also pass a single document.
        :param max_length: The maximum length of the documents. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param **kwargs: Any additional arguments. These are ignored. The removed `batch_size`,
            `show_progress_bar`, `use_multiprocessing` and `multiprocessing_threshold` raise a DeprecationWarning.
        :return: The encoded documents as a CSR matrix. If a single document was passed, a 1-row matrix is returned.
        """
        _warn_removed_arguments(kwargs)
        return self._encode_sparse(
            sentences, batch_fn=self._encode_document_batch, max_length=max_length, normalize=normalize
        )

    def _encode_sparse(
        self,
        sentences: str | Sequence[str],
        *,
        batch_fn: Callable[[list[list[int]], bool], csr_matrix],
        max_length: int | None | _UnsetType,
        normalize: bool | None,
    ) -> csr_matrix:
        """Resolve defaults, tokenize, and encode the token ids with `batch_fn`.

        :param sentences: The sentences to encode.
        :param batch_fn: The function that encodes the token ids.
        :param max_length: The maximum length of the sentences. If unset, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting vectors. If None, the model's `normalize` is used.
        :return: The encoded sentences as a CSR matrix. If a single sentence was passed, a 1-row matrix is returned.
        """
        if isinstance(max_length, _UnsetType):
            max_length = self.max_length
        if normalize is None:
            normalize = self.normalize

        was_single = isinstance(sentences, str)
        sentence_list: list[str] = [sentences] if isinstance(sentences, str) else list(sentences)
        if not sentence_list:
            return csr_matrix((0, self.dim), dtype=self._dtype)

        out = batch_fn(self._tokenize_truncated(sentence_list, max_length), normalize)
        if was_single:
            return out[0]
        return out

    def _bag(self, ids: list[list[int]]) -> tuple[csr_matrix, np.ndarray]:
        """Turn token ids into a bag of token counts, and the token count of each sentence."""
        lengths = np.array([len(x) for x in ids], dtype=np.int64)
        rows = np.repeat(np.arange(len(ids)), lengths)
        cols = np.concatenate([np.asarray(x, dtype=np.int64) for x in ids])
        bag = csr_matrix(
            (np.ones(len(cols), dtype=self._dtype), (rows, cols)), shape=(len(ids), _csr_shape(self.embedding)[0])
        )
        return bag, lengths

    def saturate(self, weights: csr_matrix) -> csr_matrix:
        """Saturate encoded weights as BM25 does with b = 0: w (k1 + 1) / (w + k1).

        :param weights: Encoded weights.
        :return: The saturated weights.
        """
        out = weights.copy()
        out.data = weights.data * (self.k1 + 1) / (weights.data + self.k1)
        return out

    def _encode_document_batch(self, ids: list[list[int]], normalize: bool) -> csr_matrix:
        """Encode the token ids of a batch of documents into sparse vectors.

        :param ids: The token ids of each document.
        :param normalize: Whether to normalize the resulting vectors.
        :return: The encoded documents as a CSR matrix.
        """
        bag, lengths = self._bag(ids)
        length_norm = diags(np.maximum(lengths, 1).astype(self._dtype) ** -self.length_exponent)
        summed = csr_matrix(bag @ self.embedding)
        summed.data = np.sqrt(summed.data)
        pooled = csr_matrix(length_norm @ summed)
        return _maybe_normalize(self.saturate(pooled), normalize)

    def _encode_query_batch(self, ids: list[list[int]], normalize: bool) -> csr_matrix:
        """Encode the token ids of a batch of queries into sparse vectors.

        :param ids: The token ids of each query.
        :param normalize: Whether to normalize the resulting vectors.
        :return: The encoded queries as a CSR matrix.
        """
        bag, _ = self._bag(ids)
        bag.data = np.sqrt(bag.data) * self.query_weights[bag.indices]
        bag.eliminate_zeros()
        return _maybe_normalize(bag, normalize)


def _check_finite(name: str, value: float) -> None:
    """Raise if a parameter is NaN or infinite.

    :param name: The name of the parameter.
    :param value: The value of the parameter.
    :raises ValueError: If the value is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, but got {value}.")


def _csr_shape(matrix: csr_matrix) -> tuple[int, int]:
    """Get the shape of a CSR matrix."""
    return cast(tuple[int, int], matrix.shape)


def _read_only_csr(matrix: csr_matrix) -> csr_matrix:
    """Return a CSR matrix that shares the arrays of `matrix` through read-only views."""
    frozen = csr_matrix(matrix)
    frozen.data = _read_only(frozen.data)
    frozen.indices = _read_only(frozen.indices)
    frozen.indptr = _read_only(frozen.indptr)
    return frozen


def _maybe_normalize(matrix: csr_matrix, normalize: bool) -> csr_matrix:
    """L2-normalize the rows of a sparse matrix if `normalize` is True; all-zero rows stay zero."""
    if not normalize:
        return matrix
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return csr_matrix(diags(1.0 / norms) @ matrix)


def _sparse_to_tensors(matrix: csr_matrix) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Convert a canonical CSR matrix to safetensors-compatible CSR arrays and header metadata."""
    tensors: dict[str, np.ndarray] = {
        SPARSE_INDPTR_KEY: np.ascontiguousarray(matrix.indptr, dtype=np.int64),
        SPARSE_INDICES_KEY: np.ascontiguousarray(matrix.indices, dtype=np.int32),
        SPARSE_DATA_KEY: np.ascontiguousarray(matrix.data),
    }
    return tensors, {SPARSE_SHAPE_KEY: json.dumps([int(dim) for dim in _csr_shape(matrix)])}


def _tensors_to_sparse(tensor_file: SafeOpenProtocol) -> csr_matrix:
    """Read a sparse matrix stored with `_sparse_to_tensors` from an opened safetensors file."""
    header = tensor_file.metadata() or {}
    try:
        indptr = tensor_file.get_tensor(SPARSE_INDPTR_KEY)
        indices = tensor_file.get_tensor(SPARSE_INDICES_KEY)
        data = tensor_file.get_tensor(SPARSE_DATA_KEY)
        shape = json.loads(header[SPARSE_SHAPE_KEY])
    except Exception as e:
        # Bare except because safetensors does not export its own errors.
        raise ValueError(
            f"Could not find a sparse matrix in `model.safetensors`. Expected tensors `{SPARSE_INDPTR_KEY}`, "
            f"`{SPARSE_INDICES_KEY}` and `{SPARSE_DATA_KEY}`, and `{SPARSE_SHAPE_KEY}` in the header. "
            "Is this a dense model? Use `StaticModel` instead."
        ) from e
    return csr_matrix((data, indices, indptr), shape=tuple(shape))
