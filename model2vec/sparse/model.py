from __future__ import annotations

from model2vec.utils import get_package_extras, importable

_REQUIRED_EXTRA = "sparse"

for extra_dependency in get_package_extras("model2vec", _REQUIRED_EXTRA):
    importable(extra_dependency, _REQUIRED_EXTRA)

import json
import math
import shutil
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from typing import Any, cast

import model2vec_rs
import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from model2vec.base import BaseStaticModel, PathLike
from model2vec.model import StaticModel, _read_only
from model2vec.persistence.persistence import (
    SPARSE_DATA_KEY,
    SPARSE_INDICES_KEY,
    SPARSE_INDPTR_KEY,
    SPARSE_SHAPE_KEY,
)
from model2vec.sparse.codebook import neighbour_codes
from model2vec.types import _UNSET, SparseStaticModelConfig, _UnsetType
from model2vec.utils import SafeOpenProtocol

logger = getLogger(__name__)

_SENTENCE_TRANSFORMERS_MODULE_FILE = Path(__file__).parent.parent / "sentence-transformers" / "sparse_encoder.py"
_SENTENCE_TRANSFORMERS_MODULE_TYPE = f"{_SENTENCE_TRANSFORMERS_MODULE_FILE.stem}.SparseStaticEmbedding"
_SENTENCE_TRANSFORMERS_MODULES = [{"idx": 0, "name": "0", "path": "", "type": _SENTENCE_TRANSFORMERS_MODULE_TYPE}]
_SENTENCE_TRANSFORMERS_CONFIG = {"model_type": "SparseEncoder", "similarity_fn_name": "dot"}
_POOL_EXPONENT = 0.7


class SparseStaticModel(BaseStaticModel[SparseStaticModelConfig]):
    _RUST_CACHES = ("_rust_backend",)
    _rust_backend: tuple[csr_matrix, model2vec_rs.SparseStaticModel] | None
    _embedding: csr_matrix

    def __init__(
        self,
        vectors: csr_matrix | np.ndarray,
        tokenizer: Tokenizer,
        config: SparseStaticModelConfig | None = None,
        base_model_name: str | None = None,
        language: list[str] | None = None,
        max_length: int | None = None,
        *,
        k1: float,
        norm_coefficient: float,
        length_exponent: float,
    ) -> None:
        """Initialize the SparseStaticModel.

        Each token has a sparse code over the tokens of the vocabulary. A document is the summed codes of its tokens
        to the power 0.7, divided by its length to the length exponent, and saturated as BM25 does with b = 0. Its
        length is the sum of its tokens' own code values, so frequent tokens with small codes count for less.
        A query token only activates itself: a query is the square root of its token counts, multiplied by the query
        weight of each token, which is its own code value to the power norm_coefficient.
        Scoring is the dot product of `encode_query` and `encode_document`.

        :param vectors: The sparse code of each token, as a matrix of shape (vocabulary size, vocabulary size).
            The model stores it as a read-only CSR matrix; assign a new matrix to `embedding` to change it.
        :param tokenizer: The tokenizer to use. Stored as a copy.
        :param config: Any metadata config. Stored as a copy, so mutating it afterwards does not affect
            the model, and vice versa.
        :param base_model_name: The used base model name. Used for creating a model card.
        :param language: The language of the model. Used for creating a model card.
        :param max_length: The default maximum sequence length (in tokens) used by `encode` when its own
            `max_length` argument is not passed. Defaults to None, which disables truncation.
        :param k1: The BM25 term frequency saturation of the document weights. Must be positive.
            Written to `config["k1"]`.
        :param norm_coefficient: The power of its own code value that weights a query token.
            Written to `config["norm_coefficient"]`.
        :param length_exponent: The power of the length each document is divided by.
            Written to `config["length_exponent"]`.
        """
        super().__init__(
            tokenizer=tokenizer,
            config=config,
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
        for name in ("_rust_tokenizer", "_diagonal", "_query_weights"):
            state.pop(name, None)
        vars(self).update(state)
        self._embedding = _read_only_csr(self._embedding)
        self._rust_backend = None

    @property
    def embedding(self) -> csr_matrix:
        """The read-only sparse code of each token."""
        return self._embedding

    @embedding.setter
    def embedding(self, value: csr_matrix | np.ndarray) -> None:
        """Validate and store the sparse codes.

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

    @property
    def dim(self) -> int:
        """Get the dimension of the model."""
        return _csr_shape(self.embedding)[1]

    @property
    def embedding_dtype(self) -> str:
        """Get the dtype (precision) of the sparse codes."""
        return np.dtype(self.embedding.dtype).name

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
        """Validate the norm coefficient and update the config.

        :param value: The new norm coefficient.
        """
        _check_finite("norm_coefficient", value)
        self._norm_coefficient = value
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
            tokenizer=self._tokenizer_to_save(),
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
        :param subfolder: The subfolder to load from.
        :param max_length: The default maximum sequence length (in tokens) for `encode`. If not passed, the
            value from the model's config is used, falling back to None if the config does not specify one.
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
            base_model_name=metadata.get("base_model"),
            language=metadata.get("language"),
            max_length=config.get("max_length") if isinstance(max_length, _UnsetType) else max_length,
            k1=k1,
            norm_coefficient=norm_coefficient,
            length_exponent=length_exponent,
        )

    @classmethod
    def from_static_model(
        cls,
        model: StaticModel,
        n_neighbours: int = 15,
        neighbour_weight: float = 1.0,
        min_similarity: float = 0.4,
        k1: float = 0.2,
        norm_coefficient: float = 2.0,
        length_exponent: float = 0.4,
        max_length: int | None = 2048,
    ) -> SparseStaticModel:
        """Build a SparseStaticModel whose latents are the tokens of a static model.

        Each token activates itself and its nearest neighbour tokens by cosine similarity, each valued by its
        rescaled similarity to the token times the token's norm. Norms are divided by the median norm of the
        vocabulary. Token vectors are taken after the model's token mapping and weights are applied.

        :param model: The static model.
        :param n_neighbours: The most neighbours per token.
        :param neighbour_weight: The factor the rescaled similarity of every neighbour is multiplied by.
        :param min_similarity: The cosine similarity below which a neighbour gets weight 0. Similarities above it are
            rescaled to run from 0 at the threshold to 1. If it is 1, each token only activates itself.
        :param k1: The BM25 term frequency saturation of the document weights.
        :param norm_coefficient: The power of its own code value that weights a query token.
        :param length_exponent: The power of the length each document is divided by.
        :param max_length: The default maximum sequence length (in tokens) for `encode`, or None to not truncate.
        :return: A SparseStaticModel.
        """
        token_vectors = model._encode_helper(np.arange(len(model.tokens)))
        codes, norm_scale = neighbour_codes(token_vectors, n_neighbours, neighbour_weight, min_similarity)
        config: SparseStaticModelConfig = {
            "codebook": {
                "n_neighbours": n_neighbours,
                "neighbour_weight": neighbour_weight,
                "min_similarity": min_similarity,
                "norm_scale": norm_scale,
            }
        }
        return cls(
            vectors=codes,
            tokenizer=model.tokenizer,
            config=config,
            base_model_name=model.base_model_name,
            language=model.language,
            max_length=max_length,
            k1=k1,
            norm_coefficient=norm_coefficient,
            length_exponent=length_exponent,
        )

    def encode(self, sentences: str | Sequence[str], *, max_length: int | None | _UnsetType = _UNSET) -> csr_matrix:
        """Encode a list of documents into sparse vectors. This is the same as `encode_document`.

        :param sentences: The list of documents to encode. You can also pass a single document.
        :param max_length: The maximum length of the documents. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :return: The encoded documents as a float32 CSR matrix. If a single document was passed, a 1-row matrix is
            returned.
        """
        return self.encode_document(sentences, max_length=max_length)

    def encode_query(
        self, sentences: str | Sequence[str], *, max_length: int | None | _UnsetType = _UNSET
    ) -> csr_matrix:
        """Encode a list of queries into sparse vectors.

        Query tokens with a query weight of 0, which are tokens whose own code value is 0, are left out.

        :param sentences: The list of queries to encode. You can also pass a single query.
        :param max_length: The maximum length of the queries. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :return: The encoded queries as a float32 CSR matrix. If a single query was passed, a 1-row matrix is returned.
        """
        if isinstance(max_length, _UnsetType):
            max_length = self.max_length
        arrays = self._get_rust_backend().encode_query(
            sentences, max_length=max_length, norm_coefficient=self.norm_coefficient
        )
        return self._to_csr(arrays)

    def encode_document(
        self, sentences: str | Sequence[str], *, max_length: int | None | _UnsetType = _UNSET
    ) -> csr_matrix:
        """Encode a list of documents into sparse vectors.

        :param sentences: The list of documents to encode. You can also pass a single document.
        :param max_length: The maximum length of the documents. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :return: The encoded documents as a float32 CSR matrix. If a single document was passed, a 1-row matrix is
            returned.
        """
        if isinstance(max_length, _UnsetType):
            max_length = self.max_length
        arrays = self._get_rust_backend().encode_document(
            sentences,
            max_length=max_length,
            k1=self.k1,
            length_exponent=self.length_exponent,
            pool_exponent=_POOL_EXPONENT,
        )
        return self._to_csr(arrays)

    def _to_csr(self, arrays: tuple[np.ndarray, np.ndarray, np.ndarray]) -> csr_matrix:
        """Turn the CSR arrays the Rust backend returns into a float32 CSR matrix.

        :param arrays: The `(data, indices, indptr)` arrays, with a row per encoded sentence.
        :return: The CSR matrix.
        """
        data, indices, indptr = arrays
        return csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, self.dim))

    def _get_rust_backend(self) -> model2vec_rs.SparseStaticModel:
        """Get the Rust backend used for encoding, rebuilding it if the codes or tokenizer were assigned.

        Building the backend replaces the arrays of `embedding` with read-only views of the backend's memory when
        the codes are float32.

        :return: The Rust backend.
        """
        cached = self._rust_backend
        if cached is not None and cached[0] is self.embedding:
            return cached[1]
        backend = model2vec_rs.SparseStaticModel.from_arrays(
            self.tokenizer.to_str(),
            np.ascontiguousarray(self.embedding.indptr, dtype=np.int64),
            np.ascontiguousarray(self.embedding.indices, dtype=np.int32),
            np.ascontiguousarray(self.embedding.data, dtype=np.float32),
        )
        if self.embedding.dtype == np.float32:
            self.embedding = csr_matrix(
                (backend.data, backend.indices, self.embedding.indptr), shape=_csr_shape(self.embedding)
            )
        self._rust_backend = (self.embedding, backend)
        return backend

    @property
    def rust_tokenizer(self) -> model2vec_rs.Tokenizer:
        """The tokenizer of the Rust backend, which shares its state with the backend."""
        return self._get_rust_backend().tokenizer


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
