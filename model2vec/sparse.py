from __future__ import annotations

from model2vec.utils import get_package_extras, importable

_REQUIRED_EXTRA = "sparse"

for extra_dependency in get_package_extras("model2vec", _REQUIRED_EXTRA):
    importable(extra_dependency, _REQUIRED_EXTRA)

import json
from collections.abc import Callable, Sequence
from logging import getLogger
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.sparse import csr_matrix, diags, vstack
from tokenizers import Tokenizer

from model2vec.model import _DEFAULT_NORMALIZE, DEFAULT_MAX_LENGTH, PathLike, StaticModel
from model2vec.persistence.persistence import (
    SPARSE_DATA_KEY,
    SPARSE_INDICES_KEY,
    SPARSE_INDPTR_KEY,
    SPARSE_SHAPE_KEY,
)
from model2vec.types import _UNSET, SparseStaticModelConfig, _UnsetType
from model2vec.utils import SafeOpenProtocol

logger = getLogger(__name__)


class SparseStaticModel(StaticModel[SparseStaticModelConfig]):
    def __init__(
        self,
        vectors: csr_matrix,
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

        :param vectors: The sparse code of each token, as a CSR matrix of shape (vocabulary size, vocabulary size).
        :param tokenizer: The Transformers tokenizer to use.
        :param config: Any metadata config. Stored as a copy, so mutating it afterwards does not affect
            the model, and vice versa.
        :param normalize: Whether to normalize the embeddings. Defaults to False. This value is authoritative:
            it is written to `config["normalize"]`, and any conflicting value already in `config` is overridden.
        :param base_model_name: The used base model name. Used for creating a model card.
        :param language: The language of the model. Used for creating a model card.
        :param max_length: The default maximum sequence length (in tokens) used by `encode` when its own
            `max_length` argument is not passed. Defaults to 512; pass None to disable truncation.
        :param k1: The BM25 term frequency saturation of the document weights. Written to `config["k1"]`.
        :param norm_coefficient: The power of its own code value that weights a query token.
            Written to `config["norm_coefficient"]`.
        :param length_exponent: The power of the token count each document is divided by.
            Written to `config["length_exponent"]`.
        """
        super().__init__(
            vectors=cast(np.ndarray, vectors),
            tokenizer=tokenizer,
            config=config,
            normalize=normalize,
            base_model_name=base_model_name,
            language=language,
            weights=None,
            token_mapping=None,
            max_length=max_length,
        )
        self.k1 = k1
        self.norm_coefficient = norm_coefficient
        self.length_exponent = length_exponent

    @property  # type: ignore[override]
    def embedding(self) -> csr_matrix:
        """Get the sparse code of each token."""
        return self._embedding

    @embedding.setter
    def embedding(self, value: csr_matrix) -> None:
        """Validate and store the sparse codes, and reset the query weights.

        :param value: The sparse code of each token.
        :raises ValueError: If the matrix is not square, or contains negative or non-finite values.
        """
        codes = csr_matrix(value)
        if codes.shape[0] != codes.shape[1]:
            raise ValueError(
                f"The sparse codes must be square, with one latent per token, but got shape {codes.shape}."
            )
        if not np.isfinite(codes.data).all():
            raise ValueError("The sparse codes must be finite.")
        if codes.nnz and codes.data.min() < 0:
            raise ValueError("The sparse codes must be non-negative.")
        self._embedding = codes
        self._query_weights: np.ndarray | None = None

    @property
    def codes(self) -> csr_matrix:
        """Get the sparse code of each token."""
        return self.embedding

    @property
    def _dtype(self) -> np.dtype:
        """Get the floating point dtype of the encoded vectors."""
        return np.result_type(self.codes.dtype, np.float32)

    @property
    def query_weights(self) -> np.ndarray:
        """Get the query weight of each token: its own code value to the power norm_coefficient, or 0 if that is 0."""
        if self._query_weights is None:
            diagonal = self.codes.diagonal().astype(self._dtype)
            weights = np.zeros_like(diagonal)
            positive = diagonal > 0
            weights[positive] = diagonal[positive] ** self.norm_coefficient
            self._query_weights = weights
        return self._query_weights

    @property
    def k1(self) -> float:
        """Get the k1 value."""
        return self._k1

    @k1.setter
    def k1(self, value: float) -> None:
        """Update the config."""
        self._k1 = value
        self._update_config("k1", value)

    @property
    def norm_coefficient(self) -> float:
        """Get the norm coefficient."""
        return self._norm_coefficient

    @norm_coefficient.setter
    def norm_coefficient(self, value: float) -> None:
        """Update the config and reset the query weights."""
        self._norm_coefficient = value
        self._query_weights = None
        self._update_config("norm_coefficient", value)

    @property
    def length_exponent(self) -> float:
        """Get the length exponent."""
        return self._length_exponent

    @length_exponent.setter
    def length_exponent(self, value: float) -> None:
        """Update the config."""
        self._length_exponent = value
        self._update_config("length_exponent", value)

    def _update_config(self, key: str, value: float) -> None:
        """Write a value to the config, warning if it conflicts with the value already there."""
        config = cast(dict[str, Any], self.config)
        config_value = config.get(key)
        if config_value is not None and value != config_value:
            logger.warning(
                f"Set {key} to `{value}`, which does not match config value `{config_value}`. Updating config."
            )
        config[key] = value

    def save_pretrained(self, path: PathLike, model_name: str | None = None, subfolder: str | None = None) -> None:
        """Save the pretrained sparse model.

        The sparse matrix is stored in `model.safetensors` as CSR arrays: `embeddings.indptr`, an int64 array of
        shape (rows + 1,), `embeddings.indices`, an int32 array of column indices of shape (nnz,), and
        `embeddings.data`, an array of values of shape (nnz,). The shape of the matrix is stored in the
        safetensors header.

        :param path: The path to save to.
        :param model_name: The model name to use in the Model Card.
        :param subfolder: The subfolder to save to.
        """
        from model2vec.persistence import save_folder

        tensors, tensor_metadata = _sparse_to_tensors(self.codes)
        config = {**self.config, "embedding_dtype": np.dtype(self.codes.dtype).name}

        save_folder(
            folder_path=Path(path),
            tensors=tensors,
            tokenizer=self.tokenizer,
            config=config,
            subfolder=subfolder,
            tensor_metadata=tensor_metadata,
            base_model_name=self.base_model_name,
            language=self.language,
            model_name=model_name,
            template_path="sparse_model_card_template.md",
            tags=["embeddings", "static-embeddings", "sparse"],
        )

    @classmethod
    def from_pretrained(  # type: ignore[override]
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

    def encode(  # type: ignore[override]
        self,
        sentences: Sequence[str],
        *,
        show_progress_bar: bool = False,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        batch_size: int = 1024,
        use_multiprocessing: bool = True,
        multiprocessing_threshold: int = 10_000,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of documents into saturated sparse weights, which depend on no corpus statistics.

        :param sentences: The list of sentences to encode. You can also pass a single sentence.
        :param show_progress_bar: Whether to show the progress bar.
        :param max_length: The maximum length of the sentences. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param batch_size: The batch size to use.
        :param use_multiprocessing: Whether to use multiprocessing.
            By default, this is enabled for inputs > multiprocessing_threshold sentences and disabled otherwise.
        :param multiprocessing_threshold: The threshold in number of sentences for using multiprocessing.
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The encoded sentences as a CSR matrix. If a single sentence was passed, a 1-row matrix is returned.
        """
        return self._encode_sparse(
            sentences,
            batch_fn=self._encode_batch,
            show_progress_bar=show_progress_bar,
            max_length=max_length,
            normalize=normalize,
            batch_size=batch_size,
            use_multiprocessing=use_multiprocessing,
            multiprocessing_threshold=multiprocessing_threshold,
        )

    def encode_query(
        self,
        sentences: Sequence[str],
        *,
        show_progress_bar: bool = False,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        batch_size: int = 1024,
        use_multiprocessing: bool = True,
        multiprocessing_threshold: int = 10_000,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of queries into sparse vectors.

        :param sentences: The list of queries to encode. You can also pass a single query.
        :param show_progress_bar: Whether to show the progress bar.
        :param max_length: The maximum length of the queries. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param batch_size: The batch size to use.
        :param use_multiprocessing: Whether to use multiprocessing.
            By default, this is enabled for inputs > multiprocessing_threshold sentences and disabled otherwise.
        :param multiprocessing_threshold: The threshold in number of sentences for using multiprocessing.
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The encoded queries as a CSR matrix. If a single query was passed, a 1-row matrix is returned.
        """
        return self._encode_sparse(
            sentences,
            batch_fn=self._encode_query_batch,
            show_progress_bar=show_progress_bar,
            max_length=max_length,
            normalize=normalize,
            batch_size=batch_size,
            use_multiprocessing=use_multiprocessing,
            multiprocessing_threshold=multiprocessing_threshold,
        )

    def encode_document(
        self,
        sentences: Sequence[str],
        *,
        show_progress_bar: bool = False,
        max_length: int | None | _UnsetType = _UNSET,
        normalize: bool | None = None,
        batch_size: int = 1024,
        use_multiprocessing: bool = True,
        multiprocessing_threshold: int = 10_000,
        **kwargs: Any,
    ) -> csr_matrix:
        """Encode a list of documents into sparse vectors.

        :param sentences: The list of documents to encode. You can also pass a single document.
        :param show_progress_bar: Whether to show the progress bar.
        :param max_length: The maximum length of the documents. Any tokens beyond this length will be truncated.
            If this is None, no truncation is done. If not passed, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting embeddings. If not passed, the model's `normalize`
            setting is used.
        :param batch_size: The batch size to use.
        :param use_multiprocessing: Whether to use multiprocessing.
            By default, this is enabled for inputs > multiprocessing_threshold sentences and disabled otherwise.
        :param multiprocessing_threshold: The threshold in number of sentences for using multiprocessing.
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The encoded documents as a CSR matrix. If a single document was passed, a 1-row matrix is returned.
        """
        return self.encode(
            sentences,
            show_progress_bar=show_progress_bar,
            max_length=max_length,
            normalize=normalize,
            batch_size=batch_size,
            use_multiprocessing=use_multiprocessing,
            multiprocessing_threshold=multiprocessing_threshold,
        )

    def encode_as_sequence(  # type: ignore[override]
        self, sentences: str | list[str], **kwargs: Any
    ) -> list[np.ndarray] | np.ndarray:
        """Not supported for sparse models.

        :param sentences: The sentences to encode.
        :param **kwargs: Any additional arguments.
        :return: Never returns.
        :raises NotImplementedError: Always.
        """
        raise NotImplementedError("encode_as_sequence is not supported for SparseStaticModel.")

    def _encode_sparse(
        self,
        sentences: Sequence[str],
        *,
        batch_fn: Callable[[Sequence[str], bool], csr_matrix],
        show_progress_bar: bool,
        max_length: int | None | _UnsetType,
        normalize: bool | None,
        batch_size: int,
        use_multiprocessing: bool,
        multiprocessing_threshold: int,
    ) -> csr_matrix:
        """Resolve defaults, dispatch the batches to `batch_fn`, and stack the results.

        :param sentences: The sentences to encode.
        :param batch_fn: The function that encodes a single batch.
        :param show_progress_bar: Whether to show the progress bar.
        :param max_length: The maximum length of the sentences. If unset, the model's `max_length` is used.
        :param normalize: Whether to normalize the resulting vectors. If None, the model's `normalize` is used.
        :param batch_size: The batch size to use.
        :param use_multiprocessing: Whether to use multiprocessing.
        :param multiprocessing_threshold: The threshold in number of sentences for using multiprocessing.
        :return: The encoded sentences as a CSR matrix. If a single sentence was passed, a 1-row matrix is returned.
        """
        if isinstance(max_length, _UnsetType):
            max_length = self.max_length
        if normalize is None:
            normalize = self.normalize

        results, was_single = self._encode_dispatch(
            sentences,
            max_length=max_length,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            use_multiprocessing=use_multiprocessing,
            multiprocessing_threshold=multiprocessing_threshold,
            batch_fn=batch_fn,
            batch_args=(normalize,),
        )
        out = vstack(results, format="csr") if results else csr_matrix((0, self.dim), dtype=self._dtype)

        if was_single:
            return out[0]
        return out

    def _bag(self, sentences: Sequence[str]) -> tuple[csr_matrix, np.ndarray]:
        """Tokenize sentences into a bag of token counts, and their token counts."""
        ids = self.tokenize(sentences)
        lengths = np.array([len(x) for x in ids], dtype=np.int64)
        rows = np.repeat(np.arange(len(ids)), lengths)
        cols = np.concatenate([np.asarray(x, dtype=np.int64) for x in ids]) if ids else np.zeros(0, np.int64)
        bag = csr_matrix((np.ones(len(cols), dtype=self._dtype), (rows, cols)), shape=(len(ids), self.codes.shape[0]))
        return bag, lengths

    def saturate(self, weights: csr_matrix) -> csr_matrix:
        """Saturate encoded weights as BM25 does with b = 0: w (k1 + 1) / (w + k1).

        :param weights: Encoded weights.
        :return: The saturated weights.
        """
        out = weights.copy()
        out.data = weights.data * (self.k1 + 1) / (weights.data + self.k1)
        return out

    def _encode_batch(self, sentences: Sequence[str], normalize: bool) -> csr_matrix:  # type: ignore[override]
        """Encode a batch of documents into sparse vectors.

        :param sentences: The documents to encode.
        :param normalize: Whether to normalize the resulting vectors.
        :return: The encoded documents as a CSR matrix.
        """
        bag, lengths = self._bag(sentences)
        length_norm = diags(np.maximum(lengths, 1).astype(self._dtype) ** -self.length_exponent)
        pooled = (length_norm @ (bag @ self.codes).sqrt()).tocsr()
        return _maybe_normalize(self.saturate(pooled), normalize)

    def _encode_query_batch(self, sentences: Sequence[str], normalize: bool) -> csr_matrix:
        """Encode a batch of queries into sparse vectors.

        :param sentences: The queries to encode.
        :param normalize: Whether to normalize the resulting vectors.
        :return: The encoded queries as a CSR matrix.
        """
        bag, _ = self._bag(sentences)
        bag.data = np.sqrt(bag.data) * self.query_weights[bag.indices]
        bag.eliminate_zeros()
        return _maybe_normalize(bag, normalize)


def _maybe_normalize(matrix: csr_matrix, normalize: bool) -> csr_matrix:
    """L2-normalize the rows of a sparse matrix if `normalize` is True; all-zero rows stay zero."""
    if not normalize:
        return matrix
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return csr_matrix(diags(1.0 / norms) @ matrix)


def _sparse_to_tensors(matrix: csr_matrix) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Convert a sparse matrix to safetensors-compatible CSR arrays and header metadata."""
    csr = csr_matrix(matrix, copy=True)
    csr.sum_duplicates()
    tensors: dict[str, np.ndarray] = {
        SPARSE_INDPTR_KEY: np.ascontiguousarray(csr.indptr, dtype=np.int64),
        SPARSE_INDICES_KEY: np.ascontiguousarray(csr.indices, dtype=np.int32),
        SPARSE_DATA_KEY: np.ascontiguousarray(csr.data),
    }
    return tensors, {SPARSE_SHAPE_KEY: json.dumps([int(dim) for dim in csr.shape])}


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
