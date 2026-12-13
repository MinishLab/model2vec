from __future__ import annotations

from typing import Any, TypedDict


class _UnsetType:
    pass


_UNSET = _UnsetType()


class BaseStaticModelConfig(TypedDict, total=False):
    """The metadata config shared by dense and sparse model2vec models, e.g. in `config.json`."""

    max_length: int | None
    model_type: str
    architectures: list[str]
    tokenizer_name: str
    apply_pca: int | float | str | None
    sif_coefficient: float | None
    hidden_dim: int
    seq_length: int
    pooling: str
    embedding_dtype: str
    vocabulary_quantization: int
    head_config: dict[str, Any]


class StaticModelConfig(BaseStaticModelConfig, total=False):
    """The metadata config stored alongside a model2vec model, e.g. in `config.json`."""

    normalize: bool


class CodebookConfig(TypedDict):
    """The settings a sparse model's codes were built from a static model with."""

    n_neighbours: int
    neighbour_weight: float
    min_similarity: float
    norm_scale: float


class SparseStaticModelConfig(BaseStaticModelConfig, total=False):
    """The metadata config stored alongside a sparse model2vec model."""

    k1: float
    norm_coefficient: float
    length_exponent: float
    codebook: CodebookConfig
