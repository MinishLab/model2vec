from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, cast

import huggingface_hub
import numpy as np
import safetensors
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from model2vec.modelcards import create_model_card as make_model_card
from model2vec.modelcards import get_metadata_from_readme
from model2vec.persistence.datamodels import FOLDER_LAYOUTS, Layout, get_all_model2vec_paths
from model2vec.persistence.hf import maybe_get_cached_model_path
from model2vec.persistence.utils import SilentTqdm
from model2vec.types import StaticModelConfig
from model2vec.utils import SafeOpenProtocol

logger = logging.getLogger(__name__)

SPARSE_INDPTR_KEY = "embeddings.indptr"
SPARSE_INDICES_KEY = "embeddings.indices"
SPARSE_DATA_KEY = "embeddings.data"
SPARSE_SHAPE_KEY = "embeddings.shape"


def save_pretrained(
    folder_path: Path,
    embeddings: np.ndarray,
    tokenizer: Tokenizer,
    config: StaticModelConfig,
    create_model_card: bool = True,
    subfolder: str | None = None,
    weights: np.ndarray | None = None,
    mapping: np.ndarray | None = None,
    **kwargs: Any,
) -> None:
    """Save a model to a folder.

    :param folder_path: The path to the folder.
    :param embeddings: The embeddings.
    :param tokenizer: The tokenizer.
    :param config: A metadata config.
    :param create_model_card: Whether to create a model card.
    :param subfolder: The subfolder to save the model in.
    :param weights: The weights of the model. If None, no weights are saved.
    :param mapping: The token mapping of the model. If None, there is no token mapping.
    :param **kwargs: Any additional arguments.
    """
    model_weights = {"embeddings": np.ascontiguousarray(embeddings)}
    if weights is not None:
        model_weights["weights"] = np.ascontiguousarray(weights)
    if mapping is not None:
        model_weights["mapping"] = np.ascontiguousarray(mapping)

    cfg = dict(config)
    cfg["embedding_dtype"] = np.dtype(embeddings.dtype).name
    if mapping is not None:
        cfg["vocabulary_quantization"] = int(embeddings.shape[0])
    else:
        cfg.pop("vocabulary_quantization", None)

    modules = [{"idx": 0, "name": "0", "path": ".", "type": "sentence_transformers.models.StaticEmbedding"}]
    if cfg.get("normalize"):
        # If normalize=True, add sentence_transformers.models.Normalize
        modules.append({"idx": 1, "name": "1", "path": "1_Normalize", "type": "sentence_transformers.models.Normalize"})

    save_folder(
        folder_path=folder_path,
        tensors=model_weights,
        tokenizer=tokenizer,
        config=cfg,
        modules=modules,
        create_model_card=create_model_card,
        subfolder=subfolder,
        **kwargs,
    )


def save_folder(
    folder_path: Path,
    tensors: dict[str, np.ndarray],
    tokenizer: Tokenizer,
    config: Mapping[str, Any],
    modules: list[dict[str, Any]] | None = None,
    create_model_card: bool = True,
    subfolder: str | None = None,
    tensor_metadata: dict[str, str] | None = None,
    sentence_transformers_config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> None:
    """Save tensors, a tokenizer, a config, and optionally Sentence Transformers files and a model card to a folder.

    :param folder_path: The path to the folder.
    :param tensors: The tensors to store in `model.safetensors`.
    :param tokenizer: The tokenizer.
    :param config: The config to store in `config.json`. Stored as is.
    :param modules: The contents of `modules.json`. If None, no `modules.json` is written.
    :param create_model_card: Whether to create a model card.
    :param subfolder: The subfolder to save the model in.
    :param tensor_metadata: Metadata to store in the header of `model.safetensors`.
    :param sentence_transformers_config: The contents of `config_sentence_transformers.json`. If None, no
        `config_sentence_transformers.json` is written.
    :param **kwargs: Any additional arguments, passed to the model card.
    """
    folder_path = folder_path / subfolder if subfolder else folder_path
    folder_path.mkdir(exist_ok=True, parents=True)

    save_file(tensors, folder_path / "model.safetensors", metadata=tensor_metadata)
    tokenizer.save(str(folder_path / "tokenizer.json"), pretty=False)

    with open(folder_path / "config.json", "w") as config_file:
        json.dump(dict(config), config_file, indent=4)

    if modules is not None:
        with open(folder_path / "modules.json", "w") as modules_file:
            json.dump(modules, modules_file, indent=4)

    if sentence_transformers_config is not None:
        with open(folder_path / "config_sentence_transformers.json", "w") as st_config_file:
            json.dump(dict(sentence_transformers_config), st_config_file, indent=4)

    logger.info(f"Saved model to {folder_path}")

    if create_model_card:
        make_model_card(folder_path, **kwargs)


def load_pretrained(
    folder_or_repo_path: str | Path,
    subfolder: str | None,
    token: str | None,
    force_download: bool,
) -> tuple[np.ndarray, Tokenizer, StaticModelConfig, dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Loads a pretrained model from a folder.

    :param folder_or_repo_path: The folder or repo path to load from.
        - If this is a local path, we will load from the local path.
        - If the local path is not found, we will attempt to load from the huggingface hub.
    :param subfolder: The subfolder to load from.
    :param token: The huggingface token to use.
    :param force_download: Whether to force the download of the model. If False, the model is only downloaded if it is not
        already present in the cache.
    :return: The embeddings, tokenizer, config, metadata, weights and mapping.
    :raises ValueError: If the folder contains a sparse model.

    """
    tensor_file, layout, tokenizer, config, metadata = load_folder(
        folder_or_repo_path=folder_or_repo_path, subfolder=subfolder, token=token, force_download=force_download
    )
    if SPARSE_INDICES_KEY in tensor_file.keys():
        raise ValueError(
            "This is a sparse model. Load it with `SparseStaticModel` from `model2vec.sparse` instead, which "
            "requires the `sparse` extra: `pip install model2vec[sparse]`."
        )

    embedding_name = "embedding.weight" if layout.is_sentence_transformers else "embeddings"
    embeddings = tensor_file.get_tensor(embedding_name)
    try:
        weights = tensor_file.get_tensor("weights")
    except Exception:
        # Bare except because safetensors does not export its own errors.
        weights = None
    try:
        mapping = tensor_file.get_tensor("mapping")
    except Exception:
        mapping = None

    return embeddings, tokenizer, cast(StaticModelConfig, config), metadata, weights, mapping


def load_folder(
    folder_or_repo_path: str | Path,
    subfolder: str | None,
    token: str | None,
    force_download: bool,
) -> tuple[SafeOpenProtocol, Layout, Tokenizer, dict[str, Any], dict[str, Any]]:
    """Resolve a folder or repo, and open its tensors, tokenizer, config, and README metadata.

    :param folder_or_repo_path: The folder or repo path to load from.
        - If this is a local path, we will load from the local path.
        - If the local path is not found, we will attempt to load from the huggingface hub.
    :param subfolder: The subfolder to load from.
    :param token: The huggingface token to use.
    :param force_download: Whether to force the download of the model. If False, the model is only downloaded if it is not
        already present in the cache.
    :return: The opened tensor file, the selected layout, the tokenizer, the config, and the README metadata.
    """
    folder_or_repo_path = Path(folder_or_repo_path)

    # We resolve a folder or repo path to an actual local folder.
    folder = _resolve_folder(
        folder_or_repo_path=folder_or_repo_path, subfolder=subfolder, token=token, force_download=force_download
    )

    if subfolder:
        folder = folder / subfolder

    selected_layout = _get_paths(folder)
    readme_path = folder / "README.md"

    tensor_file = cast(SafeOpenProtocol, safetensors.safe_open(selected_layout.embeddings, framework="numpy"))

    if readme_path.exists():
        metadata = get_metadata_from_readme(readme_path)
    else:
        metadata = {}

    tokenizer: Tokenizer = Tokenizer.from_file(str(selected_layout.tokenizer))
    with open(selected_layout.config) as config_file:
        config = json.load(config_file)

    return tensor_file, selected_layout, tokenizer, config, metadata


def _resolve_folder(folder_or_repo_path: Path, subfolder: str | None, token: str | None, force_download: bool) -> Path:
    """Resolve a folder locally or from hugging face hub."""
    if folder_or_repo_path.exists():
        return folder_or_repo_path
    # We now know we're dealing with either an invalid path, or
    # a HF model ID.
    if not force_download:
        folder = maybe_get_cached_model_path(str(folder_or_repo_path))
        if folder is not None and _has_valid_layout(folder / subfolder if subfolder else folder):
            return folder

    allow_patterns = [*get_all_model2vec_paths(), "README.md"]
    if subfolder:
        allow_patterns = [f"{subfolder.strip('/')}/{pattern}" for pattern in allow_patterns]

    # We use `tqdm_class=SilentTqdm` to disable download progress bars.
    # No partial because that doesn't always work, this is safer.
    folder = Path(
        huggingface_hub.snapshot_download(
            str(folder_or_repo_path.as_posix()),
            repo_type="model",
            token=token,
            tqdm_class=SilentTqdm,
            allow_patterns=allow_patterns,
        )
    )

    return folder


def _has_valid_layout(folder: Path) -> bool:
    """Check if any known layout is present in a folder."""
    return any(layout.with_parent(folder).is_valid() for layout in FOLDER_LAYOUTS)


def _get_paths(folder: Path) -> Layout:
    """Get all paths by trying out multiple layouts."""
    for layout in FOLDER_LAYOUTS:
        layout = layout.with_parent(folder)
        if layout.is_valid():
            return layout

    raise ValueError(
        f"Could not find expected model files in {folder}. "
        "Tried model2vec, sentence-transformers, and 0_StaticEmbedding layouts."
    )
