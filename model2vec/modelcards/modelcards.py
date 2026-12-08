import logging
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import ModelCard, ModelCardData
from huggingface_hub.repocard import REGEX_YAML_BLOCK

logger = logging.getLogger(__name__)


class _HubYamlLoader(yaml.SafeLoader):
    """A safe YAML loader that, like the Hugging Face Hub, only reads `true` and `false` as booleans."""


def _construct_bool(loader: _HubYamlLoader, node: yaml.ScalarNode) -> bool | str:
    """Construct a boolean from `true` or `false`, and keep words such as `no` or `on` as strings."""
    if node.value.lower() in ("true", "false"):
        return loader.construct_yaml_bool(node)
    return node.value


_HubYamlLoader.add_constructor("tag:yaml.org,2002:bool", _construct_bool)


def create_model_card(
    folder_path: Path,
    base_model_name: str = "unknown",
    license: str = "mit",
    language: list[str] | None = None,
    model_name: str | None = None,
    template_path: str = "model_card_template.md",
    tags: list[str] | None = None,
    **kwargs: Any,
) -> None:
    """Create a model card and store it in the specified path.

    :param folder_path: The path where the model card will be stored.
    :param base_model_name: The name of the base model.
    :param license: The license to use.
    :param language: The language of the model.
    :param model_name: The name of the model to use in the Model Card.
    :param template_path: The path to the template.
    :param tags: The tags to add to the model card. Defaults to the standard Model2Vec tags.
    :param **kwargs: Additional metadata for the model card (e.g., model_name, base_model, etc.).
    """
    folder_path = Path(folder_path)
    model_name = model_name or folder_path.name
    full_path = Path(__file__).parent / template_path

    model_card_data = ModelCardData(
        model_name=model_name,
        base_model=base_model_name,
        license=license,
        language=language,
        tags=tags or ["embeddings", "static-embeddings", "sentence-transformers"],
        library_name="model2vec",
        **kwargs,
    )
    model_card = ModelCard.from_template(model_card_data, template_path=str(full_path))
    model_card.save(folder_path / "README.md")


def get_metadata_from_readme(readme_path: Path) -> dict[str, Any]:
    """Get metadata from a README file."""
    if not readme_path.exists():
        logger.info(f"README file not found in {readme_path}. No model card loaded.")
        return {}
    match = REGEX_YAML_BLOCK.search(readme_path.read_text(encoding="utf-8"))
    metadata = yaml.load(match.group(2), Loader=_HubYamlLoader) if match else None
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError(f"The metadata block in {readme_path} should be a dict.")
    data: dict[str, Any] = ModelCardData(**metadata).to_dict()
    if not data:
        logger.info("File README.md exists, but was empty. No model card loaded.")
    return data
