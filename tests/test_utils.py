from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from huggingface_hub import ModelCardData

from model2vec.distill.utils import select_optimal_device
from model2vec.modelcards import get_metadata_from_readme
from model2vec.utils import get_package_extras, importable


def test__get_metadata_from_readme_not_exists() -> None:
    """Test getting metadata from a README."""
    assert get_metadata_from_readme(Path("zzz")) == {}


def test__get_metadata_from_readme_mocked_file(tmp_path: Path) -> None:
    """Test getting metadata from a README."""
    path = tmp_path / "README.md"
    path.write_text("---\nkey: value\n---\n", encoding="utf-8")

    assert get_metadata_from_readme(path)["key"] == "value"


def test__get_metadata_from_readme_mocked_file_keys(tmp_path: Path) -> None:
    """Test getting metadata from a README."""
    path = tmp_path / "README.md"
    path.write_text("b", encoding="utf-8")
    assert set(get_metadata_from_readme(path)) == set()


def test__get_metadata_from_readme_keeps_norwegian(tmp_path: Path) -> None:
    """A bare `no` in the language list is Norwegian, not the boolean False, and is saved quoted."""
    path = tmp_path / "README.md"
    path.write_text("---\nlanguage:\n- nl\n- no\n- ny\n---\n\n# Model\n", encoding="utf-8")
    metadata = get_metadata_from_readme(path)
    assert metadata["language"] == ["nl", "no", "ny"]
    assert "- 'no'" in ModelCardData(language=metadata["language"]).to_yaml()


def test__get_metadata_from_readme_keeps_single_norwegian(tmp_path: Path) -> None:
    """A bare `no` as the only language is Norwegian, not the boolean False."""
    path = tmp_path / "README.md"
    path.write_text("---\nlanguage: no\n---\n", encoding="utf-8")
    assert get_metadata_from_readme(path)["language"] == "no"


def test__get_metadata_from_readme_yaml_12_booleans(tmp_path: Path) -> None:
    """Only `true` and `false` are booleans; YAML 1.1 words like `yes`, `on` and `off` stay strings."""
    path = tmp_path / "README.md"
    path.write_text("---\ntags:\n- yes\n- on\n- off\ninference: false\npipeline: True\n---\n", encoding="utf-8")
    metadata = get_metadata_from_readme(path)
    assert metadata["tags"] == ["yes", "on", "off"]
    assert metadata["inference"] is False
    assert metadata["pipeline"] is True


def test__get_metadata_from_readme_not_a_dict(tmp_path: Path) -> None:
    """A metadata block that is not a mapping is rejected."""
    path = tmp_path / "README.md"
    path.write_text("---\n- a\n- b\n---\n", encoding="utf-8")
    with pytest.raises(ValueError):
        get_metadata_from_readme(path)


@pytest.mark.parametrize(
    "torch_version, device, expected, cuda, mps, should_raise",
    [
        ("2.7.0", "cpu", "cpu", True, True, False),
        ("2.8.0", "cpu", "cpu", True, True, False),
        ("2.7.0", "clown", "clown", False, False, False),
        ("2.8.0", "clown", "clown", False, False, False),
        ("2.7.0", "mps", "mps", False, True, False),
        ("2.8.0", "mps", None, False, True, True),
        ("2.7.0", None, "cuda", True, True, False),
        ("2.7.0", None, "mps", False, True, False),
        ("2.7.0", None, "cpu", False, False, False),
        ("2.8.0", None, "cuda", True, True, False),
        ("2.8.0", None, "cpu", False, True, False),
        ("2.8.0", None, "cpu", False, False, False),
        ("2.9.0", None, "cpu", False, True, False),
        ("3.0.0", None, "cpu", False, True, False),
    ],
)
def test_select_optimal_device(torch_version, device, expected, cuda, mps, should_raise) -> None:
    """Test whether the optimal device is selected across versions and backends."""
    with (
        patch("torch.cuda.is_available", return_value=cuda),
        patch("torch.backends.mps.is_available", return_value=mps),
        patch("torch.__version__", torch_version),
    ):
        if should_raise:
            with pytest.raises(RuntimeError):
                select_optimal_device(device)
        else:
            assert select_optimal_device(device) == expected


def test_importable() -> None:
    """Test the importable function."""
    with pytest.raises(ImportError):
        importable("clown", "clown")

    importable("os", "clown")


def test_get_package_extras() -> None:
    """Test package extras."""
    extras = set(get_package_extras("model2vec", "distill"))
    assert extras == {"skeletoken", "torch", "transformers"}


def test_get_package_extras_empty() -> None:
    """Test package extras with an empty package."""
    assert not list(get_package_extras("tqdm", ""))
