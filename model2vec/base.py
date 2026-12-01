from __future__ import annotations

import copy
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar, Generic, TypeVar, cast

import model2vec_rs
import numpy as np
from tokenizers import Tokenizer

from model2vec.types import BaseStaticModelConfig

PathLike = Path | str

logger = getLogger(__name__)

DEFAULT_MAX_LENGTH = 512


ConfigT = TypeVar("ConfigT", bound=BaseStaticModelConfig)


class BaseStaticModel(ABC, Generic[ConfigT]):
    _RUST_CACHES: ClassVar[tuple[str, ...]] = ("_rust_tokenizer",)
    _rust_tokenizer: model2vec_rs.Tokenizer | None

    def __init__(
        self,
        tokenizer: Tokenizer,
        config: ConfigT | None = None,
        base_model_name: str | None = None,
        language: list[str] | None = None,
        max_length: int | None = DEFAULT_MAX_LENGTH,
    ) -> None:
        """Initialize the tokenizer, config and settings shared by dense and sparse static models.

        :param tokenizer: The tokenizer to use. Stored as a copy. If you change `model.tokenizer`
            in place, assign it again (`model.tokenizer = model.tokenizer`) for `encode` to use the changes.
        :param config: Any metadata config. Stored as a copy, so mutating it afterwards does not affect
            the model, and vice versa.
        :param base_model_name: The used base model name. Used for creating a model card.
        :param language: The language of the model. Used for creating a model card.
        :param max_length: The default maximum sequence length (in tokens) used by `encode` when its own
            `max_length` argument is not passed. Defaults to 512; pass None to disable truncation. This value
            is authoritative: it is written to `config["max_length"]`, and any conflicting value already in
            `config` is overridden.
        """
        super().__init__()
        tokens, _ = zip(*sorted(tokenizer.get_vocab().items(), key=lambda x: x[1]))
        self.tokens = tokens

        self.tokenizer = copy.deepcopy(tokenizer)
        self.config: ConfigT = cast(ConfigT, {**config} if config is not None else {})
        self.base_model_name = base_model_name
        self.language = language
        self.max_length = max_length

    def __getstate__(self) -> dict[str, Any]:
        """Get the state for pickling, without the Rust objects."""
        state = vars(self).copy()
        for name in self._RUST_CACHES:
            state[name] = None
        return state

    @property
    def tokenizer(self) -> Tokenizer:
        """The tokenizer. Assign it again after changing it in place, so that encoding uses the changes."""
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value: Tokenizer) -> None:
        self._tokenizer = value
        for name in self._RUST_CACHES:
            setattr(self, name, None)

    def _tokenizer_to_save(self) -> Tokenizer:
        """Get a copy of the tokenizer that truncates to `max_length` tokens and does not pad."""
        tokenizer = copy.deepcopy(self.tokenizer)
        _disable_padding(tokenizer)
        if self.max_length is None:
            tokenizer.no_truncation()
        else:
            tokenizer.enable_truncation(self.max_length)
        return tokenizer

    @property
    def rust_tokenizer(self) -> model2vec_rs.Tokenizer:
        """The Rust tokenizer used for encoding, built from `tokenizer` and rebuilt when it is assigned."""
        if self._rust_tokenizer is None:
            self._rust_tokenizer = model2vec_rs.Tokenizer.from_str(self.tokenizer.to_str())
        return self._rust_tokenizer

    @property
    def median_token_length(self) -> int:
        """The median character length of the tokens in the vocabulary."""
        return self.rust_tokenizer.median_token_length

    @property
    def unk_token_id(self) -> int | None:
        """The id of the unk token, which is left out of tokenized sentences, or None if there is none."""
        return self.rust_tokenizer.unk_token_id

    @property
    def max_length(self) -> int | None:
        """Get the max_length value.

        :return: The max_length value.
        """
        return self._max_length

    @max_length.setter
    def max_length(self, value: int | None) -> None:
        """Update the config."""
        self._max_length = value
        self._update_config("max_length", value)

    def _update_config(self, key: str, value: Any) -> None:
        """Write a value to the config, warning if it conflicts with the value already there."""
        config = cast(dict[str, Any], self.config)
        config_value = config.get(key)
        if config_value is not None and value != config_value:
            logger.warning(
                f"Set {key} to `{value}`, which does not match config value `{config_value}`. Updating config."
            )
        config[key] = value

    @abstractmethod
    def save_pretrained(self, path: PathLike, model_name: str | None = None, subfolder: str | None = None) -> None:
        """Save the pretrained model.

        :param path: The path to save to.
        :param model_name: The model name to use in the Model Card.
        :param subfolder: The subfolder to save to.
        """

    def tokenize(self, sentences: Sequence[str]) -> list[list[int]]:
        """Tokenize a list of sentences into the token ids that `encode` uses, truncated to the model's `max_length`.

        :param sentences: The sentences to tokenize.
        :return: A list of list of tokens.
        """
        ids, offsets = self._tokenize_flat(sentences, max_length=self.max_length)
        return [ids[start:end].tolist() for start, end in zip(offsets[:-1].tolist(), offsets[1:].tolist())]

    def _tokenize_flat(self, sentences: Sequence[str], max_length: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Tokenize sentences into flat token ids and offsets, as `model2vec_rs.Tokenizer.tokenize` does.

        :param sentences: The sentences to tokenize.
        :param max_length: The maximum number of tokens per sentence, or None to not truncate.
        :return: The token ids, and the offsets of each sentence's ids.
        """
        return self.rust_tokenizer.tokenize(list(sentences), max_length=max_length)

    def push_to_hub(
        self, repo_id: str, private: bool = False, token: str | None = None, subfolder: str | None = None
    ) -> None:
        """Push the model to the huggingface hub.

        NOTE: you need to pass a token if you are pushing a private model.

        :param repo_id: The repo id to push to.
        :param private: Whether the repo, if created is set to private.
            If the repo already exists, this doesn't change the visibility.
        :param token: The huggingface token to use.
        :param subfolder: The subfolder to push to.
        """
        from model2vec.persistence import push_folder_to_hub

        with TemporaryDirectory() as temp_dir:
            self.save_pretrained(temp_dir, model_name=repo_id)
            push_folder_to_hub(Path(temp_dir), subfolder=subfolder, repo_id=repo_id, private=private, token=token)


def _disable_padding(tokenizer: Tokenizer) -> None:
    """Stop the tokenizer from padding, while keeping its pad token."""
    padding = tokenizer.padding
    if padding is not None:
        tokenizer.enable_padding(
            pad_id=padding["pad_id"], pad_token=padding["pad_token"], pad_type_id=padding["pad_type_id"], length=0
        )


def _get_unk_token_id(tokenizer: Tokenizer) -> int | None:
    """Get the unk token id."""
    model = tokenizer.model
    # Wordpiece + BPE + Word level
    if hasattr(model, "unk_token"):
        token = model.unk_token
        if token is None:
            return None
        return tokenizer.token_to_id(token)
    # Unigram
    return json.loads(tokenizer.to_str())["model"].get("unk_id")
