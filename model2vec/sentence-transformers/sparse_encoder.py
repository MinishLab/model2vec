from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from sentence_transformers.base.modality_types import PairInput, SingleInput
from sentence_transformers.base.modules import InputModule
from transformers import PreTrainedTokenizerFast

from model2vec.sparse import SparseStaticModel

_TASKS = (None, "query", "document")


class SparseStaticEmbedding(InputModule):
    def __init__(self, model: SparseStaticModel) -> None:
        """A Sentence Transformers input module that encodes texts with a SparseStaticModel.

        Texts encoded with the "query" task, as `SparseEncoder.encode_query` does, are encoded with
        `SparseStaticModel.encode_query`. All other texts are encoded with `SparseStaticModel.encode_document`.

        :param model: The sparse model.
        """
        super().__init__()
        self.model = model
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=model.tokenizer)

    @property
    def max_seq_length(self) -> int | None:
        """The maximum number of tokens of a text."""
        return self.model.max_length

    @max_seq_length.setter
    def max_seq_length(self, value: int | None) -> None:
        self.model.max_length = value

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the sparse vectors.

        :return: The dimension.
        """
        return self.model.dim

    def preprocess(
        self,
        inputs: list[SingleInput | PairInput],
        prompt: str | None = None,
        task: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Collect the texts and the task to encode them with.

        :param inputs: The texts. Only text inputs are supported.
        :param prompt: A prompt to prepend to each text.
        :param task: The task: "query", "document", or None, which is encoded as "document".
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The texts and the task.
        :raises ValueError: If the task is not "query", "document" or None.
        """
        if task not in _TASKS:
            raise ValueError(f"Unknown task `{task}`. Expected one of {_TASKS}.")
        texts = cast(list[str], inputs)
        texts = self._prepend_prompt(texts, prompt) if prompt else list(texts)
        return {"texts": texts, "task": task}

    def forward(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Encode the texts as queries or documents.

        :param features: The texts and the task, as returned by `preprocess`.
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The features, with the sparse vectors as a dense tensor under `sentence_embedding`.
        """
        encode = self.model.encode_query if features["task"] == "query" else self.model.encode_document
        features["sentence_embedding"] = torch.from_numpy(encode(features["texts"]).toarray())
        return features

    def save(self, output_path: str, *args: Any, safe_serialization: bool = True, **kwargs: Any) -> None:
        """Save the sparse model, without the files that Sentence Transformers writes itself.

        :param output_path: The folder to save to.
        :param *args: Any additional arguments. These are ignored.
        :param safe_serialization: Ignored: the model is always stored as safetensors.
        :param **kwargs: Any additional arguments. These are ignored.
        """
        self.model._save(Path(output_path), sentence_transformers_files=False)

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        subfolder: str = "",
        token: bool | str | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> SparseStaticEmbedding:
        """Load the module from a local folder or a Hugging Face repo.

        :param model_name_or_path: The local folder or the Hugging Face repo id.
        :param subfolder: The subfolder to load from.
        :param token: The Hugging Face token to use.
        :param cache_folder: The folder to cache downloaded files in.
        :param revision: The revision of the repo to load.
        :param local_files_only: Whether to only use local files.
        :param **kwargs: Any additional arguments. These are ignored.
        :return: The module.
        :raises ValueError: If the model could not be found.
        """
        folder = cls.load_dir_path(
            model_name_or_path,
            subfolder=subfolder,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if folder is None:
            raise ValueError(f"Could not find a sparse model at `{model_name_or_path}`.")
        return cls(SparseStaticModel.from_pretrained(folder, force_download=False))
