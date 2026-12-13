# Sparse models

A `SparseStaticModel` is a drop-in replacement for BM25: it encodes documents and queries into sparse vectors over the vocabulary, which you can store in an inverted index and score with a dot product. Sparse models are built from a dense `StaticModel`. Our sparse model [shimmer](https://huggingface.co/minishlab/shimmer) is built from [blink-8M](https://huggingface.co/minishlab/blink-8M), and [shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual) from [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M).

Sparse models need the `sparse` extra:

```bash
pip install model2vec[sparse]
```

## Creating a sparse model

Build a sparse model from any dense static model with `SparseStaticModel.from_static_model`:

```python
from model2vec import StaticModel
from model2vec.sparse import SparseStaticModel

dense = StaticModel.from_pretrained("minishlab/blink-8M")
model = SparseStaticModel.from_static_model(dense)

documents = model.encode_document(["It's dangerous to go alone!", "It's a secret to everybody."])
queries = model.encode_query(["Is it safe to go alone?"])
scores = queries @ documents.T
```

With the default settings, this reproduces [shimmer](https://huggingface.co/minishlab/shimmer) exactly. Building takes a few seconds for a 30k token vocabulary, as it compares every token with every other token.

Save the model, or push it to the HuggingFace hub, as you would a dense model:

```python
model.save_pretrained("my-sparse-model")
model.push_to_hub("my-org/my-sparse-model")
```

## How it works

The latents of a sparse model are the tokens of its vocabulary. Each token gets a sparse code over the vocabulary, built from the dense embeddings:

- The token activates itself, with a value equal to its norm.
- It also activates its `n_neighbours` nearest tokens by cosine similarity. A neighbour's similarity is rescaled to run from 0 at `min_similarity` to 1 at a similarity of 1, multiplied by `neighbour_weight` and by the token's norm. Neighbours below `min_similarity` are dropped.
- All norms are divided by the median token norm of the vocabulary, so the same `k1` works for dense models whose norms differ.

A document is the sum of its tokens' codes, pooled, length-normalized and saturated as in BM25. A query only activates its own tokens, each weighted by its own code value to the power `norm_coefficient`. Because documents carry the neighbours of their tokens, a query matches documents that use related words, not only the exact ones.

The settings the codes were built with are stored in the model's config under `codebook`.

## Parameters

| Parameter          | Default | Description |
|--------------------|---------|-------------|
| `n_neighbours`     | 15      | The most neighbour tokens each token activates. |
| `neighbour_weight` | 1.0     | The factor neighbour values are multiplied by. Lower values bring the model closer to exact lexical matching. |
| `min_similarity`   | 0.4     | The cosine similarity below which a neighbour is dropped. |
| `k1`               | 0.2     | The BM25 term frequency saturation of documents. |
| `norm_coefficient` | 2.0     | The power of its own code value that weights a query token. |
| `length_exponent`  | 0.4     | The power of the length each document is divided by. |
| `max_length`       | 2048    | The number of tokens texts are truncated to, or `None` to not truncate. |

`n_neighbours`, `neighbour_weight` and `min_similarity` determine the codes, so changing them means building the model again. `k1`, `norm_coefficient` and `length_exponent` are only used at encoding time, so you can also override them when loading a model:

```python
model = SparseStaticModel.from_pretrained("minishlab/shimmer", k1=0.5)
```

[shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual) uses the defaults except for `norm_coefficient=1.5`.
