---
{{ card_data }}
---

# {{ model_name }} Model Card

This is a sparse [Model2Vec](https://github.com/MinishLab/model2vec) model{% if base_model %} based on [{{ base_model }}](https://huggingface.co/{{ base_model }}){% endif %}. Each token has a static sparse code over the vocabulary, so sparse document and query vectors are computed with lookups alone, without running a neural network.


## Installation

Install model2vec with the `sparse` extra using pip:
```
pip install model2vec[sparse]
```

## Usage

Load this model using the `from_pretrained` method of `SparseStaticModel`:
```python
from model2vec.sparse import SparseStaticModel

# Load a pretrained sparse Model2Vec model
model = SparseStaticModel.from_pretrained("{{ model_name }}")

# Compute sparse query and document vectors
queries = model.encode_query(["Example query"])
documents = model.encode_document(["Example document"])

# Score queries against documents
scores = queries @ documents.T
```

This model can also be loaded as a [Sentence Transformers](https://github.com/huggingface/sentence-transformers) `SparseEncoder`. This requires Sentence Transformers in addition to `model2vec[sparse]`:
```
pip install model2vec[sparse] sentence-transformers
```

```python
from sentence_transformers import SparseEncoder

model = SparseEncoder("{{ model_name }}", trust_remote_code=True)

queries = model.encode_query(["Example query"])
documents = model.encode_document(["Example document"])
scores = model.similarity(queries, documents)
```

## Additional Resources

- [Model2Vec Repo](https://github.com/MinishLab/model2vec)
- [Model2Vec Docs](https://minish.ai/packages/model2vec/introduction)


## Library Authors

Model2Vec was developed by the [Minish Lab](https://github.com/MinishLab) team consisting of [Stephan Tulkens](https://github.com/stephantul) and [Thomas van Dongen](https://github.com/Pringled).

## Citation

Please cite the [Model2Vec repository](https://github.com/MinishLab/model2vec) if you use this model in your work.
```
@software{minishlab2024model2vec,
  author       = {Stephan Tulkens and {van Dongen}, Thomas},
  title        = {Model2Vec: Fast State-of-the-Art Static Embeddings},
  year         = {2024},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.17270888},
  url          = {https://github.com/MinishLab/model2vec},
  license      = {MIT}
}
```
