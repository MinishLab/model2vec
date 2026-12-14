
<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MinishLab/model2vec/main/assets/images/model2vec_logo_dark.png">
    <img width="45%" alt="Model2Vec logo" src="https://raw.githubusercontent.com/MinishLab/model2vec/main/assets/images/model2vec_logo_light.png">
  </picture><br/>
  Fast State-of-the-Art Static Embeddings
</h2>



<div align="center">
  <h2>
    <a href="https://pypi.org/project/model2vec/"><img src="https://img.shields.io/pypi/v/model2vec?color=%23007ec6&label=pypi%20package" alt="Package version"></a>
    <a href="https://minish.ai/packages/model2vec/introduction"><img src="https://img.shields.io/badge/docs-minish.ai-blue.svg" alt="Docs"></a>
    <a href="https://pepy.tech/project/model2vec">
      <img src="https://static.pepy.tech/badge/model2vec" alt="Downloads">
    </a>
    <a href="https://app.codecov.io/gh/MinishLab/model2vec">
      <img src="https://codecov.io/gh/MinishLab/model2vec/graph/badge.svg?token=21TWJ6B5ET" alt="Codecov">
    </a>
    <a href="https://discord.gg/4BDPR5nmtK">
      <img src="https://img.shields.io/badge/Join-Discord-5865F2?logo=discord&logoColor=white" alt="Join Discord">
    </a>
    <a href="https://github.com/MinishLab/model2vec/blob/main/LICENSE">
      <img src="https://img.shields.io/badge/license-MIT-green" alt="License - MIT">
    </a>
 </h2>
</div>



Model2Vec is a library for static models: dense embeddings, sparse retrieval and classifiers that look up a vector per token instead of running a transformer. They're up to 30,000 times faster than transformer-based embeddings on a CPU, and small enough to ship anywhere. Our [dense models](https://huggingface.co/collections/minishlab/blink) are the strongest static embedding models in the world, and our [sparse models](https://huggingface.co/collections/minishlab/shimmer) are drop-in replacements for BM25 that outperform it on most retrieval benchmarks. See our [results](results/README.md) or read our [docs](https://minish.ai/packages/model2vec/introduction).


## Quickstart

Install the base package with:

```bash
pip install model2vec
```

Load one of our [pre-trained models from the HuggingFace hub](https://huggingface.co/collections/minishlab/blink) and make embeddings, which you can use for retrieval, classification, clustering or RAG:

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("minishlab/blink-8M")

embeddings = model.encode(["It's dangerous to go alone!", "It's a secret to everybody."])
```

### Sparse retrieval

Sparse models can be stored in any inverted index, just like BM25, but need no corpus statistics. Install the `sparse` extra with:

```bash
pip install model2vec[sparse]
```

Then encode documents and queries, and score them with a dot product:

```python
from model2vec.sparse import SparseStaticModel

model = SparseStaticModel.from_pretrained("minishlab/shimmer")

documents = model.encode_document(["It's dangerous to go alone!", "It's a secret to everybody."])
queries = model.encode_query(["Is it safe to go alone?"])

scores = queries @ documents.T
```

You can also build a sparse model from any dense static model with `SparseStaticModel.from_static_model`, see our [sparse docs](docs/sparse.md).

### Training a classifier

You can fine-tune a pre-trained model for classification, similarity, regression or pair similarity (for example query-document retrieval). Install the `train` extra with:

```bash
pip install model2vec[train]
```

Then train a classifier as follows:

```python
from datasets import load_dataset
from model2vec.train import StaticModelForClassification

# Initialize a classifier from a pre-trained model
classifier = StaticModelForClassification.from_pretrained(path="minishlab/blink-8M")

# Load a dataset. Both single and multi-label classification datasets are supported
ds = load_dataset("setfit/subj")

# Train the classifier on text (X) and labels (y)
classifier.fit(ds["train"]["text"], ds["train"]["label"])

# Evaluate the classifier
classification_report = classifier.evaluate(ds["test"]["text"], ds["test"]["label"])
```

Trained models run without `torch`. You can also distill your own static model from any Sentence Transformer, see our [distillation docs](https://minish.ai/packages/model2vec/distillation).


## Main Features

- **Dense and sparse models**: dense embeddings for semantic search, classification and clustering, and sparse models for inverted-index retrieval as a replacement for BM25.
- **Multilingual and code**: [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) reaches 99% of the performance of [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) on MMTEB, and [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M) outperforms BM25 on code retrieval (CoIR). Our multilingual sparse model, [shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual), outperforms BM25 on all five multilingual retrieval benchmarks we tested. See our [results](results/README.md).
- **Small**: our [best dense model](https://huggingface.co/minishlab/blink-8M) has 7.7M parameters and is ~30 MB on disk. Our sparse model, [shimmer](https://huggingface.co/minishlab/shimmer), has 76k parameters and is under 1 MB.
- **Fast on CPU**: encoding is a token lookup and a sum, done in Rust by [model2vec-rs](https://github.com/MinishLab/model2vec-rs).
- **Lightweight dependencies**: the base package needs no `torch` or `transformers`, just `numpy`, `tokenizers` and the Rust backend.
- **Fine-tuning**: fine-tune models for classification, similarity, regression or pair similarity, and run them without `torch`. A fine-tuned classifier scores within 1 point of a fully fine-tuned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) over 26 datasets, while running about 300 times faster (see our [training results](results/README.md#training-results)).
- **Integrations**: load models directly in [Sentence Transformers](https://github.com/UKPLab/sentence-transformers) and [LangChain](https://github.com/langchain-ai/langchain), and share them on the HuggingFace hub with `from_pretrained` and `push_to_hub`. See our [integrations docs](https://minish.ai/packages/model2vec/integrations).

## Documentation

Our official documentation can be found [here](https://minish.ai/packages/model2vec/introduction). This includes in-depth documentation on [inference](https://minish.ai/packages/model2vec/inference), [training](https://minish.ai/packages/model2vec/training), [distillation](https://minish.ai/packages/model2vec/distillation) and [integrations](https://minish.ai/packages/model2vec/integrations).

For creating your own sparse models, see [sparse models](docs/sparse.md). For details on the Rust backend and which dtypes to use, see [internals](docs/internals.md).


## Model List

These models are available on the [HuggingFace hub](https://huggingface.co/minishlab) and can be loaded with `from_pretrained`.

| Model                                                                 | Language     | Base model                                                       | Params  | Task             |
|-----------------------------------------------------------------------|--------------|------------------------------------------------------------------|---------|------------------|
| [blink-8M](https://huggingface.co/minishlab/blink-8M)                 | English      | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 7.7M    | General          |
| [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | Multilingual | [bge-m3](https://huggingface.co/BAAI/bge-m3)        | 64M     | General          |
| [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M)     | Code         | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)   | 16M     | Code             |
| [shimmer](https://huggingface.co/minishlab/shimmer)                     | English      | [blink-8M](https://huggingface.co/minishlab/blink-8M)            | 76k     | Sparse retrieval |
| [shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual) | Multilingual | [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | 3.0M    | Sparse retrieval |



## Results

We have performed extensive experiments to evaluate the performance of Model2Vec models. The results are documented in the [results](results/README.md) folder:
- [MTEB Results](results/README.md#mteb-results-english)
- [MMTEB Results](results/README.md#mmteb-results-multilingual)
- [Sparse Retrieval Results](results/README.md#sparse-retrieval-results)
- [CoIR Results](results/README.md#coir-results-code)
- [Training Results](results/README.md#training-results)

## Acknowledgements

Thanks to [Greptile](https://greptile.com) for providing free access to their AI code review platform.

## License

MIT

## Citing

If you use Model2Vec in your research, please cite the following:

```bibtex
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
