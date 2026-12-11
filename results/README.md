# Results

This document contains the results of the Model2Vec project. The results are presented in the following sections:
- [MTEB Results (English)](#mteb-results-english)
- [MMTEB Results (Multilingual)](#mmteb-results-multilingual)
- [Sparse Retrieval Results](#sparse-retrieval-results)
- [CoIR Results (Code)](#coir-results-code)
- [Training Results](#training-results)

## MTEB Results (English)

Model2Vec is evaluated on [MTEB(eng, v2)](https://github.com/embeddings-benchmark/mteb) (41 tasks). Models are ranked by the mean over tasks. The results are shown in the table below.

Every static model is evaluated at 256 dimensions. Models with more dimensions are truncated to their first 256 dimensions and use L2 normalized embeddings, even if the original model did not have normalization. all-MiniLM-L6-v2 (384 dimensions) and GloVe (300 dimensions) cannot be truncated, so they are evaluated at their native size.

Note: The `blink` and `potion` models are our static models.

| Model | Mean (Task) | Mean (TaskType) | Class | Clust | PairClass | Rank | Ret | STS | Sum |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 59.03 | 55.93 | 69.25 | 44.90 | 82.37 | 47.14 | 42.92 | 78.95 | 25.96 |
| [blink-8M](https://huggingface.co/minishlab/blink-8M) | 55.35 | 52.26 | 67.88 | 41.49 | 78.42 | 43.12 | 38.86 | 73.56 | 22.48 |
| [lattice-retrieval](https://huggingface.co/erikkaum/lattice-retrieval) | 55.24 | 52.12 | 68.25 | 42.11 | 77.51 | 42.96 | 38.01 | 73.41 | 22.56 |
| [bekko-static-embedding-v1](https://huggingface.co/hotchpotch/bekko-static-embedding-v1) | 55.21 | 52.07 | 68.42 | 40.77 | 78.32 | 42.54 | 37.62 | 74.60 | 22.24 |
| [potion-base-32M](https://huggingface.co/minishlab/potion-base-32M) | 54.02 | 51.58 | 70.48 | 41.49 | 77.33 | 42.52 | 31.94 | 73.17 | 24.14 |
| [potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M) | 53.70 | 50.54 | 66.67 | 41.76 | 75.94 | 41.95 | 34.64 | 72.89 | 19.95 |
| [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) | 53.30 | 51.07 | 70.41 | 39.88 | 76.62 | 41.79 | 31.22 | 72.45 | 25.14 |
| [static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1) | 52.00 | 49.08 | 63.16 | 39.98 | 74.68 | 41.57 | 33.87 | 71.35 | 18.95 |
| [GloVe_300d](https://huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d) | 46.13 | 45.82 | 62.73 | 37.16 | 72.48 | 38.28 | 21.80 | 61.52 | 26.78 |


<details>
  <summary>  Task Abbreviations </summary>

For readability, the MTEB task names are abbreviated as follows:
- Class: Classification
- Clust: Clustering
- PairClass: PairClassification
- Rank: Reranking
- Ret: Retrieval
- STS: Semantic Textual Similarity
- Sum: Summarization
</details>

The results show that [blink-8M](https://huggingface.co/minishlab/blink-8M) is the most performant static embedding model, ahead of the larger [potion-base-32M](https://huggingface.co/minishlab/potion-base-32M) with about a quarter of the parameters. It reaches 93.77% of the performance of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) with a mean task score of 55.35, while being orders of magnitude faster.

The figure below shows the relationship between the number of sentences per second and the mean MTEB score over tasks. The circle sizes correspond to the number of parameters in the models (larger = more parameters).
This plot shows that [blink-8M](https://huggingface.co/minishlab/blink-8m) is much faster than the other models, while still being competitive in terms of performance with the [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model.
NOTE: all models encode the same 1,000 Wikipedia articles on CPU. Model2Vec models are truncated to 512 tokens, like [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5). All sentence-transformers models are run with the [sentence-transformers](https://github.com/UKPLab/sentence-transformers) library's default settings for `encode`. The script is [make_speed_vs_mteb_plot.py](make_speed_vs_mteb_plot.py).

| ![Average MTEB score plotted against samples per second](../assets/images/speed_vs_mteb_plot.svg) |
|:--:|
|*Figure: The mean MTEB score plotted against sentences per second. The circle size indicates model size.*|


## MMTEB Results (Multilingual)
The results for the multilingual models are shown in the table below. We compare against the [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) model, as well as other multilingual static embedding models, on [MTEB(Multilingual, v2)](https://github.com/embeddings-benchmark/mteb) (131 tasks). As for English, every static model is evaluated at 256 dimensions. LaBSE cannot be truncated, so it is evaluated at its native 768 dimensions.

Note: the MMTEB leaderboard ranks models using a [Borda count](https://en.wikipedia.org/wiki/Borda_count) over per-task ranks rather than a simple average. This rewards models that perform consistently well across all tasks, rather than those that excel on one task type while performing poorly on others.

| Model | Mean (Task) | Mean (TaskType) | BitMining | Class | Clust | InstRet | MultiClass | PairClass | Rank | Ret | STS |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | 52.06 | 45.65 | 76.35 | 54.60 | 38.08 | −3.00 | 20.12 | 75.94 | 50.20 | 33.17 | 65.35 |
| [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | 51.60 | 45.11 | 57.03 | 52.11 | 39.67 | −1.33 | 17.47 | 73.47 | 52.61 | 47.52 | 67.47 |
| [bekko-static-embedding-v1](https://huggingface.co/hotchpotch/bekko-static-embedding-v1) | 48.37 | 41.64 | 37.30 | 50.41 | 39.84 | −1.79 | 14.32 | 72.60 | 50.78 | 47.62 | 63.72 |
| [potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M) | 47.67 | 40.59 | 40.72 | 52.34 | 37.88 | −1.65 | 15.15 | 71.38 | 47.08 | 41.22 | 61.15 |
| [static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1) | 46.88 | 41.06 | 48.50 | 47.98 | 34.46 | −0.86 | 14.29 | 73.16 | 48.83 | 39.49 | 63.67 |

As can be seen, [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) is the most performant static multilingual model, reaching 99.12% of the performance of [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) with a mean task score of 51.60, while being much smaller. LaBSE is still far ahead on bitext mining, while blink-multilingual-64M is better on retrieval, reranking, STS and clustering. Note that MMTEB does not include tasks for every language, and there may be a bias towards larger languages.


<details>
  <summary>  Task Abbreviations </summary>

For readability, the MMTEB task names are abbreviated as follows:

- BitMining: Bitext Mining
- Class: Classification
- Clust: Clustering
- InstRet: Instruction Retrieval
- MultiClass: Multilabel Classification
- PairClass: PairClassification
- Rank: Reranking
- Ret: Retrieval
- STS: Semantic Textual Similarity

</details>

## Sparse Retrieval Results

Our sparse model, [shimmer](https://huggingface.co/minishlab/shimmer), is a drop-in replacement for BM25, so we compare it against BM25 and against [blink-8M](https://huggingface.co/minishlab/blink-8M), the dense static model it is built from. All scores are nDCG@10.

| Benchmark | blink-8M | BM25 | shimmer |
|:--|--:|--:|--:|
| BEIR-15 | 37.7 | 41.3 | 43.0 |
| Decon-BEIR | 45.0 | 48.5 | 50.8 |
| RTEB(eng, beta) | 30.8 | 32.2 | 39.6 |

- **BEIR-15** is BEIR with CQADupStack (the mean over its 12 subforums) and MS MARCO dev.
- **Decon-BEIR** is LightOn's decontaminated BEIR.
- **RTEB** is the main RTEB English set.
- **BM25** is bm25s Lucene BM25 with k1 = 0.9 and b = 0.4, over stemmed English words without stopwords (Pyserini's defaults).

[shimmer](https://huggingface.co/minishlab/shimmer) outperforms BM25 on all three benchmarks without using any corpus statistics, and outperforms blink-8M by a wide margin. For per-dataset results, see the [model card](https://huggingface.co/minishlab/shimmer).

### Multilingual

[shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual) is built from [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) in the same way. All scores are nDCG@10.

| Benchmark | blink-multilingual-64M | BM25 | shimmer-multilingual |
|:--|--:|--:|--:|
| MIRACL | 23.8 | 20.4 | 34.4 |
| NanoMIRACL | 65.4 | 52.3 | 66.2 |
| MNanoBEIR | 41.2 | 43.9 | 48.1 |
| MMTEB(Multilingual, v2.1) retrieval | 48.8 | 44.2 | 51.9 |
| RTEB(beta) | 27.6 | 36.8 | 38.6 |

- **MIRACL** is the MIRACL dev set with every corpus in full, all 18 languages.
- **NanoMIRACL** and **MNanoBEIR** come from [HAKARI-Bench](https://github.com/hakari-bench/hakari-bench): MIRACL reduced to 10,000 documents per language, and NanoBEIR in 14 languages.
- **MMTEB(Multilingual, v2.1) retrieval** is the retrieval part of the MMTEB leaderboard, without the synthetic LEMBPasskeyRetrieval.
- **RTEB** is the main RTEB set.
- **BM25** is MTEB's leaderboard baseline (`baseline-bm25s`: k1 = 1.5, b = 0.75, with language-specific stop words and stemmers).

shimmer-multilingual outperforms BM25 and blink-multilingual-64M on all five benchmarks. For per-language and per-task results, see the [model card](https://huggingface.co/minishlab/shimmer-multilingual).

## CoIR Results (Code)

[blink-code-16M](https://huggingface.co/minishlab/blink-code-16M) is evaluated on [CoIR](https://github.com/CoIR-team/coir), the standard code retrieval benchmark: 10 tasks covering text-to-code, code-to-code, code-to-text and code Q&A. All scores are nDCG@10. We compare against BM25 and our older code models.

| Model | Mean | Apps | CSN | CFMT | CFST | CSNCC | CTContest | CTDL | CosQA | SO | Text2SQL |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M) | 46.82 | 6.08 | 53.59 | 51.72 | 65.87 | 51.42 | 57.31 | 38.34 | 24.34 | 64.03 | 55.45 |
| BM25 | 42.31 | 4.76 | 40.86 | 59.19 | 68.15 | 53.97 | 47.78 | 34.42 | 18.75 | 70.26 | 24.94 |
| [potion-code-16M-v2](https://huggingface.co/minishlab/potion-code-16M-v2) | 40.67 | 5.05 | 46.34 | 46.50 | 54.40 | 43.70 | 48.55 | 33.48 | 24.39 | 60.13 | 44.12 |
| [potion-code-16M](https://huggingface.co/minishlab/potion-code-16M) | 38.78 | 4.11 | 43.10 | 45.09 | 52.24 | 43.09 | 45.40 | 32.81 | 22.19 | 58.10 | 41.66 |

<details>
  <summary>  Task Abbreviations </summary>

- CSN: CodeSearchNet
- CFMT: CodeFeedbackMT
- CFST: CodeFeedbackST
- CSNCC: CodeSearchNetCC
- CTContest: CodeTransContest
- CTDL: CodeTransDL
- SO: StackOverflow
</details>

[blink-code-16M](https://huggingface.co/minishlab/blink-code-16M) scores 4.51 points above BM25 and 6.15 above potion-code-16M-v2. It is best on 5 of 10 tasks, while BM25 is still ahead on CodeFeedback, CodeSearchNetCC and StackOverflow. Combining it with BM25 in a hybrid search raises the mean to 49.36. For more code benchmarks, see the [model card](https://huggingface.co/minishlab/blink-code-16M).

## Training Results

The main results for Model2Vec training are outlined in this section.

We compare six different architectures for our main results:
- `tfidf`: A TF-IDF model with a scikit-learn `LogisticRegressionCV` on top.
- `fasttext`: A supervised [fastText](https://fasttext.cc/) classifier.
- `model2vec + logreg`: A model2vec model ([potion-base-32M](https://huggingface.co/minishlab/potion-base-32M)) with a scikit-learn `LogisticRegressionCV` on top.
- `model2vec full finetune`: A model2vec classifier with the full model finetuned, starting from [potion-base-32M](https://huggingface.co/minishlab/potion-base-32M). This uses our `StaticModelForClassification`.
- `setfit`: A [SetFit](https://github.com/huggingface/setfit/tree/main) model trained using [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) as a base model.
- `minilm full finetune`: A [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model, fully finetuned as a sequence classifier using the Hugging Face `Trainer`.

We use 26 classification datasets, using 1000 examples from the train set, and the full test set. The scores are weighted F1 scores on the test set. No parameters were tuned on any validation set. All datasets except `banking77` ([mteb/banking77](https://huggingface.co/datasets/mteb/banking77)) and `clinc_oos` ([clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos)) were taken from the [Setfit organization on Hugging Face](https://huggingface.co/datasets/SetFit).

| dataset                    | tfidf | fasttext | model2vec + logreg | model2vec full finetune | setfit | minilm full finetune |
|:---------------------------|------:|---------:|-------------------:|------------------------:|-------:|---------------------:|
| 20_newgroups               | 52.13 |    28.27 |              56.24 |                   58.14 |  61.28 |                58.49 |
| ade                        | 79.76 |    76.25 |              79.20 |                   75.65 |  80.23 |                82.81 |
| ag_news                    | 82.91 |    77.09 |              86.70 |                   87.00 |  87.69 |                87.95 |
| amazon_counterfactual      | 92.77 |    93.00 |              90.96 |                   91.31 |  90.81 |                94.85 |
| amazon_polarity            | 78.36 |    74.30 |              82.04 |                   83.25 |  78.87 |                87.77 |
| banking77                  | 69.60 |    53.23 |              79.95 |                   75.61 |  56.42 |                48.72 |
| bbc                        | 96.60 |    95.30 |              95.80 |                   96.41 |  94.59 |                96.70 |
| clinc_oos                  | 56.71 |    39.67 |              68.11 |                   68.89 |  41.82 |                38.53 |
| emotion                    | 61.88 |    56.48 |              65.57 |                   66.46 |  60.73 |                81.22 |
| enron_spam                 | 96.30 |    95.50 |              96.40 |                   96.95 |  96.05 |                96.85 |
| ethos                      | 61.82 |    58.31 |              69.38 |                   63.11 |  67.66 |                74.70 |
| hatespeech_offensive       | 80.59 |    77.78 |              83.54 |                   84.90 |  85.50 |                86.20 |
| imdb                       | 81.78 |    78.03 |              85.34 |                   86.08 |  82.92 |                81.30 |
| insincere_questions        | 90.79 |    91.89 |              93.50 |                   93.24 |  94.43 |                94.09 |
| massive_intent             | 67.54 |    63.99 |              73.83 |                   72.00 |  62.32 |                67.00 |
| massive_scenario           | 79.60 |    77.37 |              82.86 |                   83.91 |  81.24 |                86.53 |
| senteval_cr                | 74.89 |    73.78 |              77.03 |                   79.11 |  82.52 |                86.00 |
| sst2                       | 72.16 |    70.70 |              79.76 |                   81.33 |  82.81 |                82.26 |
| sst5                       | 31.12 |    33.02 |              32.34 |                   37.71 |  40.96 |                35.65 |
| student                    | 79.74 |    75.39 |              83.20 |                   85.60 |  87.27 |                89.22 |
| subj                       | 86.95 |    87.39 |              89.20 |                   89.79 |  89.90 |                92.65 |
| toxic_conversations        | 88.30 |    88.48 |              90.44 |                   88.30 |  91.45 |                89.93 |
| trec                       | 67.68 |    66.50 |              56.34 |                   55.97 |  57.79 |                73.58 |
| tweet_sentiment_extraction | 57.88 |    52.53 |              64.96 |                   64.45 |  72.07 |                72.79 |
| tweet_stance_abortion      | 63.58 |    64.11 |              71.99 |                   68.33 |  66.86 |                69.72 |
| yelp_review_full           | 45.21 |    41.77 |              48.42 |                   50.96 |  48.38 |                48.54 |


|         | tfidf | fasttext | model2vec + logreg | model2vec full finetune | setfit | minilm full finetune |
|:--------|------:|---------:|-------------------:|------------------------:|-------:|---------------------:|
| average |  72.9 |     68.9 |               76.3 |                    76.3 |   74.7 |                 77.1 |


The fully finetuned MiniLM model has the highest average score, followed by the two model2vec variants, which both outperform `setfit`. Full fine-tuning of model2vec scores higher than logistic regression on 17 of the 26 datasets, but loses heavily on a few, such as `ethos` and `banking77`, which leads to the same average score. Our advice is to test both if you can use `potion-base-32m`, and to use full fine-tuning if you are starting from another base model.

The table below shows inference speed. The model2vec full finetune is about 80x faster than `setfit` and about 295x faster than the `minilm full finetune`, and comes close to the speed of `tfidf` and `fasttext`.


|                  | tfidf | fasttext | model2vec + logreg | model2vec full finetune | setfit | minilm full finetune |
|:-----------------|------:|---------:|-------------------:|------------------------:|-------:|---------------------:|
| samples / second | 93718 |    96288 |              32869 |                   81018 |   1010 |                  274 |
