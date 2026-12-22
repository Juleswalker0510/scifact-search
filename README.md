# SciFact Search

A search engine for biomedical abstracts, built from scratch in Python, that finds the papers relevant to a scientific claim.

**BM25 raised nDCG@10 from 0.640 to 0.681 over TF-IDF on 300 held-out claims. Field weighting, synonyms and phrase matching added nothing further.**

<!-- results:start -->
| System | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | P@10 |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0.640 | 0.590 | **0.821** | **0.916** | **0.090** |
| BM25 (single field) | **0.681** | **0.645** | 0.806 | **0.916** | 0.089 |
| Field-weighted BM25 | 0.677 | 0.642 | 0.803 | 0.913 | 0.089 |
| BM25F | 0.675 | 0.639 | 0.803 | 0.913 | 0.089 |
| Field-weighted BM25 + synonyms | 0.674 | 0.641 | 0.793 | 0.907 | 0.088 |
| Field-weighted BM25 + phrase boost | 0.677 | 0.642 | 0.803 | 0.913 | 0.089 |
<!-- results:end -->

*300 held-out test claims, 5,183 abstracts. Higher is better; best in bold.*

## What it does

You type a claim, such as "aspirin reduces heart attack risk", and the engine ranks 5,183 paper abstracts by how relevant they are. It shows each paper's best-matching sentence with your terms highlighted. The index, ranking models, query expansion and metrics are written from scratch, with NLTK used only for text processing. The project measures which classic search techniques help on scientific text and which don't.

## Approach

- **Text processing:** lower-casing, stopword removal and Porter stemming. Lemmatisation is available for comparison.
- **Inverted index with fields:** titles and abstracts are indexed separately, so a title match can count for more.
- **Four rankers, one interface:** they share the same index and text processing, so differences come from the ranking alone.

| Ranker | How it scores a document |
|---|---|
| TF-IDF | Cosine similarity, title and abstract as one text |
| BM25 | Adds term saturation and length correction, still one text |
| Field-weighted BM25 | Scores each field with BM25, then adds the weighted scores |
| BM25F | Combines weighted term counts across fields, then scores once |

- **Query expansion:** up to two WordNet synonyms per word, at half weight.
- **Phrase boost:** doubles the score of documents containing the whole query as a phrase.
- **Evaluation:** experiments use the training claims. The test claims are used only for the table above.

## Results

![nDCG@10 for each system](results/ndcg_by_system.png)

![Queries improved and harmed compared with TF-IDF](results/changes_vs_baseline.png)

**Why nDCG@10 and not precision@10?** Most claims have only one relevant abstract, so even a perfect system scores about 0.1 on precision@10. nDCG@10 rewards placing that abstract near the top.

**What I learned**

- **BM25 beats TF-IDF by ordering results better, not by finding more.** It improved 73 claims and hurt 36. Recall@10 was slightly lower (0.806 vs 0.821), but the first relevant paper ranked higher (MRR@10 0.645 vs 0.590).
- **Separate title and abstract fields didn't help.** Plain BM25 scored 0.681, field-weighted BM25 0.677 and BM25F 0.675, which are too close to separate. Titles are short, and plain BM25 already includes their words.
- **BM25F is easier to tune.** On the training claims it scored 0.677 to 0.681 for any title weight from 1 to 8. Field-weighted BM25 fell from 0.672 to 0.541 as the weight rose from 0.5 to 8, because each field saturates separately.
- **WordNet synonyms didn't help.** A small training gain (0.672 to 0.677) became a small test loss (0.677 to 0.674). WordNet often picks the wrong sense: "leads" adds "Pb", the metal.
- **Whole-query phrase matching doesn't suit full-sentence claims.** It applied to 1 of 809 training claims.

**Limitations:** I tuned only the title weight, not k1 or b. All the models match words, so they can't connect different terms for the same idea.

## How to run it

Written for Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py     # SciFact and NLTK data, once
python scripts/build_index.py       # build the index
python scripts/evaluate.py          # test metrics, plots and the table above
```

Search it yourself:

```bash
python scripts/search.py                              # desktop window
python scripts/search.py "vitamin D and bone density" # terminal
```

Run the tests with `pytest`. All settings are in `configs/default.yaml`. Nothing is random and ties are broken by document ID, so repeated runs give identical results.

## Project structure

```
├── configs/default.yaml     # every setting, and the systems to compare
├── scripts/                 # download_data, build_index, evaluate, search
├── src/search_engine/
│   ├── data.py              # load documents, claims and judgments
│   ├── tokenizer.py         # text processing
│   ├── index.py             # inverted index
│   ├── ranking.py           # TF-IDF, BM25, field-weighted BM25, BM25F
│   ├── expansion.py         # WordNet synonyms
│   ├── phrase.py            # phrase matching
│   ├── engine.py            # the full query pipeline
│   ├── snippets.py          # snippets and highlighting
│   ├── metrics.py           # nDCG, MRR, recall, precision
│   ├── evaluation.py        # run a system over judged queries
│   ├── plots.py
│   └── gui.py               # desktop window
├── notebooks/               # experiments on the training claims
├── results/                 # generated metrics and plots
└── tests/
```

## Credits

- **Data:** [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020, *Fact or Fiction: Verifying Scientific Claims*), licensed CC BY-NC 2.0, in the version packaged by [BEIR](https://github.com/beir-cellar/beir) (Thakur et al., 2021). The data is downloaded by a script and not included here.
- **Libraries:** NLTK, pandas, Matplotlib, PyYAML.

This project began as university coursework and was rebuilt on a public dataset. The code is under the MIT licence.
