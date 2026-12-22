# SciFact Search

A search engine for biomedical abstracts, built from scratch in Python, that finds the papers relevant to a scientific claim.

<!-- TODO: headline sentence once you have results, e.g. "nDCG@10 rose from X to Y". -->

<!-- results:start -->
*Run `python scripts/evaluate.py` to fill in this table.*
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

<!-- TODO: write this from your own results. Prompts:
- Does BM25 beat TF-IDF, and how much of any gain comes from the fields?
- Do field-weighted BM25 and BM25F differ, and why might they?
- Do WordNet synonyms help on biomedical text? Give an example from notebook 03.
- How often does the phrase boost apply to full-sentence claims?
-->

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
