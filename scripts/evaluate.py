"""Evaluate every system in the config on the held-out test claims.

Writes the metrics, the plots and the results table in the README.
"""

import argparse

import pandas as pd

from search_engine.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from search_engine.data import load_corpus, load_split
from search_engine.engine import build_engine
from search_engine.evaluation import evaluate
from search_engine.index import InvertedIndex
from search_engine.plots import plot_changes, plot_systems
from search_engine.tokenizer import Tokenizer

README = PROJECT_ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def to_markdown(summary: pd.DataFrame) -> str:
    """Markdown table with the best value(s) in each column in bold."""
    rounded = summary.round(3)
    lines = [
        "| System | " + " | ".join(rounded.columns) + " |",
        "|---|" + "---:|" * len(rounded.columns),
    ]
    for label, row in rounded.iterrows():
        cells = [f"**{v:.3f}**" if v == rounded[c].max() else f"{v:.3f}" for c, v in row.items()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(table: str) -> None:
    text = README.read_text(encoding="utf-8")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    README.write_text(f"{before}{START}\n{table}\n{END}{after}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--no-readme", action="store_true", help="leave README.md unchanged")
    args = parser.parse_args()

    config = load_config(args.config)
    corpus = load_corpus(config["paths"]["data"])
    queries, qrels = load_split(config["paths"]["data"], "test")
    index = InvertedIndex.load(config["paths"]["index"])
    tokenizer = Tokenizer(config["tokenizer"])

    summary, per_query = {}, {}
    for system in config["systems"]:
        engine = build_engine(system, config, corpus, index, tokenizer)
        scores = evaluate(engine, queries, qrels)
        summary[system["label"]] = scores.mean()
        per_query[system["label"]] = scores["nDCG@10"]
        print(f"{system['label']:<36} nDCG@10 = {scores['nDCG@10'].mean():.3f}")

    summary = pd.DataFrame(summary).T.rename_axis("System")
    per_query = pd.DataFrame(per_query)

    out = config["paths"]["results"]
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "test_metrics.csv", float_format="%.4f")
    per_query.to_csv(out / "test_ndcg_per_query.csv", float_format="%.4f")
    plot_systems(summary, out / "ndcg_by_system.png")
    plot_changes(per_query, config["systems"][0]["label"], out / "changes_vs_baseline.png")
    if not args.no_readme:
        update_readme(to_markdown(summary))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
