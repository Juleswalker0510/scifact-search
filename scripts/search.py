"""Search the abstracts: a desktop window, or one query in the terminal.

python scripts/search.py
python scripts/search.py "vitamin D and bone density"
"""

import argparse

from search_engine.config import DEFAULT_CONFIG, load_config
from search_engine.data import load_corpus
from search_engine.engine import build_engine
from search_engine.index import InvertedIndex
from search_engine.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query", nargs="?", help="leave out to open the desktop window")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = load_config(args.config)
    system = next(s for s in config["systems"] if s["name"] == config["search"]["system"])
    engine = build_engine(
        system,
        config,
        load_corpus(config["paths"]["data"]),
        InvertedIndex.load(config["paths"]["index"]),
        Tokenizer(config["tokenizer"]),
    )
    top_k = config["search"]["top_k"]

    if args.query is None:
        from search_engine.gui import SearchApp  # imported here: some servers lack Tkinter

        SearchApp(engine, top_k).run()
        return

    results = engine.search(args.query, top_k)
    if not results:
        print("No results found.")
    for r in results:
        print(f"{r.rank}. {r.title}\n   Document {r.doc_id}, score {r.score:.3f}\n   {r.snippet}\n")


if __name__ == "__main__":
    main()
