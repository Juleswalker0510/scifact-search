"""Build the inverted index. Run again after changing the tokenizer."""

import argparse
import time

from search_engine.config import DEFAULT_CONFIG, load_config
from search_engine.data import load_corpus
from search_engine.index import InvertedIndex
from search_engine.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)

    start = time.perf_counter()
    index = InvertedIndex.build(load_corpus(config["paths"]["data"]), Tokenizer(config["tokenizer"]))
    index.save(config["paths"]["index"])
    print(
        f"Indexed {index.num_docs} documents and {len(index.postings)} terms "
        f"in {time.perf_counter() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
