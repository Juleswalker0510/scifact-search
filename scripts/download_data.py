"""Download SciFact (BEIR version) and the NLTK data. Run once."""

import argparse
import io
import urllib.request
import zipfile

from search_engine.config import DEFAULT_CONFIG, load_config
from search_engine.data import load_corpus, load_split
from search_engine.tokenizer import download_nltk_data

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
EXPECTED_DOCS, EXPECTED_TEST_QUERIES = 5183, 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    data_dir = load_config(parser.parse_args().config)["paths"]["data"]

    if not (data_dir / "corpus.jsonl").exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        # The zip holds one folder called "scifact".
        archive.extractall(data_dir.parent)

    docs = len(load_corpus(data_dir))
    test_queries = len(load_split(data_dir, "test")[0])
    if (docs, test_queries) != (EXPECTED_DOCS, EXPECTED_TEST_QUERIES):
        raise SystemExit(
            f"Expected {EXPECTED_DOCS} documents and {EXPECTED_TEST_QUERIES} test queries, "
            f"found {docs} and {test_queries}. Delete {data_dir} and try again."
        )
    download_nltk_data()
    print(f"Ready: {docs} documents and {test_queries} test queries in {data_dir}")


if __name__ == "__main__":
    main()
