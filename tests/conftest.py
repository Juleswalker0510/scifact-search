import pytest

from search_engine.index import InvertedIndex
from search_engine.tokenizer import Tokenizer, download_nltk_data

CORPUS = {
    "d1": {
        "title": "Aspirin lowers heart attack risk",
        "abstract": "We gave aspirin to 500 patients. Heart attack rates fell in the aspirin group.",
    },
    "d2": {
        "title": "Sleep and memory in mice",
        "abstract": "Mice deprived of sleep performed worse. One group also received aspirin.",
    },
    "d3": {
        "title": "Gene expression in yeast",
        "abstract": "Yeast cells were grown in glucose. Expression changed after one hour.",
    },
}


@pytest.fixture(scope="session", autouse=True)
def nltk_data():
    download_nltk_data()


@pytest.fixture(scope="session")
def corpus():
    return CORPUS


@pytest.fixture(scope="session")
def tokenizer(nltk_data):
    return Tokenizer("stem")


@pytest.fixture(scope="session")
def index(corpus, tokenizer):
    return InvertedIndex.build(corpus, tokenizer)
