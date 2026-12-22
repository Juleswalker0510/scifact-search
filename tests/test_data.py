import json

from search_engine.data import load_corpus, load_split


def write_dataset(folder):
    (folder / "qrels").mkdir()
    docs = [{"_id": "1", "title": "T", "text": "A"}, {"_id": "2", "title": "U", "text": "B"}]
    queries = [{"_id": "q1", "text": "one"}, {"_id": "q2", "text": "two"}]
    (folder / "corpus.jsonl").write_text("\n".join(map(json.dumps, docs)))
    (folder / "queries.jsonl").write_text("\n".join(map(json.dumps, queries)))
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\t2\t1\nq1\t1\t0\n"
    )


def test_corpus_fields(tmp_path):
    write_dataset(tmp_path)
    assert load_corpus(tmp_path)["1"] == {"title": "T", "abstract": "A"}


def test_split_keeps_only_its_own_queries_and_relevant_documents(tmp_path):
    write_dataset(tmp_path)
    queries, qrels = load_split(tmp_path, "test")
    assert queries == {"q1": "one"}
    assert qrels == {"q1": {"2": 1}}
