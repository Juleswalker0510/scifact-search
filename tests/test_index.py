from search_engine.index import InvertedIndex


def test_postings_are_separated_by_field(index, tokenizer):
    aspirin = index.postings[tokenizer.tokenize("aspirin")[0]]
    assert aspirin["title"] == [["d1", 1]]
    assert aspirin["abstract"] == [["d1", 2], ["d2", 1]]
    assert aspirin["all"] == [["d1", 3], ["d2", 1]]


def test_document_frequency_counts_documents_not_fields(index, tokenizer):
    assert index.document_frequency(tokenizer.tokenize("aspirin")[0]) == 2
    assert index.document_frequency("notaword") == 0


def test_save_and_load(index, tmp_path):
    index.save(tmp_path / "index.json")
    loaded = InvertedIndex.load(tmp_path / "index.json")
    assert loaded.postings == index.postings
    assert loaded.avg_lengths == index.avg_lengths
    assert loaded.tokenizer_mode == index.tokenizer_mode
