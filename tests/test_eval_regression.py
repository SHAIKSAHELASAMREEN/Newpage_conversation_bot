import os


def test_retrieval_recall_regression(monkeypatch, capsys):
    """Guard against chunking/retrieval changes silently making retrieval worse (hashing embedder, k=2)."""
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "hashing")
    from eval.retrieval_eval import CASES, main
    hybrid_hits = main(k=2)
    assert hybrid_hits / len(CASES) >= 0.80
