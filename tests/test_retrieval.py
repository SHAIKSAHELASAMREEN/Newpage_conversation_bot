from app.retrieval.bm25 import BM25
from app.retrieval.retriever import per_doc_quota, retrieve
from app.retrieval.targets import resolve_targets
from app.retrieval.tokenize import tokenize


def test_tokenizer_keeps_domain_tokens_and_aliases():
    t = tokenize("Experience with C++, C#, Node.js and K8s; REST APIs")
    assert {"c++", "c#", "node.js", "kubernetes", "api"} <= set(t)
    assert "with" not in t


def test_bm25_prefers_exact_term():
    idx = BM25(["python and fastapi services", "react frontend and css", "kubernetes helm charts"])
    assert idx.scores("kubernetes").argmax() == 2
    assert idx.scores("nonexistentterm").sum() == 0


def test_quota_shrinks_with_more_docs_but_has_floor():
    assert per_doc_quota(2, 14, 2, 5) == 5
    assert per_doc_quota(5, 14, 2, 5) == 2
    assert per_doc_quota(9, 14, 2, 5) == 2


def test_target_resolution(loaded):
    labels = lambda q: [d.label.split(":")[0] for d in resolve_targets(loaded, q)[0]]
    assert labels("What am I missing for Job #2?") == ["Resume", "Job #2"]
    assert labels("compare jobs 1 and 3") == ["Resume", "Job #1", "Job #3"]
    assert labels("how do I fit the second job?") == ["Resume", "Job #2"]
    assert labels("how do I fit the last job?") == ["Resume", "Job #3"]
    assert labels("what about Pixelbloom?") == ["Resume", "Job #3"]
    assert labels("Do I know Kubernetes?") == ["Resume", "Job #1", "Job #2", "Job #3"]
    # a reference to a job that doesn't exist falls back to everything instead of silently returning nothing
    assert len(labels("job #9?")) == 4


def test_every_target_doc_is_represented(loaded, embedder):
    docs, _ = resolve_targets(loaded, "which job fits me best?")
    hits = retrieve(loaded, "which job fits me best?", docs, embedder, 14, 2, 5)
    assert {h.chunk.doc_id for h in hits} == {d.id for d in docs}


def test_relevant_chunk_retrieved(loaded, embedder):
    jobs = {d.job_number: d for d in loaded.jobs}
    hits = retrieve(loaded, "GCP Vertex AI experience required", [jobs[2]], embedder, 14, 1, 2)
    assert any("Vertex" in h.chunk.text for h in hits)
    hits = retrieve(loaded, "Kubernetes migration EKS Helm", [loaded.resume], embedder, 14, 1, 2)
    assert any("EKS" in h.chunk.text for h in hits)


def test_hits_returned_in_reading_order(loaded, embedder):
    docs, _ = resolve_targets(loaded, "anything")
    hits = retrieve(loaded, "python", docs, embedder, 14, 2, 3)
    keys = [(docs.index(next(d for d in docs if d.id == h.chunk.doc_id)), h.chunk.index) for h in hits]
    assert keys == sorted(keys)
