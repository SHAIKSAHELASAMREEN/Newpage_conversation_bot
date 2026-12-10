import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("LOG_LEVEL", "WARNING")
SAMPLES = Path(__file__).resolve().parent.parent / "app" / "samples"


@pytest.fixture(scope="session")
def embedder():
    from app.retrieval.embeddings import HashingEmbedder
    return HashingEmbedder()  # offline + deterministic; model quality is covered by eval/, not unit tests


@pytest.fixture
def engine(embedder):
    from app.config import Settings
    from app.llm.mock_llm import MockLLM
    from app.models import SessionStore
    from app.service import Engine
    s = Settings()
    return Engine(s, embedder, MockLLM(), SessionStore(3600, 50))


@pytest.fixture
def loaded(engine):
    """A session with the sample resume + 3 jobs."""
    s = engine.sessions.create()
    for kind, f in [("resume", "resume.txt"), ("job", "job1.txt"), ("job", "job2.txt"), ("job", "job3.txt")]:
        engine.add_document(s, kind=kind, filename=f, data=(SAMPLES / f).read_bytes())
    return s


@pytest.fixture
def client(engine):
    from app.main import create_app
    with TestClient(create_app(engine.settings, engine)) as c:
        yield c
