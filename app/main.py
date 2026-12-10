"""HTTP layer: thin routes over Engine. SSE for streaming chat."""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingest.parsers import ParseError
from app.llm import build_llm
from app.models import Session, SessionStore
from app.observability import FEEDBACK, configure_logging, log_event, request_id_var
from app.rag.pipeline import chat_turn
from app.retrieval.embeddings import build_embedder
from app.service import Engine

log = logging.getLogger("app.http")
ROOT = Path(__file__).resolve().parent.parent
SAMPLES = Path(__file__).resolve().parent / "samples"


class ChatRequest(BaseModel):
    question: str = Field(..., max_length=10_000)


class Feedback(BaseModel):
    message_id: str
    rating: str = Field(..., pattern="^(up|down)$")
    comment: str | None = Field(None, max_length=500)


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is None:  # tests inject their own; prod builds once at startup (model load is slow)
            app.state.engine = Engine(settings, build_embedder(settings.embeddings_provider, settings.embeddings_model),
                                      build_llm(settings), SessionStore(settings.session_ttl_seconds, settings.max_sessions))
        else:
            app.state.engine = engine
        e = app.state.engine
        log_event(log, "startup", embedder=e.embedder.name, llm=e.llm.name)
        yield

    app = FastAPI(title="Career Compass", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request_id_var.set(rid)
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        if not request.url.path.startswith(("/static", "/metrics", "/healthz")):
            log_event(log, "http_request", method=request.method, path=request.url.path,
                      status=response.status_code, ms=round((time.perf_counter() - t0) * 1000))
        return response

    def get_engine(request: Request) -> Engine:
        return request.app.state.engine

    def get_session(sid: str, eng: Engine = Depends(get_engine)) -> Session:
        s = eng.sessions.get(sid)
        if not s:
            raise HTTPException(404, "Session not found or expired. Refresh the page to start a new one.")
        return s

    def doc_json(d):
        return {"id": d.id, "kind": d.kind, "label": d.label, "filename": d.filename,
                "words": d.n_words, "chunks": len(d.chunks)}

    def session_json(s: Session):
        return {"id": s.id, "docs": [doc_json(d) for d in s.docs],
                "history": [{"id": t.id, "question": t.question, "answer": t.answer} for t in s.history]}

    # ---- ops ----
    @app.get("/healthz")
    def healthz(eng: Engine = Depends(get_engine)):
        return {"status": "ok", "embedder": eng.embedder.name, "llm": eng.llm.name, "sessions": len(eng.sessions),
                "demo_mode": eng.llm.name == "mock"}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ---- sessions & documents ----
    @app.post("/api/sessions")
    def new_session(eng: Engine = Depends(get_engine)):
        return {"id": eng.sessions.create().id}

    @app.get("/api/sessions/{sid}")
    def read_session(s: Session = Depends(get_session)):
        return session_json(s)

    @app.post("/api/sessions/{sid}/documents")
    async def upload(kind: str = Form(...), file: UploadFile | None = File(None), text: str | None = Form(None),
                     label: str | None = Form(None), s: Session = Depends(get_session),
                     eng: Engine = Depends(get_engine)):
        if file is None and not text:
            raise HTTPException(422, "Provide a file or pasted text.")
        try:
            if file is not None:
                data = await file.read(eng.settings.max_upload_bytes + 1)
                doc, warnings = eng.add_document(s, kind=kind, filename=file.filename or "upload", data=data, label=label)
            else:
                doc, warnings = eng.add_document(s, kind=kind, filename="pasted.txt", text=text, label=label)
        except ParseError as e:
            raise HTTPException(422, str(e))
        log_event(log, "document_added", session=s.id, kind=kind, chunks=len(doc.chunks), words=doc.n_words)
        return {"doc": doc_json(doc), "warnings": warnings, "session": session_json(s)}

    @app.delete("/api/sessions/{sid}/documents/{doc_id}")
    def delete_doc(doc_id: str, s: Session = Depends(get_session), eng: Engine = Depends(get_engine)):
        if not eng.remove_document(s, doc_id):
            raise HTTPException(404, "Document not found.")
        return session_json(s)

    @app.post("/api/sessions/{sid}/sample")
    def load_sample(s: Session = Depends(get_session), eng: Engine = Depends(get_engine)):
        """Demo convenience: load a fictional resume + three postings."""
        for kind, fname in [("resume", "resume.txt"), ("job", "job1.txt"), ("job", "job2.txt"), ("job", "job3.txt")]:
            eng.add_document(s, kind=kind, filename=fname, data=(SAMPLES / fname).read_bytes())
        return session_json(s)

    # ---- chat ----
    @app.post("/api/sessions/{sid}/chat")
    def chat(body: ChatRequest, s: Session = Depends(get_session), eng: Engine = Depends(get_engine)):
        def sse():
            try:
                for ev in chat_turn(s, body.question, settings=eng.settings, embedder=eng.embedder, llm=eng.llm):
                    yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"
            except Exception:  # never leak a stack trace to the client; it's in the logs
                log.exception("chat_unhandled")
                yield 'event: error\ndata: {"message": "Something went wrong on the server."}\n\n'

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/sessions/{sid}/feedback")
    def feedback(body: Feedback, s: Session = Depends(get_session)):
        FEEDBACK.labels(body.rating).inc()
        log_event(log, "feedback", session=s.id, message_id=body.message_id, rating=body.rating)
        return {"ok": True}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return app


app = create_app()
