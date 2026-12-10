"""The chat turn: resolve targets -> retrieve -> prompt -> stream -> verify -> trace."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Iterator

from app.config import Settings
from app.llm.base import LLM, Delta, LLMError, Usage
from app.models import Session, Turn
from app.observability import (CHAT_TOTAL, GUARDRAIL_HITS, LLM_TOKENS, RETRIEVAL_SECONDS, TOTAL_SECONDS,
                               TTFT_SECONDS, log_event)
from app.rag.guardrails import check_citations, looks_like_injection
from app.rag.prompts import SYSTEM_PROMPT, build_messages
from app.retrieval.embeddings import Embedder
from app.retrieval.retriever import retrieve
from app.retrieval.targets import resolve_targets

log = logging.getLogger("app.chat")


def _retrieval_query(question: str, history: list[Turn]) -> str:
    """Short follow-ups ("and for Job #2?") carry no topic on their own, so borrow the previous
    question. A cheap stand-in for LLM query rewriting (one less model call per turn)."""
    if history and len(question.split()) < 7:
        return f"{history[-1].question} {question}"
    return question


def chat_turn(session: Session, question: str, *, settings: Settings, embedder: Embedder, llm: LLM) -> Iterator[dict]:
    t0 = time.perf_counter()
    msg_id = uuid.uuid4().hex[:12]
    question = question.strip()

    if not question:
        yield {"event": "error", "data": {"message": "Please type a question."}}
        return
    if len(question) > settings.max_question_chars:
        yield {"event": "error", "data": {"message": f"Question too long (max {settings.max_question_chars} characters)."}}
        return
    if not session.docs:
        yield {"event": "error", "data": {"message": "Upload a resume and at least one job posting first."}}
        return
    if looks_like_injection(question):
        GUARDRAIL_HITS.labels("question_injection_phrase").inc()  # logged, not blocked: users do paste odd text

    with session.lock:
        history = session.history[-settings.history_turns:]
        docs, reason = resolve_targets(session, question)
        t_ret = time.perf_counter()
        hits = retrieve(session, _retrieval_query(question, history), docs, embedder,
                        settings.retrieval_total_k, settings.retrieval_min_per_doc, settings.retrieval_max_per_doc)
        retrieval_s = time.perf_counter() - t_ret
        RETRIEVAL_SECONDS.observe(retrieval_s)
        messages = build_messages(session, hits, question, history)

    sources = [{"id": h.chunk.id, "doc": h.chunk.doc_label, "section": h.chunk.section, "text": h.chunk.text,
                "dense": round(h.dense, 3), "bm25": round(h.bm25, 2)} for h in hits]
    yield {"event": "meta", "data": {"message_id": msg_id, "targets": [d.label for d in docs],
                                       "reason": reason, "sources": sources, "llm": llm.name}}

    parts: list[str] = []
    usage = Usage()
    ttft = None
    try:
        for ev in llm.stream(SYSTEM_PROMPT, messages, settings.llm_max_tokens):
            if isinstance(ev, Delta):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                    TTFT_SECONDS.observe(ttft)
                parts.append(ev.text)
                yield {"event": "token", "data": {"t": ev.text}}
            elif isinstance(ev, Usage):
                usage = ev
    except LLMError as e:
        CHAT_TOTAL.labels("llm_error").inc()
        log_event(log, "chat_failed", session=session.id, message_id=msg_id, error=str(e))
        yield {"event": "error", "data": {"message": str(e)}}
        return

    raw = "".join(parts)
    if usage.stop_reason == "refusal":
        CHAT_TOTAL.labels("refusal").inc()
        yield {"event": "error", "data": {"message": "The model declined to answer this request."}}
        return
    truncated = usage.stop_reason == "max_tokens"

    answer, cited, invalid, no_evidence = check_citations(raw, {h.chunk.id for h in hits})
    grounded = bool(cited)
    if invalid:
        GUARDRAIL_HITS.labels("invalid_citation").inc(len(invalid))
    if not grounded and not no_evidence:
        GUARDRAIL_HITS.labels("uncited_answer").inc()
    outcome = "no_evidence" if no_evidence else ("grounded" if grounded else "unverified")
    CHAT_TOTAL.labels(outcome).inc()
    LLM_TOKENS.labels("input").inc(usage.input_tokens)
    LLM_TOKENS.labels("output").inc(usage.output_tokens)
    total_s = time.perf_counter() - t0
    TOTAL_SECONDS.observe(total_s)

    with session.lock:
        session.history.append(Turn(msg_id, question, answer))

    # One trace line per turn: enough to debug "why did it say that?" without logging resume text.
    trace = dict(session=session.id, message_id=msg_id, outcome=outcome, targets=[d.label for d in docs],
                 retrieved=[h.chunk.id for h in hits], cited=cited, invalid_citations=invalid,
                 question_chars=len(question), input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                 retrieval_ms=round(retrieval_s * 1000), ttft_ms=round((ttft or 0) * 1000),
                 total_ms=round(total_s * 1000), model=usage.model or llm.name, truncated=truncated)
    if settings.log_content:
        trace["question"] = question
    log_event(log, "chat_turn", **trace)

    yield {"event": "done", "data": {"message_id": msg_id, "answer": answer, "citations": cited,
                                       "invalid_citations": invalid, "grounded": grounded, "no_evidence": no_evidence,
                                       "truncated": truncated, "latency_ms": round(total_s * 1000),
                                       "usage": {"input": usage.input_tokens, "output": usage.output_tokens}}}
