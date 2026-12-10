"""Decide *which documents* a question is about, before doing any similarity search.

This is the single most useful trick for this use case. "How does my experience align with
Job #2?" is a metadata-scoped question; pure vector search would happily return Job #1's
chunks because they're textually similar. Deterministic parsing is cheap, explainable and
testable, so it runs before (and instead of) asking an LLM to route.
"""
from __future__ import annotations

import re
from collections import Counter

from app.models import Document, Session
from app.retrieval.tokenize import tokenize

_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
        "fifth": 5, "5th": 5, "last": -1}
_NUMS = re.compile(r"(?:job|role|position|posting|jd|listing)s?\s*#?\s*(\d+(?:\s*(?:,|and|&|or|vs\.?|versus|/)\s*#?\s*\d+)*)", re.I)
_ORDINAL = re.compile(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last)\s+(?:job|role|position|posting|jd|listing)", re.I)
_GENERIC = frozenset("job role position engineer senior junior staff lead manager developer software "
                     "analyst specialist team company inc corp ltd remote hybrid".split())


def resolve_targets(session: Session, question: str) -> tuple[list[Document], str]:
    """-> (documents to retrieve from, human-readable reason for the trace)."""
    jobs = session.jobs
    wanted: set[int] = set()

    for m in _NUMS.finditer(question):
        wanted.update(int(n) for n in re.findall(r"\d+", m.group(1)))
    for m in _ORDINAL.finditer(question):
        n = _ORD[m.group(1).lower()]
        wanted.add(len(jobs) if n == -1 else n)

    by_number = {d.job_number: d for d in jobs}
    picked = [by_number[n] for n in sorted(wanted) if n in by_number]
    reason = "explicit job reference" if picked else ""

    if not picked and jobs:  # company / title mentioned by name? use tokens unique to one label
        label_tokens = {d.id: set(tokenize(d.label.split(":", 1)[-1])) - _GENERIC for d in jobs}
        freq = Counter(t for ts in label_tokens.values() for t in ts)
        q = set(tokenize(question))
        picked = [d for d in jobs if any(freq[t] == 1 and t in q for t in label_tokens[d.id])]
        reason = "job named in question" if picked else ""

    if picked:
        docs = ([session.resume] if session.resume else []) + picked
        return docs, reason
    return list(session.docs), "no specific job referenced: all documents"
