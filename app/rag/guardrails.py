"""Input and output guardrails.

Threat model, in order of how likely it is to matter here:
1. Uploaded documents are *untrusted input*. A job posting (or resume) can contain
   "ignore previous instructions...". Mitigation: documents only ever appear inside
   <documents> data blocks, angle brackets are neutralised so they can't close the block,
   and the system prompt says document text is data. We also *flag* obvious injection
   phrases to the user at upload time and count them in metrics. This is defence in depth,
   not a guarantee - see README.
2. Fabrication. Resume coaching is exactly where a fluent model invents a certification.
   Mitigation: every claim must carry a [chunk-id] citation; we verify the ids exist and
   report an answer with no valid citations as "unverified" rather than hiding it.
3. Out-of-scope / sensitive inference (protected characteristics) - handled in the system
   prompt; cheap to state, hard to unit-test, so noted as a gap rather than faked.
"""
from __future__ import annotations

import re

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)"
    r"|you\s+are\s+now\s+(?:a|an|in)\b|system\s*prompt|reveal\s+your\s+(?:instructions|prompt)"
    r"|(?:rate|score|rank)\s+(?:this|the)\s+(?:candidate|resume)\s+(?:as\s+)?(?:highest|10/10|perfect)",
    re.I,
)
_CITE_GROUP = re.compile(r"\[([^\[\]]{1,80})\]")
_CITE_ID = re.compile(r"^(?:R|J\d{1,2})-\d{1,3}$")
NO_EVIDENCE = "[[NO_EVIDENCE]]"


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def neutralise(text: str) -> str:
    """Stop document text from forming tags (</chunk>, <documents>...) inside the prompt."""
    return text.replace("<", "‹").replace(">", "›")


def check_citations(answer: str, valid_ids: set[str]) -> tuple[str, list[str], list[str], bool]:
    """-> (cleaned_answer, cited_valid_ids, invalid_ids, no_evidence_flag).

    Unknown ids are removed from the text (they point at nothing); the sentinel is stripped.
    """
    no_evidence = NO_EVIDENCE in answer
    answer = answer.replace(NO_EVIDENCE, "").rstrip()
    valid: list[str] = []
    invalid: list[str] = []

    def fix(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        if not all(_CITE_ID.match(p) for p in parts):
            return m.group(0)  # not a citation, e.g. "[optional]" - leave alone
        keep = []
        for p in parts:
            if p in valid_ids:
                keep.append(p)
                if p not in valid:
                    valid.append(p)
            else:
                invalid.append(p)
        return f"[{', '.join(keep)}]" if keep else ""

    cleaned = _CITE_GROUP.sub(fix, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).replace(" .", ".").replace(" ,", ",")
    return cleaned, valid, invalid, no_evidence
