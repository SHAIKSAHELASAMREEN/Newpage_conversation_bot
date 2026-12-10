"""Tokenizer shared by BM25 and the hashing embedder.

Career text has tokens generic tokenizers destroy ("C++", "C#", ".NET", "Node.js"),
and the same skill appears under several spellings ("k8s"/"kubernetes"). A tiny alias
table fixes the worst of it for lexical matching without needing a thesaurus.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*|\.net", re.I)
_STOP = frozenset(
    "a an and are as at be by for from has have i in is it its me my of on or our that the their "
    "this to we with you your will can do does did how what which who about into than then there "
    "if not but so such they them these those been being was were also any all more most other".split()
)
ALIASES = {
    "k8s": "kubernetes", "js": "javascript", "ts": "typescript", "nodejs": "node.js", "node": "node.js",
    "golang": "go", "postgres": "postgresql", "psql": "postgresql", "ml": "machine-learning",
    "ai": "artificial-intelligence", "aws": "amazon-web-services", "gcp": "google-cloud",
    "ci/cd": "cicd", "ci-cd": "cicd", "py": "python", "tf": "terraform", "react.js": "react",
    "reactjs": "react", "vue.js": "vue", "llms": "llm", "dotnet": ".net",
}


def _norm(tok: str) -> str:
    tok = tok.lower().rstrip(".-/")
    if tok in ALIASES:
        return ALIASES[tok]
    # crude plural folding, only for plain words ("apis" -> "api"); never for "node.js", "c++", "k8s"
    if tok.isalpha() and len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return ALIASES.get(tok, tok)


def tokenize(text: str) -> list[str]:
    return [t for t in (_norm(m) for m in _TOKEN.findall(text)) if t and t not in _STOP]
