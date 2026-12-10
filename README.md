# Career Compass — resume ↔ job-posting assistant (Option 4)

> **DRAFT for the author to finish.** The factual parts (setup, architecture, what the code does, measured numbers,
> known gaps) are filled in. Sections marked **✍️** need *your own* words and experience — the assignment explicitly
> asks for your thinking, not generated text. Replace the prompts there before submitting, and re-read the rest so
> you can defend every line in the interview.

Upload a resume and several job postings, then ask: *"What skills am I missing for Job #2?"*,
*"Rank the jobs by fit"*, *"Give me interview questions for Job #1"*. Answers stream in, every claim is cited
to a passage you can open, and answers without evidence are labelled as such.

![answer](docs/screenshots/2-answer.png)
![source](docs/screenshots/3-source.png)

## 1. Setup

```bash
cp .env.example .env            # put ANTHROPIC_API_KEY in it
docker compose up --build       # http://localhost:8000
```

Without Docker:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
export ANTHROPIC_API_KEY=sk-ant-...          # omit for demo mode
uvicorn app.main:app --reload                # http://localhost:8000
python -m pytest -q                          # 32 tests, fully offline
EMBEDDINGS_PROVIDER=hashing python -m eval.retrieval_eval 2   # retrieval eval
```

Click **Load sample data** in the UI for a fictional resume + 3 postings. With no API key the app runs in **demo
mode** (a mock LLM returns the retrieved excerpts with citations) so the whole pipeline can be exercised offline.

## 2. Architecture

```
 Browser (static HTML/JS, SSE)
        │  upload / chat / feedback
        ▼
 FastAPI ── Engine (service.py) ── parsers (PDF/DOCX/TXT) ─▶ section-aware chunker ─▶ embed + BM25 index
        │                                                                   (in-memory, per session)
        └─ chat_turn (rag/pipeline.py)
             1 resolve_targets   "Job #2", "second job", "Aster" → which documents are in scope
             2 retrieve          per-document quota · dense cosine + BM25 → Reciprocal Rank Fusion
             3 build prompt      static system prompt + <inventory> + <documents><chunk id=…> + <question>
             4 stream LLM        Claude via the Anthropic SDK (SSE tokens to the browser)
             5 verify            check [R-3]/[J2-1] citations exist → grounded / unverified / no-evidence
             6 trace             one JSON log line + Prometheus metrics
```

Layout: `app/ingest` (parse, chunk) · `app/retrieval` (embeddings, BM25, targets, retriever) · `app/rag` (prompts,
guardrails, pipeline) · `app/llm` (Anthropic + mock behind one interface) · `app/main.py` (HTTP) · `static/` (UI) ·
`tests/` · `eval/`.

## 3. RAG / LLM approach and decisions

| Concern | Choice | Considered | Why |
|---|---|---|---|
| LLM | Claude via `anthropic` SDK, default `claude-opus-5-5`, effort `medium`, configurable (`LLM_MODEL`) | a cheaper Sonnet/Haiku; OpenAI | Fit analysis needs careful, calibrated reasoning over a few thousand tokens of context, and volume here is tiny, so quality beats cost. A smaller model is a one-line change if cost matters; I have **not** benchmarked the models against each other. |
| Embeddings | `BAAI/bge-small-en-v1.5` via `fastembed` (local ONNX, 384-d) | OpenAI/Voyage API embeddings; `sentence-transformers` | Resumes are PII: local means text isn't sent to a second vendor, no second API key, no per-token cost, and ONNX avoids a PyTorch install. Trade-off: weaker than large hosted models. |
| Vector store | NumPy matrix + cosine, in process | Chroma, pgvector, FAISS | A session holds ~50 chunks. A dedicated store would add a service and a failure mode for no benefit at this size. Retrieval is behind one function, so swapping is local. |
| Orchestration | Plain Python functions | LangChain / LlamaIndex | The pipeline is six steps; a framework would hide the parts the reviewer wants to see (chunking, quotas, citation checks) and add dependency churn. |
| Chunking | Split on headings (Experience, Requirements, …), pack paragraphs to ≈170 words, never cross a section, prefix embeddings with `"<doc> / <section>"` | Fixed-size sliding window | Both document types are short and structured. A fixed window straddles "Requirements" and "Benefits" and produces chunks that match everything. No overlap, since boundaries follow structure. |
| Retrieval | (1) deterministic *target resolution*, (2) hybrid dense + BM25 fused with RRF, (3) **per-document quotas** | one global top-k | See below. |

**The part I think matters most: document-scoped retrieval.** The questions are about *specific documents*
("Job #2"), and a vector search happily returns Job #1 chunks because they look similar. So before any similarity
search, `resolve_targets` parses the question (`job #2`, `jobs 1 and 3`, `the second job`, a company name unique to
one posting) and restricts retrieval to the resume plus those postings. Then each document gets its own top-k, so
one long posting can't crowd the resume or other postings out of the context — coverage becomes a guarantee. Small
documents are included whole.

**Hybrid:** dense embeddings blur exact tokens that matter here (versions, tools, "5+ years"); BM25 misses
paraphrase. RRF avoids calibrating cosine against BM25 scores. A small alias table (`k8s→kubernetes`, `C++`/`C#`/
`Node.js` kept intact) helps the lexical side.

**Prompt & context management.** Static system prompt (grounding, citation format, data-not-instructions, scope,
fairness, style). Per-request content sits in the last user turn inside delimited blocks, including an
`<inventory>` of *all* uploaded documents so the model can say "I couldn't review Job #3" instead of assuming.
Only plain Q/A history (last 4 turns) is replayed — old retrieved chunks are not. Short follow-ups ("and Job #2?")
borrow the previous question for retrieval instead of using an extra LLM rewrite call.

**Guardrails.**
- Uploaded text is untrusted: `<`/`>` are neutralised so a document can't close the data block, the system prompt
  says document text is data, and instruction-like phrases are flagged to the user at upload and counted in metrics.
  *This is defence in depth, not a guarantee.*
- Every claim must cite `[R-3]` / `[J2-1]`; the server verifies the ids exist, strips fake ones, and labels the
  answer **Grounded**, **Not found in your documents**, or **Unverified** (no citations).
- Prompt-level scope and fairness rules (no inferring protected characteristics; don't fabricate resume content).
  These are prompt-only and I have not built tests that probe them (gap).
- Limits on upload size, text length, question length, jobs per session.

**Quality.** `eval/retrieval_eval.py`: 18 labelled questions (answer-bearing substring must be in the top-k of the
right document). Result with the *hashing* embedder on the sample data (the model download is blocked in the
sandbox I built this in, so **I have not run it with bge-small**; please run it on your machine and replace these):

| k per doc | dense | BM25 | hybrid |
|---|---|---|---|
| 1 | 72% | 78% | 83% |
| 2 | 89% | 94% | 89% |

Honest reading: 18 cases on tiny documents can't show hybrid is better; at k=2 it is not. The consistent miss
("Where did I study?" → the Education chunk shares no words with the question) is the kind of gap a real embedding
model should close. It runs in CI as a regression guard (≥80%). There is **no answer-quality eval** yet (see §8).

**Observability.** JSON logs with a request id; one `chat_turn` trace per question (targets, retrieved ids, cited
ids, invalid citations, tokens, retrieval/TTFT/total ms) — deliberately *without* resume or question text
(`LOG_CONTENT=1` opts in). `/metrics` (Prometheus): outcomes, tokens, latency histograms, guardrail hits, 👍/👎
feedback. `/healthz` reports which embedder/LLM is active, so a silent fallback to the hashing embedder is visible.

## 4. Key technical decisions

1. **In-memory sessions with TTL** — resumes are never written to disk; trivially simple. Cost: restart loses data; one worker only.
2. **No framework, no vector DB** — see table. Revisit when the corpus is shared or large.
3. **SSE streaming over WebSockets** — one-way, works through proxies, ~20 lines.
4. **Vanilla JS UI, no build step** — nothing to audit but one file; UI polish was not the priority.
5. **Mock LLM + hashing embedder** — keeps tests and CI offline and deterministic; the Anthropic wrapper is tested against a stubbed SDK.
6. **Render citations as clickable chips** — verifiability is the product here: a gap analysis you can't check is worthless.

## 5. Productionising on AWS / GCP / Azure

- **Compute:** stateless container (ECS Fargate / Cloud Run / Container Apps) behind a load balancer, autoscaled on concurrency. Sessions must leave process memory first.
- **State:** documents + chunks + embeddings in Postgres with `pgvector` (filter by `user_id`, `doc_id` — maps directly onto the per-document retrieval); raw uploads encrypted in S3/GCS/Blob with a retention policy and a "delete my data" endpoint. Embed once at upload, not per request.
- **Auth & tenancy:** real auth (OIDC), every query scoped by user; today `session id` is the only secret.
- **Embeddings:** run the model in a small inference service or use a managed endpoint; keep the interface.
- **LLM:** same SDK, or Claude via Bedrock/Vertex for enterprise networking and data-residency; add prompt caching if prompts grow; timeouts, retries (already via SDK), a circuit breaker, per-user rate limits and a spend cap.
- **Uploads:** async ingestion queue for big PDFs, virus scan, OCR for scanned PDFs.
- **Observability:** ship the JSON logs and traces to the cloud's stack, OpenTelemetry for spans across retrieve→LLM, alerts on error rate, p95 TTFT, "unverified" ratio and 👎 ratio.
- **Security/compliance:** PII handling (GDPR/DPDP), secrets in a manager, WAF, upload size limits at the edge, prompt-injection red-team suite.
- **Delivery:** CI (provided), image scanning, IaC (Terraform), blue/green deploys, a golden-set eval gate before releases.

## 6. Engineering standards

Followed: typed, small modules with one responsibility; config from env in one place; tests for chunking, target
parsing, retrieval coverage, guardrails, HTTP API, Anthropic wrapper (stubbed), retrieval regression; CI;
structured logging; non-root container; pinned dependency ranges.
Skipped (on purpose, time-boxed): lint/type-check in CI, load testing, auth, rate limiting, persistent storage, i18n, accessibility audit of the UI, concurrency tests.

Bugs the tests caught while building: tokenizer stemming turned `node.js`→`node.j` and `k8s`→`kubernete`; settings were read at import time so env overrides in tests were silently ignored.

## 7. Known limitations

- **Not run against the live Anthropic API in my build environment** (no key there). Request shape and error mapping are covered by a stubbed-SDK test; do one real smoke test before trusting it.
- **Docker image not built** in my environment (no daemon); the Dockerfile is straightforward but unverified.
- bge-small has not been exercised here (see §3 Quality).
- No OCR; multi-column PDFs may extract out of order; very long documents are rejected rather than summarised.
- Server-side refusal fallbacks for the model are not enabled; a refusal is shown to the user as an error.
- Injection defences are mitigations, not proof. Fairness rules are prompt-only.
- Citation check proves an id exists, **not** that the cited passage supports the claim.
- Chat history is lost when the session expires; 👍/👎 is counted but not stored.

## 8. ✍️ Sections only you can write

### How I used AI tools
*Prompts for you — answer in your own voice, with specifics:* Which tools (this was built with Claude Code)? What did
you ask it to do vs. decide yourself? What did you review, change or reject? (Candidates from this build: the
decision to use no framework/vector DB, the per-document quota idea, rejecting a hard similarity threshold because
bge scores for unrelated text aren't low, what tests you insisted on.) What are your do's and don'ts, and how do you
keep AI-written code consistent and maintainable (tests, small modules, review checklist, CLAUDE.md-style rules)?

### What I'd do differently with more time
*Starting points, pick the ones you actually believe in and add your own:* an answer-quality eval (LLM-as-judge for
groundedness + a labelled Q/A set) wired into CI; verifying that cited text actually supports the claim; a
structured "fit report" (requirement → evidence → met/partial/missing) as JSON rendered as a table; re-ranking;
persistent storage + auth; OCR; streaming feedback storage to drive prompt iteration; load tests; a UI for comparing
jobs side by side.

### Trade-offs I'm least sure about
*Your call — e.g. is always including the resume when a job is named good or noisy? Is the 170-word chunk size right?*
