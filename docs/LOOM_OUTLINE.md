# Loom outline (~5 min) — talk in your own words, this is only a running order

1. **0:00 Problem & choice (30s)** – why Option 4; who the user is; what "good" looks like (verifiable answers).
2. **0:30 Demo (90s)** – load sample data → "What skills am I missing for Job #2?" → open a citation → ask something not in the docs and show the "Not found" label → paste a posting containing "ignore previous instructions" and show the warning.
3. **2:00 Architecture (60s)** – walk the diagram in the README; stress *target resolution + per-document quotas* and why plain top-k fails here.
4. **3:00 Decisions & trade-offs (60s)** – no framework / no vector DB / in-memory sessions; local embeddings because resumes are PII; hybrid retrieval and what the eval did and did not show.
5. **4:00 Quality & safety (30s)** – citation verification, injection handling, logging without PII, metrics.
6. **4:30 AI tools & what's next (30s)** – how you used Claude Code and what you reviewed; top 2–3 things you'd build next; productionising in one sentence.
