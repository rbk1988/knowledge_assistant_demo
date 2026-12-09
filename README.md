# Handbook assistant: a RAG assistant that says "not found" instead of guessing

An unofficial question-answering assistant over 15 pages of the public [GitLab Handbook](https://handbook.gitlab.com). Every factual sentence in an answer carries a numbered citation, and when the handbook pages do not contain the answer, the assistant says so instead of inventing one.

Built as a product-management project: the interesting part is not the chat box but how I measured whether the answers can be trusted.

> Unofficial demo. Not affiliated with or endorsed by GitLab. The answers are drawn from the public GitLab Handbook (handbook.gitlab.com), copyright GitLab B.V. The handbook text is **not** stored in this repository; the app downloads the 15 pages from GitLab's public repository when it starts.

## What it does

- Retrieves the 8 most relevant handbook sections for a question (Voyage `voyage-4` embeddings, Supabase pgvector, in-memory fallback).
- Answers with Claude Sonnet 5.5 using only those sections, and labels every reply **answered**, **partial** or **not found**.
- Shows the cited sources, so a reader can check each claim.

## How well does it work?

Measured on 163 questions I wrote (146 answerable, 17 deliberately unanswerable) across the 15 pages.

| Check | Result |
| --- | --- |
| Answers with no unsupported claim (answered or partial, n = 146) | 140 of 146 (95.9%) |
| Unanswerable questions correctly refused | 17 of 17 |
| Answerable questions wrongly refused | 0 of 146 |
| Correct against the reference answer (n = 163) | 157 fully, 6 partly, 0 wrong |
| Right passage among the 8 retrieved (recall at 8) | 145 of 146 |

Answers were judged by Claude Opus 5.5 at claim level (faithfulness) and against a reference answer (correctness). I validated the judge first: it caught the planted errors I added to real answers and did not flag answers I had hand-labelled as faithful. The judging run cost $9.37.

The six answers the judge flagged mostly contain small inferences or arithmetic built on the sources, not invented facts, but I count them as failures.

### Could a cheaper model do the checking?

I tested Google's Gemini 3.5 Flash and TypeSafe's Jev as judges on the same 163 answers.

| | Claude Opus 5.5 | Gemini 3.5 Flash | Jev |
| --- | --- | --- | --- |
| Faithfulness agreement with Opus (of 146) | n/a | 142 | 141 |
| Unanswerable questions refused (of 17) | 17 (Sonnet) | 15 | 13 |
| Cost to judge 163 answers | $9.37 | about $4.1 | $0.03 |
| Time per answer | 8.0 s | 25.1 s | 0.7 s |

Both cheaper judges agreed with Opus on about 97% of faithfulness verdicts, but both missed the same planted negation, and neither should decide when to refuse. Jev is the better cheap first-pass screen; Opus stays the careful judge. Results are as of 7 December 2026; Jev's version cannot be pinned.

## How it works

1. **Ingestion.** Heading-based chunking with breadcrumbs (406 chunks from 15 pages), embedded with Voyage and stored in Supabase pgvector.
2. **Retrieval.** The app searches Supabase first. If the project is paused or unreachable it falls back to an in-memory index built from the same pages and embeddings. On all 163 questions both return the same 8 chunks.
3. **Generation.** Claude answers through a forced tool call that returns the status, the answer with citations, what is missing, and where to look instead.
4. **Guardrails.** Optional access code, per-session and daily question caps, a question length limit.

## Run it yourself

```
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill in your own keys
streamlit run app.py
```

You need an Anthropic key and a Voyage key. Supabase is optional: without it the app uses the in-memory index. The ingestion and evaluation code is not part of this repository.

## Limits

- 15 pages of a very large handbook, so most real questions will not be covered. The point is the answer-or-refuse behaviour, not coverage.
- The question set was written by one person, and the judge is a language model. I checked the judge against hand labels, but 25 hand labels is a small sample.
- Retrieval quality was tuned on the same questions used to report results.

## Credits

Handbook content: GitLab B.V., [handbook.gitlab.com](https://handbook.gitlab.com). Models: Anthropic (Claude), Voyage AI (embeddings). Database: Supabase.
