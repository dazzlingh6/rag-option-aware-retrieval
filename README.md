# Option-aware Retrieval for Multiple-Choice RAG QA

My part of a 5-person team project for the Natural Language Processing course at Ewha Womans University (Fall 2026).
The team built a **RAG pipeline that answers multiple-choice questions** about Ewha's academic regulations (학칙) and general knowledge, using Upstage Solar.
I designed and evaluated **E4: Option-aware Retrieval**, a retrieval strategy that uses the answer options as part of the search query.

> Original team repository: [RAG-ewhareg/nlp-rag-project](https://github.com/RAG-ewhareg/nlp-rag-project) (private)
> This repository contains only the code and results I wrote (commit `f6d0daf`, merged into `main`).

**Tech stack:** Python · Upstage Solar (LLM + `solar-embedding-2`) · NumPy · pytest · dense retrieval with cosine similarity, Reciprocal Rank Fusion

## Problem

For multiple-choice questions, the question stem alone often doesn't hold the words that point to the right regulation article.
The deciding detail (a place name, an amendment year) is often only in the options.
Our previous pipeline (E2-v3: structure-preserving chunking + question-only vector search, Top-3) failed to retrieve the correct article for 2 of 11 regulation questions.

## What I built

`src/option_retriever.py` adds four query strategies that drop into the existing `retrieve(...)` call site:

| Strategy | Query |
|---|---|
| `question` | Question stem only (baseline) |
| `concat` | Stem + all usable options as **one** query |
| `per_option` | Stem query + one query per option, fused with Reciprocal Rank Fusion (k=60) |
| `per_option_cov` | `per_option`, but each option's top-1 chunk is promoted first |

Design details:
- **No extra API cost:** all queries for one question go in a single batched embedding request, so embedding and LLM calls per question stay the same.
- **Option cleaning:** numeric-only options (`3개월`) and meta options (`답 없음`, `A,B,C`) are dropped. Per-option speaker prefixes are stripped; prefixes shared by every option are kept.
- **Pluggable scoring:** `score_fn(client, queries, vectors)` lets a hybrid (BM25 + vector) score matrix be swapped in.
- **Traceable logs:** the run log records `retrieval_queries` and, for each chunk, `matched_queries`, so you can check whether a wrong option pulled in an unrelated article.

I also made the evaluation tooling:
- `data/gold_evidence_ewha.json`: the gold evidence article for each regulation question, which I labeled by hand. It is used for evaluation only, never in retrieval or prompts.
- `scripts/e4_retrieval_eval.py`: Recall@1/3/5 and MRR per strategy, using embeddings only (no LLM calls).
- `tests/test_option_retriever.py`: offline unit tests.
- `docs/run_py_integration.patch`: the `--retrieval` CLI option I added to the team's `run.py`.

## Results

Retrieval on 11 regulation questions with a source in the regulations (296 chunks):

| Strategy | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| `question` (baseline) | 64% (7/11) | 82% (9/11) | 0.742 |
| **`concat`** | **91% (10/11)** | **100% (11/11)** | **0.939** |
| `per_option` | 82% (9/11) | 100% (11/11) | 0.894 |
| `per_option_cov` | 82% (9/11) | 100% (11/11) | 0.894 |

- `concat` fixed both of the baseline's retrieval failures: the gold article now ranks Top-1.
- Across two end-to-end runs, the predictions matched 100% of the time (baseline: 92%).
- Accuracy alone did not go up (regulation questions: 8/12 in both runs). I traced every remaining error to a **generation failure with the gold evidence already at Top-1**. That moved the bottleneck from retrieval to generation and led to the next experiment: E4 retrieval + an evidence-focused generator.
- **Team final pipeline:** structure-preserving chunking + **my `concat` retrieval** + Wikipedia retrieval + option-verifying generation, with JSON-schema-constrained output. It reached **88% average accuracy** in cold-start runs (92% / 84%).

Full analysis: [reports/E4_OPTION_AWARE_RESULTS.md](reports/E4_OPTION_AWARE_RESULTS.md) (Korean)

## Limitations

- The evaluation set is small (11 regulation questions), so each recall step is 1–2 questions.
- The gold evidence labels were made by one annotator (me).

## Repository layout

```
src/option_retriever.py           # E4 retrieval strategies
scripts/e4_retrieval_eval.py      # recall / MRR evaluation
tests/test_option_retriever.py    # unit tests
data/gold_evidence_ewha.json      # hand-labeled gold evidence (eval only)
reports/                          # results and E2-vs-E4 comparisons
docs/run_py_integration.patch     # integration into the team pipeline
```

Note: these files import other modules from the team pipeline (`src.embeddings`, `src.parser`, `src.pdf_index_e2`), so they run inside the original repository, not on their own.
