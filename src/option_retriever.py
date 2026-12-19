"""E4 Option-aware Retrieval over the E2-v3 structure chunks.

Strategies (all use one batched query-embedding request per question, so the
LLM call count is unchanged):

- ``question``      : question stem only (same query as E1/E2 ``retrieve``)
- ``concat``        : stem + all usable option texts as ONE query
- ``per_option``    : stem query + one (stem + option) query per usable option,
                      fused with Reciprocal Rank Fusion (k=60)
- ``per_option_cov``: ``per_option`` ranking, but each option query's top-1
                      chunk is promoted first ("coverage")

Scoring is pluggable: ``score_fn(client, queries, vectors) -> [n_queries x
n_chunks]`` so a Hybrid (BM25+vector) score matrix can be swapped in later.
No answer key, question number, or gold label is ever read here.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

from .embeddings import QUERY_MODEL, _embed_batch, _normalize_rows
from .parser import OPTION_PATTERN, Question

STRATEGIES = ("question", "concat", "per_option", "per_option_cov")
RRF_K = 60

# Options that carry no searchable content.
_META_OPTION = re.compile(
    r"(답\s*없음|정답\s*없음|해당\s*없음|모두\s*맞|모두\s*옳|모두\s*틀|"
    r"none of the above|all of the above|A\s*,\s*B\s*,\s*C)",
    re.IGNORECASE,
)
_NUMERIC_ONLY = re.compile(r"^[\s\d.,%~\-+/]*(개월|개|회|년|월|주|일|시간|학점|점)?\s*$")
_SPEAKER_PREFIX = re.compile(r"^\s*([^\s:：]{1,6})\s*[:：]\s*")


def question_stem(question: Question) -> str:
    return OPTION_PATTERN.split(question.text, maxsplit=1)[0].strip()


def usable_options(question: Question) -> dict[str, str]:
    """Return {label: query text} for options worth searching.

    - drops numeric-only options ("2", "3개월") and meta options ("답 없음")
    - strips per-option speaker prefixes ("팜 : ...") when the prefixes differ
    - keeps a prefix shared by every option ("등급: ...")
    """
    prefixes = {}
    for label, text in question.options.items():
        m = _SPEAKER_PREFIX.match(text)
        prefixes[label] = m.group(1) if m else None
    shared = len(set(prefixes.values())) == 1 and None not in prefixes.values()

    out = {}
    for label, text in question.options.items():
        text = " ".join(text.split())
        if _META_OPTION.search(text) or _NUMERIC_ONLY.match(text):
            continue
        if prefixes[label] and not shared:
            text = _SPEAKER_PREFIX.sub("", text, count=1)
        if text:
            out[label] = text
    return out


def build_queries(question: Question, strategy: str) -> list[tuple[str, str]]:
    """Return [(query_name, query_text)]; the first query is always the stem-based one."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    stem = question_stem(question)
    opts = usable_options(question)
    if strategy == "question" or not opts:
        return [("q0", stem)]
    if strategy == "concat":
        return [("q_concat", stem + "\n" + "\n".join(opts.values()))]
    return [("q0", stem)] + [(f"q_{lab}", f"{stem}\n{txt}") for lab, txt in opts.items()]


def vector_scores(client, queries: list[str], vectors: np.ndarray) -> np.ndarray:
    qv = _normalize_rows(_embed_batch(client, queries, QUERY_MODEL))
    return qv @ vectors.T


def rank_chunks(score_matrix: np.ndarray, query_names: list[str], strategy: str):
    """Fuse per-query rankings. Returns (ordered chunk indices, fused scores, support)."""
    n_q, n_c = score_matrix.shape
    ranks = np.argsort(-score_matrix, axis=1)
    if n_q == 1:
        order = ranks[0]
        fused = score_matrix[0]
        support = {int(i): [query_names[0]] for i in order[:3]}
        return [int(i) for i in order], fused, support

    fused = np.zeros(n_c, dtype=np.float64)
    position = np.empty_like(ranks)
    for q in range(n_q):
        position[q, ranks[q]] = np.arange(n_c)
        fused += 1.0 / (RRF_K + position[q] + 1)
    order = [int(i) for i in np.argsort(-fused, kind="stable")]

    # support: which queries put the chunk in their top-3 (for matched_options tracing)
    support: dict[int, list[str]] = {}
    for q in range(n_q):
        for i in ranks[q, :3]:
            support.setdefault(int(i), []).append(query_names[q])

    if strategy == "per_option_cov":
        promoted = []
        for q in range(1, n_q):  # option queries only; q0 is covered by fusion
            top = int(ranks[q, 0])
            if top not in promoted:
                promoted.append(top)
        promoted.sort(key=lambda i: -fused[i])
        order = promoted + [i for i in order if i not in promoted]
    return order, fused, support


def retrieve_ranked(client, question: Question, chunks: list[dict], vectors: np.ndarray,
                    strategy: str = "concat",
                    score_fn: Callable = vector_scores):
    """Full ranking (for evaluation). Returns (order, fused_scores, support, queries)."""
    queries = build_queries(question, strategy)
    names = [n for n, _ in queries]
    matrix = score_fn(client, [t for _, t in queries], vectors)
    order, fused, support = rank_chunks(np.asarray(matrix), names, strategy)
    return order, fused, support, queries


def retrieve(client, question: Question, chunks: list[dict], vectors: np.ndarray,
             k: int = 3, strategy: str = "concat", score_fn: Callable = vector_scores):
    """Drop-in replacement for ``src.retriever.retrieve`` returning Evidence dicts."""
    order, fused, support, queries = retrieve_ranked(
        client, question, chunks, vectors, strategy, score_fn)
    out = []
    for i in order[:min(k, len(chunks))]:
        out.append(dict(chunks[i], score=float(fused[i]),
                        matched_queries=support.get(i, [])))
    return out, [n for n, _ in queries]
