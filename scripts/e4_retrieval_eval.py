#!/usr/bin/env python3
"""E4 step 1: compare Option-aware retrieval strategies on E2-v3 chunks (embedding only, no LLM).

Gold evidence labels (data/gold_evidence_ewha.json) are read ONLY here, after retrieval.

    python scripts/e4_retrieval_eval.py --out reports/E4_RETRIEVAL_RECALL.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.option_retriever import STRATEGIES, retrieve_ranked  # noqa: E402
from src.parser import is_ewha_question, read_questions  # noqa: E402
from src.pdf_index_e2 import load_or_build_index  # noqa: E402


def is_gold(chunk: dict, gold: dict) -> bool:
    if set(chunk.get("article_ids", [])) & set(gold["gold_articles"]):
        return True
    return any(chunk["chunk_id"].startswith(p) for p in gold["gold_chunk_prefixes"])


def gold_rank(order, chunks, gold):
    for pos, i in enumerate(order, 1):
        if is_gold(chunks[i], gold):
            return pos
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "data/test_samples.csv")
    ap.add_argument("--gold", type=Path, default=ROOT / "data/gold_evidence_ewha.json")
    ap.add_argument("--index", type=Path, default=ROOT / "data/ewha_e2_v3_index.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/E4_RETRIEVAL_RECALL.md")
    ap.add_argument("--json", type=Path, default=ROOT / "reports/e4_retrieval_recall.json")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["UPSTAGE_API_KEY"],
                    base_url="https://api.upstage.ai/v1", max_retries=0)
    chunks, vectors = load_or_build_index(client, ROOT / "data/ewha.pdf", args.index)

    gold_all = json.loads(args.gold.read_text(encoding="utf-8"))["items"]
    questions = [q for q in read_questions(args.input) if is_ewha_question(q)]

    rows, embed_calls = [], 0
    for q in questions:
        gold = gold_all.get(q.question_id)
        if gold is None:
            continue
        row = {"question_id": q.question_id, "no_source": bool(gold.get("no_source"))}
        for s in STRATEGIES:
            order, _, support, queries = retrieve_ranked(client, q, chunks, vectors, s)
            embed_calls += 1
            r = None if row["no_source"] else gold_rank(order, chunks, gold)
            row[s] = {
                "rank": r,
                "top3": [chunks[i]["chunk_id"] for i in order[:3]],
                "top3_articles": [chunks[i]["article_ids"] for i in order[:3]],
                "n_queries": len(queries),
                "query_names": [n for n, _ in queries],
                "top3_support": [support.get(i, []) for i in order[:3]],
            }
        rows.append(row)
        print(q.question_id, {s: row[s]["rank"] for s in STRATEGIES})

    scored = [r for r in rows if not r["no_source"]]
    n = len(scored)
    summary = {}
    for s in STRATEGIES:
        ranks = [r[s]["rank"] for r in scored]
        summary[s] = {
            **{f"recall@{k}": sum(1 for x in ranks if x and x <= k) / n for k in (1, 3, 5)},
            **{f"hits@{k}": sum(1 for x in ranks if x and x <= k) for k in (1, 3, 5)},
            "mrr": sum(1 / x for x in ranks if x) / n,
        }
    best = max(STRATEGIES, key=lambda s: (summary[s]["recall@3"], summary[s]["mrr"]))

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"n_scored": n, "summary": summary, "best": best,
                                     "query_embedding_requests": embed_calls, "rows": rows},
                                    ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# E4 Option-aware Retrieval — 검색 전략별 Recall (Upstage 임베딩, LLM 호출 없음)",
        "",
        f"- 청크: E2-v3 구조 보존 청킹 {len(chunks)}개 / 질문 임베딩 `solar-embedding-2-query` / 코사인",
        f"- 대상: 학칙 라우팅 {len(rows)}문항 중 근거가 학칙에 있는 {n}문항 (row-0004 NO_SOURCE 제외)",
        "- 정답 근거 라벨: `data/gold_evidence_ewha.json` (평가 전용, 검색·프롬프트에 미사용)",
        f"- 질문 임베딩 요청 수: {embed_calls}회 (전략·문항당 1회 배치)",
        "",
        "| 전략 | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in STRATEGIES:
        m = summary[s]
        lines.append(f"| `{s}` | {m['hits@1']}/{n} ({m['recall@1']:.0%}) | {m['hits@3']}/{n} ({m['recall@3']:.0%}) "
                     f"| {m['hits@5']}/{n} ({m['recall@5']:.0%}) | {m['mrr']:.3f} |")
    lines += ["", f"선택 기준(Recall@3 → MRR) 최상 전략: **`{best}`**", "",
              "## 문항별 정답 근거 순위", "",
              "| 문항 | " + " | ".join(f"`{s}`" for s in STRATEGIES) + " |",
              "| --- |" + " --- |" * len(STRATEGIES)]
    for r in rows:
        cells = ["NO_SOURCE" if r["no_source"] else (str(r[s]["rank"]) if r[s]["rank"] else "-")
                 for s in STRATEGIES]
        lines.append(f"| {r['question_id']} | " + " | ".join(cells) + " |")
    lines += ["", "순위는 전체 296청크 중 첫 정답 근거 청크의 위치(1 = Top-1)."]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"best={best}\nwrote {args.out} and {args.json}")


if __name__ == "__main__":
    main()
