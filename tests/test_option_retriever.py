"""Offline tests for E4 Option-aware Retrieval (no API calls)."""
import numpy as np
import pytest

from src.option_retriever import (
    STRATEGIES, build_queries, rank_chunks, retrieve, usable_options,
)
from src.parser import parse_question


def q(text):
    return parse_question(text, "row-test")


def test_numeric_and_meta_options_are_dropped():
    question = q("a+b의 값은?\n(A) 2\n(B) 3\n(C) 4\n(D) A,B,C 중 답 없음")
    assert usable_options(question) == {}
    # falls back to the stem-only query for every strategy
    for s in STRATEGIES:
        assert build_queries(question, s) == [("q0", "a+b의 값은?")]


def test_numeric_with_unit_is_dropped():
    question = q("최대 기간은?\n(A) 3개월\n(B) 6개월\n(C) 9개월\n(D) 12개월")
    assert usable_options(question) == {}


def test_speaker_prefix_removed_but_shared_prefix_kept():
    speakers = q("옳지 않은 것은?\n(A) 팜 : 징계\n(B) 지수 : 학사경고\n(C) 민 : 수업료\n(D) 로라 : 휴학")
    assert usable_options(speakers) == {"A": "징계", "B": "학사경고", "C": "수업료", "D": "휴학"}
    shared = q("잘못된 것은?\n(A) 등급: A+\n(B) 등급: A-\n(C) 등급: B+\n(D) 등급: C")
    assert usable_options(shared)["A"] == "등급: A+"


def test_query_shapes():
    question = q("전공 조항으로 옳은 것은?\n(A) 융합전공\n(B) 연계전공\n(C) 복수전공\n(D) 부전공")
    assert [n for n, _ in build_queries(question, "question")] == ["q0"]
    concat = build_queries(question, "concat")
    assert len(concat) == 1 and "융합전공" in concat[0][1] and "부전공" in concat[0][1]
    per = build_queries(question, "per_option")
    assert [n for n, _ in per] == ["q0", "q_A", "q_B", "q_C", "q_D"]
    with pytest.raises(ValueError):
        build_queries(question, "bogus")


def test_rrf_fusion_and_coverage_promotion():
    # 3 queries x 4 chunks. q0 likes chunk 0; option queries like chunks 2 and 3.
    m = np.array([[0.9, 0.8, 0.1, 0.0],
                  [0.1, 0.2, 0.9, 0.0],
                  [0.1, 0.2, 0.0, 0.9]])
    order, fused, support = rank_chunks(m, ["q0", "q_A", "q_B"], "per_option")
    assert sorted(order) == [0, 1, 2, 3]
    assert "q_A" in support[2] and "q_B" in support[3]
    cov, _, _ = rank_chunks(m, ["q0", "q_A", "q_B"], "per_option_cov")
    assert set(cov[:2]) == {2, 3}  # each option query's top-1 promoted first


def test_retrieve_uses_one_batched_scoring_call():
    calls = []

    def fake_scores(client, queries, vectors):
        calls.append(list(queries))
        return np.tile(np.array([0.1, 0.9, 0.5]), (len(queries), 1))

    chunks = [{"chunk_id": f"c{i}", "text": "t", "page": 1, "article_ids": []} for i in range(3)]
    question = q("전공 조항은?\n(A) 융합전공\n(B) 연계전공\n(C) 복수전공\n(D) 부전공")
    evidence, names = retrieve(None, question, chunks, np.zeros((3, 4)), k=2,
                               strategy="per_option", score_fn=fake_scores)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert [e["chunk_id"] for e in evidence] == ["c1", "c2"]
    assert names == ["q0", "q_A", "q_B", "q_C", "q_D"]
