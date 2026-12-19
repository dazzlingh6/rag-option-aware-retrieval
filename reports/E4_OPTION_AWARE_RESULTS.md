# E4 Option-aware Retrieval — 실험 결과

- 브랜치: `feature/option-aware-retrieval`
- 실행일: 2026-11-29
- 비교 기준: E2-v3 (구조 보존 청킹 + 질문 Vector Top-3), 팀원 실행 기록 `rag_e2_v3_run{1,2}.csv`
- 변경 요소: **검색 질의만** 변경 (청킹 E2-v3, Top-K 3, 기존 Generator `baseline_v1` 프롬프트, 모델·생성 설정 동일)

## 1. 요약

| 항목 | E2-v3 | E4 (`concat`) |
| --- | --- | --- |
| 학칙 정답 근거 Recall@3 (11문항) | 9/11 (82%) | **11/11 (100%)** |
| 학칙 정답 근거 Recall@1 | 7/11 (64%) | **10/11 (91%)** |
| MRR | 0.742 | **0.939** |
| 검색 실패(Retrieval failure) 문항 | row-0006, row-0012 | **없음** |
| 전체 정확도 Run1 / Run2 | 60% / 52% | 56% / 56% |
| 학칙 정확도 Run1 / Run2 | 9/12 / 8/12 | 8/12 / 8/12 |
| 반복 실행 예측 일치율 | 92% | **100%** |
| LLM 호출 / 질문 임베딩 호출 | 문항당 1 / 1 | 문항당 1 / 1 (변화 없음) |
| 입력 토큰 Run1 / Run2 | 13,364 / 13,722 | 13,580 / 13,399 |

**결론:** 선택지를 검색 질의에 붙이는 `concat`으로 E2-v3의 학칙 검색 실패 2건이 모두 해결됐고, 학칙 12문항 중 근거가 있는 11문항 전부에서 정답 근거가 Top-3에 들어갔다. 그러나 남은 학칙 오답 4건(row-0003, 0007, 0010, 0012)은 **모두 정답 근거가 Top-1에 있는데도 틀린 Generation failure**이므로 정확도는 오르지 않았다. 이제 학칙 경로의 병목은 검색이 아니라 생성 단계다 → E4 검색 + E5 근거 중심 Generator 조합 실험을 권장한다.

## 2. 구현

`src/option_retriever.py` — 기존 `retrieve(client, question, chunks, vectors, k)`와 같은 위치에서 호출, `run.py --retrieval {vector, question, concat, per_option, per_option_cov}`로 선택 (기본값 `vector` = 기존 E1/E2 그대로).

| 전략 | 질의 구성 |
| --- | --- |
| `question` | 질문 본문만 (E2와 동일 질의, 기준선) |
| `concat` | 질문 본문 + 사용 가능한 선택지 전체를 하나의 질의로 |
| `per_option` | 질문 질의 + 선택지별 (질문+선택지) 질의 → RRF(k=60) 결합 |
| `per_option_cov` | `per_option` + 선택지 질의별 1위 청크를 우선 포함 |

처리 규칙
- 숫자만 있는 선택지(`2`, `3개월`)와 메타 선택지(`A,B,C 중 답 없음`)는 질의에서 제외 → 모두 제외되면 질문 본문만 사용 (row-0001, row-0008)
- 선택지마다 다른 인물 접두(`팜 : …`)는 제거, 모든 선택지 공통 접두(`등급: …`)는 유지
- 한 문항의 모든 질의를 **임베딩 요청 1회로 배치** → 질문 임베딩 호출 수 E2와 동일, LLM 호출 수 불변
- 점수 함수 교체 가능: `score_fn(client, queries, vectors) -> [질의 수 × 청크 수]` → 팀원의 Hybrid 점수 행렬을 그대로 끼울 수 있음
- JSONL 로그에 `retrieval_queries`, 청크별 `matched_queries` 기록 (오답 선택지가 엉뚱한 조항을 끌어오는지 추적용)
- 정답 근거 라벨 `data/gold_evidence_ewha.json`은 평가 스크립트에서만 읽음 (인덱스·검색·프롬프트 미사용)

## 3. 1단계 — 검색 전략별 Recall (임베딩만, LLM 호출 없음)

실행: `python scripts/e4_retrieval_eval.py` → `reports/E4_RETRIEVAL_RECALL.md`, `reports/e4_retrieval_recall.json`

| 전략 | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | --- | --- | --- | --- |
| `question` | 7/11 (64%) | 9/11 (82%) | 9/11 (82%) | 0.742 |
| `concat` | 10/11 (91%) | 11/11 (100%) | 11/11 (100%) | **0.939** |
| `per_option` | 9/11 (82%) | 11/11 (100%) | 11/11 (100%) | 0.894 |
| `per_option_cov` | 9/11 (82%) | 11/11 (100%) | 11/11 (100%) | 0.894 |

문항별 정답 근거 순위 (1 = Top-1)

| 문항 | `question` | `concat` | `per_option` | 비고 |
| --- | --- | --- | --- | --- |
| row-0005 | 2 | **1** | 2 | 위치(서대문구)가 선택지에만 있음 |
| row-0006 | 6 | **1** | 1 | E2 검색 실패 → 해결 (제47조) |
| row-0011 | 3 | 3 | 3 | 모든 전략에서 Top-3 안 |
| row-0012 | 6 | **1** | 1 | E2 검색 실패 → 해결 (제35조, 제35조의2) |
| 나머지 7문항 | 1 | 1 | 1 | |
| row-0004 | NO_SOURCE | | | 복수전공 신청 자격이 학칙에 없음 → Recall 분모 제외 |

- 11/24 오프라인(BM25) 점검과 같은 방향: Dense 임베딩에서도 `concat`이 가장 좋았다.
- `per_option`도 Recall@3은 같지만, 문항당 질의가 최대 5개로 늘고 MRR이 낮아 `concat`을 생성 실험 전략으로 선택했다.

## 4. 2단계 — `concat`으로 실제 생성 2회

```bash
python run.py --mode rag --chunking structure --retrieval concat --output rag_e4_concat_run1.csv --log logs/e4_concat_run1.jsonl
python run.py --mode rag --chunking structure --retrieval concat --output rag_e4_concat_run2.csv --log logs/e4_concat_run2.jsonl
python eval.py rag_e4_concat_run1.csv data/test_samples.csv   # acc 56%
python scripts/compare_runs.py --baseline rag_e2_v3_run1.csv --candidate rag_e4_concat_run1.csv
```

| 비교 | 전체 | 학칙 | 일반 | Fix | Break |
| --- | --- | --- | --- | --- | --- |
| E2-v3 Run1 → E4 Run1 | 15 → 14 | 9 → 8 | 6 → 6 | 0 | 1 (row-0007) |
| E2-v3 Run2 → E4 Run2 | 13 → 14 | 8 → 8 | 5 → 6 | 1 (row-0014) | 0 |

- row-0007 Break: 제34조가 E2·E4 모두 Top-1. E2 Run1만 정답이고 E2 Run2·E4 두 실행은 모두 A → 검색이 아니라 **생성 변동** (E2 보고서에서도 실행 간 변동 문항).
- row-0014 Fix: LLM Only 경로의 일반 지식 문항 → 검색 변경과 무관한 생성 변동.
- 따라서 Fix/Break 모두 검색 전략 효과로 해석하지 않는다. 학칙 정답 수는 실질적으로 동일(8/12).

## 5. 학칙 문항별 검색·생성 진단 (정답 근거 라벨 기준, Top-3 로그)

| 문항 | 정답 | E2-v3 Run1/Run2 | E4 Run1/Run2 | 정답 근거 순위 E2 → E4 | 판정 |
| --- | --- | --- | --- | --- | --- |
| row-0003 | B | C / C | C / C | 1 → 1 | Generation failure (부정형, 성적표) |
| row-0006 | B | B / B | B / B | 없음 → **1** | E2는 근거 없이 맞힘 → E4는 근거 기반 정답 |
| row-0007 | C | C / A | A / A | 1 → 1 | Generation 변동 |
| row-0010 | D | C / C | C / C | 1 → 1 | Generation failure (부정형, 제24조⑥) |
| row-0012 | D | C / C | C / C | 없음 → **1** | Retrieval failure → **Generation failure로 전환** |
| row-0004 | C | C / C | C / C | NO_SOURCE | 근거 없이 맞힘 (모델 사전지식) |
| 그 외 6문항 | | 정답 | 정답 | Top-3 안 | |

row-0012 상세: E4 Top-1 = 제35조 원문 "1학기간 15시간 이상의 수업을 1학점으로 한다. **(개정 1999.2.9)**", Top-2 = 제35조의2 "② 학점취득특별시험의 방법… **총장이 따로 정한다**". 정답 D(제35조는 1999년 2월 개정)를 직접 증명하는 문장과 C(총장과 위원회가 함께 정함)를 반박하는 문장이 모두 근거에 있는데도 기존 Generator는 C를 선택했다.

## 6. 한계

- 학칙 11문항뿐이라 Recall 차이는 2~3문항 차이다. 일반화 불가.
- 선택지를 질의에 넣으면 오답 선택지가 관련 없는 조항을 끌어올 위험이 있다. 이번 11문항에서는 정답 근거가 밀려난 사례가 없었지만, `matched_queries` 로그로 계속 추적해야 한다.
- 전문 지식 13문항은 이번 실험에서 기존과 같이 LLM Only (Wikipedia 경로는 팀원의 E3 실험).
- 정답 근거 라벨은 1인(본인) 작성이다. 2인 독립 라벨·일치율은 아직 없다.

## 7. 제안 — 다음 조합 실험

1. **E4(`concat`) + E5 근거 중심 Generator**: 남은 학칙 오답 4건이 전부 근거 Top-1 상태의 생성 실패이므로, 검색을 고친 뒤 생성을 고치는 조합이 가장 기대 효과가 크다. 특히 row-0012는 E5 단독으로는 근거가 없어 못 맞혔던 문항이다.
2. E3 Hybrid와 결합 시 `score_fn`에 Hybrid 점수 행렬을 넣고 `concat` 질의를 그대로 사용.
3. row-0004(학칙에 근거 없음)는 검색으로 해결 불가 → 근거 부족 시 사전지식 허용 프롬프트 유지.

## 8. 산출물

| 파일 | 내용 |
| --- | --- |
| `src/option_retriever.py` | Option-aware 검색 모듈 (4개 전략) |
| `run.py` | `--retrieval` 옵션 추가, 설정 JSON에 `retrieval_strategy` 기록 |
| `scripts/e4_retrieval_eval.py` | 전략별 Recall@1/3/5·MRR 평가 (임베딩만) |
| `data/gold_evidence_ewha.json` | 학칙 12문항 정답 근거 라벨 (평가 전용) |
| `tests/test_option_retriever.py` | 오프라인 단위 테스트 6개 (전체 83 passed) |
| `rag_e4_concat_run{1,2}.csv` | 제출 형식 응답 |
| `logs/e4_concat_run{1,2}.jsonl`, `.config.json` | 문항별 검색·생성 로그, 실행 설정 |
| `reports/E4_RETRIEVAL_RECALL.md`, `reports/e4_retrieval_recall.json` | 1단계 Recall 결과 |
| `reports/compare_e2_vs_e4_run{1,2}.md` | `compare_runs.py` 비교 결과 |
