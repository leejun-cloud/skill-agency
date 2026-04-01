# RAG 평가 메트릭 레퍼런스

RAGAS 기반 4가지 핵심 메트릭의 계산 원리, 해석, 개선 방법을 정리합니다.

## 메트릭 요약표

| 메트릭 | 범위 | 임계값 | ground_truth 필요 | 측정 대상 |
|--------|------|--------|-------------------|-----------|
| Faithfulness | 0–1 | ≥ 0.85 | 불필요 | 답변이 컨텍스트에 근거하는지 |
| Answer Relevancy | 0–1 | ≥ 0.80 | 불필요 | 답변이 질문에 관련 있는지 |
| Context Recall | 0–1 | ≥ 0.75 | **필요** | 정답 정보가 컨텍스트에 있는지 |
| Context Precision | 0–1 | ≥ 0.70 | **필요** | 검색된 컨텍스트 중 유용한 비율 |

---

## 1. Faithfulness (신뢰도)

### 계산 원리

1. LLM으로 답변에서 주장(claims)을 추출
2. 각 주장이 검색된 컨텍스트에 의해 지지되는지 검증
3. `Faithfulness = 지지되는 주장 수 / 전체 주장 수`

### 해석

| 점수 | 상태 | 의미 |
|------|------|------|
| 0.90+ | 우수 | hallucination 거의 없음 |
| 0.85–0.90 | 양호 | 프로덕션 적합 |
| 0.70–0.85 | 주의 | 일부 hallucination 발생 |
| 0.70 미만 | 위험 | 즉시 개선 필요 |

### 낮을 때 개선 방법

1. **프롬프트 강화**: "반드시 제공된 문서만 참조하세요. 문서에 없는 내용은 '모른다'고 하세요."
2. **청크 크기 축소**: 512 → 256 토큰 (더 정밀한 컨텍스트)
3. **Temperature 0 고정**: 결정론적 출력으로 일관성 향상
4. **Context 순서 최적화**: 가장 관련 높은 청크를 프롬프트 앞부분에 배치

---

## 2. Answer Relevancy (답변 관련성)

### 계산 원리

1. LLM으로 생성된 답변에서 역방향으로 여러 질문 생성
2. 생성된 질문들과 원래 질문의 임베딩 코사인 유사도 계산
3. `Answer Relevancy = mean(cosine_similarity(generated_questions, original_question))`

### 해석

| 점수 | 상태 | 의미 |
|------|------|------|
| 0.90+ | 우수 | 답변이 질문에 정확히 대답 |
| 0.80–0.90 | 양호 | 프로덕션 적합 |
| 0.65–0.80 | 주의 | 답변이 빗나가는 경우 있음 |
| 0.65 미만 | 위험 | 시스템 프롬프트 재작성 필요 |

### 낮을 때 개선 방법

1. **시스템 프롬프트 구체화**: "사용자의 질문에 직접적으로 답변하세요"
2. **HyDE 적용**: 질문을 가상 답변 형태로 변환 후 검색
3. **쿼리 재작성**: 짧고 모호한 쿼리를 확장
4. **응답 형식 지정**: "한 문단으로 직접 답변하세요"

---

## 3. Context Recall (컨텍스트 재현율)

> **주의**: ground_truth 데이터가 없으면 측정 불가

### 계산 원리

1. ground_truth를 문장 단위로 분리
2. 각 문장이 검색된 컨텍스트에서 지지되는지 확인
3. `Context Recall = 지지되는 문장 수 / 전체 ground_truth 문장 수`

### 해석

| 점수 | 상태 | 의미 |
|------|------|------|
| 0.90+ | 우수 | 거의 모든 정답 정보 검색됨 |
| 0.75–0.90 | 양호 | 프로덕션 적합 |
| 0.60–0.75 | 주의 | 일부 정보 누락 |
| 0.60 미만 | 위험 | 검색 파이프라인 재검토 필요 |

### 낮을 때 개선 방법

1. **top-k 증가**: `k=4` → `k=8` (더 많은 문서 검색)
2. **Overlap 증가**: 청크 간 overlap 10% → 20%
3. **Hybrid Retrieval**: 벡터 검색 + BM25 키워드 검색 결합
4. **Embedding 모델 교체**: `text-embedding-3-small` → `text-embedding-3-large`
5. **청크 크기 조정**: 도메인에 맞는 청크 크기 실험

---

## 4. Context Precision (컨텍스트 정밀도)

> **주의**: ground_truth 데이터가 없으면 측정 불가

### 계산 원리

1. 각 검색된 청크가 ground_truth에 기여하는지 이진 판단
2. Precision@K 방식으로 순위 가중치 적용
3. `Context Precision@K = Σ(precision@i × relevance@i) / relevant 청크 수`

### 해석

| 점수 | 상태 | 의미 |
|------|------|------|
| 0.85+ | 우수 | 검색 노이즈 매우 적음 |
| 0.70–0.85 | 양호 | 프로덕션 적합 |
| 0.50–0.70 | 주의 | 노이즈가 많은 컨텍스트 |
| 0.50 미만 | 위험 | 검색 필터링 강화 필요 |

### 낮을 때 개선 방법

1. **유사도 임계값 높이기**: `score_threshold=0.75` 이하 청크 제거
2. **Reranker 추가**: Cross-encoder로 2단계 정밀 재순위
3. **메타데이터 필터링**: 날짜, 카테고리 등으로 검색 범위 축소
4. **top-k 감소**: `k=8` → `k=4` (정밀도 우선)

---

## ground_truth 없이 평가하는 방법

Context Recall과 Context Precision은 ground_truth 없이 직접 측정이 불가합니다.
대안:

### 방법 1: Claude로 자동 생성

```python
import anthropic

client = anthropic.Anthropic()

def generate_ground_truth(query: str, contexts: list[str]) -> str:
    """검색된 컨텍스트 기반으로 이상적인 답변을 ground_truth로 생성합니다."""
    context_text = "\n\n".join(contexts)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        temperature=0,
        messages=[{
            "role": "user",
            "content": f"다음 문서를 바탕으로 질문에 대한 완전하고 정확한 답변을 작성하세요.\n\n문서:\n{context_text}\n\n질문: {query}\n\n답변:"
        }]
    )
    return response.content[0].text
```

### 방법 2: Faithfulness만으로 모니터링

ground_truth 없이도 Faithfulness + Answer Relevancy만으로 핵심 품질 이슈의 80%를 감지할 수 있습니다.

---

## 메트릭 조합 해석

| Faithfulness | Answer Relevancy | 진단 |
|---|---|---|
| 높음 | 높음 | 최적 상태 |
| 높음 | 낮음 | 답변이 사실이지만 질문과 무관 → 프롬프트 개선 |
| 낮음 | 높음 | 질문에 답하지만 hallucination → 프롬프트 강화 |
| 낮음 | 낮음 | 전면 재검토 필요 |

---

**참고자료:**
- [RAGAS 공식 문서](https://docs.ragas.io)
- [RAGAS 논문](https://arxiv.org/abs/2309.15217)
