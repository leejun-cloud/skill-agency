---
name: "rag-eval-dashboard"
description: "RAG 앱에 자동 평가 대시보드를 붙이는 스킬. Faithfulness·Context Recall·Answer Relevancy를 실시간 추적하고 Streamlit 대시보드로 시각화합니다. RAG 파이프라인이 있는 프로젝트에서 eval 대시보드가 필요할 때 자동 트리거됩니다."
triggers:
  - rag eval
  - rag 평가
  - eval 대시보드
  - faithfulness
  - context recall
  - answer relevancy
  - RAGAS
  - RAG 모니터링
  - 답변 품질 추적
---

# RAG Eval Dashboard

RAG 앱 어디에나 5분 안에 붙이는 평가 대시보드. 로그 수집 → RAGAS 채점 → Streamlit 시각화를 자동화합니다.

---

## Table of Contents

- [When to Use This Skill](#when-to-use-this-skill)
- [What Claude Code Must Do](#what-claude-code-must-do)
- [Quick Start Workflow](#quick-start-workflow)
- [Architecture](#architecture)
- [Mandatory Constraints](#mandatory-constraints)
- [Metrics Reference](#metrics-reference)
- [Tools](#tools)
- [Troubleshooting](#troubleshooting)

---

## When to Use This Skill

이 스킬을 자동으로 적용하는 상황:

- 사용자가 "eval 대시보드 붙여줘" 또는 "RAG 품질 측정하고 싶어"라고 말할 때
- 프로젝트에 `retriever`, `vector_store`, `qa_chain`, `rag_chain` 같은 RAG 패턴이 보일 때
- `langchain`, `llama_index`, `haystack`, `chromadb`, `pinecone` 등 RAG 관련 임포트가 있을 때
- 답변 품질 저하 또는 hallucination 문제를 언급할 때

---

## What Claude Code Must Do

### Step 1: 프로젝트 RAG 호출부 탐지

```bash
# RAG 관련 패턴 검색
grep -r "retriever\|qa_chain\|rag_chain\|vector_store" . --include="*.py" -l
```

탐지 후 해당 파일의 RAG 호출 직후에 `logger.py`의 `RAGLogger`를 주입한다.

### Step 2: logger.py 주입

`scripts/logger.py`를 프로젝트 루트 또는 `utils/` 폴더에 복사한다.

**주입 패턴 (LangChain 기준):**

```python
# Before (기존 코드)
result = qa_chain({"query": user_query})
answer = result["result"]
contexts = [doc.page_content for doc in result["source_documents"]]

# After (logger 주입 후)
from utils.logger import RAGLogger

logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")

result = qa_chain({"query": user_query})
answer = result["result"]
contexts = [doc.page_content for doc in result["source_documents"]]

logger.log(
    query=user_query,
    answer=answer,
    contexts=contexts,
    # ground_truth 있으면 추가, 없으면 생략
    # ground_truth="정답 텍스트"
)
```

**주입 패턴 (LlamaIndex 기준):**

```python
from utils.logger import RAGLogger

logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")

response = query_engine.query(user_query)
contexts = [node.get_content() for node in response.source_nodes]

logger.log(
    query=user_query,
    answer=str(response),
    contexts=contexts,
)
```

### Step 3: scorer.py 연결

`eval_logs/` 폴더가 생성되면 `scripts/scorer.py`를 스케줄러 또는 수동 실행으로 연결한다.

```bash
# 수동 채점
python scripts/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl

# cron 자동화 (매 1시간)
# crontab -e 에 추가:
# 0 * * * * cd /your/project && python scripts/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl
```

### Step 4: dashboard.py를 /eval 라우트에 마운트

**FastAPI 프로젝트:**

```python
# main.py에 추가
from starlette.responses import RedirectResponse

@app.get("/eval")
def eval_redirect():
    return RedirectResponse("http://localhost:8501")
```

별도 터미널에서:
```bash
streamlit run scripts/dashboard.py
```

**Streamlit 단독 실행:**
```bash
streamlit run scripts/dashboard.py --server.port 8501
```

---

## Quick Start Workflow

```
1. 스킬 파일 복사
   cp -r path/to/rag-eval-dashboard/scripts ./scripts/eval/
   mkdir -p eval_logs

2. logger.py 주입 (RAG 호출부에)
   → 위의 "Step 2: logger.py 주입" 패턴 적용

3. 테스트 쿼리 10개 실행
   → eval_logs/rag_calls.jsonl 생성 확인

4. 채점 실행
   python scripts/eval/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl

5. 대시보드 실행
   streamlit run scripts/eval/dashboard.py
   → http://localhost:8501 에서 확인
```

---

## Architecture

```
사용자 쿼리
    ↓
RAG 파이프라인 (LangChain / LlamaIndex / 직접구현)
    ↓
logger.py → eval_logs/rag_calls.jsonl
    ↓ (배치 or 실시간)
scorer.py → eval_logs/scores.jsonl
    ↓
dashboard.py → Streamlit UI (localhost:8501)
    ↓ (선택)
Slack 알림 (Faithfulness < 0.85 시)
```

### 파일 구조 (프로젝트에 주입 후)

```
your-rag-project/
├── eval_logs/
│   ├── rag_calls.jsonl    ← logger.py가 기록
│   └── scores.jsonl       ← scorer.py가 기록
├── scripts/eval/
│   ├── logger.py          ← RAG 호출 로거
│   ├── scorer.py          ← RAGAS 채점 파이프라인
│   └── dashboard.py       ← Streamlit 대시보드
└── (기존 프로젝트 파일들)
```

---

## Mandatory Constraints

Claude Code가 반드시 지켜야 하는 규칙:

| 규칙 | 이유 |
|------|------|
| `temperature=0` 고정 (LLM-as-Judge 사용 시) | 채점 결과 재현성 확보 |
| `Faithfulness < 0.85` 시 Slack 알림 트리거 | hallucination 조기 감지 |
| `ground_truth` 없으면 `Context Recall` 스킵 | 없는 데이터로 채점하지 않음 |
| 로그는 `.jsonl` 형식으로 append | 스트리밍 처리 및 대용량 지원 |
| `eval_logs/` 를 `.gitignore`에 추가 | 사용자 쿼리 노출 방지 |

**필수 `.gitignore` 추가:**
```
eval_logs/
*.jsonl
```

---

## Metrics Reference

### Faithfulness (신뢰도)

- **정의:** 생성된 답변이 검색된 컨텍스트에 근거한 정도
- **범위:** 0.0 ~ 1.0
- **임계값:** `>= 0.85` (프로덕션 기준)
- **낮을 때:** RAG가 컨텍스트를 무시하고 hallucination 발생
- **개선:** 프롬프트에 "반드시 제공된 문서만 참조하세요" 추가, 청크 크기 축소

### Answer Relevancy (답변 관련성)

- **정의:** 생성된 답변이 원래 질문에 얼마나 잘 대답하는지
- **범위:** 0.0 ~ 1.0
- **임계값:** `>= 0.80`
- **낮을 때:** 답변이 맞지만 엉뚱한 방향으로 흐름
- **개선:** 시스템 프롬프트 구체화, 쿼리 재작성(HyDE) 적용

### Context Recall (컨텍스트 재현율)

- **정의:** ground_truth의 정보가 검색된 컨텍스트에 포함된 정도
- **범위:** 0.0 ~ 1.0
- **임계값:** `>= 0.75`
- **조건:** `ground_truth` 데이터 필요
- **낮을 때:** 관련 문서가 검색되지 않음
- **개선:** 청크 overlap 증가, embedding 모델 교체, top-k 증가

### Context Precision (컨텍스트 정밀도)

- **정의:** 검색된 컨텍스트 중 실제로 유용한 비율
- **범위:** 0.0 ~ 1.0
- **임계값:** `>= 0.70`
- **조건:** `ground_truth` 데이터 필요
- **낮을 때:** 노이즈가 많은 컨텍스트가 검색됨
- **개선:** 유사도 임계값 높이기, reranker 추가

---

## Tools

### logger.py

```
위치: scripts/logger.py
용도: RAG 호출 시 query, answer, contexts, ground_truth를 .jsonl로 기록
실행: 직접 실행 불필요 (import해서 사용)
의존성: 표준 라이브러리만 사용 (json, datetime, pathlib)
```

```bash
# 테스트 실행
python scripts/logger.py --test
```

### scorer.py

```
위치: scripts/scorer.py
용도: rag_calls.jsonl 읽어 RAGAS 메트릭 계산 후 scores.jsonl 출력
실행: python scripts/scorer.py --input eval_logs/rag_calls.jsonl
의존성: ragas, datasets, openai (또는 anthropic)
```

```bash
# 기본 실행
python scripts/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl

# LLM 프로바이더 지정
python scripts/scorer.py --input eval_logs/rag_calls.jsonl --llm anthropic

# 특정 메트릭만 채점
python scripts/scorer.py --input eval_logs/rag_calls.jsonl --metrics faithfulness,answer_relevancy

# 도움말
python scripts/scorer.py --help
```

### dashboard.py

```
위치: scripts/dashboard.py
용도: scores.jsonl 읽어 Streamlit 대시보드 시각화
실행: streamlit run scripts/dashboard.py
의존성: streamlit, pandas, plotly
```

```bash
# 기본 실행 (기본 포트 8501)
streamlit run scripts/dashboard.py

# 포트 지정
streamlit run scripts/dashboard.py --server.port 8502

# 로그 파일 경로 지정
streamlit run scripts/dashboard.py -- --scores eval_logs/scores.jsonl

# 도움말
python scripts/dashboard.py --help
```

---

## Troubleshooting

### ragas ImportError

```bash
pip install ragas datasets
# OpenAI 사용 시
pip install openai
# Anthropic 사용 시
pip install anthropic
```

### 채점이 너무 느림

- `--sample 50` 옵션으로 최근 50개만 채점
- `RAGAS_BATCH_SIZE=5` 환경변수로 배치 크기 조정

### Streamlit 포트 충돌

```bash
streamlit run scripts/dashboard.py --server.port 8502
```

### ground_truth 없이 Context Recall 측정하고 싶을 때

Context Recall은 ground_truth 없이 측정 불가합니다.
대신 `Context Precision`을 대체 지표로 사용하거나,
Claude에게 "이 질문의 이상적인 답변"을 생성하도록 해서 ground_truth로 활용하세요.

---

**Last Updated:** 2026-04-01  
**Version:** 1.0.0  
**Dependencies:** ragas, streamlit, pandas, plotly, datasets
