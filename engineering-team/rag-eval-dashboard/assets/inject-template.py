"""
RAG Eval Logger 주입 템플릿
이 파일을 복사해서 기존 RAG 호출부에 붙여넣으세요.

LangChain / LlamaIndex / 직접구현 패턴 3가지 포함.
"""

# ──────────────────────────────────────────────────────────────────────────────
# 패턴 1: LangChain RetrievalQA
# ──────────────────────────────────────────────────────────────────────────────

from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma

# === 기존 코드 (변경 없음) ===
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=...)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
)

# === 추가: RAGLogger 초기화 ===
from scripts.logger import RAGLogger  # 경로는 프로젝트에 맞게 조정
logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")

# === 기존 쿼리 함수에 logger.log() 주입 ===
def ask(user_query: str, ground_truth: str | None = None) -> str:
    result = qa_chain({"query": user_query})
    answer = result["result"]
    contexts = [doc.page_content for doc in result["source_documents"]]

    # ↓ 이 한 줄 추가
    logger.log(query=user_query, answer=answer, contexts=contexts, ground_truth=ground_truth)

    return answer


# ──────────────────────────────────────────────────────────────────────────────
# 패턴 2: LlamaIndex QueryEngine
# ──────────────────────────────────────────────────────────────────────────────

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from scripts.logger import RAGLogger

logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")

documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=4)

def ask_llama(user_query: str) -> str:
    response = query_engine.query(user_query)
    contexts = [node.get_content() for node in response.source_nodes]

    # ↓ 이 한 줄 추가
    logger.log(query=user_query, answer=str(response), contexts=contexts)

    return str(response)


# ──────────────────────────────────────────────────────────────────────────────
# 패턴 3: 직접 구현 RAG (OpenAI API + 벡터 검색)
# ──────────────────────────────────────────────────────────────────────────────

import openai
from scripts.logger import RAGLogger

logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")
client = openai.OpenAI()

def ask_custom(user_query: str, retrieved_docs: list[str]) -> str:
    context = "\n\n".join(retrieved_docs)
    messages = [
        {"role": "system", "content": "반드시 제공된 문서만 참조하여 답변하세요."},
        {"role": "user", "content": f"문서:\n{context}\n\n질문: {user_query}"},
    ]
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0,
    )
    answer = response.choices[0].message.content

    # ↓ 이 한 줄 추가
    logger.log(
        query=user_query,
        answer=answer,
        contexts=retrieved_docs,
        metadata={"model": "gpt-4o-mini"},
    )

    return answer
