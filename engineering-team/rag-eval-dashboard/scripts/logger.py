#!/usr/bin/env python3
"""
RAG Eval Logger
RAG 호출 시 query, answer, contexts, ground_truth를 .jsonl 파일에 기록합니다.
표준 라이브러리만 사용 - 의존성 없음.

Usage (import):
    from scripts.logger import RAGLogger
    logger = RAGLogger(log_file="eval_logs/rag_calls.jsonl")
    logger.log(query="...", answer="...", contexts=["..."])

Usage (test):
    python scripts/logger.py --test
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


class RAGLogger:
    """RAG 호출 로그를 .jsonl 파일에 append 방식으로 기록합니다."""

    def __init__(self, log_file: str = "eval_logs/rag_calls.jsonl"):
        self.log_path = Path(log_file)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        ground_truth: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """
        RAG 호출 1건을 기록합니다.

        Args:
            query:        사용자 질문
            answer:       LLM이 생성한 답변
            contexts:     검색된 문서 조각 리스트 (page_content 문자열들)
            ground_truth: 정답 텍스트 (없으면 Context Recall 채점 스킵)
            metadata:     추가 메타데이터 (model, latency_ms, session_id 등)

        Returns:
            기록된 dict (디버깅/테스트용)
        """
        if not isinstance(contexts, list):
            raise TypeError(f"contexts must be a list of strings, got {type(contexts)}")

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
            "metadata": metadata or {},
        }

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return record

    def read_all(self) -> list[dict]:
        """저장된 모든 로그를 읽어 리스트로 반환합니다."""
        if not self.log_path.exists():
            return []
        records = []
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def count(self) -> int:
        """저장된 로그 건수를 반환합니다."""
        return len(self.read_all())

    def clear(self) -> None:
        """로그 파일을 초기화합니다 (테스트/개발용)."""
        if self.log_path.exists():
            self.log_path.unlink()


def _run_test() -> None:
    """로거 동작을 간단히 검증합니다."""
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test_logs", "rag_calls.jsonl")
        logger = RAGLogger(log_file=log_file)

        # 기본 로그 (ground_truth 없음)
        r1 = logger.log(
            query="서울의 수도는 어디인가요?",
            answer="서울은 대한민국의 수도입니다.",
            contexts=["서울은 대한민국의 수도이며 인구 약 950만의 도시입니다."],
        )
        assert r1["query"] == "서울의 수도는 어디인가요?"
        assert r1["ground_truth"] is None

        # ground_truth 포함 로그
        r2 = logger.log(
            query="RAGAS란 무엇인가요?",
            answer="RAGAS는 RAG 평가 프레임워크입니다.",
            contexts=["RAGAS(Retrieval Augmented Generation Assessment)는 RAG 파이프라인을 평가하는 오픈소스 프레임워크입니다."],
            ground_truth="RAGAS는 RAG 파이프라인의 품질을 자동으로 측정하는 평가 프레임워크입니다.",
            metadata={"model": "claude-sonnet-4-6", "latency_ms": 432},
        )
        assert r2["ground_truth"] is not None
        assert r2["metadata"]["model"] == "claude-sonnet-4-6"

        assert logger.count() == 2
        records = logger.read_all()
        assert len(records) == 2

    print("[PASS] RAGLogger 테스트 완료")
    print("  - 기본 로그 (ground_truth 없음): OK")
    print("  - ground_truth + metadata 로그: OK")
    print("  - 읽기 및 카운트: OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Eval Logger - RAG 호출을 .jsonl 파일에 기록",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 테스트 실행
  python scripts/logger.py --test

  # 코드에서 import해서 사용
  from scripts.logger import RAGLogger
  logger = RAGLogger("eval_logs/rag_calls.jsonl")
  logger.log(query="...", answer="...", contexts=["..."])
        """,
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="로거 동작 테스트를 실행합니다",
    )
    parser.add_argument(
        "--log-file",
        default="eval_logs/rag_calls.jsonl",
        help="로그 파일 경로 (기본값: eval_logs/rag_calls.jsonl)",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="현재 로그 파일의 기록 건수를 출력합니다",
    )

    args = parser.parse_args()

    if args.test:
        _run_test()
    elif args.count:
        logger = RAGLogger(log_file=args.log_file)
        print(f"총 {logger.count()}건의 RAG 호출이 기록되어 있습니다.")
        print(f"파일: {args.log_file}")
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
