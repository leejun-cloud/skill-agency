#!/usr/bin/env python3
"""
RAG Eval Scorer
rag_calls.jsonl을 읽어 RAGAS 메트릭으로 채점하고 scores.jsonl에 출력합니다.

의존성:
    pip install ragas datasets openai   (OpenAI 사용 시)
    pip install ragas datasets anthropic (Anthropic 사용 시)

Usage:
    python scripts/scorer.py --input eval_logs/rag_calls.jsonl
    python scripts/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl
    python scripts/scorer.py --input eval_logs/rag_calls.jsonl --llm anthropic
    python scripts/scorer.py --input eval_logs/rag_calls.jsonl --metrics faithfulness,answer_relevancy
    python scripts/scorer.py --input eval_logs/rag_calls.jsonl --sample 50
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


# Slack 알림 (선택적 의존성)
def _send_slack_alert(webhook_url: str, message: str) -> None:
    try:
        import urllib.request
        payload = json.dumps({"text": message}).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception as e:
        print(f"[WARN] Slack 알림 전송 실패: {e}", file=sys.stderr)


def _load_records(input_path: Path, sample: int | None = None) -> list[dict]:
    """jsonl 파일에서 레코드를 읽습니다."""
    if not input_path.exists():
        print(f"[ERROR] 입력 파일을 찾을 수 없습니다: {input_path}", file=sys.stderr)
        sys.exit(1)

    records = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if sample and len(records) > sample:
        records = records[-sample:]  # 최근 N건

    return records


def _build_ragas_dataset(records: list[dict]) -> "Dataset":
    """RAGAS 평가용 Dataset을 구성합니다."""
    try:
        from datasets import Dataset
    except ImportError:
        print("[ERROR] datasets 패키지가 없습니다: pip install datasets", file=sys.stderr)
        sys.exit(1)

    rows = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }
    for r in records:
        rows["question"].append(r.get("query", ""))
        rows["answer"].append(r.get("answer", ""))
        rows["contexts"].append(r.get("contexts", []))
        rows["ground_truth"].append(r.get("ground_truth") or "")

    return Dataset.from_dict(rows)


def _resolve_metrics(metric_names: list[str], has_ground_truth: bool) -> list:
    """요청된 메트릭 이름을 RAGAS 메트릭 객체로 변환합니다."""
    try:
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        )
    except ImportError:
        print("[ERROR] ragas 패키지가 없습니다: pip install ragas", file=sys.stderr)
        sys.exit(1)

    all_metrics = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_recall": context_recall,
        "context_precision": context_precision,
    }

    # ground_truth 없으면 recall/precision 자동 제외
    ground_truth_required = {"context_recall", "context_precision"}

    resolved = []
    for name in metric_names:
        if name not in all_metrics:
            print(f"[WARN] 알 수 없는 메트릭: {name} (건너뜀)", file=sys.stderr)
            continue
        if name in ground_truth_required and not has_ground_truth:
            print(f"[INFO] ground_truth 없음 → {name} 채점 스킵", file=sys.stderr)
            continue
        resolved.append(all_metrics[name])

    return resolved


def _get_llm(llm_provider: str):
    """LLM 프로바이더를 반환합니다 (temperature=0 고정)."""
    if llm_provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model="claude-sonnet-4-6",
                temperature=0,
                api_key=os.environ.get("ANTHROPIC_API_KEY"),
            )
        except ImportError:
            print("[ERROR] langchain-anthropic이 없습니다: pip install langchain-anthropic anthropic", file=sys.stderr)
            sys.exit(1)
    else:
        # openai (기본값)
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                api_key=os.environ.get("OPENAI_API_KEY"),
            )
        except ImportError:
            print("[ERROR] langchain-openai이 없습니다: pip install langchain-openai openai", file=sys.stderr)
            sys.exit(1)


def score(
    input_path: Path,
    output_path: Path,
    metric_names: list[str],
    llm_provider: str = "openai",
    sample: int | None = None,
    slack_webhook: str | None = None,
    faithfulness_threshold: float = 0.85,
) -> list[dict]:
    """
    메인 채점 함수.

    Returns:
        채점 결과 리스트 (각 항목에 scores dict 포함)
    """
    try:
        from ragas import evaluate
    except ImportError:
        print("[ERROR] ragas 패키지가 없습니다: pip install ragas", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] 로그 파일 읽는 중: {input_path}")
    records = _load_records(input_path, sample=sample)
    print(f"[INFO] {len(records)}건 로드 완료")

    if not records:
        print("[WARN] 채점할 레코드가 없습니다.")
        return []

    has_ground_truth = any(r.get("ground_truth") for r in records)
    if not has_ground_truth:
        print("[INFO] ground_truth 없음 → Context Recall, Context Precision 스킵")

    dataset = _build_ragas_dataset(records)
    metrics = _resolve_metrics(metric_names, has_ground_truth)

    if not metrics:
        print("[ERROR] 사용 가능한 메트릭이 없습니다.", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] 채점 메트릭: {[m.name for m in metrics]}")
    print(f"[INFO] LLM 프로바이더: {llm_provider} (temperature=0)")

    llm = _get_llm(llm_provider)

    # RAGAS evaluate
    result = evaluate(dataset, metrics=metrics, llm=llm)
    result_df = result.to_pandas()

    # 결과 저장
    scored_records = []
    low_faithfulness_count = 0

    for i, record in enumerate(records):
        row = result_df.iloc[i]
        scores = {}
        for metric in metrics:
            val = row.get(metric.name)
            scores[metric.name] = round(float(val), 4) if val is not None and str(val) != "nan" else None

        # Faithfulness 임계값 체크
        faith_score = scores.get("faithfulness")
        if faith_score is not None and faith_score < faithfulness_threshold:
            low_faithfulness_count += 1

        scored_record = {
            **record,
            "scores": scores,
            "scored_at": datetime.now(timezone.utc).isoformat(),
        }
        scored_records.append(scored_record)

    # scores.jsonl 저장
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in scored_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 요약 출력
    print(f"\n{'='*50}")
    print(f"채점 완료: {len(scored_records)}건")
    print(f"결과 저장: {output_path}")
    print(f"{'='*50}")

    # 평균 점수 출력
    for metric in metrics:
        vals = [r["scores"][metric.name] for r in scored_records if r["scores"].get(metric.name) is not None]
        if vals:
            avg = sum(vals) / len(vals)
            flag = " ⚠️  임계값 미달" if metric.name == "faithfulness" and avg < faithfulness_threshold else ""
            print(f"  {metric.name:25s}: {avg:.4f}{flag}")

    # Slack 알림
    if low_faithfulness_count > 0 and slack_webhook:
        rate = low_faithfulness_count / len(scored_records)
        _send_slack_alert(
            slack_webhook,
            f"[RAG Eval Alert] Faithfulness < {faithfulness_threshold} 발생\n"
            f"대상: {low_faithfulness_count}/{len(scored_records)}건 ({rate:.1%})\n"
            f"시각: {datetime.now(timezone.utc).isoformat()}",
        )
        print(f"\n[ALERT] Faithfulness 임계값({faithfulness_threshold}) 미달 {low_faithfulness_count}건 → Slack 알림 전송")
    elif low_faithfulness_count > 0:
        print(f"\n[ALERT] Faithfulness 임계값({faithfulness_threshold}) 미달 {low_faithfulness_count}건")
        print("  Slack 알림을 원하면 --slack-webhook 또는 SLACK_WEBHOOK_URL 환경변수를 설정하세요.")

    return scored_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Eval Scorer - RAGAS 메트릭으로 RAG 품질을 채점합니다",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 실행
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl

  # 출력 파일 지정
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl --output eval_logs/scores.jsonl

  # Anthropic Claude 사용
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl --llm anthropic

  # 특정 메트릭만 채점
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl --metrics faithfulness,answer_relevancy

  # 최근 50건만 채점
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl --sample 50

  # Slack 알림 포함
  python scripts/scorer.py --input eval_logs/rag_calls.jsonl --slack-webhook https://hooks.slack.com/...

필요한 환경변수:
  OPENAI_API_KEY    (--llm openai 사용 시, 기본값)
  ANTHROPIC_API_KEY (--llm anthropic 사용 시)
  SLACK_WEBHOOK_URL (Slack 알림 사용 시, --slack-webhook 대신 사용 가능)
        """,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="입력 .jsonl 파일 경로 (rag_calls.jsonl)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="출력 .jsonl 파일 경로 (기본값: 입력 파일 디렉토리의 scores.jsonl)",
    )
    parser.add_argument(
        "--llm",
        default="openai",
        choices=["openai", "anthropic"],
        help="LLM 프로바이더 (기본값: openai)",
    )
    parser.add_argument(
        "--metrics",
        default="faithfulness,answer_relevancy,context_recall,context_precision",
        help="채점할 메트릭 목록, 쉼표로 구분 (기본값: 전체)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="최근 N건만 채점 (기본값: 전체)",
    )
    parser.add_argument(
        "--slack-webhook",
        default=None,
        help="Slack Incoming Webhook URL (Faithfulness 임계값 미달 시 알림)",
    )
    parser.add_argument(
        "--faithfulness-threshold",
        type=float,
        default=0.85,
        help="Faithfulness 알림 임계값 (기본값: 0.85)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.parent / "scores.jsonl"
    metric_names = [m.strip() for m in args.metrics.split(",")]
    slack_webhook = args.slack_webhook or os.environ.get("SLACK_WEBHOOK_URL")

    score(
        input_path=input_path,
        output_path=output_path,
        metric_names=metric_names,
        llm_provider=args.llm,
        sample=args.sample,
        slack_webhook=slack_webhook,
        faithfulness_threshold=args.faithfulness_threshold,
    )


if __name__ == "__main__":
    main()
