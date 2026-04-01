#!/usr/bin/env python3
"""
RAG Eval Dashboard
scores.jsonl을 읽어 Streamlit 대시보드로 시각화합니다.

의존성:
    pip install streamlit pandas plotly

Usage:
    streamlit run scripts/dashboard.py
    streamlit run scripts/dashboard.py -- --scores eval_logs/scores.jsonl
    streamlit run scripts/dashboard.py --server.port 8502
    python scripts/dashboard.py --help   (도움말만 보기)
"""

import argparse
import json
import sys
from pathlib import Path


# argparse (--help 및 --scores 처리, streamlit과 분리)
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Eval Dashboard - Streamlit 기반 RAG 품질 시각화",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 실행 (localhost:8501)
  streamlit run scripts/dashboard.py

  # 로그 파일 경로 지정
  streamlit run scripts/dashboard.py -- --scores eval_logs/scores.jsonl

  # 포트 지정
  streamlit run scripts/dashboard.py --server.port 8502

  # 도움말만 보기 (Streamlit 없이)
  python scripts/dashboard.py --help

임계값 기준:
  Faithfulness       >= 0.85  (hallucination 방지)
  Answer Relevancy   >= 0.80
  Context Recall     >= 0.75  (ground_truth 필요)
  Context Precision  >= 0.70  (ground_truth 필요)
        """,
    )
    parser.add_argument(
        "--scores",
        default="eval_logs/scores.jsonl",
        help="채점 결과 .jsonl 파일 경로 (기본값: eval_logs/scores.jsonl)",
    )

    # streamlit이 없을 때 --help만 동작하도록
    if "--help" in sys.argv or "-h" in sys.argv:
        parser.print_help()
        sys.exit(0)

    # streamlit run 시 sys.argv는 [dashboard.py, ...streamlit args...]
    # "--" 이후 인자만 파싱
    try:
        idx = sys.argv.index("--")
        args = parser.parse_args(sys.argv[idx + 1:])
    except ValueError:
        args = parser.parse_args([])

    return args


def _load_scores(scores_path: Path) -> list[dict]:
    """scores.jsonl 파일을 읽어 리스트로 반환합니다."""
    if not scores_path.exists():
        return []
    records = []
    with open(scores_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _run_dashboard(scores_path: Path) -> None:
    """Streamlit 대시보드를 렌더링합니다."""
    try:
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go
        import streamlit as st
    except ImportError as e:
        print(f"[ERROR] 의존성 설치 필요: pip install streamlit pandas plotly\n{e}", file=sys.stderr)
        sys.exit(1)

    # 임계값 정의
    THRESHOLDS = {
        "faithfulness": 0.85,
        "answer_relevancy": 0.80,
        "context_recall": 0.75,
        "context_precision": 0.70,
    }

    METRIC_LABELS = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "Answer Relevancy",
        "context_recall": "Context Recall",
        "context_precision": "Context Precision",
    }

    # 페이지 설정
    st.set_page_config(
        page_title="RAG Eval Dashboard",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 RAG Eval Dashboard")
    st.caption(f"데이터 소스: `{scores_path}`")

    # 사이드바: 파일 경로 및 새로고침
    with st.sidebar:
        st.header("설정")
        custom_path = st.text_input("scores.jsonl 경로", value=str(scores_path))
        if st.button("새로고침"):
            st.rerun()

        st.markdown("---")
        st.subheader("임계값")
        for k, v in THRESHOLDS.items():
            st.metric(METRIC_LABELS.get(k, k), f">= {v}")

        st.markdown("---")
        st.caption("Slack 알림: SLACK_WEBHOOK_URL 환경변수 설정")

    scores_path = Path(custom_path)
    records = _load_scores(scores_path)

    if not records:
        st.warning(f"채점 결과가 없습니다.\n\n`{scores_path}` 파일을 확인하거나 scorer.py를 먼저 실행하세요.")
        st.code("python scripts/scorer.py --input eval_logs/rag_calls.jsonl")
        return

    # DataFrame 구성
    rows = []
    for r in records:
        row = {
            "timestamp": r.get("scored_at", r.get("timestamp", "")),
            "query": r.get("query", ""),
            "answer": r.get("answer", ""),
            "has_ground_truth": bool(r.get("ground_truth")),
        }
        for metric_key in THRESHOLDS:
            row[metric_key] = r.get("scores", {}).get(metric_key)
        rows.append(row)

    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    available_metrics = [m for m in THRESHOLDS if df[m].notna().any()]

    # ── 요약 메트릭 카드 ──────────────────────────────────────────────
    st.subheader("전체 평균 점수")
    cols = st.columns(len(available_metrics))
    for i, metric in enumerate(available_metrics):
        avg = df[metric].dropna().mean()
        threshold = THRESHOLDS[metric]
        delta_color = "normal" if avg >= threshold else "inverse"
        cols[i].metric(
            label=METRIC_LABELS.get(metric, metric),
            value=f"{avg:.3f}",
            delta=f"임계값 {threshold}",
            delta_color=delta_color,
        )

    # ── Faithfulness 경고 배너 ────────────────────────────────────────
    if "faithfulness" in available_metrics:
        low_faith = df[df["faithfulness"] < THRESHOLDS["faithfulness"]]
        if len(low_faith) > 0:
            rate = len(low_faith) / len(df)
            st.error(
                f"⚠️  **Faithfulness 임계값 미달**: {len(low_faith)}건 ({rate:.1%})\n\n"
                "hallucination 위험이 있습니다. 아래 '상세 로그' 탭에서 해당 쿼리를 확인하세요."
            )

    st.markdown("---")

    # ── 탭 ──────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📈 시계열 트렌드", "📊 분포 분석", "🔍 상세 로그"])

    with tab1:
        st.subheader("메트릭 시계열 트렌드")
        if "timestamp" in df.columns and df["timestamp"].notna().any():
            df_sorted = df.sort_values("timestamp")
            # 이동 평균
            window = min(10, max(1, len(df_sorted) // 5))
            for metric in available_metrics:
                df_sorted[f"{metric}_ma"] = df_sorted[metric].rolling(window=window, min_periods=1).mean()

            fig = go.Figure()
            colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
            for i, metric in enumerate(available_metrics):
                # 원본 점
                fig.add_trace(go.Scatter(
                    x=df_sorted["timestamp"],
                    y=df_sorted[metric],
                    mode="markers",
                    name=f"{METRIC_LABELS.get(metric, metric)} (원본)",
                    marker=dict(color=colors[i % len(colors)], opacity=0.4, size=6),
                    showlegend=True,
                ))
                # 이동 평균
                fig.add_trace(go.Scatter(
                    x=df_sorted["timestamp"],
                    y=df_sorted[f"{metric}_ma"],
                    mode="lines",
                    name=f"{METRIC_LABELS.get(metric, metric)} ({window}건 이동평균)",
                    line=dict(color=colors[i % len(colors)], width=2),
                ))
                # 임계값 선
                fig.add_hline(
                    y=THRESHOLDS[metric],
                    line_dash="dot",
                    line_color=colors[i % len(colors)],
                    opacity=0.5,
                    annotation_text=f"임계값 {THRESHOLDS[metric]}",
                )

            fig.update_layout(
                xaxis_title="시각",
                yaxis_title="점수",
                yaxis_range=[0, 1.05],
                height=450,
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("타임스탬프 정보가 없어 시계열 트렌드를 표시할 수 없습니다.")

    with tab2:
        st.subheader("메트릭 분포")
        col_a, col_b = st.columns(2)
        for i, metric in enumerate(available_metrics):
            target_col = col_a if i % 2 == 0 else col_b
            with target_col:
                metric_data = df[metric].dropna()
                if len(metric_data) == 0:
                    st.info(f"{METRIC_LABELS.get(metric, metric)}: 데이터 없음")
                    continue

                fig = px.histogram(
                    metric_data,
                    nbins=20,
                    title=METRIC_LABELS.get(metric, metric),
                    labels={"value": "점수", "count": "건수"},
                    color_discrete_sequence=["#636EFA"],
                )
                fig.add_vline(
                    x=THRESHOLDS[metric],
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"임계값 {THRESHOLDS[metric]}",
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                # 임계값 미달 비율
                below = (metric_data < THRESHOLDS[metric]).sum()
                st.caption(
                    f"임계값 미달: {below}/{len(metric_data)}건 ({below/len(metric_data):.1%})"
                )

    with tab3:
        st.subheader("상세 로그")

        # 필터
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            show_low_faith = st.checkbox(
                "Faithfulness 임계값 미달만 보기",
                value=False,
                disabled="faithfulness" not in available_metrics,
            )
        with filter_col2:
            query_search = st.text_input("쿼리 검색", placeholder="검색어 입력...")

        filtered_df = df.copy()
        if show_low_faith and "faithfulness" in available_metrics:
            filtered_df = filtered_df[filtered_df["faithfulness"] < THRESHOLDS["faithfulness"]]
        if query_search:
            filtered_df = filtered_df[
                filtered_df["query"].str.contains(query_search, case=False, na=False)
            ]

        st.caption(f"표시 중: {len(filtered_df)}/{len(df)}건")

        # 테이블 표시
        display_cols = ["timestamp", "query", "answer"] + available_metrics
        display_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(
            filtered_df[display_cols].sort_values("timestamp", ascending=False)
            if "timestamp" in filtered_df.columns else filtered_df[display_cols],
            use_container_width=True,
            height=400,
        )

        # 개별 레코드 상세 보기
        if len(filtered_df) > 0:
            st.markdown("---")
            st.subheader("레코드 상세")
            idx = st.selectbox(
                "레코드 선택 (인덱스)",
                options=list(filtered_df.index),
                format_func=lambda i: f"[{i}] {filtered_df.loc[i, 'query'][:60]}...",
            )
            if idx is not None:
                record = records[idx]
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**질문**")
                    st.info(record.get("query", ""))
                    st.markdown("**답변**")
                    st.success(record.get("answer", ""))
                    if record.get("ground_truth"):
                        st.markdown("**정답 (ground_truth)**")
                        st.warning(record["ground_truth"])
                with col2:
                    st.markdown("**검색된 컨텍스트**")
                    for j, ctx in enumerate(record.get("contexts", []), 1):
                        with st.expander(f"컨텍스트 {j}"):
                            st.write(ctx)
                    st.markdown("**채점 결과**")
                    scores = record.get("scores", {})
                    for metric, val in scores.items():
                        if val is not None:
                            threshold = THRESHOLDS.get(metric, 0)
                            status = "✅" if val >= threshold else "❌"
                            st.metric(
                                label=f"{status} {METRIC_LABELS.get(metric, metric)}",
                                value=f"{val:.4f}",
                            )


def main() -> None:
    args = _parse_args()
    scores_path = Path(args.scores)

    # streamlit으로 실행된 경우
    try:
        import streamlit as st
        _run_dashboard(scores_path)
    except ImportError:
        print(
            "[ERROR] Streamlit이 설치되어 있지 않습니다.\n"
            "설치: pip install streamlit pandas plotly\n"
            "실행: streamlit run scripts/dashboard.py",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
