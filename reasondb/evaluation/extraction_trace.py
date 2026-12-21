"""Helpers for exporting the per-review extraction work done by join operators."""

import re
from typing import Any, Dict, List, Sequence

import pandas as pd

EXTRACTION_TRACE_COLUMNS = (
    "method",
    "query",
    "side",
    "review_index",
    "text",
    "question",
    "answer",
)

DECISION_TRACE_COLUMNS = (
    "method",
    "query",
    "left_review_index",
    "right_review_index",
    "left_text",
    "right_text",
    "question",
    "context",
    "answer",
    "log_odds",
)

DECISION_DETAILS_COLUMNS = (
    "method",
    "query",
    "left_review_index",
    "left_review",
    "left_extraction",
    "left_extraction_question",
    "right_review_index",
    "right_review",
    "right_extraction",
    "right_extraction_question",
    "decision_question",
    "decision_context",
    "request_payload",
    "decision_response",
    "log_odds",
)


def query_name_from_expression(expression: str) -> str:
    """Remove the two source-column references from a join expression."""
    return re.sub(
        r"^\s*\{[^{}]+\}\s+and\s+\{[^{}]+\}\s*",
        "",
        expression,
    ).strip()


def build_extraction_trace_rows(
    *,
    method: str,
    expression: str,
    side: str,
    question: str,
    data: pd.DataFrame,
    text_column: str,
    answers: Sequence[tuple[Any, Any, Any]],
) -> List[Dict[str, Any]]:
    """Pair source rows with their model answers for the extraction CSV."""
    query = query_name_from_expression(expression)
    answer_by_index = {data_id: answer for data_id, answer, _ in answers}
    side_index = 0 if side == "left" else -1
    records = []
    for data_id, row in data.iterrows():
        if data_id not in answer_by_index:
            raise ValueError(f"No extraction answer returned for row index {data_id!r}")
        source_index = data_id[side_index] if isinstance(data_id, tuple) else data_id
        records.append(
            {
                "method": method,
                "query": query,
                "_source_expression": expression,
                "side": side,
                "review_index": source_index,
                "text": row[text_column],
                "question": question,
                "answer": answer_by_index[data_id],
            }
        )
    return records


def build_decision_details_rows(
    extraction_rows: Sequence[Dict[str, Any]],
    decision_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join pair decisions with the source reviews and extracted values."""
    extraction_by_index = {}
    extraction_by_text = {}
    for row in extraction_rows:
        scoped_key = (row["method"], row["query"], row["side"])
        extraction_by_index[(*scoped_key, row["review_index"])] = row
        extraction_by_text[(*scoped_key, row["text"])] = row

    details = []
    for decision in decision_rows:
        method = decision["method"]
        query = decision["query"]

        def find_extraction(side: str) -> Dict[str, Any]:
            review_index = decision[f"{side}_review_index"]
            review_text = decision[f"{side}_text"]
            scoped_key = (method, query, side)
            return extraction_by_index.get(
                (*scoped_key, review_index),
                extraction_by_text.get((*scoped_key, review_text), {}),
            )

        left = find_extraction("left")
        right = find_extraction("right")
        details.append(
            {
                "method": method,
                "query": query,
                "left_review_index": decision["left_review_index"],
                "left_review": decision["left_text"],
                "left_extraction": left.get("answer", ""),
                "left_extraction_question": left.get("question", ""),
                "right_review_index": decision["right_review_index"],
                "right_review": decision["right_text"],
                "right_extraction": right.get("answer", ""),
                "right_extraction_question": right.get("question", ""),
                "decision_question": decision["question"],
                "decision_context": decision["context"],
                "request_payload": decision.get("request_payload", ""),
                "decision_response": decision["answer"],
                "log_odds": decision["log_odds"],
            }
        )
    return details
