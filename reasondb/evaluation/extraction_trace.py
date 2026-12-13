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
