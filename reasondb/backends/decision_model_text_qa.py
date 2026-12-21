"""Text-QA backend for local d3-lite decision-model inference."""

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from transformers import AutoModel

from reasondb.backends.backend import group_rows_by_question_and_context
from reasondb.backends.text_qa import TextQaBackend
from reasondb.database.indentifier import (
    ConcreteColumnIdentifier,
    DataType,
    VirtualColumnIdentifier,
)
from reasondb.query_plan.llm_parameters import LlmParameterTemplate
from reasondb.utils.logging import FileLogger


class DecisionModelTextQABackend(TextQaBackend):
    """Run yes/no questions with the local ``vllm-sr/d3-lite`` model.

    With ``batch_size`` > 0 (default 32, or the ``D3_BATCH_SIZE`` environment variable) the
    distinct requests of a call are prepared one by one with d3's own runtime, sorted by length
    and run ``batch_size`` per forward pass; ``batch_size=0`` calls ``system_one`` once per
    request, as before. The kernels are compiled and autotuned once when the model loads
    (d3's ``warmup``), so that cost is not charged to the first query. d3 runs much faster with
    the ``flash-linear-attention`` package installed; without it transformers falls back to a
    slower PyTorch implementation, with the same answers.
    """

    def __init__(
        self, model_name: str = "vllm-sr/d3-lite", batch_size: Optional[int] = None
    ):
        self.model_name = model_name
        if batch_size is None:
            batch_size = int(os.environ.get("D3_BATCH_SIZE", "32") or 0)
        self.batch_size = max(int(batch_size), 0)
        self.model: Optional[Any] = None

    @property
    def returns_log_odds(self) -> bool:
        return True

    def setup(self, logger: FileLogger):
        if self.model is None:
            options: Dict[str, Any] = {}
            if self.batch_size > 0:
                options["batch_size"] = self.batch_size
            self.model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                **options,
            )
            if self.batch_size > 0:
                seconds = self.model._require().warmup(images=False)
                logger.info(
                    __name__,
                    f"{self.model_name}: batch size {self.batch_size}, "
                    f"kernel warm-up {seconds:.1f}s",
                )

    async def prepare(
        self,
        column: ConcreteColumnIdentifier,
        cache_dir: Path,
        texts: Sequence[str],
    ):
        if self.model is None:
            raise RuntimeError("Decision model backend is not set up.")

    async def wind_down(self):
        # Keep the model loaded because one executor can process multiple queries.
        pass

    async def run(
        self,
        question_template: LlmParameterTemplate,
        columns: Sequence[VirtualColumnIdentifier],
        context_column_virtual: VirtualColumnIdentifier,
        context_column_concrete: ConcreteColumnIdentifier,
        data: pd.DataFrame,
        data_type: DataType,
        cache_dir: Path,
        boolean_question: bool,
        logger: FileLogger,
    ) -> Tuple[Sequence[Tuple[Sequence[int], Any, float]], float, float]:
        self._require_boolean_question(boolean_question)
        placeholders = [col for col in columns if col != context_column_virtual]

        def fill(values: Dict[str, Any]) -> str:
            return question_template.fill(
                {col: values[col.column_name] for col in placeholders}
            )

        # Dynamically identify index tracking columns to make sure they are part of grouping/preservation
        index_cols = [c for c in data.columns if c.startswith('_index_')]
        
        pair_to_indices = group_rows_by_question_and_context(
            data,
            context_column_virtual.column_name,
            [col.column_name for col in placeholders] + index_cols,
            fill,
        )
        responses, runtime, cost = await self._run_unique(
            list((q, c) for (q, c, *_) in pair_to_indices.keys())
        )
        results: List[Optional[Tuple[Sequence[int], Any, float]]] = [None] * len(data)
        for key_tuple, entries in pair_to_indices.items():
            q, c = key_tuple[0], key_tuple[1]
            _answer, log_odds, pair_runtime = responses[(q, c)]
            for position, data_id in entries:
                results[position] = (data_id, log_odds, pair_runtime)
        return [result for result in results if result is not None], runtime, cost

    async def run_direct(
        self,
        questions: List[str],
        contexts: List[str],
        boolean_question: bool,
        logger: FileLogger,
    ) -> Tuple[List[Tuple[str, float, float]], float, float]:
        self._require_boolean_question(boolean_question)
        pairs = list(zip(questions, contexts))
        pair_to_indices: Dict[Tuple[str, str], List[int]] = {}
        for index, pair in enumerate(pairs):
            pair_to_indices.setdefault(pair, []).append(index)

        responses, runtime, cost = await self._run_unique(list(pair_to_indices))
        results: List[Optional[Tuple[str, float, float]]] = [None] * len(questions)
        for pair, indices in pair_to_indices.items():
            answer, log_odds, pair_runtime = responses[pair]
            for index in indices:
                results[index] = (answer, log_odds, pair_runtime)
        return [result for result in results if result is not None], runtime, cost

    async def _run_unique(
        self, pairs: Sequence[Tuple[str, str]]
    ) -> Tuple[Dict[Tuple[str, str], Tuple[str, float, float]], float, float]:
        if self.batch_size > 0:
            return await self._run_unique_batched(pairs)
        responses: Dict[Tuple[str, str], Tuple[str, float, float]] = {}
        runtime = 0.0
        cost = 0.0
        for question, context in dict.fromkeys(pairs):
            answer, log_odds, pair_runtime, pair_cost = await self._request(
                question=question,
                context=str(context),
            )
            responses[(question, context)] = (answer, log_odds, pair_runtime)
            runtime += pair_runtime
            cost += pair_cost
        return responses, runtime, cost

    async def _run_unique_batched(
        self, pairs: Sequence[Tuple[str, str]]
    ) -> Tuple[Dict[Tuple[str, str], Tuple[str, float, float]], float, float]:
        """Answer the distinct pairs ``batch_size`` per forward pass.

        The whole step's wall time (preparing, tokenizing and running the requests) is
        charged evenly to the pairs, like ``system_one``'s own time in the unbatched path.
        """
        if self.model is None:
            raise RuntimeError("Decision model backend is not set up.")
        started = time.perf_counter()
        runtime = self.model._require()
        unique = list(dict.fromkeys(pairs))
        answers: Dict[Tuple[str, str], Tuple[str, float]] = {}
        prepared: List[Tuple[Tuple[str, str], Any]] = []
        single: List[Tuple[str, str]] = []
        for question, context in unique:
            request = self.build_system_one_request(question, str(context))
            state = runtime.prepare(request["state"], request["questions"])
            # A request d3 cannot run in a batch (e.g. over its input limit) goes through
            # system_one, which answers it (or fails) exactly as in the unbatched path.
            if "decision" in state.sequences:
                prepared.append(((question, context), state))
            else:
                single.append((question, context))
        prepared.sort(key=lambda item: len(item[1].sequences["decision"]))

        for start in range(0, len(prepared), self.batch_size):
            chunk = prepared[start : start + self.batch_size]
            probabilities = runtime.probabilities(
                [state.sequences["decision"] for _, state in chunk],
                [len(state.questions["decision"].keys) for _, state in chunk],
            )
            for (key, state), row in zip(chunk, probabilities):
                result = runtime.respond(
                    state, {"decision": row}, len(state.sequences["decision"])
                )
                answers[key] = self._to_answer(result["answers"]["decision"]["noul"])
        for question, context in single:
            answer, log_odds, _seconds, _cost = await self._request(
                question=question, context=str(context)
            )
            answers[(question, context)] = (answer, log_odds)

        total = time.perf_counter() - started
        per_pair = total / max(len(unique), 1)
        responses = {
            key: (answer, log_odds, per_pair)
            for key, (answer, log_odds) in answers.items()
        }
        return responses, total, 0.0

    @staticmethod
    def build_system_one_request(question: str, context: str) -> Dict[str, Any]:
        return {
            "state": context,
            "questions": {
                "decision": {
                    "type": "noul",
                    "instructions": question,
                }
            },
        }

    @staticmethod
    def _to_answer(probability: Any) -> Tuple[str, float]:
        if not isinstance(probability, (int, float)):
            raise ValueError("d3-lite decision answer must be numeric.")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("d3-lite decision probability must be between 0 and 1.")
        probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
        return (
            "yes" if probability >= 0.5 else "no",
            math.log(probability / (1.0 - probability)),
        )

    async def _request(
        self, question: str, context: str
    ) -> Tuple[str, float, float, float]:
        if self.model is None:
            raise RuntimeError("Decision model backend is not set up.")

        started = time.perf_counter()
        result = self.model.system_one(
            **self.build_system_one_request(question, context)
        )
        answer, log_odds = self._to_answer(result["answers"]["decision"]["noul"])
        return answer, log_odds, time.perf_counter() - started, 0.0

    @staticmethod
    def _require_boolean_question(boolean_question: bool):
        if not boolean_question:
            raise ValueError("Decision models only support yes/no questions.")

    def get_operation_identifier(self) -> str:
        return f"DecisionModelTextQABackend-{self.model_name}"
