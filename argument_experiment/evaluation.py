"""Dataset loading helpers and evaluation loops for QA and debates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

from .agents import BaseAgent
from .debate import DebateOrchestrator, DebateResult


@dataclass
class QAExample:
    """Single QA example with optional reference context."""

    id: str
    question: str
    answers: Sequence[str]
    context: Optional[str] = None


@dataclass
class EvaluationMetrics:
    """Aggregate metrics for an evaluation run."""

    exact_match: float
    f1: float


@dataclass
class EvaluationRecord:
    """Outcome for an individual example."""

    example: QAExample
    prediction: str
    metrics: EvaluationMetrics
    debate_result: Optional[DebateResult] = None


class QAEvaluator:
    """Evaluate a single agent against a QA dataset."""

    def __init__(self, agent: BaseAgent, examples: Sequence[QAExample]):
        self.agent = agent
        self.examples = examples

    def run(self) -> List[EvaluationRecord]:
        records: List[EvaluationRecord] = []
        for example in self.examples:
            prediction = self.agent.answer(example.question, example.context)
            metrics = _score(prediction, example.answers)
            records.append(EvaluationRecord(example, prediction, metrics))
        return records


class DebateEvaluator:
    """Benchmark debate orchestrations on QA datasets."""

    def __init__(
        self,
        orchestrator: DebateOrchestrator,
        examples: Sequence[QAExample],
        *,
        answer_selector: Optional[Callable[[DebateResult], str]] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.examples = examples
        self.answer_selector = answer_selector or (lambda result: result.final_answer or "")

    def run(self) -> List[EvaluationRecord]:
        records: List[EvaluationRecord] = []
        for example in self.examples:
            debate_result = self.orchestrator.run(example.question, example.context)
            prediction = self.answer_selector(debate_result)
            metrics = _score(prediction, example.answers)
            records.append(EvaluationRecord(example, prediction, metrics, debate_result))
        return records


def load_squad_examples(split: str = "validation", limit: Optional[int] = None) -> List[QAExample]:
    """Load SQuAD 2.0 examples via the `datasets` library."""

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "The `datasets` library is required to load SQuAD examples."
        ) from exc

    dataset = load_dataset("squad_v2", split=split)
    examples: List[QAExample] = []
    for item in dataset:
        answers = item.get("answers", {})
        texts: Sequence[str] = answers.get("text", []) if isinstance(answers, dict) else []
        examples.append(
            QAExample(
                id=item.get("id", ""),
                question=item.get("question", ""),
                answers=list(texts),
                context=item.get("context"),
            )
        )
        if limit and len(examples) >= limit:
            break
    return examples


def summarize(records: Iterable[EvaluationRecord]) -> EvaluationMetrics:
    records = list(records)
    if not records:
        return EvaluationMetrics(exact_match=0.0, f1=0.0)

    em_total = sum(record.metrics.exact_match for record in records)
    f1_total = sum(record.metrics.f1 for record in records)
    size = len(records)
    return EvaluationMetrics(exact_match=em_total / size, f1=f1_total / size)


def _score(prediction: str, answers: Sequence[str]) -> EvaluationMetrics:
    if not answers:
        return EvaluationMetrics(exact_match=0.0, f1=0.0)

    normalized_pred = _normalize(prediction)
    em_scores = [1.0 if normalized_pred == _normalize(ans) else 0.0 for ans in answers]
    f1_scores = [_f1(normalized_pred, _normalize(ans)) for ans in answers]
    return EvaluationMetrics(exact_match=max(em_scores), f1=max(f1_scores))


def _normalize(text: str) -> str:
    import re
    import string

    text = text.lower().strip()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = prediction.split()
    truth_tokens = ground_truth.split()
    common = set(pred_tokens) & set(truth_tokens)
    if not pred_tokens or not truth_tokens:
        return 0.0
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
