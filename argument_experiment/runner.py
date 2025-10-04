"""High-level helpers for running QA vs. debate benchmarks."""

from __future__ import annotations

from typing import Optional, Sequence

from .agents import BaseAgent
from .debate import DebateConfig, DebateOrchestrator
from .evaluation import DebateEvaluator, QAEvaluator, summarize, load_squad_examples


def run_single_agent_squad(
    agent: BaseAgent,
    *,
    split: str = "validation",
    limit: Optional[int] = None,
):
    examples = load_squad_examples(split=split, limit=limit)
    evaluator = QAEvaluator(agent, examples)
    records = evaluator.run()
    metrics = summarize(records)
    return metrics, records


def run_debate_squad(
    agents: Sequence[BaseAgent],
    *,
    judge: Optional[BaseAgent] = None,
    split: str = "validation",
    limit: Optional[int] = None,
    max_rounds: int = 3,
):
    examples = load_squad_examples(split=split, limit=limit)
    orchestrator = DebateOrchestrator(agents, DebateConfig(max_rounds=max_rounds, judge=judge))
    evaluator = DebateEvaluator(orchestrator, examples)
    records = evaluator.run()
    metrics = summarize(records)
    return metrics, records


def format_metrics_report(title: str, metrics, *, indent: int = 2) -> str:
    padding = " " * indent
    return (
        f"{title}\n"
        f"{padding}Exact Match: {metrics.exact_match:.3f}\n"
        f"{padding}F1 Score:   {metrics.f1:.3f}"
    )
