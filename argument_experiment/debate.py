"""Utilities for running argument-style debates between agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .agents import BaseAgent


@dataclass
class DebateTurn:
    """Single utterance produced during the debate."""

    round_index: int
    speaker: str
    content: str


@dataclass
class DebateResult:
    """Summary outcome for a completed debate."""

    question: str
    context: Optional[str]
    transcript: List[DebateTurn]
    final_answer: Optional[str]
    winning_agent: Optional[str]


@dataclass
class DebateConfig:
    """Configuration knobs for orchestrating debates."""

    max_rounds: int = 3
    judge: Optional[BaseAgent] = None
    judge_prompt: str = (
        "Act as an impartial judge. Review the debate transcript and respond with "
        "three lines formatted exactly as follows:\n"
        "Winner: <Agent Name>\n"
        "Rationale: <Brief justification>\n"
        "Answer: <Final answer>."
    )
    allow_self_judgement: bool = False


@dataclass
class DebateOrchestrator:
    """Coordinate debate rounds between multiple agents."""

    agents: Sequence[BaseAgent]
    config: DebateConfig = field(default_factory=DebateConfig)

    def run(self, question: str, context: Optional[str] = None) -> DebateResult:
        transcript: List[DebateTurn] = []
        for round_index in range(1, self.config.max_rounds + 1):
            for agent in self.agents:
                combined_context = self._compose_context(context, transcript)
                reply = agent.answer(question, combined_context)
                transcript.append(
                    DebateTurn(
                        round_index=round_index,
                        speaker=agent.name or agent.persona.name,
                        content=reply.strip(),
                    )
                )

        final_answer: Optional[str] = None
        winning_agent: Optional[str] = None
        if self.config.judge:
            judge_context = self._compose_context(context, transcript, include_prompt=True)
            final_answer = self.config.judge.answer(question, judge_context)
            winning_agent = self._extract_winner(final_answer)
        elif transcript:
            final_answer = transcript[-1].content

        return DebateResult(
            question=question,
            context=context,
            transcript=transcript,
            final_answer=final_answer,
            winning_agent=winning_agent,
        )

    def _compose_context(
        self,
        base_context: Optional[str],
        transcript: Sequence[DebateTurn],
        *,
        include_prompt: bool = False,
    ) -> str:
        sections: List[str] = []
        if base_context:
            sections.append(f"Source context:\n{base_context.strip()}")

        if transcript:
            lines = [
                f"Round {turn.round_index} | {turn.speaker}: {turn.content}"
                for turn in transcript
            ]
            sections.append("Debate transcript so far:\n" + "\n".join(lines))

        if include_prompt and self.config.judge:
            sections.append(self.config.judge_prompt)

        return "\n\n".join(sections).strip()

    @staticmethod
    def _extract_winner(judge_output: Optional[str]) -> Optional[str]:
        if not judge_output:
            return None

        lowered = judge_output.lower()
        marker = "winner:"
        if marker in lowered:
            winner_segment = lowered.split(marker, 1)[1].strip()
            winner_name = winner_segment.split("\n", 1)[0]
            return winner_name.title()
        return None
