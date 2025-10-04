"""Agent abstractions for single-agent QA and debate experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence


@dataclass
class Message:
    """Conversation message exchanged with an LLM."""

    role: str  # expected values: "system", "user", "assistant"
    content: str


@dataclass
class Persona:
    """Configuration for shaping an agent's behaviour."""

    name: str
    system_prompt: str
    style_guidelines: Sequence[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    def build_system_message(self) -> Message:
        """Create a system message that encodes persona rules."""

        if not self.style_guidelines:
            return Message(role="system", content=self.system_prompt)

        bullet_points = "\n".join(f"- {item}" for item in self.style_guidelines)
        prompt = f"{self.system_prompt}\n\nGuidelines:\n{bullet_points}"
        return Message(role="system", content=prompt)


class LLMClient(Protocol):
    """Callable that sends messages to an LLM backend and returns its reply."""

    def __call__(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
        **kwargs,
    ) -> str:
        ...  # pragma: no cover - protocol definition only


@dataclass
class BaseAgent:
    """Shared interface for agents participating in QA or debates."""

    persona: Persona
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.persona.name

    def build_context(self, question: str, context: Optional[str] = None) -> List[Message]:
        """Return the default conversation preamble for the agent."""

        messages = [self.persona.build_system_message()]
        if context:
            messages.append(
                Message(
                    role="user",
                    content=(
                        "You are given background context for a question.\n" +
                        f"Context: {context}\n"
                    ),
                )
            )
        messages.append(Message(role="user", content=f"Question: {question}"))
        return messages

    def answer(self, question: str, context: Optional[str] = None) -> str:
        """Produce an answer. Subclasses must override."""

        raise NotImplementedError


@dataclass
class LLMAgent(BaseAgent):
    """Agent that proxies calls to an LLM client function."""

    llm_client: LLMClient = field(repr=False, kw_only=True)
    response_postprocessor: Optional[Callable[[str], str]] = None
    generation_kwargs: Dict[str, float] = field(default_factory=dict)

    def answer(self, question: str, context: Optional[str] = None) -> str:
        messages = self.build_context(question, context)
        reply = self.llm_client(messages, **self.generation_kwargs)
        if self.response_postprocessor:
            return self.response_postprocessor(reply)
        return reply

    def answer_with_history(
        self,
        history: Sequence[Message],
        new_message: Message,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Call the LLM client with prior debate history included."""

        messages = list(history) + [new_message]
        kwargs: Dict[str, float] = dict(self.generation_kwargs)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        reply = self.llm_client(messages, **kwargs)
        if self.response_postprocessor:
            return self.response_postprocessor(reply)
        return reply


@dataclass
class ToolAugmentedAgent(BaseAgent):
    """Agent wrapper that injects external tools before deferring to another agent."""

    inner_agent: BaseAgent = field(kw_only=True)
    tools: Sequence[Callable[[str], str]] = field(default_factory=list)

    def answer(self, question: str, context: Optional[str] = None) -> str:
        for tool in self.tools:
            context_fragment = tool(question)
            if context_fragment:
                context = (context or "") + f"\n[Tool] {context_fragment}"
        return self.inner_agent.answer(question, context)


def strip_citation_markers(text: str) -> str:
    """Remove lightweight citation markers like `[1]` from answers."""

    import re

    return re.sub(r"\s*\[[0-9]+\]", "", text).strip()
