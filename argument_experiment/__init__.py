"""Core package for agent debate QA experiments."""

from .agents import Persona, BaseAgent, LLMAgent, Message, ToolAugmentedAgent
from .debate import DebateOrchestrator, DebateResult, DebateConfig
from .evaluation import QAEvaluator, DebateEvaluator, load_squad_examples, summarize
from .personas import PRESET_PERSONAS, get_persona
from .runner import run_single_agent_squad, run_debate_squad, format_metrics_report
from .llm import LLMSettings, create_llm_client

__all__ = [
    "Persona",
    "BaseAgent",
    "LLMAgent",
    "ToolAugmentedAgent",
    "Message",
    "DebateOrchestrator",
    "DebateConfig",
    "DebateResult",
    "QAEvaluator",
    "DebateEvaluator",
    "load_squad_examples",
    "summarize",
    "PRESET_PERSONAS",
    "get_persona",
    "run_single_agent_squad",
    "run_debate_squad",
    "format_metrics_report",
    "LLMSettings",
    "create_llm_client",
]
