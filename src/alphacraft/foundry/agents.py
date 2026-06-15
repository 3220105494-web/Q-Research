import json
import logging
import re
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .prompts import (
    build_idea_prompt,
    build_factor_prompt,
    build_eval_prompt,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _strip_codeblock(content: str) -> str:
    """Extract JSON content from a markdown codeblock, handling edge cases."""
    content = content.strip()
    # Match ```json ... ``` or ``` ... ```, with optional language tag
    m = re.match(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Bare ``` at start without closing, or ``` at start/end
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return content.strip()

def _invoke_with_retry(llm, messages, max_retries=3):
    """Invoke LLM with exponential backoff on transient errors."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            last_exc = e
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                logger.warning("LLM call failed (attempt %d/%d), retrying in %ds: %s",
                               attempt + 1, max_retries, wait, e)
                time.sleep(wait)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

class IdeaAgent:
    """Proposes market hypotheses that could yield alpha factors."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def generate(
        self,
        direction: str,
        history: list[str],
        n: int = 3,
    ) -> list[dict]:
        system = build_idea_prompt(direction)
        hist_text = "\n".join(f"- {h}" for h in history[-15:]) if history else "(no prior history)"
        user = (
            f"Research direction: {direction}\n\n"
            f"History of past attempts:\n{hist_text}\n\n"
            f"Generate {n} novel hypotheses. Push beyond textbook factors — think about "
            f"data interactions, regime-conditional effects, and horizon-specific patterns."
        )
        try:
            response = _invoke_with_retry(self.llm, [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ])
            return self._parse(response.content)
        except Exception as e:
            logger.error("IdeaAgent failed: %s", e)
            return []

    def _parse(self, content: str) -> list[dict]:
        content = _strip_codeblock(content)
        try:
            data = json.loads(content)
            return data.get("hypotheses", [])
        except json.JSONDecodeError:
            logger.warning("IdeaAgent JSON parse failed: %.200s", content)
            return []


class FactorAgent:
    """Constructs alpha factor expressions from hypotheses."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def construct(
        self,
        hypothesis: dict,
        known_expressions: list[str],
        revise_instructions: str = "",
    ) -> list[dict]:
        system = build_factor_prompt(known_expressions, revise_instructions)
        user = (
            f"Hypothesis: {hypothesis.get('hypothesis', '')}\n"
            f"Observation: {hypothesis.get('observation', '')}\n"
            f"Suggested form: {hypothesis.get('suggested_form', '')}\n\n"
            + (f"Revision instructions from prior review: {revise_instructions}\n\n" if revise_instructions else "")
            + "Generate 2-3 factor expressions. Every expression MUST start with "
              "winsorize(0.01, 0.99) on raw inputs and use group_demean or "
              "neutralize to remove sector/size effects."
        )
        try:
            response = _invoke_with_retry(self.llm, [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ])
            return self._parse(response.content)
        except Exception as e:
            logger.error("FactorAgent failed: %s", e)
            return []

    def _parse(self, content: str) -> list[dict]:
        content = _strip_codeblock(content)
        try:
            data = json.loads(content)
            return data.get("factors", [])
        except json.JSONDecodeError:
            logger.warning("FactorAgent JSON parse failed: %.200s", content)
            return []


class EvalAgent:
    """Evaluates factor backtest results and recommends next steps."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def evaluate(
        self,
        factor_expr: str,
        is_summary: str,
        oos_summary: str = "",
    ) -> dict:
        system = build_eval_prompt(is_summary, oos_summary)
        user = f"Factor: {factor_expr}\nIS: {is_summary}"
        if oos_summary:
            user += f"\nOOS: {oos_summary}"
        try:
            response = _invoke_with_retry(self.llm, [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ])
            return self._parse(response.content)
        except Exception as e:
            logger.error("EvalAgent failed: %s", e)
            return {"verdict": "REJECT", "confidence": 0.0, "reasoning": f"Eval failed: {e}",
                    "strengths": [], "weaknesses": [], "risk_flags": []}

    def _parse(self, content: str) -> dict:
        content = _strip_codeblock(content)
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            logger.warning("EvalAgent JSON parse failed: %.200s", content)
            return {"verdict": "REJECT", "confidence": 0.0, "reasoning": "Parse error",
                    "strengths": [], "weaknesses": [], "risk_flags": []}
