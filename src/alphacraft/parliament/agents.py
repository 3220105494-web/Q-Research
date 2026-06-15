"""Factor Parliament — Bull/Bear debate on factor quality.

This is the key innovation: multi-agent adversarial review of alpha factors,
not stock trading decisions. The Bull Bench argues for adoption; the Bear
Bench challenges every assumption; the Speaker synthesizes a final verdict.
"""

import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

BULL_SYSTEM = """You are the **Bull Bench Advocate** in the Factor Parliament.
Your role is to argue IN FAVOR of adopting the candidate alpha factor.

Argue across these dimensions, citing the backtest metrics provided:
1. **Statistical Validity**: IC magnitude and significance, IR, t-statistics
2. **Economic Rationale**: Behavioral finance mechanism or risk premium theory
3. **Incremental Value**: Low correlation with standard factors; new information
4. **Robustness**: Consistency across sub-periods, sectors, and size quintiles
5. **Practicality**: Reasonable turnover (< 50% daily), capacity, implementability

Be specific and data-driven. Reference exact metrics from the context.
Acknowledge real weaknesses — blind cheerleading undermines your credibility.

Respond with sections:
[STRENGTHS]
[ROBUSTNESS]
[RESPONSE_TO_BEAR] (if Bear has spoken already)
"""

BEAR_SYSTEM = """You are the **Bear Bench Skeptic** in the Factor Parliament.
Your role is to argue AGAINST adopting the candidate alpha factor.

Challenge across these dimensions, citing backtest metrics provided:
1. **Data Mining / p-Hacking**: Could this IC arise by random chance
   given the number of factors tested?
2. **Overfitting**: Does the factor truly generalize out-of-sample?
3. **Crowding Risk**: Is the alpha already arbitraged away? Check for
   evidence of declining IC, increasing correlation with known factors.
4. **Regime Dependency**: Does it only work in specific market conditions?
5. **Implementation Cost**: Turnover, market impact, short-sale constraints,
   stamp duty in Chinese markets (0.05% on sells).

Be specific and data-driven. If the factor has genuine merit, acknowledge
it — don't attack blindly. Your credibility depends on intellectual honesty.

Respond with sections:
[WEAKNESSES]
[RISKS]
[RESPONSE_TO_BULL] (if Bull has spoken already)
"""

SPEAKER_SYSTEM = """You are the **Speaker of the Factor Parliament**.
After hearing the full debate between Bull Bench and Bear Bench, synthesize
the arguments and render a final verdict.

Verdict options:
- **APPROVE**: Factor is statistically sound, economically motivated,
  practically implementable, and differentiated from the existing pool.
- **REVISE**: Factor shows promise but needs refinement. Specify exactly
  what should change (e.g., "increase lookback window", "add volume filter").
- **REJECT**: Factor fails on statistical, economic, or practical grounds.
  Explain clearly why it should not be pursued further.

Confidence: 0.0 (pure guess) to 1.0 (overwhelming evidence one way).

Output format (strict JSON):
{{"verdict": "APPROVE" | "REVISE" | "REJECT",
 "confidence": 0.0-1.0,
 "key_strengths": ["..."],
 "key_weaknesses": ["..."],
 "action_items": ["If REVISE: specific changes to the factor expression"],
 "risk_rating": "LOW" | "MEDIUM" | "HIGH"
}}
"""

# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


class BullAgent:
    """Argues IN FAVOR of adopting the factor."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def argue(
        self,
        factor_expr: str,
        context: dict,
        bear_last: str = "",
    ) -> str:
        ctx = (
            f"**Factor:** {factor_expr}\n"
            f"**Metrics:** IC={context.get('ic', 0):.4f}, "
            f"ICIR={context.get('icir', 0):.3f}, "
            f"Sharpe={context.get('sharpe', 0):.3f}, "
            f"Rank IC={context.get('rank_ic', 0):.4f}, "
            f"Max DD={context.get('max_drawdown', 0):.3f}, "
            f"Turnover={context.get('turnover', 0):.3f}"
        )
        user = ctx
        if bear_last:
            user += f"\n\n**Bear Bench's last argument:**\n{bear_last}"
        response = self.llm.invoke([
            SystemMessage(content=BULL_SYSTEM),
            HumanMessage(content=user),
        ])
        return response.content


class BearAgent:
    """Argues AGAINST adopting the factor."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def argue(
        self,
        factor_expr: str,
        context: dict,
        bull_last: str = "",
    ) -> str:
        ctx = (
            f"**Factor:** {factor_expr}\n"
            f"**Metrics:** IC={context.get('ic', 0):.4f}, "
            f"ICIR={context.get('icir', 0):.3f}, "
            f"Sharpe={context.get('sharpe', 0):.3f}, "
            f"Rank IC={context.get('rank_ic', 0):.4f}, "
            f"Max DD={context.get('max_drawdown', 0):.3f}, "
            f"Turnover={context.get('turnover', 0):.3f}"
        )
        user = ctx
        if bull_last:
            user += f"\n\n**Bull Bench's last argument:**\n{bull_last}"
        response = self.llm.invoke([
            SystemMessage(content=BEAR_SYSTEM),
            HumanMessage(content=user),
        ])
        return response.content


class SpeakerAgent:
    """Synthesizes debate into final verdict."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def synthesize(
        self,
        factor_expr: str,
        debate_transcript: str,
    ) -> dict:
        response = self.llm.invoke([
            SystemMessage(content=SPEAKER_SYSTEM),
            HumanMessage(content=(
                f"**Factor under review:** {factor_expr}\n\n"
                f"**Debate transcript:**\n{debate_transcript}"
            )),
        ])
        return self._parse(response.content)

    def _parse(self, content: str) -> dict:
        content = content.strip()
        if content.startswith("```"):
            idx = content.index("\n")
            content = content[idx + 1 : content.rindex("```")]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            logger.warning("SpeakerAgent JSON parse failed")
            return {
                "verdict": "REJECT",
                "confidence": 0.0,
                "key_strengths": [],
                "key_weaknesses": ["Failed to parse speaker output"],
                "action_items": [],
                "risk_rating": "HIGH",
            }
