"""Debate orchestration — multi-round Bull vs Bear with Speaker verdict."""

import logging

from .agents import BullAgent, BearAgent, SpeakerAgent

logger = logging.getLogger(__name__)


class DebateOrchestrator:
    """Orchestrate multi-round Bull vs Bear debate on factor quality.

    Each round:
    1. Bull Bench presents strengths
    2. Bear Bench challenges with weaknesses and risks
    3. Arguments are appended to a transcript

    After all rounds, the Speaker synthesizes the transcript into a verdict.
    """

    def __init__(
        self,
        bull_agent: BullAgent,
        bear_agent: BearAgent,
        speaker_agent: SpeakerAgent,
        max_rounds: int = 3,
    ):
        self.bull = bull_agent
        self.bear = bear_agent
        self.speaker = speaker_agent
        self.max_rounds = max_rounds

    def debate(
        self,
        factor_expr: str,
        context: dict,
    ) -> str:
        """Run full debate. Returns the complete transcript as markdown."""
        parts: list[str] = [
            "# Factor Parliament\n",
            f"**Factor:** `{factor_expr}`\n",
            f"**In-Sample:** IC={context.get('ic', 0):.4f}, "
            f"ICIR={context.get('icir', 0):.3f}, "
            f"Sharpe={context.get('sharpe', 0):.3f}",
        ]
        if "oos_ic" in context:
            parts.append(
                f"  |  **Out-of-Sample:** IC={context.get('oos_ic', 0):.4f}, "
                f"ICIR={context.get('oos_icir', 0):.3f}"
            )
        parts.append("\n---\n")

        # Track last arguments explicitly instead of scanning
        last_bear = ""
        last_bull = ""

        for r in range(self.max_rounds):
            logger.info(
                "Debate round %d/%d for %s", r + 1, self.max_rounds, factor_expr
            )

            bull_arg = self.bull.argue(factor_expr, context, bear_last=last_bear)
            parts.append(f"## Round {r + 1}\n\n### Bull Bench\n{bull_arg}\n")
            last_bull = bull_arg

            bear_arg = self.bear.argue(factor_expr, context, bull_last=last_bull)
            parts.append(f"### Bear Bench\n{bear_arg}\n")
            last_bear = bear_arg

        return "\n".join(parts)

    def synthesize(self, factor_expr: str, transcript: str) -> dict:
        """Have the Speaker render a verdict on the debate transcript."""
        return self.speaker.synthesize(factor_expr, transcript)
