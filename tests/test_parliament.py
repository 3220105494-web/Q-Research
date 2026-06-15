import pytest
from unittest.mock import MagicMock

from alphacraft.parliament.agents import BullAgent, BearAgent, SpeakerAgent
from alphacraft.parliament.debate import DebateOrchestrator


class TestParliamentAgents:
    def setup_method(self):
        self.llm = MagicMock()
        self.bull = BullAgent(self.llm)
        self.bear = BearAgent(self.llm)
        self.speaker = SpeakerAgent(self.llm)

    def test_bull_agent_returns_string(self):
        self.llm.invoke.return_value = MagicMock(content="[STRENGTHS]\nStrong IC of 0.05")
        result = self.bull.argue(
            "ts_mean(close, 20)",
            {"ic": 0.05, "icir": 0.6, "sharpe": 1.2},
        )
        assert isinstance(result, str)
        assert "STRENGTHS" in result

    def test_bull_agent_responds_to_bear(self):
        self.llm.invoke.return_value = MagicMock(
            content="[STRENGTHS]\nGood IC\n\n[RESPONSE_TO_BEAR]\nOverfitting concern addressed"
        )
        result = self.bull.argue(
            "ts_mean(close, 20)",
            {"ic": 0.05, "icir": 0.6, "sharpe": 1.2},
            bear_last="Bear: This might be overfitting.",
        )
        assert "RESPONSE_TO_BEAR" in result

    def test_bear_agent_returns_string(self):
        self.llm.invoke.return_value = MagicMock(
            content="[WEAKNESSES]\nIC only 0.02\n\n[RISKS]\nOverfitting risk"
        )
        result = self.bear.argue(
            "ts_zscore(close, 252)",
            {"ic": 0.02, "icir": 0.3, "sharpe": 0.5},
        )
        assert isinstance(result, str)
        assert "WEAKNESSES" in result

    def test_speaker_agent_returns_valid_verdict(self):
        self.llm.invoke.return_value = MagicMock(content='''
        {"verdict": "APPROVE", "confidence": 0.85, "key_strengths": ["Good IC"], "key_weaknesses": ["Short sample"], "action_items": [], "risk_rating": "LOW"}
        ''')
        result = self.speaker.synthesize(
            "ts_mean(close, 20)",
            "Bull: good factor\nBear: risky",
        )
        assert result["verdict"] in ("APPROVE", "REVISE", "REJECT")
        assert 0 <= result["confidence"] <= 1

    def test_speaker_handles_malformed_json(self):
        self.llm.invoke.return_value = MagicMock(content="not valid json at all")
        result = self.speaker.synthesize("ts_mean(close, 20)", "debate transcript")
        assert result["verdict"] == "REJECT"
        assert result["confidence"] == 0.0


class TestDebateOrchestrator:
    def setup_method(self):
        self.llm = MagicMock()
        self.bull = BullAgent(self.llm)
        self.bear = BearAgent(self.llm)
        self.speaker = SpeakerAgent(self.llm)

    def test_full_debate_produces_transcript(self):
        call_count = [0]
        def side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] % 2 == 1:  # odd = bull
                return MagicMock(content=f"[STRENGTHS]\nRound {call_count[0]} bull argument")
            else:  # even = bear
                return MagicMock(content=f"[WEAKNESSES]\nRound {call_count[0]} bear counter")

        self.llm.invoke = MagicMock(side_effect=side_effect)

        orchestrator = DebateOrchestrator(
            bull_agent=self.bull,
            bear_agent=self.bear,
            speaker_agent=self.speaker,
            max_rounds=2,
        )
        transcript = orchestrator.debate(
            "ts_mean(close, 20)",
            {"ic": 0.04, "icir": 0.5, "sharpe": 1.0},
        )
        assert "Round 1" in transcript
        assert "Round 2" in transcript
        assert "Bull Bench" in transcript
        assert "Bear Bench" in transcript
        # 2 rounds × 2 agents = 4 LLM calls
        assert call_count[0] == 4
