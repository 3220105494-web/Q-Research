from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str | None = None
    temperature: float = 0.3


@dataclass(frozen=True)
class FoundryConfig:
    max_iterations: int = 5
    max_factors_per_iteration: int = 3
    max_revise_attempts: int = 2


@dataclass(frozen=True)
class ParliamentConfig:
    max_debate_rounds: int = 3
    models: MappingProxyType = field(
        default_factory=lambda: MappingProxyType({
            "bull": "gpt-4o", "bear": "gpt-4o", "speaker": "gpt-4o",
        })
    )


@dataclass(frozen=True)
class ZooConfig:
    max_size: int = 1000
    similarity_threshold: int = 8
    decay_warning_ic: float = 0.015


@dataclass(frozen=True)
class BacktestConfig:
    market: str = "csi300"
    train_start: str = "2020-01-01"
    train_end: str = "2022-12-31"
    val_start: str = "2023-01-01"
    val_end: str = "2024-12-31"


@dataclass(frozen=True)
class AlphaCraftConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    foundry: FoundryConfig = field(default_factory=FoundryConfig)
    parliament: ParliamentConfig = field(default_factory=ParliamentConfig)
    zoo: ZooConfig = field(default_factory=ZooConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    output_dir: str = "./outputs"
