"""LLM Provider Protocol."""
from typing import Any, Protocol

from pydantic import BaseModel


class StructuredGenerationRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    output_schema: type[BaseModel]
    temperature: float = 0.1
    max_output_tokens: int = 4096


class StructuredGenerationResponse(BaseModel):
    success: bool
    parsed_output: dict[str, Any] | None = None
    raw_output: str = ""
    error_code: str | None = None
    token_usage: dict[str, int] | None = None
    model: str = ""
    request_id: str = ""


class LLMProvider(Protocol):
    def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        ...
