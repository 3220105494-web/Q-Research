"""DeepSeek LLM Provider — API-key from environment, structured JSON output."""
import json
import os
import uuid
from typing import Any

from qresearch.agent.providers.base import (
    StructuredGenerationRequest,
    StructuredGenerationResponse,
)


class DeepSeekProvider:
    """DeepSeek API provider with structured output support.
    API key from DEEPSEEK_API_KEY environment variable.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: int = 60,
        max_retries: int = 2,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
    ):
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._api_key: str | None = None
        self.call_count = 0

    @property
    def api_key(self) -> str:
        if self._api_key is None:
            self._api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        return self._api_key

    def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        """Generate structured output via DeepSeek API.

        Note: Requires DEEPSEEK_API_KEY environment variable.
        Falls back to error response if key is missing.
        """
        self.call_count += 1

        if not self.api_key:
            return StructuredGenerationResponse(
                success=False,
                error_code="LLM_AUTH_ERROR",
                raw_output="DEEPSEEK_API_KEY not set",
            )

        # Build the request payload for DeepSeek's API
        schema_fields = self._extract_schema(request.output_schema)
        system_msg = (
            f"{request.system_prompt}\n\n"
            f"IMPORTANT: Your response MUST be valid JSON with these exact fields: "
            f"{json.dumps(schema_fields)}\n"
            f"Do NOT include code blocks, markdown, or explanatory text. "
            f"Output ONLY raw JSON."
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "response_format": {"type": "json_object"},
        }

        try:
            import urllib.error
            import urllib.request

            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            # Don't log auth header

            import ssl
            ctx = ssl.create_default_context()
            response = urllib.request.urlopen(req, timeout=self.timeout_seconds, context=ctx)
            data = response.read().decode("utf-8")
            result = json.loads(data)

            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = result.get("usage", {})

            # Parse JSON from response
            parsed = json.loads(content)
            validated = request.output_schema(**parsed)

            return StructuredGenerationResponse(
                success=True,
                parsed_output=validated.model_dump(),
                raw_output=content,
                model=result.get("model", self.model),
                request_id=result.get("id", f"ds_{uuid.uuid4().hex[:8]}"),
                token_usage={
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            )

        except urllib.error.HTTPError as e:
            status = e.code
            if status == 401 or status == 403:
                return StructuredGenerationResponse(
                    success=False, error_code="LLM_AUTH_ERROR",
                )
            if status == 429:
                return StructuredGenerationResponse(
                    success=False, error_code="LLM_RATE_LIMITED",
                )
            return StructuredGenerationResponse(
                success=False, error_code="LLM_PROVIDER_ERROR",
            )

        except urllib.error.URLError:
            return StructuredGenerationResponse(
                success=False, error_code="LLM_TIMEOUT",
            )

        except (json.JSONDecodeError, ValueError) as e:
            return StructuredGenerationResponse(
                success=False,
                error_code="LLM_SCHEMA_VALIDATION_FAILED",
                raw_output=str(e)[:500],
            )

        except Exception:
            return StructuredGenerationResponse(
                success=False, error_code="LLM_PROVIDER_ERROR",
            )

    def _extract_schema(self, model_class: type) -> dict[str, Any]:
        """Extract field names and types from a Pydantic model."""
        fields = {}
        for name, field_info in model_class.model_fields.items():
            annotation = str(field_info.annotation).replace("typing.", "").replace("<class '", "").replace("'>", "")
            fields[name] = annotation
        return fields


class DeepSeekProviderFactory:
    """Factory for DeepSeek provider — configuration-driven."""
    @staticmethod
    def create(config: dict[str, Any]) -> DeepSeekProvider:
        return DeepSeekProvider(
            model=config.get("model", "deepseek-chat"),
            base_url=config.get("base_url", "https://api.deepseek.com"),
            timeout_seconds=config.get("timeout_seconds", 60),
            temperature=config.get("temperature", 0.1),
            max_output_tokens=config.get("max_output_tokens", 4096),
        )
