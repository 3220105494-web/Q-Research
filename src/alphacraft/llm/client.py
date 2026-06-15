import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel

from alphacraft.config import LLMConfig

logger = logging.getLogger(__name__)

__all__ = ["create_llm", "SUPPORTED_PROVIDERS"]

# Base URLs for providers that use OpenAI-compatible APIs
_PROVIDER_BASE_URLS = {
    "openai": None,  # uses default api.openai.com
    "deepseek": "https://api.deepseek.com",
    "siliconflow": "https://api.siliconflow.cn/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
}

SUPPORTED_PROVIDERS = frozenset(_PROVIDER_BASE_URLS.keys())


def create_llm(cfg: LLMConfig) -> BaseChatModel:
    """Create an LLM client from configuration.

    Supported providers: openai, deepseek, siliconflow, zhipu.
    All use OpenAI-compatible APIs via ChatOpenAI with appropriate base_url.
    """
    provider = cfg.provider.lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider: '{cfg.provider}'. "
            f"Supported: {sorted(SUPPORTED_PROVIDERS)}"
        )

    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "temperature": cfg.temperature,
    }

    # Use provider-specific base_url, fall back to config override
    base_url = cfg.base_url or _PROVIDER_BASE_URLS.get(provider)
    if base_url:
        kwargs["base_url"] = base_url

    # API key: config > env var
    api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        kwargs["api_key"] = api_key

    logger.info("Creating LLM: provider=%s model=%s base_url=%s",
                 provider, cfg.model, base_url)
    return ChatOpenAI(**kwargs)
