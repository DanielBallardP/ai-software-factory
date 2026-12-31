"""Chat model factory for host/orchestrator LLM agents.

Translates RuntimeSettings into a LangChain BaseChatModel so agent modules
remain provider-agnostic and accept injected fake chat models in offline tests.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from software_factory.config import RuntimeSettings


def build_chat_model(
    settings: RuntimeSettings,
    *,
    model_override: str | None = None,
    temperature: float = 0.0,
    timeout_s: float | None = None,
    max_retries: int | None = None,
) -> BaseChatModel:
    """Build a configured chat model for the selected RuntimeSettings provider."""
    effective_timeout = settings.llm_timeout_s if timeout_s is None else timeout_s
    effective_retries = settings.llm_max_retries if max_retries is None else max_retries

    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if effective_timeout <= 0.0:
        raise ValueError("timeout_s must be positive")
    if effective_retries < 0:
        raise ValueError("max_retries must be non-negative")

    raw_model = settings.llm_model if model_override is None else model_override
    model_name = raw_model.strip()
    if not model_name:
        raise ValueError("ASF_LLM_MODEL must be non-empty")

    if settings.llm_provider == "openai_compatible":
        base_url = settings.llm_base_url.strip()
        if not base_url:
            raise ValueError(
                "ASF_LLM_BASE_URL must be non-empty when "
                "ASF_LLM_PROVIDER=openai_compatible"
            )
        return ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=SecretStr(settings.llm_api_key),
            temperature=temperature,
            timeout=effective_timeout,
            max_retries=effective_retries,
        )

    if settings.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=SecretStr(settings.llm_api_key),
            temperature=temperature,
            timeout=effective_timeout,
            max_retries=effective_retries,
            reasoning_effort=settings.llm_thinking_level,
        )

    raise ValueError(
        f"Unsupported llm_provider {settings.llm_provider!r}; "
        "expected 'openai_compatible' or 'gemini'."
    )
