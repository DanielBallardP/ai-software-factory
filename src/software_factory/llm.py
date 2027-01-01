"""Chat model factory for host/orchestrator LLM agents.

Translates RuntimeSettings into a LangChain BaseChatModel so agent modules
remain provider-agnostic and accept injected fake chat models in offline tests.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from software_factory.config import RuntimeSettings, StageLLMConfig


def build_chat_model(
    settings: RuntimeSettings,
    *,
    model_override: str | None = None,
    stage_config: StageLLMConfig | None = None,
    temperature: float = 0.0,
    timeout_s: float | None = None,
    max_retries: int | None = None,
) -> BaseChatModel:
    """Build a configured chat model for the selected provider/stage config."""
    effective_timeout = settings.llm_timeout_s if timeout_s is None else timeout_s
    effective_retries = settings.llm_max_retries if max_retries is None else max_retries

    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if effective_timeout <= 0.0:
        raise ValueError("timeout_s must be positive")
    if effective_retries < 0:
        raise ValueError("max_retries must be non-negative")

    provider = (
        stage_config.provider if stage_config is not None else settings.llm_provider
    )
    raw_model = (
        model_override
        if model_override is not None
        else (stage_config.model if stage_config is not None else settings.llm_model)
    )
    model_name = raw_model.strip()
    if not model_name:
        raise ValueError("ASF_LLM_MODEL must be non-empty")

    raw_base_url = (
        stage_config.base_url if stage_config is not None else settings.llm_base_url
    )
    api_key = stage_config.api_key if stage_config is not None else settings.llm_api_key
    thinking_level = (
        stage_config.thinking_level
        if stage_config is not None
        else settings.llm_thinking_level
    )

    if provider == "openai_compatible":
        base_url = raw_base_url.strip()
        if not base_url:
            raise ValueError(
                "ASF_LLM_BASE_URL must be non-empty when "
                "ASF_LLM_PROVIDER=openai_compatible"
            )
        return ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=SecretStr(api_key),
            temperature=temperature,
            timeout=effective_timeout,
            max_retries=effective_retries,
        )

    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=SecretStr(api_key),
            temperature=temperature,
            timeout=effective_timeout,
            max_retries=effective_retries,
            reasoning_effort=thinking_level,
        )

    raise ValueError(
        f"Unsupported llm_provider {provider!r}; "
        "expected 'openai_compatible' or 'gemini'."
    )
