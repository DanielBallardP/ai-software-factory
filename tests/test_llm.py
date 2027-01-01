import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from software_factory.config import RuntimeSettings
from software_factory.llm import build_chat_model


def test_build_chat_model_openai_compatible() -> None:
    secret_key = "sk-local-test-secret"
    settings = RuntimeSettings(
        llm_provider="openai_compatible",
        llm_base_url="  http://localhost:1234/v1  ",
        llm_api_key=secret_key,
        llm_model="  google/gemma-4-12b-qat  ",
        _env_file=None,
    )

    model = build_chat_model(
        settings,
        temperature=0.2,
        timeout_s=45.0,
        max_retries=3,
    )

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "google/gemma-4-12b-qat"
    assert model.openai_api_base == "http://localhost:1234/v1"
    assert model.temperature == 0.2
    assert model.request_timeout == 45.0
    assert model.max_retries == 3
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == secret_key
    assert secret_key not in repr(model)


def test_build_chat_model_gemini() -> None:
    secret_key = "AIza-test-secret-key"
    settings = RuntimeSettings(
        llm_provider="gemini",
        llm_api_key=secret_key,
        llm_model="  gemini-3.5-flash  ",
        _env_file=None,
    )

    model = build_chat_model(
        settings,
        temperature=0.0,
        timeout_s=30.0,
        max_retries=1,
    )

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "gemini-3.5-flash"
    assert model.temperature == 0.0
    assert model.timeout == 30.0
    assert model.max_retries == 1
    assert model.google_api_key is not None
    assert model.google_api_key.get_secret_value() == secret_key
    assert secret_key not in repr(model)


def test_build_chat_model_rejects_unsupported_provider() -> None:
    settings = RuntimeSettings.model_construct(
        llm_provider="unsupported_provider",
        llm_base_url="http://localhost:1234/v1",
        llm_api_key="not-needed",
        llm_model="some-model",
    )

    with pytest.raises(ValueError, match="unsupported_provider"):
        build_chat_model(settings)


@pytest.mark.parametrize(
    ("kwargs", "expected_match"),
    [
        ({"temperature": -0.1}, "temperature"),
        ({"timeout_s": 0.0}, "timeout_s"),
        ({"timeout_s": -5.0}, "timeout_s"),
        ({"max_retries": -1}, "max_retries"),
    ],
)
def test_build_chat_model_rejects_invalid_numeric_parameters(
    kwargs: dict[str, float | int], expected_match: str
) -> None:
    settings = RuntimeSettings(_env_file=None)

    with pytest.raises(ValueError, match=expected_match):
        build_chat_model(settings, **kwargs)


def test_build_chat_model_rejects_blank_model_or_base_url() -> None:
    blank_model = RuntimeSettings(llm_model="   ", _env_file=None)
    with pytest.raises(ValueError, match="ASF_LLM_MODEL"):
        build_chat_model(blank_model)

    blank_url = RuntimeSettings(
        llm_provider="openai_compatible",
        llm_base_url="   ",
        _env_file=None,
    )
    with pytest.raises(ValueError, match="ASF_LLM_BASE_URL"):
        build_chat_model(blank_url)


def test_build_chat_model_inherits_runtime_settings_tuning_and_thinking_level() -> None:
    openai_settings = RuntimeSettings(
        llm_provider="openai_compatible",
        llm_timeout_s=240.0,
        llm_max_retries=5,
        _env_file=None,
    )
    openai_model = build_chat_model(openai_settings)
    assert isinstance(openai_model, ChatOpenAI)
    assert openai_model.request_timeout == 240.0
    assert openai_model.max_retries == 5

    gemini_settings = RuntimeSettings(
        llm_provider="gemini",
        llm_api_key="AIza-test-secret-key",
        llm_model="gemini-3.5-flash",
        llm_timeout_s=150.0,
        llm_max_retries=3,
        llm_thinking_level="low",
        _env_file=None,
    )
    gemini_model = build_chat_model(gemini_settings)
    assert isinstance(gemini_model, ChatGoogleGenerativeAI)
    assert gemini_model.timeout == 150.0
    assert gemini_model.max_retries == 3
    assert gemini_model.reasoning_effort == "low"


def test_build_chat_model_supports_stage_model_override() -> None:
    settings = RuntimeSettings(
        llm_provider="gemini",
        llm_api_key="AIza-test-secret-key",
        llm_model="gemini-3.5-flash",
        _env_file=None,
    )
    pro_model = build_chat_model(settings, model_override="  gemini-3.5-pro  ")
    assert isinstance(pro_model, ChatGoogleGenerativeAI)
    assert pro_model.model == "gemini-3.5-pro"

    with pytest.raises(ValueError, match="ASF_LLM_MODEL"):
        build_chat_model(settings, model_override="   ")


def test_build_chat_model_supports_mixed_local_and_cloud_stage_configs() -> None:
    settings = RuntimeSettings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:1234/v1",
        llm_api_key="not-needed",
        llm_model="google/gemma-4-12b-qat",
        builder_provider="gemini",
        builder_api_key="AIza-builder-key",
        builder_model="gemini-4-helium",
        builder_thinking_level="high",
        _env_file=None,
    )

    spec_model = build_chat_model(
        settings, stage_config=settings.llm_config_for_stage("spec")
    )
    builder_model = build_chat_model(
        settings, stage_config=settings.llm_config_for_stage("builder")
    )

    assert isinstance(spec_model, ChatOpenAI)
    assert spec_model.model_name == "google/gemma-4-12b-qat"
    assert isinstance(builder_model, ChatGoogleGenerativeAI)
    assert builder_model.model == "gemini-4-helium"
    assert builder_model.reasoning_effort == "high"
    assert builder_model.google_api_key is not None
    assert builder_model.google_api_key.get_secret_value() == "AIza-builder-key"
