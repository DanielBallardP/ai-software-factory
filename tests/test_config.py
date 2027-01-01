from pathlib import Path

import pytest
from pydantic import ValidationError

from software_factory.config import (
    RepoPolicyConfig,
    RuntimeSettings,
    UIReviewPolicy,
    load_repo_policy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ASSISTANT_CONFIG = REPO_ROOT / "configs" / "project-assistant.yaml"


def test_loads_project_assistant_policy():
    policy = load_repo_policy(PROJECT_ASSISTANT_CONFIG)

    assert policy.repo == "DanielBallardP/project-assistant"
    assert policy.owner == "DanielBallardP"
    assert policy.repo_name == "project-assistant"
    assert policy.clone_url == "https://github.com/DanielBallardP/project-assistant.git"
    assert policy.intake.trigger_label == "ai-factory"
    assert policy.intake.allowed_actors == ["DanielBallardP"]
    assert policy.sandbox.network_disabled is True
    assert policy.sandbox.allow_dependency_install is True
    assert policy.budgets.max_builder_steps == 50
    assert "uv run ruff check --ignore EXE002 ." in policy.deterministic_gate.commands
    assert policy.ui_review is not None
    assert policy.ui_review.watch_paths == ["src/project_assistant/static/**"]
    assert policy.ui_review.urls == ["http://127.0.0.1:8000/"]
    assert policy.ui_review.startup_timeout_s == 30
    assert "src/project_assistant/auth.py" in policy.risk_policy.high_risk_paths


def test_policy_rejects_unknown_keys_loudly(tmp_path: Path):
    bad_yaml = tmp_path / "typo.yaml"
    bad_yaml.write_text(
        """
repo: "DanielBallardP/project-assistant"
intake:
  trigger_label: "ai-factory"
  allowed_actor: ["DanielBallardP"]
sandbox:
  image: "asf-sandbox:latest"
deterministic_gate:
  commands: ["uv run pytest"]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_repo_policy(bad_yaml)


def test_policy_fails_closed_when_allowed_actors_empty():
    with pytest.raises(ValidationError, match="allowed_actors"):
        RepoPolicyConfig.model_validate(
            {
                "repo": "DanielBallardP/project-assistant",
                "intake": {
                    "trigger_label": "ai-factory",
                    "allowed_actors": ["   "],
                },
                "sandbox": {"image": "asf-sandbox:latest"},
                "deterministic_gate": {"commands": ["uv run pytest"]},
            }
        )


@pytest.mark.parametrize("bad_slug", ["project-assistant", "a/b/c", "bad slug/repo"])
def test_policy_rejects_invalid_repo_slug(bad_slug: str):
    with pytest.raises(ValidationError, match="owner/name"):
        RepoPolicyConfig.model_validate(
            {
                "repo": bad_slug,
                "intake": {
                    "trigger_label": "ai-factory",
                    "allowed_actors": ["DanielBallardP"],
                },
                "sandbox": {"image": "asf-sandbox:latest"},
                "deterministic_gate": {"commands": ["uv run pytest"]},
            }
        )


def test_runtime_settings_defaults_to_openai_compatible():
    settings = RuntimeSettings(_env_file=None)

    assert settings.llm_provider == "openai_compatible"
    assert settings.llm_base_url == "http://localhost:1234/v1"
    assert settings.llm_timeout_s == 180.0
    assert settings.llm_max_retries == 4
    assert settings.llm_thinking_level is None
    assert settings.workspace_dir == Path(".factory")


def test_runtime_settings_normalizes_and_validates_llm_tuning():
    blank = RuntimeSettings(llm_thinking_level="   ", _env_file=None)
    assert blank.llm_thinking_level is None

    upper = RuntimeSettings(
        llm_timeout_s=90.0,
        llm_max_retries=6,
        llm_thinking_level="  LOW  ",
        _env_file=None,
    )
    assert upper.llm_timeout_s == 90.0
    assert upper.llm_max_retries == 6
    assert upper.llm_thinking_level == "low"

    with pytest.raises(ValidationError):
        RuntimeSettings(llm_thinking_level="turbo", _env_file=None)
    with pytest.raises(ValidationError):
        RuntimeSettings(llm_timeout_s=0.0, _env_file=None)
    with pytest.raises(ValidationError):
        RuntimeSettings(llm_max_retries=-1, _env_file=None)
    with pytest.raises(ValidationError):
        RuntimeSettings(llm_max_retries=11, _env_file=None)


def test_runtime_settings_gemini_requires_real_api_key():
    with pytest.raises(ValidationError, match="ASF_LLM_API_KEY"):
        RuntimeSettings(llm_provider="gemini", _env_file=None)

    settings = RuntimeSettings(
        llm_provider="gemini",
        llm_api_key="AIza-test-key",
        llm_model="gemini-3.5-flash",
        _env_file=None,
    )
    assert settings.llm_provider == "gemini"
    assert settings.llm_api_key == "AIza-test-key"


def test_runtime_settings_per_stage_model_routing_and_normalization():
    settings = RuntimeSettings(
        llm_model="gemini-3.5-flash",
        spec_model="   ",
        builder_model="  gemini-3.5-pro  ",
        review_model=None,
        approver_model="gemini-2.5-flash-lite",
        _env_file=None,
    )
    assert settings.spec_model is None
    assert settings.builder_model == "gemini-3.5-pro"
    assert settings.model_for_stage("spec") == "gemini-3.5-flash"
    assert settings.model_for_stage("builder") == "gemini-3.5-pro"
    assert settings.model_for_stage("review") == "gemini-3.5-flash"
    assert settings.model_for_stage("approver") == "gemini-2.5-flash-lite"


def test_runtime_settings_mixed_per_stage_provider_routing_and_validation():
    # Default local LM Studio + cloud Gemini override strictly for Builder
    settings = RuntimeSettings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:1234/v1",
        llm_api_key="not-needed",
        llm_model="google/gemma-4-12b-qat",
        builder_provider="GEMINI",
        builder_api_key="AIza-builder-secret",
        builder_model="gemini-4-helium",
        builder_thinking_level="MEDIUM",
        review_base_url="http://127.0.0.1:8080/v1",
        _env_file=None,
    )

    spec_cfg = settings.llm_config_for_stage("spec")
    assert spec_cfg.provider == "openai_compatible"
    assert spec_cfg.base_url == "http://localhost:1234/v1"
    assert spec_cfg.model == "google/gemma-4-12b-qat"

    builder_cfg = settings.llm_config_for_stage("builder")
    assert builder_cfg.provider == "gemini"
    assert builder_cfg.api_key == "AIza-builder-secret"
    assert builder_cfg.model == "gemini-4-helium"
    assert builder_cfg.thinking_level == "medium"

    review_cfg = settings.llm_config_for_stage("review")
    assert review_cfg.provider == "openai_compatible"
    assert review_cfg.base_url == "http://127.0.0.1:8080/v1"

    # Cloud stage override without any real API key fails closed at startup
    with pytest.raises(ValidationError, match="ASF_BUILDER_API_KEY"):
        RuntimeSettings(
            llm_provider="openai_compatible",
            llm_api_key="not-needed",
            builder_provider="gemini",
            builder_model="gemini-4-helium",
            _env_file=None,
        )


def test_ui_review_policy_allows_loopback_and_omission_on_repo_policy():
    policy = UIReviewPolicy(
        watch_paths=["  src/static/**  "],
        start_cmd="  uv run uvicorn app:app --port 8000  ",
        urls=["http://127.0.0.1:8000/", "http://localhost:3000/chat"],
    )
    assert policy.watch_paths == ["src/static/**"]
    assert policy.start_cmd == "uv run uvicorn app:app --port 8000"
    assert len(policy.urls) == 2

    backend_only = RepoPolicyConfig.model_validate(
        {
            "repo": "DanielBallardP/project-assistant",
            "intake": {
                "trigger_label": "ai-factory",
                "allowed_actors": ["DanielBallardP"],
            },
            "sandbox": {"image": "asf-sandbox:latest"},
            "deterministic_gate": {"commands": ["uv run pytest"]},
        }
    )
    assert backend_only.ui_review is None


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example.com/",
        "http://169.254.169.254/latest/meta-data/",
        "ftp://localhost:8000/",
        "file:///etc/passwd",
    ],
)
def test_ui_review_policy_blocks_non_loopback_ssrf_urls(bad_url: str):
    with pytest.raises(ValidationError, match="localhost/127.0.0.1"):
        UIReviewPolicy(
            watch_paths=["static/**"],
            start_cmd="uv run uvicorn app:app",
            urls=[bad_url],
        )


def test_ui_review_policy_rejects_blank_fields_and_unknown_keys():
    with pytest.raises(ValidationError, match="watch_paths"):
        UIReviewPolicy(
            watch_paths=["   "],
            start_cmd="uv run uvicorn app:app",
            urls=["http://127.0.0.1:8000/"],
        )
    with pytest.raises(ValidationError, match="start_cmd"):
        UIReviewPolicy(
            watch_paths=["static/**"],
            start_cmd="   ",
            urls=["http://127.0.0.1:8000/"],
        )
    with pytest.raises(ValidationError):
        UIReviewPolicy.model_validate(
            {
                "watch_paths": ["static/**"],
                "start_cmd": "uv run uvicorn app:app",
                "urls": ["http://127.0.0.1:8000/"],
                "unknown_key": True,
            }
        )
