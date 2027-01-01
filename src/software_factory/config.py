"""Typed runtime settings (.env) and version-controlled target repository policy (YAML).

Keeping secrets/provider credentials (RuntimeSettings) strictly separate from
declarative repository rules (RepoPolicyConfig) lets one factory engine govern
any target repository safely, while failing closed on malformed policy files.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ALLOWED_UI_HOSTS = frozenset({"127.0.0.1", "localhost"})


class IntakePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trigger_label: str = Field(min_length=1)
    allowed_actors: list[str] = Field(min_length=1)
    require_spec_approval: bool = True

    @field_validator("trigger_label")
    @classmethod
    def strip_trigger_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("trigger_label must not be blank")
        return cleaned

    @field_validator("allowed_actors")
    @classmethod
    def validate_allowed_actors(cls, actors: list[str]) -> list[str]:
        cleaned = [actor.strip() for actor in actors if actor.strip()]
        if not cleaned:
            raise ValueError(
                "allowed_actors must contain at least one non-empty GitHub username "
                "(fail-closed public-repo protection)"
            )
        return cleaned


class BudgetPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_rework_iterations: int = Field(default=2, ge=0, le=10)
    max_builder_steps: int = Field(default=25, ge=1, le=150)
    max_issue_cost_usd: float = Field(default=2.0, gt=0.0)
    command_timeout_s: int = Field(default=120, ge=5, le=900)


class SandboxPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = Field(min_length=1)
    network_disabled: bool = True
    allow_dependency_install: bool = False
    allowed_dependencies: list[str] = Field(default_factory=list)
    memory_limit: str = Field(default="2g", min_length=2)
    cpu_limit: float = Field(default=2.0, gt=0.0)

    @field_validator("allowed_dependencies")
    @classmethod
    def normalize_allowed_dependencies(cls, deps: list[str]) -> list[str]:
        return [dep.strip() for dep in deps if dep.strip()]


class DeterministicGatePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    commands: list[str] = Field(min_length=1)
    enable_gitleaks: bool = True
    enable_bandit: bool = True

    @field_validator("commands")
    @classmethod
    def validate_commands(cls, commands: list[str]) -> list[str]:
        cleaned = [cmd.strip() for cmd in commands if cmd.strip()]
        if not cleaned:
            raise ValueError("deterministic_gate.commands must not be empty")
        return cleaned


class UIReviewPolicy(BaseModel):
    """Declarative config for Stage 4c conditional Playwright UI/UX review."""

    model_config = ConfigDict(extra="forbid")

    watch_paths: list[str] = Field(min_length=1)
    start_cmd: str = Field(min_length=1)
    urls: list[str] = Field(min_length=1)
    startup_timeout_s: int = Field(default=30, ge=5, le=180)

    @field_validator("watch_paths")
    @classmethod
    def validate_watch_paths(cls, paths: list[str]) -> list[str]:
        cleaned = [p.strip() for p in paths if p.strip()]
        if not cleaned:
            raise ValueError("ui_review.watch_paths must not be empty")
        return cleaned

    @field_validator("start_cmd")
    @classmethod
    def validate_start_cmd(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ui_review.start_cmd must not be blank")
        return cleaned

    @field_validator("urls")
    @classmethod
    def validate_local_urls(cls, urls: list[str]) -> list[str]:
        """Enforce loopback-only URLs to prevent SSRF during visual probing."""
        cleaned = [u.strip() for u in urls if u.strip()]
        if not cleaned:
            raise ValueError("ui_review.urls must not be empty")
        for url in cleaned:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or (
                parsed.hostname not in _ALLOWED_UI_HOSTS
            ):
                raise ValueError(
                    f"ui_review.urls must target localhost/127.0.0.1, got {url!r}"
                )
        return cleaned


class RiskPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_low_risk_files: int = Field(default=5, ge=1)
    max_low_risk_lines: int = Field(default=250, ge=1)
    allow_unlisted_test_files: bool = True
    high_risk_paths: list[str] = Field(default_factory=list)


class RepoPolicyConfig(BaseModel):
    """Declarative policy loaded from configs/<target>.yaml.

    Uses extra='forbid' so typos in security keys (e.g. 'allowed_actor' instead
    of 'allowed_actors') fail loudly at startup instead of silently weakening checks.
    """

    model_config = ConfigDict(extra="forbid")

    repo: str
    default_branch: str = Field(default="main", min_length=1)
    intake: IntakePolicy
    budgets: BudgetPolicy = Field(default_factory=BudgetPolicy)
    sandbox: SandboxPolicy
    deterministic_gate: DeterministicGatePolicy
    ui_review: UIReviewPolicy | None = None
    risk_policy: RiskPolicy = Field(default_factory=RiskPolicy)

    @field_validator("repo")
    @classmethod
    def validate_repo_slug(cls, value: str) -> str:
        cleaned = value.strip()
        if not _REPO_PATTERN.fullmatch(cleaned):
            raise ValueError(
                f"Invalid repo slug {value!r}; expected 'owner/name' format"
            )
        return cleaned

    @property
    def owner(self) -> str:
        return self.repo.split("/", 1)[0]

    @property
    def repo_name(self) -> str:
        return self.repo.split("/", 1)[1]

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.repo}.git"


def load_repo_policy(path: Path) -> RepoPolicyConfig:
    """Load and strictly validate a target repository policy YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: policy YAML must be a mapping")
    return RepoPolicyConfig.model_validate(raw)


class RuntimeSettings(BaseSettings):
    """Host/orchestrator environment settings (never mounted inside Builder sandbox)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ASF_",
        extra="ignore",
    )

    llm_provider: Literal["openai_compatible", "gemini"] = "openai_compatible"
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "google/gemma-4-12b-qat"

    # Optional per-stage model overrides (default to llm_model when omitted/blank)
    spec_model: str | None = None
    builder_model: str | None = None
    review_model: str | None = None
    approver_model: str | None = None

    llm_timeout_s: float = Field(default=180.0, gt=0.0)
    llm_max_retries: int = Field(default=4, ge=0, le=10)
    llm_thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] | None = (
        None
    )

    github_token: str = ""
    workspace_dir: Path = Path(".factory")
    config_path: Path = Path("configs/project-assistant.yaml")

    @field_validator(
        "spec_model",
        "builder_model",
        "review_model",
        "approver_model",
        mode="before",
    )
    @classmethod
    def normalize_optional_model_override(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    def model_for_stage(
        self,
        stage: Literal["spec", "builder", "review", "approver"],
    ) -> str:
        """Return the configured model name for a pipeline stage."""
        override = getattr(self, f"{stage}_model")
        return override if override else self.llm_model.strip()

    @field_validator("llm_thinking_level", mode="before")
    @classmethod
    def normalize_thinking_level(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value

    @model_validator(mode="after")
    def validate_provider_credentials(self) -> "RuntimeSettings":
        if self.llm_provider == "gemini" and (
            not self.llm_api_key or self.llm_api_key == "not-needed"
        ):
            raise ValueError("ASF_LLM_API_KEY is required when ASF_LLM_PROVIDER=gemini")
        return self


@lru_cache
def get_runtime_settings() -> RuntimeSettings:
    """Return process-wide cached runtime settings."""
    return RuntimeSettings()
