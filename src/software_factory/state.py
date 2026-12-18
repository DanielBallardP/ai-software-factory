from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IssueInput(BaseModel):
    """Normalized snapshot from Stage 1 intake"""

    model_config = ConfigDict(str_strip_whitespace=True)
    number: int = Field(ge=1)
    title: str = Field(min_length=1)
    body: str = ""
    author: str = Field(min_length=1)
    labels: list[str] = Field(default_factory=list)
    url: str = Field(min_length=1)
    trigger_actor: str = Field(min_length=1)


class SpecDocument(BaseModel):
    """Structured output from Stage 2 (Spec-Writer)"""

    model_config = ConfigDict(str_strip_whitespace=True)
    status: Literal["ready", "needs_clarification"]
    summary: str = Field(min_length=1)
    clarifying_questions: list[str] = Field(default_factory=list)
    affected_files: list[str] = Field(default_factory=list)
    technical_plan: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    test_plan: list[str] = Field(default_factory=list)
    ui_impact: bool = False

    @model_validator(mode="after")
    def validate_status_invariants(self) -> "SpecDocument":
        self.clarifying_questions = [q for q in self.clarifying_questions if q.strip()]
        self.technical_plan = [step for step in self.technical_plan if step.strip()]
        self.acceptance_criteria = [ac for ac in self.acceptance_criteria if ac.strip()]

        if self.status == "needs_clarification" and not self.clarifying_questions:
            raise ValueError(
                "clarifying_questions must be non-empty when status is "
                "'needs_clarification'"
            )
        if self.status == "ready" and (
            not self.technical_plan or not self.acceptance_criteria
        ):
            raise ValueError(
                "technical_plan and acceptance_criteria must be non-empty when "
                "status is 'ready'"
            )
        return self


class CommandResult(BaseModel):
    """Output of one sandboxed command (shared by Builder and Deterministic Gate)"""

    command: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_s: float = Field(default=0.0, ge=0.0)

    @property
    def passed(self) -> bool:
        return not self.timed_out and self.exit_code == 0

    @model_validator(mode="after")
    def validate_exit_code(self) -> "CommandResult":
        if not self.timed_out and self.exit_code is None:
            raise ValueError("exit_code is required when timed_out is False.")
        return self


def _truncate_tail(text: str, max_chars: int) -> str:
    """Keep the trailing max_chars of a command stream, where tracebacks live."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"... ({omitted} chars truncated)\n{text[-max_chars:]}"


class GateReport(BaseModel):
    """Aggregate Stage 3.5 Deterministic Gate result"""

    checks: list[CommandResult]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def failure_summary(self, max_chars_per_stream: int = 2000) -> str:
        if max_chars_per_stream < 1:
            raise ValueError("max_chars_per_stream must be at least 1")
        if not self.checks:
            return "Deterministic gate failed: no checks were executed."

        failed_sections: list[str] = []

        for check in self.checks:
            if check.passed:
                continue

            status = "TIMED OUT" if check.timed_out else f"exit code {check.exit_code}"
            lines = [f"### Command: `{check.command}` ({status})"]

            if check.stdout:
                tail = _truncate_tail(check.stdout, max_chars_per_stream)
                lines.append(f"**stdout:**\n```\n{tail}\n```")
            if check.stderr:
                tail = _truncate_tail(check.stderr, max_chars_per_stream)
                lines.append(f"**stderr:**\n```\n{tail}\n```")

            failed_sections.append("\n".join(lines))

        return "\n\n".join(failed_sections)


class PullRequestResult(BaseModel):
    """Output of opening a PR"""

    model_config = ConfigDict(str_strip_whitespace=True)
    number: int = Field(ge=1)
    url: str = Field(min_length=1)
    branch: str = Field(min_length=1)
    draft: bool = True


class FactoryState(TypedDict, total=False):
    """The LangGraph graph state"""

    issue_number: int
    issue: IssueInput
    spec: SpecDocument
    spec_approved: bool
    branch_name: str
    worktree_path: str
    diff: str
    builder_notes: str
    gate_report: GateReport
    rework_iteration: int
    pr: PullRequestResult
    status: Literal[
        "intake",
        "needs_clarification",
        "building",
        "gate_failed",
        "pr_opened",
        "escalated",
        "rejected",
    ]
    error: str
