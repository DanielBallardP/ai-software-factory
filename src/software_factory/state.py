from typing import Annotated, Literal, TypedDict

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
    requested_dependencies: list[str] = Field(default_factory=list)
    technical_plan: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    test_plan: list[str] = Field(default_factory=list)
    ui_impact: bool = False

    @model_validator(mode="after")
    def validate_status_invariants(self) -> "SpecDocument":
        self.clarifying_questions = [q for q in self.clarifying_questions if q.strip()]
        self.requested_dependencies = [
            dep.strip() for dep in self.requested_dependencies if dep.strip()
        ]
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
    node_id: str | None = None


class PullRequestStatus(BaseModel):
    """Live GitHub Pull Request metadata used for SHA binding & outcome tracking."""

    model_config = ConfigDict(str_strip_whitespace=True)
    number: int = Field(ge=1)
    url: str = Field(min_length=1)
    state: str = Field(min_length=1)
    draft: bool = False
    head_sha: str = ""
    node_id: str | None = None
    merged: bool = False
    merged_at: str | None = None
    merge_commit_sha: str | None = None


ReviewerKind = Literal["security", "code_quality", "ui_ux"]
FindingSeverity = Literal["blocking", "non_blocking"]


class ReviewFinding(BaseModel):
    """Single actionable finding emitted by a Stage 4 specialist reviewer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    reviewer: ReviewerKind
    severity: FindingSeverity
    file: str | None = None
    line: int | None = Field(default=None, ge=1)
    title: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggested_fix: str = Field(min_length=1)


class ReviewerOutput(BaseModel):
    """Structured verdict from one Stage 4 specialist reviewer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    reviewer: ReviewerKind
    summary: str = Field(min_length=1)
    findings: list[ReviewFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_finding_ownership(self) -> "ReviewerOutput":
        for finding in self.findings:
            if finding.reviewer != self.reviewer:
                raise ValueError(
                    f"Finding reviewer {finding.reviewer!r} does not match "
                    f"ReviewerOutput reviewer {self.reviewer!r}."
                )
        return self


class SynthesizedReview(BaseModel):
    """Deduplicated Stage 4 verdict consolidating all specialist reviewers."""

    model_config = ConfigDict(str_strip_whitespace=True)

    summary: str = Field(min_length=1)
    blocking_findings: list[ReviewFinding] = Field(default_factory=list)
    non_blocking_findings: list[ReviewFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_severity_buckets(self) -> "SynthesizedReview":
        for finding in self.blocking_findings:
            if finding.severity != "blocking":
                raise ValueError(
                    "blocking_findings may only contain severity='blocking' items."
                )
        for finding in self.non_blocking_findings:
            if finding.severity != "non_blocking":
                raise ValueError(
                    "non_blocking_findings may only contain "
                    "severity='non_blocking' items."
                )
        return self

    @property
    def has_blocking(self) -> bool:
        return bool(self.blocking_findings)

    def rework_feedback(self) -> str:
        """Render blocking findings as a focused fix checklist for Builder rework."""
        if not self.blocking_findings:
            return ""

        sections = [f"### Review Summary\n{self.summary}"]
        for idx, finding in enumerate(self.blocking_findings, start=1):
            location = finding.file or "(general)"
            if finding.file and finding.line is not None:
                location = f"{finding.file}:{finding.line}"
            sections.append(
                f"{idx}. **[{finding.reviewer.upper()}] {finding.title}** "
                f"(`{location}`)\n"
                f"   - **Issue:** {finding.explanation}\n"
                f"   - **Suggested fix:** {finding.suggested_fix}"
            )
        return "\n\n".join(sections)


class VisualScreenshot(BaseModel):
    """One captured viewport screenshot from the Stage 4c Playwright probe."""

    model_config = ConfigDict(str_strip_whitespace=True)

    viewport: Literal["desktop", "mobile"]
    url: str = Field(min_length=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    image_base64: str = Field(min_length=1)


class VisualProbeReport(BaseModel):
    """Artifacts collected by Stage 4c Playwright probe for multimodal UI review."""

    screenshots: list[VisualScreenshot] = Field(default_factory=list)
    console_errors: list[str] = Field(default_factory=list)
    network_errors: list[str] = Field(default_factory=list)
    probe_error: str | None = None

    @property
    def has_errors(self) -> bool:
        return bool(self.probe_error or self.console_errors or self.network_errors)


class StageUsage(BaseModel):
    """Token, latency, and estimated USD cost for one LLM stage invocation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    stage: str = Field(min_length=1)
    model: str = Field(min_length=1)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_s: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    cost_estimated: bool = False


class RunCostReport(BaseModel):
    """Cumulative per-issue LLMOps usage and cost ledger."""

    entries: list[StageUsage] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(entry.input_tokens for entry in self.entries)

    @property
    def total_output_tokens(self) -> int:
        return sum(entry.output_tokens for entry in self.entries)

    @property
    def total_latency_s(self) -> float:
        return round(sum(entry.latency_s for entry in self.entries), 3)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(entry.cost_usd for entry in self.entries), 6)


RiskTier = Literal["low", "high"]
RiskDecider = Literal["deterministic_policy", "approver_agent"]


class RiskDecision(BaseModel):
    """Stage 5 fail-closed risk classification governing auto-merge vs HITL."""

    model_config = ConfigDict(str_strip_whitespace=True)

    tier: RiskTier
    decided_by: RiskDecider
    reasons: list[str] = Field(min_length=1)
    auto_merge_eligible: bool = False

    @model_validator(mode="after")
    def validate_fail_closed_invariants(self) -> "RiskDecision":
        self.reasons = [reason for reason in self.reasons if reason.strip()]
        if not self.reasons:
            raise ValueError("reasons must contain at least one non-empty entry")
        if self.tier == "high" and self.auto_merge_eligible:
            raise ValueError("HIGH RISK decisions can never be auto_merge_eligible")
        if self.decided_by == "deterministic_policy" and self.auto_merge_eligible:
            raise ValueError(
                "deterministic_policy alone cannot authorize auto_merge; "
                "approver_agent confirmation is required"
            )
        return self


def _merge_cost_reports(
    existing: RunCostReport | None,
    update: RunCostReport | None,
) -> RunCostReport:
    """Append stage usage entries cleanly across sequential and parallel nodes."""
    entries: list[StageUsage] = []
    if existing is not None:
        entries.extend(existing.entries)
    if update is not None:
        entries.extend(update.entries)
    return RunCostReport(entries=entries)


def _merge_review_errors(
    existing: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """Collect parallel reviewer failures; passing None resets for a new round."""
    if update is None:
        return []
    return [*(existing or []), *update]


class FactoryState(TypedDict, total=False):
    """The LangGraph graph state"""

    issue_number: int
    issue: IssueInput
    policy_hash: str
    base_sha: str
    spec: SpecDocument
    spec_hash: str
    spec_approved: bool
    spec_auto_approved: bool
    spec_approved_by: str
    branch_name: str
    worktree_path: str
    diff: str
    head_sha: str
    builder_notes: str
    builder_hit_step_limit: bool
    builder_hit_budget_limit: bool
    gate_report: GateReport
    visual_probe: VisualProbeReport | None
    security_review: ReviewerOutput | None
    code_quality_review: ReviewerOutput | None
    ui_ux_review: ReviewerOutput | None
    review_errors: Annotated[list[str], _merge_review_errors]
    synthesized_review: SynthesizedReview | None
    cost_report: Annotated[RunCostReport, _merge_cost_reports]
    rework_iteration: int
    pr: PullRequestResult
    risk_decision: RiskDecision | None
    hitl_approved: bool
    hitl_approved_by: str
    hitl_reason: str
    status: Literal[
        "intake",
        "needs_clarification",
        "building",
        "gate_failed",
        "reviewing",
        "review_failed",
        "awaiting_human_approval",
        "pr_opened",
        "escalated",
        "rejected",
    ]
    error: str
