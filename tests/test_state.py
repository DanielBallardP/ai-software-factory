import pytest
from pydantic import ValidationError

from software_factory.state import (
    CommandResult,
    GateReport,
    IssueInput,
    PullRequestResult,
    ReviewerOutput,
    ReviewFinding,
    RiskDecision,
    RunCostReport,
    SpecDocument,
    StageUsage,
    SynthesizedReview,
    VisualProbeReport,
    VisualScreenshot,
)


def test_spec_document_rejects_needs_clarification_without_questions() -> None:
    with pytest.raises(ValidationError, match="clarifying_questions"):
        SpecDocument(
            status="needs_clarification",
            summary="Unclear requirements",
            clarifying_questions=[],
        )


def test_spec_document_rejects_ready_without_plan_or_criteria() -> None:
    # Missing technical_plan
    with pytest.raises(ValidationError, match="technical_plan"):
        SpecDocument(
            status="ready",
            summary="Add login endpoint",
            technical_plan=[],
            acceptance_criteria=["POST /login returns 200"],
        )

    # Missing acceptance_criteria
    with pytest.raises(ValidationError, match="acceptance_criteria"):
        SpecDocument(
            status="ready",
            summary="Add login endpoint",
            technical_plan=["Create auth router"],
            acceptance_criteria=[],
        )


def test_spec_document_accepts_valid_payloads() -> None:
    needs_clarification = SpecDocument(
        status="needs_clarification",
        summary="Need auth provider details",
        clarifying_questions=["Should we use OAuth2 or JWT"],
    )
    assert needs_clarification.status == "needs_clarification"
    assert len(needs_clarification.clarifying_questions) == 1

    ready = SpecDocument(
        status="ready",
        summary="Implement JWT auth",
        affected_files=["src/auth.py"],
        technical_plan=["Add token verification middleware"],
        acceptance_criteria=["Invalid tokens return 401"],
        test_plan=["Test expired token rejection"],
        ui_impact=False,
    )
    assert ready.status == "ready"
    assert ready.technical_plan == ["Add token verification middleware"]


def test_command_result_timeout_fails_even_with_zero_exit_code() -> None:
    timed_out_cmd = CommandResult(
        command="pytest",
        exit_code=0,
        timed_out=True,
    )
    assert timed_out_cmd.passed is False

    clean_cmd = CommandResult(command="pytest", exit_code=0, timed_out=False)
    assert clean_cmd.passed is True


def test_command_result_requires_exit_code_when_not_timed_out() -> None:
    with pytest.raises(ValidationError, match="timed_out is False"):
        CommandResult(command="pytest", exit_code=None, timed_out=False)

    timed_out_without_code = CommandResult(
        command="pytest", exit_code=None, timed_out=True
    )
    assert timed_out_without_code.passed is False


def test_gate_report_fails_closed_when_empty() -> None:
    empty_report = GateReport(checks=[])
    assert empty_report.passed is False
    assert (
        empty_report.failure_summary()
        == "Deterministic gate failed: no checks were executed."
    )


def test_gate_report_failure_summary_formatting_and_truncation() -> None:
    passing_check = CommandResult(
        command="ruff check .",
        exit_code=0,
        stdout="All checks passed!",
    )
    failing_check = CommandResult(
        command="pytest tests/test_api.py",
        exit_code=1,
        stdout="HEAD_NOISE_" + ("x" * 80) + "REAL_STDOUT_ERROR",
        stderr="short error",
    )
    timeout_check = CommandResult(
        command="pytest tests/test_slow.py",
        exit_code=None,
        timed_out=True,
        stderr="OLD_LINES_" + ("e" * 80) + "FINAL_TIMEOUT_LINE",
    )

    report = GateReport(checks=[passing_check, failing_check, timeout_check])
    assert report.passed is False

    summary = report.failure_summary(max_chars_per_stream=20)

    # Omits passing checks
    assert "ruff check ." not in summary
    assert "All checks passed!" not in summary

    # Includes failing checks and exit code / timeout markers
    assert "pytest tests/test_api.py" in summary
    assert "exit code 1" in summary
    assert "pytest tests/test_slow.py" in summary
    assert "TIMED OUT" in summary

    # Preserves the tail (where tracebacks live) and marks truncation
    assert "REAL_STDOUT_ERROR" in summary
    assert "HEAD_NOISE_" not in summary
    assert "FINAL_TIMEOUT_LINE" in summary
    assert "OLD_LINES_" not in summary
    assert "chars truncated" in summary

    # Short streams are included verbatim without truncation markers
    assert "short error" in summary


@pytest.mark.parametrize("bad_limit", [0, -1, -100])
def test_gate_report_failure_summary_rejects_non_positive_limit(bad_limit: int) -> None:
    report = GateReport(
        checks=[CommandResult(command="pytest", exit_code=1, stdout="fail")]
    )
    with pytest.raises(ValueError, match="max_chars_per_stream"):
        report.failure_summary(max_chars_per_stream=bad_limit)


def test_models_json_round_trip() -> None:
    issue = IssueInput(
        number=42,
        title="Fix rate limiter bug",
        body="Requests bypass limit on burst.",
        author="external-contributor",
        labels=["bug", "ai-factory"],
        url="https://github.com",
        trigger_actor="repo-maintainer",
    )
    assert IssueInput.model_validate_json(issue.model_dump_json()) == issue

    spec = SpecDocument(
        status="ready",
        summary="Patch token bucket refill math",
        affected_files=["src/limiter.py"],
        technical_plan=["Clamp elapsed time to non-negative"],
        acceptance_criteria=["Burst traffic respects rate cap"],
        test_plan=["Add unit test for clock skew"],
        ui_impact=False,
    )
    assert SpecDocument.model_validate_json(spec.model_dump_json()) == spec

    report = GateReport(
        checks=[
            CommandResult(command="ruff check .", exit_code=0, stdout="OK"),
            CommandResult(command="pytest", exit_code=1, stderr="1 failed"),
        ]
    )
    restored_report = GateReport.model_validate_json(report.model_dump_json())
    assert restored_report == report
    assert restored_report.passed == report.passed

    pr = PullRequestResult(
        number=7,
        url="https://github.com/DanielBallardP/project-assistant/pull/7",
        branch="factory/issue-42-fix-rate-limiter",
        draft=True,
    )
    assert PullRequestResult.model_validate_json(pr.model_dump_json()) == pr


def test_pull_request_result_rejects_invalid_number_or_blank_fields() -> None:
    with pytest.raises(ValidationError):
        PullRequestResult(
            number=0, url="https://github.com/org/repo/pull/1", branch="b"
        )
    with pytest.raises(ValidationError):
        PullRequestResult(number=1, url="   ", branch="factory/issue-1")
    with pytest.raises(ValidationError):
        PullRequestResult(
            number=1, url="https://github.com/org/repo/pull/1", branch="   "
        )


def test_spec_document_rejects_whitespace_only_items() -> None:
    # Whitespace-only clarifying_questions for 'needs_clarification'
    with pytest.raises(ValidationError, match="clarifying_questions"):
        SpecDocument(
            status="needs_clarification",
            summary="Need details",
            clarifying_questions=["   ", "\t\n", ""],
        )

    # Whitespace-only technical_plan for 'ready'
    with pytest.raises(ValidationError, match="technical_plan"):
        SpecDocument(
            status="ready",
            summary="Add endpoint",
            technical_plan=["   ", ""],
            acceptance_criteria=["Endpoint returns 200"],
        )

    # Whitespace-only acceptance_criteria for 'ready'
    with pytest.raises(ValidationError, match="acceptance_criteria"):
        SpecDocument(
            status="ready",
            summary="Add endpoint",
            technical_plan=["Create router"],
            acceptance_criteria=["   \n  "],
        )


def test_spec_document_strips_and_drops_blank_list_entries() -> None:
    clarification = SpecDocument(
        status="needs_clarification",
        summary="  Clarify scope  ",
        clarifying_questions=["  Which database?  ", "   ", ""],
    )
    assert clarification.summary == "Clarify scope"
    assert clarification.clarifying_questions == ["Which database?"]

    ready = SpecDocument(
        status="ready",
        summary="Implement feature",
        technical_plan=["  Step 1  ", "   "],
        acceptance_criteria=["", "  Passes tests  ", "\t"],
    )
    assert ready.technical_plan == ["Step 1"]
    assert ready.acceptance_criteria == ["Passes tests"]


# --- Slice 2 Stage 4 & Observability contracts ---


def _sample_finding(
    *,
    reviewer: str = "security",
    severity: str = "blocking",
    file: str | None = "src/auth.py",
    line: int | None = 42,
) -> ReviewFinding:
    return ReviewFinding(
        reviewer=reviewer,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        file=file,
        line=line,
        title="Missing auth check",
        explanation="Endpoint skips bearer token verification.",
        suggested_fix="Add Depends(require_auth) to the route handler.",
    )


def test_reviewer_output_enforces_finding_ownership() -> None:
    valid = ReviewerOutput(
        reviewer="security",
        summary="Found 1 blocking security issue.",
        findings=[_sample_finding(reviewer="security")],
    )
    assert len(valid.findings) == 1

    with pytest.raises(ValidationError, match="does not match"):
        ReviewerOutput(
            reviewer="security",
            summary="Mismatched owner",
            findings=[_sample_finding(reviewer="code_quality")],
        )


def test_synthesized_review_enforces_severity_buckets_and_formats_feedback() -> None:
    blocking = _sample_finding(reviewer="security", severity="blocking")
    general_blocking = _sample_finding(
        reviewer="ui_ux", severity="blocking", file=None, line=None
    )
    nit = _sample_finding(reviewer="code_quality", severity="non_blocking")

    clean = SynthesizedReview(
        summary="All checks look good.",
        blocking_findings=[],
        non_blocking_findings=[nit],
    )
    assert clean.has_blocking is False
    assert clean.rework_feedback() == ""

    with_blockers = SynthesizedReview(
        summary="Two blocking issues require rework.",
        blocking_findings=[blocking, general_blocking],
        non_blocking_findings=[nit],
    )
    assert with_blockers.has_blocking is True
    feedback = with_blockers.rework_feedback()
    assert "### Review Summary" in feedback
    assert "[SECURITY] Missing auth check" in feedback
    assert "`src/auth.py:42`" in feedback
    assert "[UI_UX] Missing auth check" in feedback
    assert "`(general)`" in feedback

    with pytest.raises(ValidationError, match="blocking_findings"):
        SynthesizedReview(summary="Bad bucket", blocking_findings=[nit])

    with pytest.raises(ValidationError, match="non_blocking_findings"):
        SynthesizedReview(summary="Bad bucket", non_blocking_findings=[blocking])


def test_visual_probe_report_and_cost_report_aggregation_and_round_trip() -> None:
    shot = VisualScreenshot(
        viewport="desktop",
        url="http://127.0.0.1:8000/",
        width=1280,
        height=800,
        image_base64="iVBORw0KGgo=",
    )
    clean_probe = VisualProbeReport(screenshots=[shot])
    assert clean_probe.has_errors is False

    err_probe = VisualProbeReport(
        screenshots=[shot],
        console_errors=["Uncaught TypeError: x is undefined"],
    )
    assert err_probe.has_errors is True
    assert VisualProbeReport.model_validate_json(err_probe.model_dump_json()) == (
        err_probe
    )

    cost = RunCostReport(
        entries=[
            StageUsage(
                stage="spec_writer",
                model="gemini-3.5-flash",
                input_tokens=1000,
                output_tokens=400,
                latency_s=2.125,
                cost_usd=0.0012,
            ),
            StageUsage(
                stage="builder",
                model="gemini-3.5-flash",
                input_tokens=3000,
                output_tokens=1200,
                latency_s=5.5,
                cost_usd=0.0038,
                cost_estimated=True,
            ),
        ]
    )
    assert cost.total_input_tokens == 4000
    assert cost.total_output_tokens == 1600
    assert cost.total_latency_s == 7.625
    assert cost.total_cost_usd == 0.005
    assert RunCostReport.model_validate_json(cost.model_dump_json()) == cost


# --- Slice 3 Stage 5 RiskDecision invariants ---


def test_risk_decision_enforces_fail_closed_auto_merge_invariants() -> None:
    candidate = RiskDecision(
        tier="low",
        decided_by="deterministic_policy",
        reasons=["  Within thresholds  ", "   "],
        auto_merge_eligible=False,
    )
    assert candidate.reasons == ["Within thresholds"]

    approved = RiskDecision(
        tier="low",
        decided_by="approver_agent",
        reasons=["Confirmed isolated utility change with strong unit tests."],
        auto_merge_eligible=True,
    )
    assert RiskDecision.model_validate_json(approved.model_dump_json()) == approved

    with pytest.raises(ValidationError, match="HIGH RISK"):
        RiskDecision(
            tier="high",
            decided_by="approver_agent",
            reasons=["Touches auth.py"],
            auto_merge_eligible=True,
        )

    with pytest.raises(ValidationError, match="deterministic_policy"):
        RiskDecision(
            tier="low",
            decided_by="deterministic_policy",
            reasons=["Small diff"],
            auto_merge_eligible=True,
        )

    with pytest.raises(ValidationError, match="reasons"):
        RiskDecision(
            tier="high",
            decided_by="deterministic_policy",
            reasons=["   "],
            auto_merge_eligible=False,
        )
