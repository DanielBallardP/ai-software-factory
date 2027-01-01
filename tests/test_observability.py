import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from software_factory.observability import (
    ModelPricing,
    StageMeter,
    append_run_audit_log,
    append_stage_usage,
    build_stage_usage,
    detect_pr_outcome,
    estimate_cost_usd,
    extract_token_usage,
    format_cost_markdown,
    format_economics_table,
    is_cost_budget_exceeded,
    load_ledger_records,
    lookup_model_pricing,
    merge_cost_reports,
    reconcile_ledger,
    sum_token_usage,
)
from software_factory.state import (
    CommandResult,
    GateReport,
    PullRequestStatus,
    ReviewFinding,
    RiskDecision,
    RunCostReport,
    SynthesizedReview,
)

# --- 1. Model pricing lookup & cost estimation ---


def test_lookup_model_pricing_handles_prefix_stripping_and_longest_match() -> None:
    flash = lookup_model_pricing("models/gemini-2.5-flash")
    assert flash is not None
    assert flash.input_per_1m_usd == 0.30

    # Longest-prefix match picks gemini-2.5-flash-lite over gemini-2.5-flash
    lite_snapshot = lookup_model_pricing("gemini-2.5-flash-lite-001")
    assert lite_snapshot is not None
    assert lite_snapshot.input_per_1m_usd == 0.10
    assert lite_snapshot.output_per_1m_usd == 0.40

    assert lookup_model_pricing("   ") is None
    assert lookup_model_pricing("google/gemma-4-12b-qat") is None

    helium = lookup_model_pricing("gemini-4-helium")
    assert helium is not None
    assert helium.input_per_1m_usd == 1.50
    assert helium.output_per_1m_usd == 7.50

    carbon = lookup_model_pricing("gemini-4-carbon")
    assert carbon is not None
    assert carbon.input_per_1m_usd == 4.00
    assert carbon.output_per_1m_usd == 20.00


def test_estimate_cost_usd_known_unknown_fallback_and_validation() -> None:
    cost, estimated = estimate_cost_usd(
        model="gemini-3.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
    )
    assert estimated is False
    assert cost == pytest.approx(0.55)

    local_cost, local_estimated = estimate_cost_usd(
        model="google/gemma-4-12b-qat",
        input_tokens=5000,
        output_tokens=1000,
    )
    assert local_cost == 0.0
    assert local_estimated is True

    fb_cost, fb_estimated = estimate_cost_usd(
        model="custom-model",
        input_tokens=1_000_000,
        output_tokens=0,
        fallback_pricing=ModelPricing(input_per_1m_usd=1.0, output_per_1m_usd=2.0),
    )
    assert fb_cost == pytest.approx(1.0)
    assert fb_estimated is True

    with pytest.raises(ValueError, match="non-negative"):
        estimate_cost_usd(model="gemini-3.5-flash", input_tokens=-1, output_tokens=0)


# --- 2. Token usage extraction across provider metadata shapes ---


def test_extract_token_usage_across_langchain_openai_and_gemini_shapes() -> None:
    lc_msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
    )
    assert extract_token_usage(lc_msg) == (120, 45)

    openai_msg = SimpleNamespace(
        response_metadata={
            "token_usage": {"prompt_tokens": 200, "completion_tokens": 80}
        }
    )
    assert extract_token_usage(openai_msg) == (200, 80)

    gemini_msg = SimpleNamespace(
        response_metadata={
            "usage_metadata": {"prompt_token_count": 300, "candidates_token_count": 90}
        }
    )
    assert extract_token_usage(gemini_msg) == (300, 90)

    # Ignores booleans, negative ints, and missing metadata
    bad_msg = SimpleNamespace(
        usage_metadata={"input_tokens": True, "output_tokens": -5}
    )
    assert extract_token_usage(bad_msg) == (0, 0)
    assert extract_token_usage(object()) == (0, 0)

    assert sum_token_usage([lc_msg, openai_msg, gemini_msg]) == (620, 215)


# --- 3. StageMeter, RunCostReport helpers & budget cap ---


def test_stage_meter_accumulates_messages_and_manual_tokens() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        StageMeter(stage="  ", model="gemini-3.5-flash")

    meter = StageMeter(stage="builder", model="gemini-3.5-flash")
    meter.record_message(
        AIMessage(
            content="step 1",
            usage_metadata={
                "input_tokens": 500,
                "output_tokens": 100,
                "total_tokens": 600,
            },
        )
    )
    meter.record_tokens(input_tokens=500, output_tokens=100)

    with pytest.raises(ValueError, match="non-negative"):
        meter.record_tokens(input_tokens=-1, output_tokens=0)

    usage = meter.finish()
    assert usage.stage == "builder"
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 200
    assert usage.latency_s >= 0.0
    assert usage.cost_usd > 0.0
    assert usage.cost_estimated is False


def test_cost_report_immutability_merge_and_budget_guard() -> None:
    e1 = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=100_000,
        output_tokens=20_000,
        latency_s=1.5,
    )
    e2 = build_stage_usage(
        stage="security_reviewer",
        model="gemini-3.5-flash",
        input_tokens=100_000,
        output_tokens=20_000,
        latency_s=1.0,
    )

    r1 = append_stage_usage(None, e1)
    r2 = append_stage_usage(r1, e2)
    # Original report was not mutated
    assert len(r1.entries) == 1
    assert len(r2.entries) == 2

    merged = merge_cost_reports([r1, None, RunCostReport(entries=[e2])])
    assert len(merged.entries) == 2
    assert merged.total_cost_usd == r2.total_cost_usd

    assert is_cost_budget_exceeded(None, 2.0) is False
    assert is_cost_budget_exceeded(r2, 2.0) is False
    assert is_cost_budget_exceeded(r2, r2.total_cost_usd) is True

    with pytest.raises(ValueError, match="positive"):
        is_cost_budget_exceeded(r2, 0.0)


# --- 4. Markdown formatting & JSONL audit trail ---


def test_format_cost_markdown_renders_table_footnote_and_empty_state() -> None:
    assert format_cost_markdown(None) == "_No LLM usage recorded._"
    assert format_cost_markdown(RunCostReport()) == "_No LLM usage recorded._"

    e1 = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=10_000,
        output_tokens=2_000,
        latency_s=2.34,
    )
    e2 = build_stage_usage(
        stage="builder|1",
        model="google/gemma-4-12b-qat",
        input_tokens=5_000,
        output_tokens=1_000,
        latency_s=4.5,
    )
    md = format_cost_markdown(RunCostReport(entries=[e1, e2]))

    assert (
        "| Stage | Model | Input Tokens | Output Tokens | Latency | Cost (USD) |" in md
    )
    assert "| `spec_writer` | `gemini-3.5-flash` | 10,000 | 2,000 | 2.3s |" in md
    assert "`builder\\|1`" in md
    assert "**Total**" in md
    assert "**15,000**" in md
    assert "*One or more stages used an unpriced/local model" in md


def test_append_run_audit_log_writes_jsonl_records(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "factory_runs.jsonl"
    entry = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=1000,
        output_tokens=200,
        latency_s=1.2,
    )
    report = RunCostReport(entries=[entry])

    append_run_audit_log(
        log_file,
        repo="DanielBallardP/project-assistant",
        issue_number=7,
        status="pr_opened",
        rework_iterations=1,
        cost_report=report,
    )
    append_run_audit_log(
        log_file,
        repo="DanielBallardP/project-assistant",
        issue_number=8,
        status="rejected",
        rework_iterations=0,
        cost_report=None,
    )

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])

    assert first["issue_number"] == 7
    assert first["status"] == "pr_opened"
    assert first["total_input_tokens"] == 1000
    assert len(first["stages"]) == 1
    assert second["issue_number"] == 8
    assert second["total_cost_usd"] == 0.0

    with pytest.raises(ValueError, match="issue_number"):
        append_run_audit_log(
            log_file,
            repo="o/r",
            issue_number=0,
            status="rejected",
            rework_iterations=0,
            cost_report=None,
        )


def test_provenance_ledger_and_reconcile_append_only_outcome_economics(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "factory_runs.jsonl"
    repo = "DanielBallardP/project-assistant"

    def _cost(usd_in_tokens: int) -> RunCostReport:
        # gemini-3.5-flash input is $0.30 / 1M tokens -> 1M tokens = $0.30
        return RunCostReport(
            entries=[
                build_stage_usage(
                    stage="builder",
                    model="gemini-3.5-flash",
                    input_tokens=usd_in_tokens,
                    output_tokens=0,
                    latency_s=1.0,
                )
            ]
        )

    gate = GateReport(
        checks=[CommandResult(command="uv run pytest -v", exit_code=0, duration_s=1.2)]
    )
    review = SynthesizedReview(
        summary="Clean",
        blocking_findings=[],
        non_blocking_findings=[
            ReviewFinding(
                reviewer="code_quality",
                severity="non_blocking",
                title="Minor naming",
                explanation="Could rename variable.",
                suggested_fix="Rename x to count.",
            )
        ],
    )
    risk = RiskDecision(
        tier="low",
        decided_by="approver_agent",
        reasons=["Small isolated change."],
        auto_merge_eligible=True,
    )

    # Run 1: PR #10 -> will be merged ($0.30)
    rec1 = append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=1,
        status="pr_opened",
        rework_iterations=0,
        cost_report=_cost(1_000_000),
        thread_id="issue-1-aaa",
        issue_author="external-user",
        trigger_actor="DanielBallardP",
        trigger_label="ai-factory",
        policy_hash="pol123",
        base_sha="base111",
        head_sha="head222",
        spec_hash="spec333",
        spec_approved_by="DanielBallardP",
        spec_auto_approved=False,
        gate_report=gate,
        synthesized_review=review,
        reviewers_run=["security", "code_quality"],
        risk_decision=risk,
        hitl_approved_by=None,
        pr_number=10,
        pr_url=f"https://github.com/{repo}/pull/10",
    )
    assert rec1["record_type"] == "run"
    assert rec1["policy_hash"] == "pol123"
    assert rec1["head_sha"] == "head222"
    assert rec1["gate_passed"] is True
    assert rec1["review_non_blocking_count"] == 1
    assert rec1["cost_usd"] == pytest.approx(0.30)

    # Run 2: PR #11 -> closed unmerged ($0.30)
    append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=2,
        status="pr_opened",
        rework_iterations=2,
        cost_report=_cost(1_000_000),
        thread_id="issue-2-bbb",
        pr_number=11,
        pr_url=f"https://github.com/{repo}/pull/11",
    )
    # Run 3: PR #12 -> merged then reverted ($0.30)
    append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=3,
        status="pr_opened",
        rework_iterations=1,
        cost_report=_cost(1_000_000),
        thread_id="issue-3-ccc",
        pr_number=12,
        pr_url=f"https://github.com/{repo}/pull/12",
    )
    # Run 4: escalated with no PR ($0.30) — still counts in total spend!
    append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=4,
        status="escalated",
        rework_iterations=1,
        cost_report=_cost(1_000_000),
        thread_id="issue-4-ddd",
    )

    original_lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(original_lines) == 4

    class _FakeReconcileGH:
        def get_pull_request(self, pr_number: int) -> PullRequestStatus:
            if pr_number == 10:
                return PullRequestStatus(
                    number=10,
                    url=f"https://github.com/{repo}/pull/10",
                    state="closed",
                    merged=True,
                    merged_at="2027-01-01T15:00:00Z",
                    merge_commit_sha="merge_sha_10",
                )
            if pr_number == 11:
                return PullRequestStatus(
                    number=11,
                    url=f"https://github.com/{repo}/pull/11",
                    state="closed",
                    merged=False,
                )
            if pr_number == 12:
                return PullRequestStatus(
                    number=12,
                    url=f"https://github.com/{repo}/pull/12",
                    state="closed",
                    merged=True,
                    merged_at="2027-01-01T15:10:00Z",
                    merge_commit_sha="merge_sha_12",
                )
            raise AssertionError(f"Unexpected PR {pr_number}")

        def list_branch_commits(
            self, branch: str, *, since: str | None = None
        ) -> list[dict[str, str]]:
            assert branch == "main"
            return [
                {
                    "sha": "revert_sha",
                    "message": (
                        "Revert feature (#12)\n\nThis reverts commit merge_sha_12."
                    ),
                }
            ]

    summary = reconcile_ledger(
        ledger,
        repo=repo,
        default_branch="main",
        github_client=_FakeReconcileGH(),
    )

    # Prior ledger lines were NEVER mutated (strictly append-only)
    updated_lines = ledger.read_text(encoding="utf-8").splitlines()
    assert updated_lines[:4] == original_lines
    assert len(updated_lines) == 7

    assert summary.total_runs == 4
    assert summary.prs_opened == 3
    assert summary.merged_count == 1
    assert summary.closed_unmerged_count == 1
    assert summary.reverted_count == 1
    assert summary.open_count == 0
    assert summary.total_cost_usd == pytest.approx(1.20)
    # True cost per merged PR includes all 4 runs ($1.20 / 1 merged PR = $1.20)
    assert summary.cost_per_merged_pr_usd == pytest.approx(1.20)
    assert summary.mean_rework_iterations == pytest.approx(1.0)
    assert summary.reconciled_new_outcomes == 3

    table = format_economics_table(summary)
    assert "Cost per merged PR:" in table
    assert "$1.2000" in table

    # Running reconcile a second time is idempotent (0 new rows appended)
    summary2 = reconcile_ledger(
        ledger,
        repo=repo,
        default_branch="main",
        github_client=_FakeReconcileGH(),
    )
    assert summary2.reconciled_new_outcomes == 0
    assert len(load_ledger_records(ledger)) == 7

    assert (
        detect_pr_outcome(
            PullRequestStatus(
                number=99, url="https://github.com/o/r/pull/99", state="open"
            )
        )
        == "open"
    )


def test_reconcile_excludes_dry_runs_and_bounds_merged_pr_revert_window(
    tmp_path: Path,
) -> None:
    """Dry runs do not skew economics; merged PRs skip redundant GET /pulls/{n}."""
    from datetime import UTC, datetime

    from software_factory.observability import append_outcome_record

    ledger = tmp_path / "factory_runs.jsonl"
    repo = "DanielBallardP/project-assistant"
    now = datetime(2027, 4, 15, 12, 0, tzinfo=UTC)

    def _cost(tokens: int) -> RunCostReport:
        return RunCostReport(
            entries=[
                build_stage_usage(
                    stage="builder",
                    model="gemini-3.5-flash",
                    input_tokens=tokens,
                    output_tokens=0,
                    latency_s=1.0,
                )
            ]
        )

    # 1. Dry-run record ($3.00) must NOT inflate production economics
    dry_rec = append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=99,
        status="pr_opened",
        rework_iterations=2,
        cost_report=_cost(10_000_000),
        dry_run=True,
    )
    assert dry_rec["dry_run"] is True

    # 2. Old merged PR (#1, merged 60 days ago -> outside 30-day revert window)
    append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=1,
        status="pr_opened",
        rework_iterations=0,
        cost_report=_cost(1_000_000),
        pr_number=1,
        pr_url=f"https://github.com/{repo}/pull/1",
    )
    append_outcome_record(
        ledger,
        repo=repo,
        pr_number=1,
        pr_url=f"https://github.com/{repo}/pull/1",
        outcome="merged",
        merged_at="2027-02-01T10:00:00Z",
        merge_commit_sha="old_sha_1",
        time_to_merge_s=120.0,
    )

    # 3. Recent merged PR (#2, merged 5d ago -> inside 30d window, later reverted)
    append_run_audit_log(
        ledger,
        repo=repo,
        issue_number=2,
        status="pr_opened",
        rework_iterations=0,
        cost_report=_cost(1_000_000),
        pr_number=2,
        pr_url=f"https://github.com/{repo}/pull/2",
    )
    append_outcome_record(
        ledger,
        repo=repo,
        pr_number=2,
        pr_url=f"https://github.com/{repo}/pull/2",
        outcome="merged",
        merged_at="2027-04-10T10:00:00Z",
        merge_commit_sha="recent_sha_2",
        time_to_merge_s=60.0,
    )

    class _TrackingGH:
        def __init__(self) -> None:
            self.pr_calls: list[int] = []
            self.commit_since: list[str | None] = []

        def get_pull_request(self, pr_number: int) -> PullRequestStatus:
            self.pr_calls.append(pr_number)
            raise AssertionError(f"Should not re-query already-merged PR #{pr_number}")

        def list_branch_commits(
            self, branch: str, *, since: str | None = None
        ) -> list[dict[str, str]]:
            self.commit_since.append(since)
            return [
                {
                    "sha": "rev_2",
                    "message": "Revert PR (#2)\n\nThis reverts commit recent_sha_2.",
                }
            ]

    gh = _TrackingGH()
    summary = reconcile_ledger(
        ledger,
        repo=repo,
        default_branch="main",
        github_client=gh,
        revert_window_days=30,
        now_utc=now,
    )

    # Zero GET /pulls/{n} calls for already-merged PRs; commit scan starts at recent PR
    assert gh.pr_calls == []
    assert gh.commit_since == ["2027-04-10T10:00:00Z"]
    assert summary.total_runs == 2
    assert summary.excluded_dry_runs == 1
    assert summary.merged_count == 1
    assert summary.reverted_count == 1
    assert summary.total_cost_usd == pytest.approx(0.60)
    assert summary.cost_per_merged_pr_usd == pytest.approx(0.60)
    assert "Dry runs excluded:       1" in format_economics_table(summary)

    # Re-running with revert_window_days=0 skips commit scan entirely
    gh2 = _TrackingGH()
    summary_with_dry = reconcile_ledger(
        ledger,
        repo=repo,
        default_branch="main",
        github_client=gh2,
        revert_window_days=0,
        include_dry_runs=True,
        now_utc=now,
    )
    assert gh2.pr_calls == []
    assert gh2.commit_since == []
    assert summary_with_dry.total_runs == 3
    assert summary_with_dry.excluded_dry_runs == 0
    assert summary_with_dry.total_cost_usd == pytest.approx(3.60)
