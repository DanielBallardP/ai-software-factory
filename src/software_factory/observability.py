"""Per-issue LLMOps observability: token usage, latency, USD cost, and JSONL audit logs.

All calculations run locally without mandatory external services, while keeping
the data contracts (StageUsage, RunCostReport) cleanly exportable to e.g. Langfuse or
OpenTelemetry later.
"""

import json
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from software_factory.state import (
    GateReport,
    PullRequestStatus,
    RiskDecision,
    RunCostReport,
    StageUsage,
    SynthesizedReview,
)

OutcomeStatus = Literal["open", "merged", "closed_unmerged", "reverted"]


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1,000,000 input and output tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Reference USD rates per 1M tokens (override via pricing_table as rates evolve).
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-4-carbon": ModelPricing(input_per_1m_usd=4.00, output_per_1m_usd=20.00),
    "gemini-4-helium": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-helium": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-3.8-flash": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-3.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m_usd=0.10, output_per_1m_usd=0.40
    ),
    "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-2.5-flash-lite": ModelPricing(
        input_per_1m_usd=0.10, output_per_1m_usd=0.40
    ),
    "gemini-2.5-pro": ModelPricing(input_per_1m_usd=1.25, output_per_1m_usd=10.00),
    "gpt-4o-mini": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gpt-4o": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
}


def _normalize_model_name(model: str) -> str:
    cleaned = model.strip().lower()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def lookup_model_pricing(
    model: str,
    *,
    pricing_table: Mapping[str, ModelPricing] | None = None,
) -> ModelPricing | None:
    """Resolve pricing by exact name or longest matching versioned prefix."""
    table = pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
    normalized = _normalize_model_name(model)
    if not normalized:
        return None

    normalized_table = {
        _normalize_model_name(key): price for key, price in table.items()
    }
    if normalized in normalized_table:
        return normalized_table[normalized]

    # Longest-prefix match handles versioned snapshots like "gemini-2.5-flash-001"
    best_match: tuple[int, ModelPricing] | None = None
    for key, price in normalized_table.items():
        if normalized.startswith(f"{key}-") and (
            best_match is None or len(key) > best_match[0]
        ):
            best_match = (len(key), price)
    return best_match[1] if best_match is not None else None


def estimate_cost_usd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    fallback_pricing: ModelPricing | None = None,
) -> tuple[float, bool]:
    """Return (cost_usd, cost_estimated) for one model invocation.

    Unknown or local models return (0.0, True) unless fallback_pricing is provided.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("input_tokens and output_tokens must be non-negative")

    pricing = lookup_model_pricing(model, pricing_table=pricing_table)
    estimated = False
    if pricing is None:
        estimated = True
        if fallback_pricing is None:
            return 0.0, True
        pricing = fallback_pricing

    cost = (input_tokens / 1_000_000) * pricing.input_per_1m_usd + (
        output_tokens / 1_000_000
    ) * pricing.output_per_1m_usd
    return round(cost, 6), estimated


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def extract_token_usage(message: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage or metadata."""
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, Mapping):
        inp = _non_negative_int(usage_meta.get("input_tokens"))
        out = _non_negative_int(usage_meta.get("output_tokens"))
        if inp is not None or out is not None:
            return inp or 0, out or 0

    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, Mapping):
        token_usage = response_meta.get("token_usage")
        if isinstance(token_usage, Mapping):
            inp = _non_negative_int(token_usage.get("prompt_tokens"))
            out = _non_negative_int(token_usage.get("completion_tokens"))
            if inp is not None or out is not None:
                return inp or 0, out or 0

        genai_usage = response_meta.get("usage_metadata")
        if isinstance(genai_usage, Mapping):
            inp = _non_negative_int(genai_usage.get("prompt_token_count"))
            out = _non_negative_int(genai_usage.get("candidates_token_count"))
            if inp is not None or out is not None:
                return inp or 0, out or 0

    return 0, 0


def sum_token_usage(messages: Sequence[Any]) -> tuple[int, int]:
    """Sum (input_tokens, output_tokens) across a sequence of LLM messages."""
    total_in = 0
    total_out = 0
    for msg in messages:
        inp, out = extract_token_usage(msg)
        total_in += inp
        total_out += out
    return total_in, total_out


def build_stage_usage(
    *,
    stage: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_s: float,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    fallback_pricing: ModelPricing | None = None,
) -> StageUsage:
    """Build a StageUsage record with computed USD cost."""
    cost_usd, estimated = estimate_cost_usd(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        pricing_table=pricing_table,
        fallback_pricing=fallback_pricing,
    )
    return StageUsage(
        stage=stage,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=round(max(0.0, latency_s), 3),
        cost_usd=cost_usd,
        cost_estimated=estimated,
    )


class StageMeter:
    """Accumulates tokens and wall-clock latency across multi-turn stage calls."""

    def __init__(self, *, stage: str, model: str) -> None:
        cleaned_stage = stage.strip()
        cleaned_model = model.strip()
        if not cleaned_stage or not cleaned_model:
            raise ValueError("stage and model must be non-empty")
        self._stage = cleaned_stage
        self._model = cleaned_model
        self._started = time.monotonic()
        self._input_tokens = 0
        self._output_tokens = 0

    def record_message(self, message: Any) -> None:
        """Add token counts from one LLM response message."""
        inp, out = extract_token_usage(message)
        self._input_tokens += inp
        self._output_tokens += out

    def record_tokens(self, *, input_tokens: int, output_tokens: int) -> None:
        """Manually add non-negative token counts."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("input_tokens and output_tokens must be non-negative")
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens

    def current_cost_usd(
        self,
        *,
        pricing_table: Mapping[str, ModelPricing] | None = None,
        fallback_pricing: ModelPricing | None = None,
    ) -> float:
        """Return cumulative USD cost accrued so far in this stage."""
        cost_usd, _ = estimate_cost_usd(
            model=self._model,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            pricing_table=pricing_table,
            fallback_pricing=fallback_pricing,
        )
        return cost_usd

    def finish(
        self,
        *,
        pricing_table: Mapping[str, ModelPricing] | None = None,
        fallback_pricing: ModelPricing | None = None,
    ) -> StageUsage:
        """Finalize elapsed latency and return a StageUsage snapshot."""
        elapsed = time.monotonic() - self._started
        return build_stage_usage(
            stage=self._stage,
            model=self._model,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            latency_s=elapsed,
            pricing_table=pricing_table,
            fallback_pricing=fallback_pricing,
        )


def append_stage_usage(
    report: RunCostReport | None,
    entry: StageUsage,
) -> RunCostReport:
    """Return a new RunCostReport with entry appended (immutable copy)."""
    existing = list(report.entries) if report is not None else []
    existing.append(entry)
    return RunCostReport(entries=existing)


def merge_cost_reports(reports: Sequence[RunCostReport | None]) -> RunCostReport:
    """Combine multiple RunCostReports in order (useful after parallel fan-in)."""
    entries: list[StageUsage] = []
    for report in reports:
        if report is not None:
            entries.extend(report.entries)
    return RunCostReport(entries=entries)


def is_cost_budget_exceeded(
    report: RunCostReport | None,
    max_issue_cost_usd: float,
) -> bool:
    """Fail-closed check returning True once cumulative USD cost hits the cap."""
    if max_issue_cost_usd <= 0.0:
        raise ValueError("max_issue_cost_usd must be positive")
    if report is None:
        return False
    return report.total_cost_usd >= max_issue_cost_usd


def format_cost_markdown(report: RunCostReport | None) -> str:
    """Render a per-issue LLMOps usage and cost audit table for PR descriptions."""
    if report is None or not report.entries:
        return "_No LLM usage recorded._"

    lines = [
        "| Stage | Model | Input Tokens | Output Tokens | Latency | Cost (USD) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    any_estimated = False
    for entry in report.entries:
        stage = entry.stage.replace("|", "\\|")
        model = entry.model.replace("|", "\\|")
        suffix = "*" if entry.cost_estimated else ""
        if entry.cost_estimated:
            any_estimated = True
        lines.append(
            f"| `{stage}` | `{model}` | {entry.input_tokens:,} | "
            f"{entry.output_tokens:,} | {entry.latency_s:.1f}s | "
            f"${entry.cost_usd:.4f}{suffix} |"
        )

    total_suffix = "*" if any_estimated else ""
    lines.append(
        f"| **Total** | | **{report.total_input_tokens:,}** | "
        f"**{report.total_output_tokens:,}** | **{report.total_latency_s:.1f}s** | "
        f"**${report.total_cost_usd:.4f}{total_suffix}** |"
    )
    if any_estimated:
        lines.append(
            "\n_*One or more stages used an unpriced/local model or fallback estimate._"
        )
    return "\n".join(lines)


def append_run_audit_log(
    log_path: Path,
    *,
    repo: str,
    issue_number: int,
    status: str,
    rework_iterations: int,
    cost_report: RunCostReport | None,
    thread_id: str | None = None,
    issue_author: str | None = None,
    trigger_actor: str | None = None,
    trigger_label: str | None = None,
    policy_hash: str | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    spec_hash: str | None = None,
    spec_approved_by: str | None = None,
    spec_auto_approved: bool | None = None,
    gate_report: GateReport | None = None,
    synthesized_review: SynthesizedReview | None = None,
    reviewers_run: Sequence[str] = (),
    risk_decision: RiskDecision | None = None,
    hitl_approved_by: str | None = None,
    pr_number: int | None = None,
    pr_url: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Append one structured JSONL provenance & telemetry record for an issue run."""
    if issue_number < 1:
        raise ValueError("issue_number must be at least 1")
    report = cost_report if cost_report is not None else RunCostReport()
    gate_checks = (
        [
            {
                "command": check.command,
                "exit_code": check.exit_code,
                "timed_out": check.timed_out,
                "passed": check.passed,
                "duration_s": check.duration_s,
            }
            for check in gate_report.checks
        ]
        if gate_report is not None
        else []
    )
    record: dict[str, Any] = {
        "record_type": "run",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "thread_id": thread_id,
        "repo": repo,
        "issue_number": issue_number,
        "issue_author": issue_author,
        "trigger_actor": trigger_actor,
        "trigger_label": trigger_label,
        "policy_hash": policy_hash,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "spec_hash": spec_hash,
        "spec_approved_by": spec_approved_by,
        "spec_auto_approved": spec_auto_approved,
        "gate_passed": gate_report.passed if gate_report is not None else None,
        "gate_checks": gate_checks,
        "review_blocking_count": (
            len(synthesized_review.blocking_findings)
            if synthesized_review is not None
            else None
        ),
        "review_non_blocking_count": (
            len(synthesized_review.non_blocking_findings)
            if synthesized_review is not None
            else None
        ),
        "reviewers_run": list(reviewers_run),
        "risk_tier": risk_decision.tier if risk_decision is not None else None,
        "risk_decided_by": (
            risk_decision.decided_by if risk_decision is not None else None
        ),
        "risk_reasons": (
            list(risk_decision.reasons) if risk_decision is not None else []
        ),
        "auto_merge_eligible": (
            risk_decision.auto_merge_eligible if risk_decision is not None else None
        ),
        "hitl_approved_by": hitl_approved_by,
        "pr_number": pr_number,
        "pr_url": pr_url,
        "dry_run": bool(dry_run),
        "status": status,
        "rework_iterations": rework_iterations,
        "cost_usd": report.total_cost_usd,
        "total_cost_usd": report.total_cost_usd,
        "total_input_tokens": report.total_input_tokens,
        "total_output_tokens": report.total_output_tokens,
        "total_latency_s": report.total_latency_s,
        "stages": [entry.model_dump() for entry in report.entries],
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def append_outcome_record(
    log_path: Path,
    *,
    repo: str,
    pr_number: int,
    pr_url: str,
    outcome: OutcomeStatus,
    thread_id: str | None = None,
    issue_number: int | None = None,
    merged_at: str | None = None,
    merge_commit_sha: str | None = None,
    time_to_merge_s: float | None = None,
) -> dict[str, Any]:
    """Append an observed GitHub PR outcome record to the append-only ledger."""
    if pr_number < 1:
        raise ValueError("pr_number must be at least 1")
    record: dict[str, Any] = {
        "record_type": "outcome",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "thread_id": thread_id,
        "repo": repo,
        "issue_number": issue_number,
        "pr_number": pr_number,
        "pr_url": pr_url,
        "outcome": outcome,
        "merged_at": merged_at,
        "merge_commit_sha": merge_commit_sha,
        "time_to_merge_s": (
            round(max(0.0, time_to_merge_s), 3) if time_to_merge_s is not None else None
        ),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def load_ledger_records(log_path: Path) -> list[dict[str, Any]]:
    """Load all JSONL records from the provenance ledger (empty list if absent)."""
    if not log_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            if "record_type" not in parsed:
                parsed["record_type"] = "run"
            records.append(parsed)
    return records


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def detect_pr_outcome(
    pr_status: PullRequestStatus,
    *,
    branch_commits: Sequence[Mapping[str, str]] = (),
) -> OutcomeStatus:
    """Classify live GitHub PR status into open/merged/closed_unmerged/reverted."""
    if pr_status.merged or pr_status.merged_at:
        merge_sha = (pr_status.merge_commit_sha or "").strip().lower()
        pr_marker = f"(#{pr_status.number})"
        for commit in branch_commits:
            msg = str(commit.get("message", ""))
            msg_lower = msg.lower()
            if merge_sha and f"this reverts commit {merge_sha}" in msg_lower:
                return "reverted"
            first_line = msg.splitlines()[0].strip() if msg else ""
            if first_line.lower().startswith("revert ") and pr_marker in first_line:
                return "reverted"
        return "merged"
    if pr_status.state.lower() == "closed":
        return "closed_unmerged"
    return "open"


@dataclass(frozen=True, slots=True)
class OutcomeEconomics:
    """Aggregated delivery economics computed across the append-only ledger."""

    repo: str | None
    total_runs: int
    prs_opened: int
    merged_count: int
    closed_unmerged_count: int
    reverted_count: int
    open_count: int
    total_cost_usd: float
    mean_rework_iterations: float
    merge_rate_of_resolved: float | None
    merge_rate_of_runs: float | None
    cost_per_merged_pr_usd: float | None
    mean_time_to_merge_s: float | None
    reconciled_new_outcomes: int = 0
    excluded_dry_runs: int = 0


def compute_outcome_economics(
    records: Sequence[Mapping[str, Any]],
    *,
    repo: str | None = None,
    reconciled_new_outcomes: int = 0,
    include_dry_runs: bool = False,
) -> OutcomeEconomics:
    """Compute true merge rate, mean rework, and USD cost per merged PR."""
    all_repo_runs = [
        row
        for row in records
        if row.get("record_type", "run") == "run"
        and (repo is None or row.get("repo") == repo)
    ]
    if include_dry_runs:
        run_rows = all_repo_runs
        excluded_dry_runs = 0
    else:
        run_rows = [row for row in all_repo_runs if row.get("dry_run") is not True]
        excluded_dry_runs = len(all_repo_runs) - len(run_rows)

    outcome_rows = [
        row
        for row in records
        if row.get("record_type") == "outcome"
        and (repo is None or row.get("repo") == repo)
    ]

    total_runs = len(run_rows)
    total_cost = round(
        sum(
            float(row.get("cost_usd", row.get("total_cost_usd", 0.0)) or 0.0)
            for row in run_rows
        ),
        6,
    )
    mean_rework = (
        round(
            sum(int(row.get("rework_iterations", 0) or 0) for row in run_rows)
            / total_runs,
            2,
        )
        if total_runs
        else 0.0
    )

    pr_keys: set[tuple[str, int]] = set()
    for row in run_rows:
        pr_num = row.get("pr_number")
        row_repo = str(row.get("repo") or "")
        if isinstance(pr_num, int) and pr_num >= 1 and row_repo:
            pr_keys.add((row_repo, pr_num))

    latest_outcome: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in outcome_rows:
        pr_num = row.get("pr_number")
        row_repo = str(row.get("repo") or "")
        if isinstance(pr_num, int) and pr_num >= 1 and row_repo:
            latest_outcome[(row_repo, pr_num)] = row
            pr_keys.add((row_repo, pr_num))

    merged_count = 0
    closed_unmerged_count = 0
    reverted_count = 0
    open_count = 0
    merge_durations: list[float] = []

    for key in sorted(pr_keys):
        latest = latest_outcome.get(key)
        status = str(latest.get("outcome", "open")) if latest is not None else "open"
        if status == "merged":
            merged_count += 1
            ttm = latest.get("time_to_merge_s") if latest is not None else None
            if isinstance(ttm, (int, float)) and not isinstance(ttm, bool):
                merge_durations.append(float(ttm))
        elif status == "closed_unmerged":
            closed_unmerged_count += 1
        elif status == "reverted":
            reverted_count += 1
        else:
            open_count += 1

    resolved = merged_count + closed_unmerged_count + reverted_count
    merge_rate_resolved = round(merged_count / resolved, 4) if resolved > 0 else None
    merge_rate_runs = round(merged_count / total_runs, 4) if total_runs > 0 else None
    cost_per_merged = round(total_cost / merged_count, 6) if merged_count > 0 else None
    mean_ttm = (
        round(sum(merge_durations) / len(merge_durations), 1)
        if merge_durations
        else None
    )

    return OutcomeEconomics(
        repo=repo,
        total_runs=total_runs,
        prs_opened=len(pr_keys),
        merged_count=merged_count,
        closed_unmerged_count=closed_unmerged_count,
        reverted_count=reverted_count,
        open_count=open_count,
        total_cost_usd=total_cost,
        mean_rework_iterations=mean_rework,
        merge_rate_of_resolved=merge_rate_resolved,
        merge_rate_of_runs=merge_rate_runs,
        cost_per_merged_pr_usd=cost_per_merged,
        mean_time_to_merge_s=mean_ttm,
        reconciled_new_outcomes=reconciled_new_outcomes,
        excluded_dry_runs=excluded_dry_runs,
    )


DEFAULT_REVERT_WINDOW_DAYS = 30


def reconcile_ledger(
    log_path: Path,
    *,
    repo: str,
    default_branch: str,
    github_client: Any,
    revert_window_days: int = DEFAULT_REVERT_WINDOW_DAYS,
    include_dry_runs: bool = False,
    now_utc: datetime | None = None,
) -> OutcomeEconomics:
    """Query GitHub for PR outcomes, append changed states, and compute economics.

    Settled PRs (`closed_unmerged`, `reverted`, or `merged` older than
    `revert_window_days`) require zero GitHub API calls. Already-merged PRs inside
    the revert window reuse their immutable ledger metadata (`merged_at`,
    `merge_commit_sha`) instead of re-querying `GET /pulls/{n}`.
    """
    if revert_window_days < 0:
        raise ValueError("revert_window_days must be non-negative")

    records = load_ledger_records(log_path)
    effective_now = now_utc if now_utc is not None else datetime.now(UTC)
    revert_cutoff = effective_now - timedelta(days=revert_window_days)

    pr_meta: dict[int, dict[str, Any]] = {}
    for row in records:
        if row.get("record_type", "run") != "run" or row.get("repo") != repo:
            continue
        if not include_dry_runs and row.get("dry_run") is True:
            continue
        pr_num = row.get("pr_number")
        if not isinstance(pr_num, int) or pr_num < 1:
            continue
        existing = pr_meta.get(pr_num)
        if existing is None:
            pr_meta[pr_num] = {
                "first_timestamp": row.get("timestamp_utc"),
                "thread_id": row.get("thread_id"),
                "issue_number": row.get("issue_number"),
                "pr_url": row.get("pr_url") or "",
            }
        else:
            existing["thread_id"] = row.get("thread_id") or existing["thread_id"]
            existing["pr_url"] = row.get("pr_url") or existing["pr_url"]

    latest_outcome_rows: dict[int, Mapping[str, Any]] = {}
    for row in records:
        if row.get("record_type") != "outcome" or row.get("repo") != repo:
            continue
        pr_num = row.get("pr_number")
        outcome = row.get("outcome")
        if isinstance(pr_num, int) and isinstance(outcome, str):
            latest_outcome_rows[pr_num] = row

    live_statuses: dict[int, PullRequestStatus] = {}
    earliest_merged_at: str | None = None

    def _track_revert_window(merged_at_str: str | None) -> bool:
        nonlocal earliest_merged_at
        if revert_window_days == 0 or not merged_at_str:
            return False
        merged_dt = _parse_iso_timestamp(merged_at_str)
        if merged_dt is not None and merged_dt < revert_cutoff:
            return False
        if earliest_merged_at is None or merged_at_str < earliest_merged_at:
            earliest_merged_at = merged_at_str
        return True

    for pr_num in sorted(pr_meta):
        latest_row = latest_outcome_rows.get(pr_num)
        latest_status = (
            str(latest_row.get("outcome")) if latest_row is not None else None
        )
        if latest_status in {"closed_unmerged", "reverted"}:
            continue

        if latest_status == "merged" and latest_row is not None:
            recorded_merged_at = latest_row.get("merged_at")
            merged_at_str = (
                recorded_merged_at if isinstance(recorded_merged_at, str) else None
            )
            if not _track_revert_window(merged_at_str):
                # Older than revert_window_days (or revert check disabled): 0 API calls
                continue
            # Reuse immutable merge metadata from ledger instead of GET /pulls/{n}
            live_statuses[pr_num] = PullRequestStatus(
                number=pr_num,
                url=(
                    str(latest_row.get("pr_url") or "")
                    or str(pr_meta[pr_num].get("pr_url") or "")
                    or f"https://github.com/{repo}/pull/{pr_num}"
                ),
                state="closed",
                merged=True,
                merged_at=merged_at_str,
                merge_commit_sha=(
                    str(latest_row["merge_commit_sha"])
                    if isinstance(latest_row.get("merge_commit_sha"), str)
                    else None
                ),
            )
            continue

        pr_status: PullRequestStatus = github_client.get_pull_request(pr_num)
        live_statuses[pr_num] = pr_status
        if pr_status.merged_at:
            _track_revert_window(pr_status.merged_at)

    branch_commits: list[dict[str, str]] = []
    if earliest_merged_at is not None:
        list_commits = getattr(github_client, "list_branch_commits", None)
        if callable(list_commits):
            with suppress(Exception):
                branch_commits = list_commits(default_branch, since=earliest_merged_at)

    new_outcomes = 0
    for pr_num, pr_status in live_statuses.items():
        observed = detect_pr_outcome(pr_status, branch_commits=branch_commits)
        latest_row = latest_outcome_rows.get(pr_num)
        if latest_row is not None and latest_row.get("outcome") == observed:
            continue

        meta = pr_meta[pr_num]
        ttm_s: float | None = None
        if observed in {"merged", "reverted"}:
            started_dt = _parse_iso_timestamp(meta.get("first_timestamp"))
            merged_dt = _parse_iso_timestamp(pr_status.merged_at)
            if started_dt is not None and merged_dt is not None:
                ttm_s = max(0.0, (merged_dt - started_dt).total_seconds())

        appended = append_outcome_record(
            log_path,
            repo=repo,
            pr_number=pr_num,
            pr_url=pr_status.url or meta.get("pr_url") or "",
            outcome=observed,
            thread_id=meta.get("thread_id"),
            issue_number=meta.get("issue_number"),
            merged_at=pr_status.merged_at,
            merge_commit_sha=pr_status.merge_commit_sha,
            time_to_merge_s=ttm_s,
        )
        records.append(appended)
        new_outcomes += 1

    return compute_outcome_economics(
        records,
        repo=repo,
        reconciled_new_outcomes=new_outcomes,
        include_dry_runs=include_dry_runs,
    )


def format_economics_table(summary: OutcomeEconomics) -> str:
    """Render an outcome-economics summary table for `factory reconcile`."""
    header = (
        f"Outcome Economics ({summary.repo})"
        if summary.repo
        else "Outcome Economics (All Repositories)"
    )
    resolved_rate = (
        f"{summary.merge_rate_of_resolved * 100:.1f}%"
        if summary.merge_rate_of_resolved is not None
        else "N/A"
    )
    run_rate = (
        f"{summary.merge_rate_of_runs * 100:.1f}%"
        if summary.merge_rate_of_runs is not None
        else "N/A"
    )
    cost_per_merged = (
        f"${summary.cost_per_merged_pr_usd:.4f}"
        if summary.cost_per_merged_pr_usd is not None
        else "N/A"
    )
    mean_ttm = (
        f"{summary.mean_time_to_merge_s:.1f}s"
        if summary.mean_time_to_merge_s is not None
        else "N/A"
    )
    lines = [
        header,
        "-" * len(header),
        f"Total runs:              {summary.total_runs}",
        f"PRs tracked:             {summary.prs_opened}",
        f"  Merged:                {summary.merged_count}",
        f"  Closed (unmerged):     {summary.closed_unmerged_count}",
        f"  Reverted:              {summary.reverted_count}",
        f"  Still open:            {summary.open_count}",
        f"Merge rate (resolved):   {resolved_rate}",
        f"Merge rate (all runs):   {run_rate}",
        f"Mean rework iterations:  {summary.mean_rework_iterations:.2f}",
        f"Mean time-to-merge:      {mean_ttm}",
        f"Total spend (all runs):  ${summary.total_cost_usd:.4f}",
        f"Cost per merged PR:      {cost_per_merged}",
        f"New outcomes appended:   {summary.reconciled_new_outcomes}",
    ]
    if summary.excluded_dry_runs > 0:
        lines.append(f"Dry runs excluded:       {summary.excluded_dry_runs}")
    return "\n".join(lines)
