"""Slice 3 LangGraph StateGraph orchestrator.

Wires Stage 1 (Authorized Intake) -> Stage 2 (Spec-Writer + interrupt() sign-off)
-> Stage 3 (Worktree + Docker Builder) -> Stage 3.5 (Hard Deterministic Gate)
-> Stage 4 (Parallel Security, Code Quality & Conditional Playwright UI/UX Reviewers
   + Review Synthesizer with retry & USD cost caps)
-> Stage 5 (Fail-Closed Deterministic Risk Policy -> Escalate-Only Approver Agent
   -> LOW RISK Auto-Merge PR OR HIGH RISK PR + durable interrupt() HITL Gateway).
"""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from software_factory.agents.approver import ApproverChatModel, run_approver_agent
from software_factory.agents.builder import BuilderChatModel, BuilderError, run_builder
from software_factory.agents.reviewers import (
    ReviewChatModel,
    ReviewerError,
    format_review_markdown,
    run_code_quality_reviewer,
    run_review_synthesizer,
    run_security_reviewer,
    run_ui_ux_reviewer,
)
from software_factory.agents.spec_writer import (
    SpecChatModel,
    SpecWriterError,
    format_clarification_comment,
    format_spec_markdown,
    run_spec_writer,
)
from software_factory.config import RepoPolicyConfig
from software_factory.deterministic_gate import (
    format_gate_markdown,
    run_deterministic_gate,
)
from software_factory.github_client import (
    GitHubClient,
    GitHubClientError,
    IntakeRejectedError,
    MergeMethod,
    fetch_authorized_issue,
)
from software_factory.observability import (
    append_stage_usage,
    format_cost_markdown,
    is_cost_budget_exceeded,
)
from software_factory.risk_policy import (
    compute_diff_stats,
    evaluate_deterministic_risk,
    format_risk_markdown,
)
from software_factory.sandbox import CommandRunner, SandboxError, WorktreeManager
from software_factory.state import (
    FactoryState,
    GateReport,
    IssueInput,
    ReviewerKind,
    RiskDecision,
    RunCostReport,
    SpecDocument,
    StageUsage,
    SynthesizedReview,
    VisualProbeReport,
)
from software_factory.visual_probe import VisualProbe, should_run_ui_review

_MAX_COMMIT_SUBJECT_LEN = 72
HIGH_RISK_LABEL = "needs-human-approval"
HIGH_RISK_APPROVED_LABEL = "human-approved"
REJECTED_LABEL = "rejected"

ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("software_factory.state", "IssueInput"),
    ("software_factory.state", "SpecDocument"),
    ("software_factory.state", "CommandResult"),
    ("software_factory.state", "GateReport"),
    ("software_factory.state", "PullRequestResult"),
    ("software_factory.state", "PullRequestStatus"),
    ("software_factory.state", "ReviewFinding"),
    ("software_factory.state", "ReviewerOutput"),
    ("software_factory.state", "SynthesizedReview"),
    ("software_factory.state", "VisualScreenshot"),
    ("software_factory.state", "VisualProbeReport"),
    ("software_factory.state", "StageUsage"),
    ("software_factory.state", "RunCostReport"),
    ("software_factory.state", "RiskDecision"),
)


def compute_spec_hash(spec: SpecDocument) -> str:
    """Return canonical SHA-256 hex digest of a SpecDocument."""
    canonical = json.dumps(
        spec.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_policy_hash(policy: RepoPolicyConfig) -> str:
    """Return canonical SHA-256 hex digest of a RepoPolicyConfig."""
    canonical = json.dumps(
        policy.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_rel_path(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def build_checkpoint_serializer() -> JsonPlusSerializer:
    """Return a serializer explicitly allow-listing FactoryState Pydantic models."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


def build_memory_checkpointer() -> InMemorySaver:
    """Return an InMemorySaver configured with FactoryState's explicit allow-list."""
    return InMemorySaver(serde=build_checkpoint_serializer())


@contextmanager
def open_sqlite_checkpointer(db_path: Path) -> Iterator[SqliteSaver]:
    """Open a thread-safe durable SqliteSaver and close its connection cleanly."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Parallel Stage 4 supersteps execute across worker threads in LangGraph.
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn, serde=build_checkpoint_serializer())
        saver.setup()
        yield saver
    finally:
        conn.close()


@dataclass(slots=True)
class FactoryDependencies:
    """Injected host-side dependencies (never serialized into LangGraph checkpoints)."""

    policy: RepoPolicyConfig
    github_client: GitHubClient
    worktree_manager: WorktreeManager
    command_runner: CommandRunner
    spec_model: SpecChatModel
    builder_model: BuilderChatModel
    review_model: ReviewChatModel | None = None
    approver_model: ApproverChatModel | None = None
    visual_probe: VisualProbe | None = None
    model_name: str = "unknown"
    spec_model_name: str | None = None
    builder_model_name: str | None = None
    review_model_name: str | None = None
    approver_model_name: str | None = None
    progress_fn: Callable[[str], None] | None = None
    trace_path: Path | None = None
    github_token: str = ""
    base_ref: str = "HEAD"
    merge_method: MergeMethod = "SQUASH"
    dry_run: bool = False


def _commit_subject(prefix: str, issue: IssueInput) -> str:
    raw = f"{prefix}: issue #{issue.number} - {issue.title}".strip()
    if len(raw) <= _MAX_COMMIT_SUBJECT_LEN:
        return raw
    return raw[: _MAX_COMMIT_SUBJECT_LEN - 3].rstrip() + "..."


def _active_reviewer_kinds(state: FactoryState) -> list[ReviewerKind]:
    kinds: list[ReviewerKind] = []
    if state.get("security_review") is not None:
        kinds.append("security")
    if state.get("code_quality_review") is not None:
        kinds.append("code_quality")
    if state.get("ui_ux_review") is not None:
        kinds.append("ui_ux")
    return kinds


def format_pr_body(
    *,
    issue: IssueInput,
    spec: SpecDocument,
    gate_report: GateReport | None,
    builder_notes: str,
    rework_iterations: int,
    synthesized_review: SynthesizedReview | None = None,
    reviewers_run: list[ReviewerKind] | None = None,
    risk_decision: RiskDecision | None = None,
    diff: str = "",
    cost_report: RunCostReport | None = None,
    policy_hash: str = "",
    base_sha: str = "",
    spec_hash: str = "",
    head_sha: str = "",
    escalated: bool = False,
    escalation_reason: str = "",
) -> str:
    """Render an auditable PR description summarizing Stages 2–5 & LLMOps cost."""
    sections: list[str] = [
        f"Closes #{issue.number}" if not escalated else f"Relates to #{issue.number}",
    ]

    if escalated:
        banner = (
            "> [!WARNING]\n"
            "> **Escalated for Human Review:** Autonomous verification did not "
            "converge within configured budgets."
        )
        if escalation_reason:
            banner += f"\n> **Reason:** {escalation_reason}"
        sections.append(banner)
    elif risk_decision is not None and risk_decision.tier == "high":
        sections.append(
            "> [!CAUTION]\n"
            "> **HIGH RISK — Human Sign-Off Required:** Auto-merge is disabled. "
            "Review the risk governance section below before merging."
        )

    sections.append(format_spec_markdown(spec))

    if builder_notes.strip():
        sections.append(f"### Builder Notes\n\n{builder_notes.strip()}")

    gate_md = (
        format_gate_markdown(gate_report)
        if gate_report is not None
        else "_Deterministic gate was not executed._"
    )
    sections.append(
        f"### Stage 3.5 Deterministic Gate (rework iterations: {rework_iterations})\n\n"
        f"{gate_md}"
    )

    if escalated and gate_report is not None and not gate_report.passed:
        sections.append(
            f"### Unresolved Gate Failures\n\n{gate_report.failure_summary()}"
        )

    review_md = format_review_markdown(
        synthesized_review,
        reviewers_run=reviewers_run or [],
    )
    sections.append(f"### Stage 4 Multi-Agent Review\n\n{review_md}")

    if risk_decision is not None:
        stats = compute_diff_stats(diff) if diff.strip() else None
        risk_md = format_risk_markdown(risk_decision, diff_stats=stats)
        sections.append(f"### Stage 5 Risk Governance\n\n{risk_md}")

    provenance_rows: list[str] = []
    if base_sha:
        provenance_rows.append(f"- **Base SHA:** `{base_sha}`")
    if head_sha:
        provenance_rows.append(f"- **Head SHA:** `{head_sha}`")
    if spec_hash:
        provenance_rows.append(f"- **Spec Hash (SHA-256):** `{spec_hash}`")
    if policy_hash:
        provenance_rows.append(f"- **Policy Hash (SHA-256):** `{policy_hash}`")
    if provenance_rows:
        sections.append("### Governance Provenance\n\n" + "\n".join(provenance_rows))

    sections.append(f"### LLMOps Usage & Cost\n\n{format_cost_markdown(cost_report)}")

    return "\n\n".join(sections)


def _is_approved(decision: Any) -> bool:
    """Interpret human resume payload fail-closed (only explicit True approves)."""
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, dict):
        return decision.get("approved") is True
    return False


def _is_auto_approved(decision: Any) -> bool:
    """Return True if a spec approval payload was auto-approved without human review."""
    return isinstance(decision, dict) and decision.get("auto_approved") is True


def _extract_decision_actor(decision: Any) -> str:
    if isinstance(decision, dict):
        actor = decision.get("actor")
        if isinstance(actor, str):
            return actor.strip()
    return ""


def _extract_decision_reason(decision: Any) -> str:
    if isinstance(decision, dict):
        reason = decision.get("reason")
        if isinstance(reason, str):
            return reason.strip()
    return ""


def build_factory_graph(
    deps: FactoryDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the full Slice 3 LangGraph workflow (Stages 1–5)."""
    active_checkpointer: BaseCheckpointSaver[Any] = (
        checkpointer if checkpointer is not None else build_memory_checkpointer()
    )
    active_review_model: ReviewChatModel = (
        deps.review_model if deps.review_model is not None else deps.spec_model
    )
    active_approver_model: ApproverChatModel = (
        deps.approver_model if deps.approver_model is not None else active_review_model
    )
    spec_model_name = deps.spec_model_name or deps.model_name
    builder_model_name = deps.builder_model_name or deps.model_name
    review_model_name = deps.review_model_name or deps.model_name
    approver_model_name = deps.approver_model_name or review_model_name

    # --- Stage 1 & 2 Nodes ---

    def intake_node(state: FactoryState) -> dict[str, Any]:
        issue_number = state.get("issue_number")
        if (
            isinstance(issue_number, bool)
            or not isinstance(issue_number, int)
            or issue_number < 1
        ):
            return {
                "status": "rejected",
                "error": "issue_number must be a positive integer.",
            }

        try:
            issue = fetch_authorized_issue(
                deps.github_client,
                issue_number,
                deps.policy.intake,
            )
        except IntakeRejectedError as exc:
            return {"status": "rejected", "error": str(exc)}
        except GitHubClientError as exc:
            return {"status": "escalated", "error": str(exc)}

        return {
            "issue": issue,
            "rework_iteration": 0,
            "status": "intake",
        }

    def spec_writer_node(state: FactoryState) -> dict[str, Any]:
        issue = state["issue"]
        usage_box: list[StageUsage] = []
        try:
            base_repo = deps.worktree_manager.ensure_base_clone(
                deps.policy.clone_url,
                default_branch=deps.policy.default_branch,
            )
            base_sha = deps.worktree_manager.get_head_sha(base_repo)
            spec = run_spec_writer(
                issue=issue,
                repo_root=base_repo,
                model=deps.spec_model,
                model_name=spec_model_name,
                usage_out=usage_box,
            )
        except (SandboxError, SpecWriterError) as exc:
            return {"status": "escalated", "error": str(exc)}

        update: dict[str, Any] = {
            "spec": spec,
            "base_sha": base_sha,
            "spec_hash": compute_spec_hash(spec),
            "policy_hash": compute_policy_hash(deps.policy),
        }
        if usage_box:
            update["cost_report"] = RunCostReport(entries=usage_box)
        return update

    def post_clarification_node(state: FactoryState) -> dict[str, Any]:
        issue = state["issue"]
        spec = state["spec"]
        comment = format_clarification_comment(issue, spec)

        if not deps.dry_run:
            try:
                deps.github_client.post_issue_comment(issue.number, comment)
            except GitHubClientError as exc:
                return {"status": "escalated", "error": str(exc)}

        return {"status": "needs_clarification"}

    def spec_approval_node(state: FactoryState) -> dict[str, Any]:
        """Optional Stage 2 HITL sign-off gate using LangGraph interrupt()."""
        if not deps.policy.intake.require_spec_approval:
            return {
                "spec_approved": True,
                "spec_auto_approved": True,
                "spec_approved_by": "auto",
            }

        issue = state["issue"]
        spec = state["spec"]
        decision = interrupt(
            {
                "kind": "spec_approval",
                "issue_number": issue.number,
                "issue_title": issue.title,
                "requested_dependencies": list(spec.requested_dependencies),
                "spec_hash": state.get("spec_hash", ""),
                "policy_hash": state.get("policy_hash", ""),
                "base_sha": state.get("base_sha", ""),
                "spec_markdown": format_spec_markdown(spec),
            }
        )

        actor = _extract_decision_actor(decision)
        if _is_approved(decision):
            auto = _is_auto_approved(decision)
            if auto and spec.requested_dependencies:
                return {
                    "spec_approved": False,
                    "spec_auto_approved": True,
                    "spec_approved_by": actor or "auto",
                    "status": "rejected",
                    "error": (
                        "Specifications requesting new dependencies require explicit "
                        "human sign-off and cannot be auto-approved."
                    ),
                }
            return {
                "spec_approved": True,
                "spec_auto_approved": auto,
                "spec_approved_by": actor or ("auto" if auto else "human"),
            }

        return {
            "spec_approved": False,
            "spec_auto_approved": False,
            "spec_approved_by": actor or "human",
            "status": "rejected",
            "error": "Specification rejected during human sign-off.",
        }

    # --- Stage 3 & 3.5 Nodes ---

    def setup_worktree_node(
        state: FactoryState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        issue = state["issue"]
        spec = state["spec"]
        prev_base_sha = state.get("base_sha", "")
        recorded_policy_hash = state.get("policy_hash", "")
        current_policy_hash = compute_policy_hash(deps.policy)
        if recorded_policy_hash and current_policy_hash != recorded_policy_hash:
            return {
                "status": "escalated",
                "error": (
                    "Policy drift detected while paused at Stage 2 spec approval "
                    f"(recorded {recorded_policy_hash[:12]}, current "
                    f"{current_policy_hash[:12]}). Re-run against the updated policy."
                ),
            }
        configurable = (
            config.get("configurable", {}) if isinstance(config, dict) else {}
        )
        raw_tid = configurable.get("thread_id")
        thread_id = (
            str(raw_tid).strip()
            if isinstance(raw_tid, str) and raw_tid.strip()
            else None
        )
        try:
            base_repo = deps.worktree_manager.ensure_base_clone(
                deps.policy.clone_url,
                default_branch=deps.policy.default_branch,
            )
            current_base_sha = deps.worktree_manager.get_head_sha(base_repo)
            if prev_base_sha and prev_base_sha != current_base_sha:
                changed_on_base = deps.worktree_manager.get_changed_files_between(
                    base_repo,
                    prev_base_sha,
                    current_base_sha,
                )
                affected_set = {
                    _normalize_rel_path(path)
                    for path in spec.affected_files
                    if path.strip()
                }
                drifted = sorted(set(changed_on_base) & affected_set)
                if drifted:
                    joined = ", ".join(drifted)
                    return {
                        "base_sha": current_base_sha,
                        "status": "escalated",
                        "error": (
                            "Base branch moved on spec affected_files while paused "
                            f"({prev_base_sha[:12]}..{current_base_sha[:12]}): "
                            f"{joined}. Re-run spec generation against latest base."
                        ),
                    }

            worktree = deps.worktree_manager.create_worktree(
                issue.number,
                issue.title,
                base_ref=deps.base_ref,
                thread_id=thread_id,
            )
        except SandboxError as exc:
            return {"status": "escalated", "error": str(exc)}

        return {
            "branch_name": worktree.branch,
            "worktree_path": str(worktree.path),
            "base_sha": current_base_sha,
            "status": "building",
        }

    def builder_node(state: FactoryState) -> dict[str, Any]:
        issue = state["issue"]
        spec = state["spec"]
        worktree_path = Path(state["worktree_path"])

        feedback: str | None = None
        if state.get("status") == "review_failed":
            synthesized = state.get("synthesized_review")
            if synthesized is not None and synthesized.has_blocking:
                feedback = synthesized.rework_feedback()
        else:
            gate_report = state.get("gate_report")
            if gate_report is not None and not gate_report.passed:
                feedback = gate_report.failure_summary()
            elif state.get("builder_hit_step_limit"):
                feedback = (
                    "The previous Builder run hit max_steps before completing "
                    "cleanly. Inspect the current worktree, complete all remaining "
                    "acceptance criteria and tests from the spec, run verification "
                    "checks, and stop calling tools once finished."
                )

        approved_dependencies = list(deps.policy.sandbox.allowed_dependencies)
        if (
            state.get("spec_approved") is True
            and not state.get("spec_auto_approved", False)
            and spec.requested_dependencies
        ):
            approved_dependencies.extend(spec.requested_dependencies)

        cost_report = state.get("cost_report")
        spent_so_far = cost_report.total_cost_usd if cost_report is not None else 0.0
        remaining_budget = deps.policy.budgets.max_issue_cost_usd - spent_so_far
        if remaining_budget <= 0.0:
            return {
                "builder_hit_budget_limit": True,
                "status": "escalated",
                "error": (
                    "Issue cost budget "
                    f"(${deps.policy.budgets.max_issue_cost_usd:.2f}) was reached "
                    "before Builder started."
                ),
            }

        try:
            result = run_builder(
                issue=issue,
                spec=spec,
                worktree_root=worktree_path,
                runner=deps.command_runner,
                model=deps.builder_model,
                model_name=builder_model_name,
                max_steps=deps.policy.budgets.max_builder_steps,
                command_timeout_s=deps.policy.budgets.command_timeout_s,
                allow_dependency_install=deps.policy.sandbox.allow_dependency_install,
                approved_dependencies=approved_dependencies,
                remaining_budget_usd=remaining_budget,
                feedback=feedback,
                existing_diff=state.get("diff") or None,
                progress_fn=deps.progress_fn,
                trace_path=deps.trace_path,
            )
            diff = deps.worktree_manager.get_diff(worktree_path)
        except (BuilderError, SandboxError) as exc:
            return {"status": "escalated", "error": str(exc)}

        update: dict[str, Any] = {
            "builder_notes": result.notes,
            "builder_hit_step_limit": result.hit_step_limit,
            "builder_hit_budget_limit": result.hit_budget_limit,
            "diff": diff,
            "status": "escalated" if result.hit_budget_limit else "building",
        }
        if result.hit_budget_limit:
            update["error"] = (
                "Builder stopped mid-loop because issue cost budget "
                f"(${deps.policy.budgets.max_issue_cost_usd:.2f}) was reached."
            )
        if result.usage is not None:
            update["cost_report"] = RunCostReport(entries=[result.usage])
        return update

    def deterministic_gate_node(state: FactoryState) -> dict[str, Any]:
        worktree_path = Path(state["worktree_path"])
        try:
            report = run_deterministic_gate(
                runner=deps.command_runner,
                policy=deps.policy.deterministic_gate,
                workdir=worktree_path,
                timeout_s=deps.policy.budgets.command_timeout_s,
            )
        except SandboxError as exc:
            return {"status": "escalated", "error": str(exc)}

        if report.passed:
            if not state.get("diff", "").strip():
                return {
                    "gate_report": report,
                    "status": "escalated",
                    "error": "Builder produced no file changes to commit.",
                }
            if state.get("builder_hit_step_limit"):
                if is_cost_budget_exceeded(
                    state.get("cost_report"),
                    deps.policy.budgets.max_issue_cost_usd,
                ):
                    return {
                        "gate_report": report,
                        "status": "escalated",
                        "error": (
                            "Builder hit max_steps without completing cleanly and "
                            "issue cost budget "
                            f"(${deps.policy.budgets.max_issue_cost_usd:.2f}) "
                            "was reached."
                        ),
                    }
                current_rework = state.get("rework_iteration", 0)
                if current_rework < deps.policy.budgets.max_rework_iterations:
                    return {
                        "gate_report": report,
                        "rework_iteration": current_rework + 1,
                        "status": "gate_failed",
                    }
                return {
                    "gate_report": report,
                    "status": "escalated",
                    "error": (
                        "Builder hit max_steps without completing cleanly after "
                        f"{current_rework} rework iteration(s)."
                    ),
                }
            return {
                "gate_report": report,
                "visual_probe": None,
                "security_review": None,
                "code_quality_review": None,
                "ui_ux_review": None,
                "synthesized_review": None,
                "risk_decision": None,
                "review_errors": None,
                "status": "reviewing",
            }

        if is_cost_budget_exceeded(
            state.get("cost_report"),
            deps.policy.budgets.max_issue_cost_usd,
        ):
            return {
                "gate_report": report,
                "status": "escalated",
                "error": (
                    "Deterministic gate failed and issue cost budget "
                    f"(${deps.policy.budgets.max_issue_cost_usd:.2f}) was reached."
                ),
            }

        current_rework = state.get("rework_iteration", 0)
        if current_rework < deps.policy.budgets.max_rework_iterations:
            return {
                "gate_report": report,
                "rework_iteration": current_rework + 1,
                "status": "gate_failed",
            }

        return {
            "gate_report": report,
            "status": "escalated",
            "error": (
                f"Deterministic gate failed after {current_rework} rework iteration(s)."
            ),
        }

    # --- Stage 4 Parallel Reviewers + Synthesizer ---

    def security_reviewer_node(state: FactoryState) -> dict[str, Any]:
        try:
            review, usage = run_security_reviewer(
                spec=state["spec"],
                diff=state.get("diff", ""),
                gate_report=state.get("gate_report"),
                model=active_review_model,
                model_name=review_model_name,
            )
        except (ReviewerError, ValueError) as exc:
            return {"review_errors": [f"security_reviewer: {exc}"]}

        return {
            "security_review": review,
            "cost_report": RunCostReport(entries=[usage]),
        }

    def code_quality_reviewer_node(state: FactoryState) -> dict[str, Any]:
        try:
            review, usage = run_code_quality_reviewer(
                spec=state["spec"],
                diff=state.get("diff", ""),
                gate_report=state.get("gate_report"),
                model=active_review_model,
                model_name=review_model_name,
                builder_hit_step_limit=bool(state.get("builder_hit_step_limit", False)),
            )
        except (ReviewerError, ValueError) as exc:
            return {"review_errors": [f"code_quality_reviewer: {exc}"]}

        return {
            "code_quality_review": review,
            "cost_report": RunCostReport(entries=[usage]),
        }

    def ui_ux_reviewer_node(state: FactoryState) -> dict[str, Any]:
        ui_policy = deps.policy.ui_review
        if ui_policy is None:
            return {}

        if deps.visual_probe is not None:
            probe_report = deps.visual_probe.capture(
                workdir=Path(state["worktree_path"]),
                ui_policy=ui_policy,
            )
        else:
            probe_report = VisualProbeReport(
                probe_error="No VisualProbe configured for Stage 4c UI review."
            )

        try:
            review, usage = run_ui_ux_reviewer(
                spec=state["spec"],
                diff=state.get("diff", ""),
                gate_report=state.get("gate_report"),
                visual_probe=probe_report,
                model=active_review_model,
                model_name=review_model_name,
            )
        except (ReviewerError, ValueError) as exc:
            return {
                "visual_probe": probe_report,
                "review_errors": [f"ui_ux_reviewer: {exc}"],
            }

        return {
            "visual_probe": probe_report,
            "ui_ux_review": review,
            "cost_report": RunCostReport(entries=[usage]),
        }

    def review_synthesizer_node(state: FactoryState) -> dict[str, Any]:
        review_errors = state.get("review_errors") or []
        if review_errors:
            return {
                "status": "escalated",
                "error": f"Stage 4 review failed: {'; '.join(review_errors)}",
            }

        try:
            synthesized, usage = run_review_synthesizer(
                spec=state["spec"],
                reviews=[
                    state.get("security_review"),
                    state.get("code_quality_review"),
                    state.get("ui_ux_review"),
                ],
                model=active_review_model,
                model_name=review_model_name,
            )
        except (ReviewerError, ValueError) as exc:
            return {"status": "escalated", "error": f"Review synthesizer failed: {exc}"}

        cost_delta = RunCostReport(entries=[usage])
        projected_cost = append_stage_usage(state.get("cost_report"), usage)

        if not synthesized.has_blocking:
            return {
                "synthesized_review": synthesized,
                "cost_report": cost_delta,
                "status": "reviewing",
            }

        if is_cost_budget_exceeded(
            projected_cost,
            deps.policy.budgets.max_issue_cost_usd,
        ):
            return {
                "synthesized_review": synthesized,
                "cost_report": cost_delta,
                "status": "escalated",
                "error": (
                    "Blocking review findings remain and issue cost budget "
                    f"(${deps.policy.budgets.max_issue_cost_usd:.2f}) was reached."
                ),
            }

        current_rework = state.get("rework_iteration", 0)
        if current_rework < deps.policy.budgets.max_rework_iterations:
            return {
                "synthesized_review": synthesized,
                "cost_report": cost_delta,
                "rework_iteration": current_rework + 1,
                "status": "review_failed",
            }

        return {
            "synthesized_review": synthesized,
            "cost_report": cost_delta,
            "status": "escalated",
            "error": (
                "Blocking review findings remain after "
                f"{current_rework} rework iteration(s)."
            ),
        }

    # --- Stage 5 Fail-Closed Risk Policy, Approver & Delivery ---

    def risk_policy_node(state: FactoryState) -> dict[str, Any]:
        """Stage 5a deterministic floor — forces HIGH RISK on any rule match."""
        decision = evaluate_deterministic_risk(
            diff=state.get("diff", ""),
            policy=deps.policy.risk_policy,
            rework_iterations=state.get("rework_iteration", 0),
            gate_report=state.get("gate_report"),
            synthesized_review=state.get("synthesized_review"),
            spec=state.get("spec"),
        )
        return {"risk_decision": decision}

    def approver_node(state: FactoryState) -> dict[str, Any]:
        """Stage 5b semantic escalate-only check for low-risk candidates."""
        det_decision = state["risk_decision"]
        assert det_decision is not None
        final_decision, usage = run_approver_agent(
            issue=state["issue"],
            spec=state["spec"],
            diff=state.get("diff", ""),
            gate_report=state.get("gate_report"),
            synthesized_review=state.get("synthesized_review"),
            deterministic_decision=det_decision,
            model=active_approver_model,
            model_name=approver_model_name,
            reviewers_run=_active_reviewer_kinds(state),
        )
        return {
            "risk_decision": final_decision,
            "cost_report": RunCostReport(entries=[usage]),
        }

    def open_auto_merge_pr_node(state: FactoryState) -> dict[str, Any]:
        """Open verified LOW RISK PR (non-draft) and enable GitHub Auto-Merge."""
        issue = state["issue"]
        spec = state["spec"]
        worktree_path = Path(state["worktree_path"])
        branch_name = state["branch_name"]
        diff = state.get("diff", "")

        if not diff.strip():
            return {
                "status": "escalated",
                "error": "Builder produced no file changes to commit.",
            }

        if deps.dry_run:
            return {"status": "pr_opened"}

        try:
            committed = deps.worktree_manager.commit_all(
                worktree_path,
                _commit_subject("feat", issue),
            )
            if not committed:
                return {
                    "status": "escalated",
                    "error": "Builder produced no file changes to commit.",
                }
            head_sha = deps.worktree_manager.get_head_sha(worktree_path)
            body = format_pr_body(
                issue=issue,
                spec=spec,
                gate_report=state.get("gate_report"),
                builder_notes=state.get("builder_notes", ""),
                rework_iterations=state.get("rework_iteration", 0),
                synthesized_review=state.get("synthesized_review"),
                reviewers_run=_active_reviewer_kinds(state),
                risk_decision=state.get("risk_decision"),
                diff=diff,
                cost_report=state.get("cost_report"),
                policy_hash=state.get("policy_hash", ""),
                base_sha=state.get("base_sha", ""),
                spec_hash=state.get("spec_hash", ""),
                head_sha=head_sha,
                escalated=False,
            )
            deps.worktree_manager.push_branch(
                worktree_path,
                branch_name,
                token=deps.github_token or None,
            )
            pr = deps.github_client.create_pull_request(
                title=f"Issue #{issue.number}: {issue.title}",
                body=body,
                head=branch_name,
                base=deps.policy.default_branch,
                draft=False,
            )
        except (SandboxError, GitHubClientError) as exc:
            return {"status": "escalated", "error": str(exc)}

        warning: str | None = None
        if pr.node_id:
            try:
                deps.github_client.enable_auto_merge(
                    pr.node_id,
                    merge_method=deps.merge_method,
                )
            except (GitHubClientError, ValueError) as exc:
                warning = f"PR opened, but GitHub Auto-Merge was not enabled: {exc}"
        else:
            warning = (
                "PR opened, but node_id was missing so Auto-Merge was not enabled."
            )

        update: dict[str, Any] = {"pr": pr, "head_sha": head_sha, "status": "pr_opened"}
        if warning:
            update["error"] = warning
        return update

    def open_high_risk_pr_node(state: FactoryState) -> dict[str, Any]:
        """Open Draft HIGH RISK PR labeled needs-human-approval before HITL."""
        issue = state["issue"]
        spec = state["spec"]
        worktree_path = Path(state["worktree_path"])
        branch_name = state["branch_name"]
        diff = state.get("diff", "")

        if not diff.strip():
            return {
                "status": "escalated",
                "error": "Builder produced no file changes to commit.",
            }

        if deps.dry_run:
            return {"status": "awaiting_human_approval"}

        try:
            committed = deps.worktree_manager.commit_all(
                worktree_path,
                _commit_subject("feat", issue),
            )
            if not committed:
                return {
                    "status": "escalated",
                    "error": "Builder produced no file changes to commit.",
                }
            head_sha = deps.worktree_manager.get_head_sha(worktree_path)
            body = format_pr_body(
                issue=issue,
                spec=spec,
                gate_report=state.get("gate_report"),
                builder_notes=state.get("builder_notes", ""),
                rework_iterations=state.get("rework_iteration", 0),
                synthesized_review=state.get("synthesized_review"),
                reviewers_run=_active_reviewer_kinds(state),
                risk_decision=state.get("risk_decision"),
                diff=diff,
                cost_report=state.get("cost_report"),
                policy_hash=state.get("policy_hash", ""),
                base_sha=state.get("base_sha", ""),
                spec_hash=state.get("spec_hash", ""),
                head_sha=head_sha,
                escalated=False,
            )
            deps.worktree_manager.push_branch(
                worktree_path,
                branch_name,
                token=deps.github_token or None,
            )
            pr = deps.github_client.create_pull_request(
                title=f"[High Risk] Issue #{issue.number}: {issue.title}",
                body=body,
                head=branch_name,
                base=deps.policy.default_branch,
                draft=True,
            )
        except (SandboxError, GitHubClientError) as exc:
            return {"status": "escalated", "error": str(exc)}

        # Best-effort label & reviewer assignment (non-fatal e.g. self-review 422)
        with suppress(GitHubClientError):
            deps.github_client.add_labels(pr.number, [HIGH_RISK_LABEL])
        with suppress(GitHubClientError):
            deps.github_client.request_reviewers(
                pr.number, deps.policy.intake.allowed_actors
            )

        return {
            "pr": pr,
            "head_sha": head_sha,
            "status": "awaiting_human_approval",
        }

    def hitl_approval_node(state: FactoryState) -> dict[str, Any]:
        """Stage 5 HITL gateway — SHA-bound effect boundary via interrupt()."""
        issue = state["issue"]
        pr = state.get("pr")
        risk_decision = state.get("risk_decision")
        diff = state.get("diff", "")
        expected_head_sha = state.get("head_sha", "")
        spec_hash = state.get("spec_hash", "")
        policy_hash = state.get("policy_hash", "")
        base_sha = state.get("base_sha", "")

        decision = interrupt(
            {
                "kind": "high_risk_approval",
                "issue_number": issue.number,
                "issue_title": issue.title,
                "pr_number": pr.number if pr is not None else None,
                "pr_url": pr.url if pr is not None else None,
                "head_sha": expected_head_sha,
                "base_sha": base_sha,
                "spec_hash": spec_hash,
                "policy_hash": policy_hash,
                "risk_markdown": format_risk_markdown(
                    risk_decision,
                    diff_stats=compute_diff_stats(diff) if diff.strip() else None,
                ),
            }
        )

        actor = _extract_decision_actor(decision) or "human"
        reason = _extract_decision_reason(decision)

        if _is_approved(decision):
            current_policy_hash = compute_policy_hash(deps.policy)
            if policy_hash and current_policy_hash != policy_hash:
                return {
                    "hitl_approved": False,
                    "hitl_approved_by": actor,
                    "hitl_reason": reason,
                    "status": "escalated",
                    "error": (
                        "Policy drift detected before approving PR "
                        f"(recorded {policy_hash[:12]}, current "
                        f"{current_policy_hash[:12]}). Approval refused fail-closed."
                    ),
                }

            updated_pr = pr
            if not deps.dry_run and pr is not None:
                try:
                    live_pr = deps.github_client.get_pull_request(pr.number)
                except GitHubClientError as exc:
                    return {
                        "hitl_approved": False,
                        "hitl_approved_by": actor,
                        "hitl_reason": reason,
                        "status": "escalated",
                        "error": (
                            f"Failed to verify live PR #{pr.number} before "
                            f"applying approval: {exc}"
                        ),
                    }

                if live_pr.state.lower() != "open":
                    return {
                        "hitl_approved": False,
                        "hitl_approved_by": actor,
                        "hitl_reason": reason,
                        "status": "escalated",
                        "error": (
                            f"Cannot approve PR #{pr.number}: live state on GitHub "
                            f"is {live_pr.state!r} (expected 'open')."
                        ),
                    }

                if not expected_head_sha or live_pr.head_sha != expected_head_sha:
                    return {
                        "hitl_approved": False,
                        "hitl_approved_by": actor,
                        "hitl_reason": reason,
                        "status": "escalated",
                        "error": (
                            f"SHA drift detected on PR #{pr.number}: expected head "
                            f"SHA {expected_head_sha or '(missing)'} but GitHub "
                            f"reports {live_pr.head_sha or '(missing)'}. Approval "
                            "refused fail-closed."
                        ),
                    }

                if live_pr.draft:
                    node_id = live_pr.node_id or pr.node_id
                    if not node_id:
                        return {
                            "hitl_approved": False,
                            "hitl_approved_by": actor,
                            "hitl_reason": reason,
                            "status": "escalated",
                            "error": (
                                f"Cannot mark Draft PR #{pr.number} ready for "
                                "review: missing GraphQL node_id."
                            ),
                        }
                    try:
                        deps.github_client.mark_pr_ready_for_review(node_id)
                    except (GitHubClientError, ValueError) as exc:
                        return {
                            "hitl_approved": False,
                            "hitl_approved_by": actor,
                            "hitl_reason": reason,
                            "status": "escalated",
                            "error": (
                                f"Failed to mark PR #{pr.number} ready for review: "
                                f"{exc}"
                            ),
                        }

                updated_pr = pr.model_copy(update={"draft": False})
                with suppress(GitHubClientError):
                    deps.github_client.remove_label(pr.number, HIGH_RISK_LABEL)
                with suppress(GitHubClientError):
                    deps.github_client.add_labels(pr.number, [HIGH_RISK_APPROVED_LABEL])

                audit_lines = [
                    "Human sign-off granted via AI Software Factory HITL gateway.",
                    f"- **Approved By:** `{actor}`",
                    f"- **Verified Head SHA:** `{expected_head_sha}`",
                ]
                if spec_hash:
                    audit_lines.append(f"- **Spec Hash:** `{spec_hash}`")
                if policy_hash:
                    audit_lines.append(f"- **Policy Hash:** `{policy_hash}`")
                if reason:
                    audit_lines.append(f"- **Reason:** {reason}")
                with suppress(GitHubClientError):
                    deps.github_client.post_issue_comment(
                        pr.number,
                        "\n".join(audit_lines),
                    )

            update: dict[str, Any] = {
                "hitl_approved": True,
                "hitl_approved_by": actor,
                "hitl_reason": reason,
                "status": "pr_opened",
            }
            if updated_pr is not None:
                update["pr"] = updated_pr
            return update

        close_warning = ""
        if not deps.dry_run and pr is not None:
            reject_lines = [
                "High-risk PR rejected via AI Software Factory HITL gateway.",
                f"- **Rejected By:** `{actor}`",
            ]
            if expected_head_sha:
                reject_lines.append(f"- **Head SHA:** `{expected_head_sha}`")
            if reason:
                reject_lines.append(f"- **Reason:** {reason}")
            with suppress(GitHubClientError):
                deps.github_client.post_issue_comment(
                    pr.number,
                    "\n".join(reject_lines),
                )
            try:
                deps.github_client.close_pull_request(pr.number)
            except GitHubClientError as exc:
                close_warning = f" (Failed to close PR #{pr.number}: {exc})"
            with suppress(GitHubClientError):
                deps.github_client.remove_label(pr.number, HIGH_RISK_LABEL)
            with suppress(GitHubClientError):
                deps.github_client.add_labels(pr.number, [REJECTED_LABEL])

        error_msg = "High-risk PR rejected during human sign-off."
        if reason:
            error_msg += f" Reason: {reason}"
        if close_warning:
            error_msg += close_warning
        return {
            "hitl_approved": False,
            "hitl_approved_by": actor,
            "hitl_reason": reason,
            "status": "rejected",
            "error": error_msg,
        }

    def escalate_node(state: FactoryState) -> dict[str, Any]:
        """Push partial work (if any) to a Draft PR with unresolved failure details."""
        reason = state.get("error") or "Workflow escalated for human review."
        worktree_str = state.get("worktree_path")
        branch_name = state.get("branch_name")
        issue = state.get("issue")
        spec = state.get("spec")

        if (
            deps.dry_run
            or not worktree_str
            or not branch_name
            or issue is None
            or spec is None
            or spec.status != "ready"
        ):
            return {"status": "escalated", "error": reason}

        worktree_path = Path(worktree_str)
        try:
            committed = deps.worktree_manager.commit_all(
                worktree_path,
                _commit_subject("wip", issue),
            )
            if not committed:
                return {"status": "escalated", "error": reason}
            head_sha = deps.worktree_manager.get_head_sha(worktree_path)
            body = format_pr_body(
                issue=issue,
                spec=spec,
                gate_report=state.get("gate_report"),
                builder_notes=state.get("builder_notes", ""),
                rework_iterations=state.get("rework_iteration", 0),
                synthesized_review=state.get("synthesized_review"),
                reviewers_run=_active_reviewer_kinds(state),
                risk_decision=state.get("risk_decision"),
                diff=state.get("diff", ""),
                cost_report=state.get("cost_report"),
                policy_hash=state.get("policy_hash", ""),
                base_sha=state.get("base_sha", ""),
                spec_hash=state.get("spec_hash", ""),
                head_sha=head_sha,
                escalated=True,
                escalation_reason=reason,
            )
            deps.worktree_manager.push_branch(
                worktree_path,
                branch_name,
                token=deps.github_token or None,
            )
            pr = deps.github_client.create_pull_request(
                title=f"[Escalated] Issue #{issue.number}: {issue.title}",
                body=body,
                head=branch_name,
                base=deps.policy.default_branch,
                draft=True,
            )
        except (SandboxError, GitHubClientError) as exc:
            return {
                "status": "escalated",
                "error": f"{reason} (Escalation Draft PR failed: {exc})",
            }

        return {
            "pr": pr,
            "head_sha": head_sha,
            "status": "escalated",
            "error": reason,
        }

    # --- Routing ---

    def route_after_intake(state: FactoryState) -> str:
        return "spec_writer" if state.get("status") == "intake" else END

    def route_after_spec_writer(state: FactoryState) -> str:
        if state.get("status") == "escalated":
            return END
        spec = state.get("spec")
        if spec is None:
            return END
        if spec.status == "needs_clarification":
            return "post_clarification"
        return "spec_approval"

    def route_after_spec_approval(state: FactoryState) -> str:
        return "setup_worktree" if state.get("spec_approved") is True else END

    def route_after_setup_worktree(state: FactoryState) -> str:
        return "builder" if state.get("status") == "building" else END

    def route_after_builder(state: FactoryState) -> str:
        return "deterministic_gate" if state.get("status") == "building" else "escalate"

    def route_after_gate(state: FactoryState) -> str | list[str]:
        status = state.get("status")
        if status == "gate_failed":
            return "builder"
        if status == "escalated":
            return "escalate"
        if should_run_ui_review(state.get("diff", ""), deps.policy.ui_review):
            return ["security_reviewer", "code_quality_reviewer", "ui_ux_reviewer"]
        return ["security_reviewer", "code_quality_reviewer"]

    def route_after_synthesizer(state: FactoryState) -> str:
        status = state.get("status")
        if status == "review_failed":
            return "builder"
        if status == "escalated":
            return "escalate"
        return "risk_policy"

    def route_after_risk_policy(state: FactoryState) -> str:
        decision = state.get("risk_decision")
        if decision is not None and decision.tier == "low":
            return "approver"
        return "open_high_risk_pr"

    def route_after_approver(state: FactoryState) -> str:
        decision = state.get("risk_decision")
        if (
            decision is not None
            and decision.tier == "low"
            and decision.auto_merge_eligible
        ):
            return "open_auto_merge_pr"
        return "open_high_risk_pr"

    def route_after_high_risk_pr(state: FactoryState) -> str:
        if state.get("status") == "awaiting_human_approval":
            return "hitl_approval"
        return END

    # --- Graph assembly ---

    builder: StateGraph[FactoryState] = StateGraph(FactoryState)
    builder.add_node("intake", intake_node)
    builder.add_node("spec_writer", spec_writer_node)
    builder.add_node("post_clarification", post_clarification_node)
    builder.add_node("spec_approval", spec_approval_node)
    builder.add_node("setup_worktree", setup_worktree_node)
    builder.add_node("builder", builder_node)
    builder.add_node("deterministic_gate", deterministic_gate_node)
    builder.add_node("security_reviewer", security_reviewer_node)
    builder.add_node("code_quality_reviewer", code_quality_reviewer_node)
    builder.add_node("ui_ux_reviewer", ui_ux_reviewer_node)
    builder.add_node("review_synthesizer", review_synthesizer_node)
    builder.add_node("risk_policy", risk_policy_node)
    builder.add_node("approver", approver_node)
    builder.add_node("open_auto_merge_pr", open_auto_merge_pr_node)
    builder.add_node("open_high_risk_pr", open_high_risk_pr_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"spec_writer": "spec_writer", END: END},
    )
    builder.add_conditional_edges(
        "spec_writer",
        route_after_spec_writer,
        {
            "spec_approval": "spec_approval",
            "post_clarification": "post_clarification",
            END: END,
        },
    )
    builder.add_edge("post_clarification", END)
    builder.add_conditional_edges(
        "spec_approval",
        route_after_spec_approval,
        {"setup_worktree": "setup_worktree", END: END},
    )
    builder.add_conditional_edges(
        "setup_worktree",
        route_after_setup_worktree,
        {"builder": "builder", END: END},
    )
    builder.add_conditional_edges(
        "builder",
        route_after_builder,
        {"deterministic_gate": "deterministic_gate", "escalate": "escalate"},
    )
    builder.add_conditional_edges(
        "deterministic_gate",
        route_after_gate,
        [
            "builder",
            "escalate",
            "security_reviewer",
            "code_quality_reviewer",
            "ui_ux_reviewer",
        ],
    )
    builder.add_edge("security_reviewer", "review_synthesizer")
    builder.add_edge("code_quality_reviewer", "review_synthesizer")
    builder.add_edge("ui_ux_reviewer", "review_synthesizer")
    builder.add_conditional_edges(
        "review_synthesizer",
        route_after_synthesizer,
        {"builder": "builder", "risk_policy": "risk_policy", "escalate": "escalate"},
    )
    builder.add_conditional_edges(
        "risk_policy",
        route_after_risk_policy,
        {"approver": "approver", "open_high_risk_pr": "open_high_risk_pr"},
    )
    builder.add_conditional_edges(
        "approver",
        route_after_approver,
        {
            "open_auto_merge_pr": "open_auto_merge_pr",
            "open_high_risk_pr": "open_high_risk_pr",
        },
    )
    builder.add_edge("open_auto_merge_pr", END)
    builder.add_conditional_edges(
        "open_high_risk_pr",
        route_after_high_risk_pr,
        {"hitl_approval": "hitl_approval", END: END},
    )
    builder.add_edge("hitl_approval", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=active_checkpointer)
