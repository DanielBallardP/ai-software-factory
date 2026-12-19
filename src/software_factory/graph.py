"""Slice 1 LangGraph StateGraph orchestrator.

Wires Stage 1 (Authorized Intake) -> Stage 2 (Spec-Writer + optional interrupt()
sign-off) -> Stage 3 (Worktree + Docker Builder) -> Stage 3.5 (Hard Deterministic
Gate with bounded rework) -> Draft PR or human escalation.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from software_factory.agents.builder import BuilderChatModel, BuilderError, run_builder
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
    fetch_authorized_issue,
)
from software_factory.sandbox import CommandRunner, SandboxError, WorktreeManager
from software_factory.state import FactoryState, GateReport, IssueInput, SpecDocument

_MAX_COMMIT_SUBJECT_LEN = 72

ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("software_factory.state", "IssueInput"),
    ("software_factory.state", "SpecDocument"),
    ("software_factory.state", "CommandResult"),
    ("software_factory.state", "GateReport"),
    ("software_factory.state", "PullRequestResult"),
)


def build_checkpoint_serializer() -> JsonPlusSerializer:
    """Return a serializer explicitly allow-listing FactoryState Pydantic models."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


def build_memory_checkpointer() -> InMemorySaver:
    """Return an InMemorySaver configured with FactoryState's explicit allow-list."""
    return InMemorySaver(serde=build_checkpoint_serializer())


@dataclass(slots=True)
class FactoryDependencies:
    """Injected host-side dependencies (never serialized into LangGraph checkpoints)."""

    policy: RepoPolicyConfig
    github_client: GitHubClient
    worktree_manager: WorktreeManager
    command_runner: CommandRunner
    spec_model: SpecChatModel
    builder_model: BuilderChatModel
    github_token: str = ""
    base_ref: str = "HEAD"
    dry_run: bool = False


def _commit_subject(prefix: str, issue: IssueInput) -> str:
    raw = f"{prefix}: issue #{issue.number} - {issue.title}".strip()
    if len(raw) <= _MAX_COMMIT_SUBJECT_LEN:
        return raw
    return raw[: _MAX_COMMIT_SUBJECT_LEN - 3].rstrip() + "..."


def format_pr_body(
    *,
    issue: IssueInput,
    spec: SpecDocument,
    gate_report: GateReport | None,
    builder_notes: str,
    rework_iterations: int,
    escalated: bool = False,
    escalation_reason: str = "",
) -> str:
    """Render an auditable Draft PR description summarizing all Slice 1 stages."""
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

    return "\n\n".join(sections)


def _is_approved(decision: Any) -> bool:
    """Interpret human resume payload fail-closed (only explicit True approves)."""
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, dict):
        return decision.get("approved") is True
    return False


def build_factory_graph(
    deps: FactoryDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the Slice 1 LangGraph workflow with a pluggable checkpointer."""
    active_checkpointer: BaseCheckpointSaver[Any] = (
        checkpointer if checkpointer is not None else build_memory_checkpointer()
    )

    # --- Nodes ---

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
        try:
            base_repo = deps.worktree_manager.ensure_base_clone(
                deps.policy.clone_url,
                default_branch=deps.policy.default_branch,
            )
            spec = run_spec_writer(
                issue=issue, repo_root=base_repo, model=deps.spec_model
            )
        except (SandboxError, SpecWriterError) as exc:
            return {"status": "escalated", "error": str(exc)}

        return {"spec": spec}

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
        """Optional HITL sign-off gate using LangGraph interrupt() (replay-safe)."""
        if not deps.policy.intake.require_spec_approval:
            return {"spec_approved": True}

        issue = state["issue"]
        spec = state["spec"]
        decision = interrupt(
            {
                "kind": "spec_approval",
                "issue_number": issue.number,
                "issue_title": issue.title,
                "spec_markdown": format_spec_markdown(spec),
            }
        )

        if _is_approved(decision):
            return {"spec_approved": True}

        return {
            "spec_approved": False,
            "status": "rejected",
            "error": "Specification rejected during human sign-off.",
        }

    def setup_worktree_node(state: FactoryState) -> dict[str, Any]:
        issue = state["issue"]
        try:
            worktree = deps.worktree_manager.create_worktree(
                issue.number,
                issue.title,
                base_ref=deps.base_ref,
            )
        except SandboxError as exc:
            return {"status": "escalated", "error": str(exc)}

        return {
            "branch_name": worktree.branch,
            "worktree_path": str(worktree.path),
            "status": "building",
        }

    def builder_node(state: FactoryState) -> dict[str, Any]:
        issue = state["issue"]
        spec = state["spec"]
        worktree_path = Path(state["worktree_path"])

        gate_report = state.get("gate_report")
        feedback = (
            gate_report.failure_summary()
            if gate_report is not None and not gate_report.passed
            else None
        )

        try:
            result = run_builder(
                issue=issue,
                spec=spec,
                worktree_root=worktree_path,
                runner=deps.command_runner,
                model=deps.builder_model,
                max_steps=deps.policy.budgets.max_builder_steps,
                command_timeout_s=deps.policy.budgets.command_timeout_s,
                feedback=feedback,
            )
            diff = deps.worktree_manager.get_diff(worktree_path)
        except (BuilderError, SandboxError) as exc:
            return {"status": "escalated", "error": str(exc)}

        return {
            "builder_notes": result.notes,
            "diff": diff,
            "status": "building",
        }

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
            return {
                "gate_report": report,
                "status": "building",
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

    def open_pr_node(state: FactoryState) -> dict[str, Any]:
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

        body = format_pr_body(
            issue=issue,
            spec=spec,
            gate_report=state.get("gate_report"),
            builder_notes=state.get("builder_notes", ""),
            rework_iterations=state.get("rework_iteration", 0),
            escalated=False,
        )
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
                draft=True,
            )
        except (SandboxError, GitHubClientError) as exc:
            return {"status": "escalated", "error": str(exc)}

        return {"pr": pr, "status": "pr_opened"}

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
        body = format_pr_body(
            issue=issue,
            spec=spec,
            gate_report=state.get("gate_report"),
            builder_notes=state.get("builder_notes", ""),
            rework_iterations=state.get("rework_iteration", 0),
            escalated=True,
            escalation_reason=reason,
        )
        try:
            committed = deps.worktree_manager.commit_all(
                worktree_path,
                _commit_subject("wip", issue),
            )
            if not committed:
                return {"status": "escalated", "error": reason}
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

        return {"pr": pr, "status": "escalated", "error": reason}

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

    def route_after_gate(state: FactoryState) -> str:
        status = state.get("status")

        if status == "gate_failed":
            return "builder"

        if status == "escalated":
            return "escalate"

        return "open_pr"

    # --- Graph assembly ---

    builder: StateGraph[FactoryState] = StateGraph(FactoryState)
    builder.add_node("intake", intake_node)
    builder.add_node("spec_writer", spec_writer_node)
    builder.add_node("post_clarification", post_clarification_node)
    builder.add_node("spec_approval", spec_approval_node)
    builder.add_node("setup_worktree", setup_worktree_node)
    builder.add_node("builder", builder_node)
    builder.add_node("deterministic_gate", deterministic_gate_node)
    builder.add_node("open_pr", open_pr_node)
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
        {"builder": "builder", "open_pr": "open_pr", "escalate": "escalate"},
    )
    builder.add_edge("open_pr", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=active_checkpointer)
