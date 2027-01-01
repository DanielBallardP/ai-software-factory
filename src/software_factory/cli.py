"""Command-line entrypoint for the AI Software Factory (`factory`)."""

import argparse
import getpass
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.types import Command
from pydantic import ValidationError

from software_factory.config import (
    PipelineStage,
    RepoPolicyConfig,
    RuntimeSettings,
    StageLLMConfig,
    load_repo_policy,
)
from software_factory.github_client import GitHubClientError, RestGitHubClient
from software_factory.graph import (
    FactoryDependencies,
    build_factory_graph,
    open_sqlite_checkpointer,
)
from software_factory.llm import build_chat_model
from software_factory.observability import (
    DEFAULT_REVERT_WINDOW_DAYS,
    append_run_audit_log,
    format_economics_table,
    reconcile_ledger,
)
from software_factory.risk_policy import find_unmatched_policy_patterns
from software_factory.sandbox import (
    DockerCommandRunner,
    SandboxError,
    WorktreeManager,
)
from software_factory.visual_probe import DockerPlaywrightProbe

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `factory`."""
    parser = argparse.ArgumentParser(
        prog="factory",
        description="AI Software Factory — autonomous, governed SDLC harness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run the full pipeline (Stages 1-5) on one authorized GitHub issue.",
    )
    run_parser.add_argument(
        "--issue",
        type=int,
        required=True,
        help="GitHub issue number to process.",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to target repo policy YAML (defaults to ASF_CONFIG_PATH).",
    )
    run_parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help=(
            "Durable LangGraph checkpoint thread ID "
            "(defaults to unique 'issue-<N>-<id>')."
        ),
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run locally through Stage 5 without pushing, posting, or opening PRs.",
    )
    run_parser.add_argument(
        "--auto-approve-spec",
        action="store_true",
        help="Skip Stage 2 spec prompt (never bypasses Stage 5 HIGH RISK sign-off).",
    )
    run_parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Exit cleanly on HITL interrupts; resume later via `factory resume`.",
    )
    run_parser.add_argument(
        "--keep-worktree",
        action="store_true",
        help="Keep the issue worktree directory after a successful run.",
    )

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume a paused LangGraph HITL checkpoint from SQLite.",
    )
    resume_parser.add_argument(
        "--thread",
        type=str,
        required=True,
        help="Checkpoint thread ID to resume (e.g. 'issue-42').",
    )
    decision_group = resume_parser.add_mutually_exclusive_group(required=True)
    decision_group.add_argument(
        "--approve",
        action="store_true",
        help="Approve the pending HITL gate and continue execution.",
    )
    decision_group.add_argument(
        "--reject",
        action="store_true",
        help="Reject the pending HITL gate and stop execution.",
    )
    resume_parser.add_argument(
        "--reason",
        type=str,
        default="",
        help="Optional approval or rejection rationale recorded in the audit trail.",
    )
    resume_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to target repo policy YAML (defaults to ASF_CONFIG_PATH).",
    )
    resume_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resume in dry-run mode without pushing or opening PRs.",
    )
    resume_parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Exit cleanly if a subsequent HITL gate pauses again.",
    )
    resume_parser.add_argument(
        "--keep-worktree",
        action="store_true",
        help="Keep the issue worktree directory after a successful run.",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Verify config, Git, Docker, and sandbox image readiness.",
    )
    doctor_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to target repo policy YAML (defaults to ASF_CONFIG_PATH).",
    )

    reconcile_parser = subparsers.add_parser(
        "reconcile",
        help=(
            "Query GitHub for PR outcomes in the provenance ledger and report "
            "cost per merged PR."
        ),
    )
    reconcile_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to target repo policy YAML (defaults to ASF_CONFIG_PATH).",
    )
    reconcile_parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Optional path to provenance JSONL ledger (defaults to workspace ledger).",
    )
    reconcile_parser.add_argument(
        "--revert-window-days",
        type=int,
        default=DEFAULT_REVERT_WINDOW_DAYS,
        help=(
            "Only scan merged PRs within the last N days for reverts "
            f"(default: {DEFAULT_REVERT_WINDOW_DAYS}; 0 disables revert re-checks)."
        ),
    )
    reconcile_parser.add_argument(
        "--include-dry-runs",
        action="store_true",
        help="Include --dry-run ledger rows in economics totals (excluded by default).",
    )
    return parser


def _prompt_yes_no(prompt: str, input_fn: InputFn) -> bool:
    """Prompt the user fail-closed (anything other than 'y'/'yes' returns False)."""
    try:
        answer = input_fn(prompt).strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _resolve_cli_actor(github_client: Any = None) -> str:
    """Resolve human actor identity from GitHub /user, falling back to OS username."""
    get_user = getattr(github_client, "get_authenticated_user", None)
    if callable(get_user):
        with suppress(GitHubClientError, ValueError, RuntimeError):
            login = str(get_user()).strip()
            if login:
                return login
    try:
        os_user = getpass.getuser().strip()
        if os_user:
            return os_user
    except Exception:
        pass
    return "unknown"


def _build_decision_payload(
    *,
    approved: bool,
    actor: str = "",
    reason: str = "",
    auto_approved: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "approved": approved,
        "auto_approved": auto_approved,
    }
    if actor.strip():
        payload["actor"] = actor.strip()
    if reason.strip():
        payload["reason"] = reason.strip()
    return payload


def _print_interrupt_payload(
    payload: Any,
    *,
    thread_id: str,
    no_wait: bool,
    output_fn: OutputFn,
) -> None:
    if isinstance(payload, dict) and payload.get("kind") == "spec_approval":
        issue_num = payload.get("issue_number")
        issue_title = payload.get("issue_title", "")
        spec_md = payload.get("spec_markdown", "")
        requested_deps = payload.get("requested_dependencies") or []
        spec_hash = payload.get("spec_hash", "")
        output_fn(
            f"\n--- Spec Sign-Off Required (Issue #{issue_num}: {issue_title}) ---"
        )
        if spec_hash:
            output_fn(f"Spec SHA-256: {spec_hash[:12]}")
        if requested_deps:
            output_fn(
                "Requested new dependencies (human approval required): "
                + ", ".join(str(dep) for dep in requested_deps)
            )
        output_fn(str(spec_md))
        output_fn("-" * 60)
    elif isinstance(payload, dict) and payload.get("kind") == "high_risk_approval":
        issue_num = payload.get("issue_number")
        issue_title = payload.get("issue_title", "")
        pr_url = payload.get("pr_url")
        head_sha = payload.get("head_sha", "")
        risk_md = payload.get("risk_markdown", "")
        output_fn(
            f"\n--- HIGH RISK Human Sign-Off Required "
            f"(Issue #{issue_num}: {issue_title}) ---"
        )
        if pr_url:
            output_fn(f"Pull Request: {pr_url}")
        if head_sha:
            output_fn(f"Verified Head SHA: {head_sha}")
        output_fn(str(risk_md))
        output_fn("-" * 60)
    else:
        output_fn(f"Unhandled graph interrupt: {payload!r}")

    if no_wait:
        output_fn(
            f"Paused durably on thread '{thread_id}'. Resume later with:\n"
            f"  uv run factory resume --thread {thread_id} --approve\n"
            f"  uv run factory resume --thread {thread_id} --reject"
        )


def _handle_interrupts(
    graph: Any,
    initial_result: dict[str, Any],
    *,
    thread_config: dict[str, Any],
    thread_id: str,
    auto_approve_spec: bool,
    no_wait: bool,
    actor: str = "",
    input_fn: InputFn,
    output_fn: OutputFn,
) -> tuple[dict[str, Any], bool]:
    """Drive LangGraph interrupt() pauses; returns (state, paused_for_later)."""
    result = initial_result
    while interrupts := result.get("__interrupt__"):
        payload = interrupts[0].value
        kind = payload.get("kind") if isinstance(payload, dict) else None

        if kind == "spec_approval":
            _print_interrupt_payload(
                payload, thread_id=thread_id, no_wait=no_wait, output_fn=output_fn
            )
            requested_deps = (
                payload.get("requested_dependencies")
                if isinstance(payload, dict)
                else None
            ) or []
            if auto_approve_spec and not requested_deps:
                output_fn("Auto-approving Stage 2 specification (--auto-approve-spec).")
                result = graph.invoke(
                    Command(
                        resume=_build_decision_payload(
                            approved=True,
                            actor=actor or "auto",
                            auto_approved=True,
                        )
                    ),
                    config=thread_config,
                )
            else:
                if auto_approve_spec and requested_deps:
                    output_fn(
                        "Cannot auto-approve Stage 2 specification: requested "
                        "dependencies require explicit human sign-off ("
                        + ", ".join(str(dep) for dep in requested_deps)
                        + ")."
                    )
                if no_wait:
                    return result, True
                approved = _prompt_yes_no(
                    "Approve specification and start Builder? [y/N]: ",
                    input_fn,
                )
                result = graph.invoke(
                    Command(
                        resume=_build_decision_payload(
                            approved=approved,
                            actor=actor,
                            auto_approved=False,
                        )
                    ),
                    config=thread_config,
                )
        elif kind == "high_risk_approval":
            _print_interrupt_payload(
                payload, thread_id=thread_id, no_wait=no_wait, output_fn=output_fn
            )
            if no_wait:
                return result, True
            approved = _prompt_yes_no(
                "Grant human sign-off for this HIGH RISK PR? [y/N]: ",
                input_fn,
            )
            result = graph.invoke(
                Command(
                    resume=_build_decision_payload(
                        approved=approved,
                        actor=actor,
                        auto_approved=False,
                    )
                ),
                config=thread_config,
            )
        else:
            output_fn(f"Unhandled graph interrupt: {payload!r}; aborting fail-closed.")
            result = graph.invoke(
                Command(
                    resume=_build_decision_payload(
                        approved=False,
                        actor=actor,
                        auto_approved=False,
                    )
                ),
                config=thread_config,
            )
    return result, False


def _build_stage_models(
    settings: RuntimeSettings,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build per-stage chat models, reusing instances for identical stage configs."""
    default_cfg = StageLLMConfig(
        provider=settings.llm_provider,
        model=settings.llm_model.strip(),
        base_url=settings.llm_base_url.strip(),
        api_key=settings.llm_api_key,
        thinking_level=settings.llm_thinking_level,
    )
    stages: tuple[PipelineStage, ...] = ("spec", "builder", "review", "approver")
    configs = {stage: settings.llm_config_for_stage(stage) for stage in stages}
    names = {stage: cfg.model for stage, cfg in configs.items()}

    cache: dict[StageLLMConfig, Any] = {}
    models: dict[str, Any] = {}
    for stage, cfg in configs.items():
        if cfg not in cache:
            if cfg == default_cfg:
                cache[cfg] = build_chat_model(settings)
            elif (
                cfg.provider == default_cfg.provider
                and cfg.base_url == default_cfg.base_url
                and cfg.api_key == default_cfg.api_key
                and cfg.thinking_level == default_cfg.thinking_level
            ):
                cache[cfg] = build_chat_model(settings, model_override=cfg.model)
            else:
                cache[cfg] = build_chat_model(settings, stage_config=cfg)
        models[stage] = cache[cfg]
    return models, names


def _load_runtime_and_policy(
    config_override: Path | None,
    *,
    output_fn: OutputFn,
) -> tuple[RuntimeSettings, RepoPolicyConfig, dict[str, Any], dict[str, str]] | None:
    try:
        settings = RuntimeSettings()
        config_path = config_override or settings.config_path
        policy = load_repo_policy(config_path)
    except (OSError, ValueError, ValidationError) as exc:
        output_fn(f"Configuration error: {exc}")
        return None

    if not settings.github_token.strip():
        output_fn("Configuration error: ASF_GITHUB_TOKEN is required to access GitHub.")
        return None

    try:
        stage_models, stage_model_names = _build_stage_models(settings)
    except ValueError as exc:
        output_fn(f"Configuration error: {exc}")
        return None

    return settings, policy, stage_models, stage_model_names


def _finalize_cli_outcome(
    final_state: dict[str, Any],
    *,
    paused: bool,
    issue_number: int | None,
    policy: RepoPolicyConfig,
    workspace_root: Path,
    worktree_manager: WorktreeManager,
    command_runner: Any = None,
    thread_id: str | None = None,
    dry_run: bool,
    keep_worktree: bool,
    output_fn: OutputFn,
) -> int:
    if paused:
        return 0

    status = final_state.get("status", "escalated")
    pr = final_state.get("pr")
    error = final_state.get("error")
    worktree_str = final_state.get("worktree_path")
    risk_decision = final_state.get("risk_decision")
    cost_report = final_state.get("cost_report")
    issue = final_state.get("issue")

    reviewers_run: list[str] = []
    if final_state.get("security_review") is not None:
        reviewers_run.append("security")
    if final_state.get("code_quality_review") is not None:
        reviewers_run.append("code_quality")
    if final_state.get("ui_ux_review") is not None:
        reviewers_run.append("ui_ux")

    if cost_report is not None and cost_report.entries:
        output_fn(
            f"LLM usage: {cost_report.total_input_tokens:,} in / "
            f"{cost_report.total_output_tokens:,} out tokens, "
            f"{cost_report.total_latency_s:.1f}s, "
            f"${cost_report.total_cost_usd:.4f}"
        )

    effective_issue = issue_number or final_state.get("issue_number")
    if isinstance(effective_issue, int) and effective_issue >= 1:
        try:
            append_run_audit_log(
                workspace_root / "factory_runs.jsonl",
                repo=policy.repo,
                issue_number=effective_issue,
                status=status,
                rework_iterations=final_state.get("rework_iteration", 0),
                cost_report=cost_report,
                thread_id=thread_id,
                issue_author=issue.author if issue is not None else None,
                trigger_actor=issue.trigger_actor if issue is not None else None,
                trigger_label=policy.intake.trigger_label,
                policy_hash=final_state.get("policy_hash"),
                base_sha=final_state.get("base_sha"),
                head_sha=final_state.get("head_sha"),
                spec_hash=final_state.get("spec_hash"),
                spec_approved_by=final_state.get("spec_approved_by"),
                spec_auto_approved=final_state.get("spec_auto_approved"),
                gate_report=final_state.get("gate_report"),
                synthesized_review=final_state.get("synthesized_review"),
                reviewers_run=reviewers_run,
                risk_decision=risk_decision,
                hitl_approved_by=final_state.get("hitl_approved_by"),
                pr_number=pr.number if pr is not None else None,
                pr_url=pr.url if pr is not None else None,
                dry_run=dry_run,
            )
        except OSError as exc:
            output_fn(f"Warning: Failed to write audit log: {exc}")

    if status == "pr_opened":
        if dry_run:
            tier = risk_decision.tier.upper() if risk_decision is not None else "N/A"
            output_fn(
                f"Dry run PASSED through Stage 5 (risk={tier}; skipping push & PR)."
            )
        elif pr is not None:
            auto_note = (
                " [Auto-Merge enabled]"
                if risk_decision is not None
                and risk_decision.auto_merge_eligible
                and not error
                else ""
            )
            output_fn(f"PR opened: {pr.url} (branch: {pr.branch}){auto_note}")
        if error:
            output_fn(f"Warning: {error}")
        if worktree_str and not keep_worktree and not dry_run:
            try:
                worktree_path = Path(worktree_str)
                worktree_manager.remove_worktree(worktree_path)
                cleanup_vol = getattr(command_runner, "cleanup_worktree_volume", None)
                if callable(cleanup_vol):
                    cleanup_vol(worktree_path)
            except SandboxError as exc:
                output_fn(f"Warning: Failed to clean up worktree: {exc}")
        elif worktree_str:
            output_fn(f"Worktree preserved for inspection: {worktree_str}")
        return 0

    if status == "needs_clarification":
        action = "Dry run: would post" if dry_run else "Posted"
        output_fn(f"{action} clarifying questions on issue #{effective_issue}.")
        return 0

    if status == "rejected":
        output_fn(f"Rejected: {error or 'Intake or sign-off rejected.'}")
        if worktree_str and not keep_worktree and not dry_run:
            try:
                worktree_path = Path(worktree_str)
                worktree_manager.remove_worktree(worktree_path)
                cleanup_vol = getattr(command_runner, "cleanup_worktree_volume", None)
                if callable(cleanup_vol):
                    cleanup_vol(worktree_path)
            except SandboxError as exc:
                output_fn(f"Warning: Failed to clean up worktree: {exc}")
        elif worktree_str:
            output_fn(f"Worktree preserved for inspection: {worktree_str}")
        return 2

    output_fn(f"Escalated: {error or 'Workflow requires human attention.'}")
    if pr is not None:
        output_fn(f"Escalation Draft PR: {pr.url}")
    if worktree_str:
        output_fn(f"Worktree preserved for inspection: {worktree_str}")
    return 1


def _default_thread_id(issue_number: int) -> str:
    """Return a unique default checkpoint thread ID for a fresh `factory run`."""
    return f"issue-{issue_number}-{uuid4().hex[:8]}"


def _run_command(
    args: argparse.Namespace,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    if args.issue < 1:
        output_fn("Error: --issue must be a positive integer.")
        return 2

    loaded = _load_runtime_and_policy(args.config, output_fn=output_fn)
    if loaded is None:
        return 1
    settings, policy, stage_models, stage_model_names = loaded

    workspace_root = settings.workspace_dir.resolve()
    base_repo_path = workspace_root / "repos" / policy.owner / policy.repo_name
    worktrees_dir = workspace_root / "worktrees" / policy.owner / policy.repo_name
    checkpoints_db = workspace_root / "checkpoints.sqlite3"
    thread_id = (args.thread_id or "").strip() or _default_thread_id(args.issue)
    trace_path = workspace_root / "traces" / f"{thread_id}.jsonl"

    worktree_manager = WorktreeManager(base_repo_path, worktrees_dir)
    command_runner = DockerCommandRunner(policy.sandbox)
    visual_probe = DockerPlaywrightProbe(policy.sandbox)

    unique_models = set(stage_model_names.values())
    if len(unique_models) == 1:
        model_summary = f"model={settings.llm_model}"
    else:
        model_summary = (
            f"models(spec={stage_model_names['spec']}, "
            f"builder={stage_model_names['builder']}, "
            f"review={stage_model_names['review']}, "
            f"approver={stage_model_names['approver']})"
        )

    output_fn(
        f"Starting AI Software Factory for {policy.repo}#{args.issue} "
        f"(provider={settings.llm_provider}, {model_summary}, "
        f"thread={thread_id}, dry_run={args.dry_run})"
    )

    with (
        RestGitHubClient(
            owner=policy.owner,
            repo=policy.repo_name,
            token=settings.github_token,
        ) as github_client,
        open_sqlite_checkpointer(checkpoints_db) as checkpointer,
    ):
        deps = FactoryDependencies(
            policy=policy,
            github_client=github_client,
            worktree_manager=worktree_manager,
            command_runner=command_runner,
            spec_model=stage_models["spec"],
            builder_model=stage_models["builder"],
            review_model=stage_models["review"],
            approver_model=stage_models["approver"],
            visual_probe=visual_probe,
            model_name=settings.llm_model,
            spec_model_name=stage_model_names["spec"],
            builder_model_name=stage_model_names["builder"],
            review_model_name=stage_model_names["review"],
            approver_model_name=stage_model_names["approver"],
            progress_fn=output_fn,
            trace_path=trace_path,
            github_token=settings.github_token,
            base_ref=f"origin/{policy.default_branch}",
            dry_run=args.dry_run,
        )
        graph = build_factory_graph(deps, checkpointer=checkpointer)
        thread_config = {"configurable": {"thread_id": thread_id}}
        actor = _resolve_cli_actor(None if args.dry_run else github_client)

        initial = graph.invoke({"issue_number": args.issue}, config=thread_config)
        final_state, paused = _handle_interrupts(
            graph,
            initial,
            thread_config=thread_config,
            thread_id=thread_id,
            auto_approve_spec=args.auto_approve_spec,
            no_wait=args.no_wait,
            actor=actor,
            input_fn=input_fn,
            output_fn=output_fn,
        )

    return _finalize_cli_outcome(
        final_state,
        paused=paused,
        issue_number=args.issue,
        policy=policy,
        workspace_root=workspace_root,
        worktree_manager=worktree_manager,
        command_runner=command_runner,
        thread_id=thread_id,
        dry_run=args.dry_run,
        keep_worktree=args.keep_worktree,
        output_fn=output_fn,
    )


def _resume_command(
    args: argparse.Namespace,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    thread_id = args.thread.strip()
    if not thread_id:
        output_fn("Error: --thread must be non-empty.")
        return 2

    loaded = _load_runtime_and_policy(args.config, output_fn=output_fn)
    if loaded is None:
        return 1
    settings, policy, stage_models, stage_model_names = loaded

    workspace_root = settings.workspace_dir.resolve()
    base_repo_path = workspace_root / "repos" / policy.owner / policy.repo_name
    worktrees_dir = workspace_root / "worktrees" / policy.owner / policy.repo_name
    checkpoints_db = workspace_root / "checkpoints.sqlite3"
    trace_path = workspace_root / "traces" / f"{thread_id}.jsonl"

    if not checkpoints_db.exists():
        output_fn(f"Error: No checkpoint database found at {checkpoints_db}.")
        return 1

    worktree_manager = WorktreeManager(base_repo_path, worktrees_dir)
    command_runner = DockerCommandRunner(policy.sandbox)
    visual_probe = DockerPlaywrightProbe(policy.sandbox)
    approved = bool(args.approve)

    with (
        RestGitHubClient(
            owner=policy.owner,
            repo=policy.repo_name,
            token=settings.github_token,
        ) as github_client,
        open_sqlite_checkpointer(checkpoints_db) as checkpointer,
    ):
        deps = FactoryDependencies(
            policy=policy,
            github_client=github_client,
            worktree_manager=worktree_manager,
            command_runner=command_runner,
            spec_model=stage_models["spec"],
            builder_model=stage_models["builder"],
            review_model=stage_models["review"],
            approver_model=stage_models["approver"],
            visual_probe=visual_probe,
            model_name=settings.llm_model,
            spec_model_name=stage_model_names["spec"],
            builder_model_name=stage_model_names["builder"],
            review_model_name=stage_model_names["review"],
            approver_model_name=stage_model_names["approver"],
            progress_fn=output_fn,
            trace_path=trace_path,
            github_token=settings.github_token,
            base_ref=f"origin/{policy.default_branch}",
            dry_run=args.dry_run,
        )
        graph = build_factory_graph(deps, checkpointer=checkpointer)
        thread_config = {"configurable": {"thread_id": thread_id}}

        snapshot = graph.get_state(thread_config)
        if not snapshot.next:
            output_fn(
                f"Error: Thread '{thread_id}' has no pending HITL interrupt to resume."
            )
            return 1

        actor = _resolve_cli_actor(None if args.dry_run else github_client)
        reason = (getattr(args, "reason", "") or "").strip()
        action = "Approving" if approved else "Rejecting"
        output_fn(f"{action} pending HITL checkpoint on thread '{thread_id}'...")
        resumed = graph.invoke(
            Command(
                resume=_build_decision_payload(
                    approved=approved,
                    actor=actor,
                    reason=reason,
                    auto_approved=False,
                )
            ),
            config=thread_config,
        )
        final_state, paused = _handle_interrupts(
            graph,
            resumed,
            thread_config=thread_config,
            thread_id=thread_id,
            auto_approve_spec=False,
            no_wait=args.no_wait,
            actor=actor,
            input_fn=input_fn,
            output_fn=output_fn,
        )

    return _finalize_cli_outcome(
        final_state,
        paused=paused,
        issue_number=None,
        policy=policy,
        workspace_root=workspace_root,
        worktree_manager=worktree_manager,
        command_runner=command_runner,
        thread_id=thread_id,
        dry_run=args.dry_run,
        keep_worktree=args.keep_worktree,
        output_fn=output_fn,
    )


def _check_cli_command(cmd: list[str]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except FileNotFoundError:
        return False, f"{cmd[0]} not found on PATH"
    except subprocess.TimeoutExpired:
        return False, f"{' '.join(cmd)} timed out"

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return False, detail or f"exit code {completed.returncode}"
    first_line = (completed.stdout or "").strip().splitlines()
    return True, first_line[0] if first_line else "ok"


def _list_git_tracked_files(repo_path: Path) -> list[str] | None:
    """Return tracked POSIX paths from `git ls-files`, or None on error."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_path), "ls-files"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def _doctor_command(
    args: argparse.Namespace,
    *,
    output_fn: OutputFn = print,
) -> int:
    ok = True

    try:
        settings = RuntimeSettings()
        output_fn(
            f"[OK] RuntimeSettings loaded "
            f"(provider={settings.llm_provider}, model={settings.llm_model})"
        )
    except (ValueError, ValidationError) as exc:
        output_fn(f"[FAIL] RuntimeSettings: {exc}")
        return 1

    config_path = args.config or settings.config_path
    try:
        policy = load_repo_policy(config_path)
        output_fn(f"[OK] Policy loaded: {config_path} (repo={policy.repo})")
    except (OSError, ValueError, ValidationError) as exc:
        output_fn(f"[FAIL] Policy {config_path}: {exc}")
        return 1

    if settings.github_token.strip():
        output_fn("[OK] ASF_GITHUB_TOKEN is set")
    else:
        output_fn("[FAIL] ASF_GITHUB_TOKEN is empty")
        ok = False

    git_ok, git_detail = _check_cli_command(["git", "--version"])
    output_fn(f"[{'OK' if git_ok else 'FAIL'}] Git: {git_detail}")
    ok = ok and git_ok

    docker_ok, docker_detail = _check_cli_command(
        ["docker", "info", "--format", "{{.ServerVersion}}"]
    )
    output_fn(f"[{'OK' if docker_ok else 'FAIL'}] Docker daemon: {docker_detail}")
    ok = ok and docker_ok

    if docker_ok:
        img_ok, img_detail = _check_cli_command(
            ["docker", "image", "inspect", "--format", "{{.Id}}", policy.sandbox.image]
        )
        if img_ok:
            output_fn(f"[OK] Sandbox image present: {policy.sandbox.image}")
        else:
            output_fn(
                f"[FAIL] Sandbox image missing: {policy.sandbox.image} ({img_detail})"
            )
            ok = False

    base_repo_path = (
        settings.workspace_dir.resolve() / "repos" / policy.owner / policy.repo_name
    )
    if git_ok and (base_repo_path / ".git").exists():
        tracked = _list_git_tracked_files(base_repo_path)
        if tracked is not None:
            unmatched_risk = find_unmatched_policy_patterns(
                tracked, policy.risk_policy.high_risk_paths
            )
            for pattern in unmatched_risk:
                output_fn(
                    f"[WARN] Policy risk_policy.high_risk_paths pattern matches 0 "
                    f"tracked files: {pattern}"
                )
            if not unmatched_risk and policy.risk_policy.high_risk_paths:
                output_fn("[OK] All risk_policy.high_risk_paths patterns match files")

            if policy.ui_review is not None:
                unmatched_ui = find_unmatched_policy_patterns(
                    tracked, policy.ui_review.watch_paths
                )
                for pattern in unmatched_ui:
                    output_fn(
                        f"[WARN] Policy ui_review.watch_paths pattern matches 0 "
                        f"tracked files: {pattern}"
                    )
                if not unmatched_ui:
                    output_fn("[OK] All ui_review.watch_paths patterns match files")

    return 0 if ok else 1


def _reconcile_command(
    args: argparse.Namespace,
    *,
    output_fn: OutputFn = print,
) -> int:
    try:
        settings = RuntimeSettings()
        config_path = args.config or settings.config_path
        policy = load_repo_policy(config_path)
    except (OSError, ValueError, ValidationError) as exc:
        output_fn(f"Configuration error: {exc}")
        return 1

    if not settings.github_token.strip():
        output_fn("Configuration error: ASF_GITHUB_TOKEN is required to access GitHub.")
        return 1

    ledger_path = (
        args.ledger
        if args.ledger is not None
        else settings.workspace_dir.resolve() / "factory_runs.jsonl"
    )
    if not ledger_path.exists():
        output_fn(f"No provenance ledger found at {ledger_path}.")
        return 0

    try:
        with RestGitHubClient(
            owner=policy.owner,
            repo=policy.repo_name,
            token=settings.github_token,
        ) as github_client:
            summary = reconcile_ledger(
                ledger_path,
                repo=policy.repo,
                default_branch=policy.default_branch,
                github_client=github_client,
                revert_window_days=args.revert_window_days,
                include_dry_runs=args.include_dry_runs,
            )
    except (OSError, ValueError, GitHubClientError) as exc:
        output_fn(f"Reconcile failed: {exc}")
        return 1

    output_fn(format_economics_table(summary))
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    """CLI entrypoint registered as `factory` in pyproject.toml."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "run":
        return _run_command(args, input_fn=input_fn, output_fn=output_fn)
    if args.command == "resume":
        return _resume_command(args, input_fn=input_fn, output_fn=output_fn)
    if args.command == "doctor":
        return _doctor_command(args, output_fn=output_fn)
    if args.command == "reconcile":
        return _reconcile_command(args, output_fn=output_fn)

    output_fn(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
