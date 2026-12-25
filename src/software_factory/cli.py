"""Command-line entrypoint for the AI Software Factory (`factory`)."""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langgraph.types import Command
from pydantic import ValidationError

from software_factory.config import RuntimeSettings, load_repo_policy
from software_factory.github_client import RestGitHubClient
from software_factory.graph import (
    FactoryDependencies,
    build_factory_graph,
    build_memory_checkpointer,
)
from software_factory.llm import build_chat_model
from software_factory.observability import append_run_audit_log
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
        help="Run the Slice 1 pipeline on one authorized GitHub issue.",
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
        "--dry-run",
        action="store_true",
        help="Run locally through the deterministic gate without pushing or posting.",
    )
    run_parser.add_argument(
        "--auto-approve-spec",
        action="store_true",
        help="Skip spec sign-off prompt when require_spec_approval is true.",
    )
    run_parser.add_argument(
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
    return parser


def _prompt_yes_no(prompt: str, input_fn: InputFn) -> bool:
    """Prompt the user fail-closed (anything other than 'y'/'yes' returns False)."""
    try:
        answer = input_fn(prompt).strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _handle_interrupts(
    graph: Any,
    initial_result: dict[str, Any],
    *,
    thread_config: dict[str, Any],
    auto_approve_spec: bool,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict[str, Any]:
    """Drive LangGraph interrupt() pauses interactively until graph completion."""
    result = initial_result
    while interrupts := result.get("__interrupt__"):
        payload = interrupts[0].value
        if isinstance(payload, dict) and payload.get("kind") == "spec_approval":
            issue_num = payload.get("issue_number")
            issue_title = payload.get("issue_title", "")
            spec_md = payload.get("spec_markdown", "")
            output_fn(
                f"\n--- Spec Sign-Off Required (Issue #{issue_num}: {issue_title}) ---"
            )
            output_fn(str(spec_md))
            output_fn("-" * 60)
            if auto_approve_spec:
                output_fn("Auto-approving specification (--auto-approve-spec).")
                approved = True
            else:
                approved = _prompt_yes_no(
                    "Approve specification and start Builder? [y/N]: ",
                    input_fn,
                )
            result = graph.invoke(Command(resume=approved), config=thread_config)
        else:
            output_fn(f"Unhandled graph interrupt: {payload!r}; aborting fail-closed.")
            result = graph.invoke(Command(resume=False), config=thread_config)
    return result


def _run_command(
    args: argparse.Namespace,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    if args.issue < 1:
        output_fn("Error: --issue must be a positive integer.")
        return 2

    try:
        settings = RuntimeSettings()
        config_path = args.config or settings.config_path
        policy = load_repo_policy(config_path)
    except (OSError, ValueError, ValidationError) as exc:
        output_fn(f"Configuration error: {exc}")
        return 1

    if not settings.github_token.strip():
        output_fn(
            "Configuration error: ASF_GITHUB_TOKEN is required to fetch GitHub issues."
        )
        return 1

    try:
        model = build_chat_model(settings)
    except ValueError as exc:
        output_fn(f"Configuration error: {exc}")
        return 1

    workspace_root = settings.workspace_dir.resolve()
    base_repo_path = workspace_root / "repos" / policy.owner / policy.repo_name
    worktrees_dir = workspace_root / "worktrees" / policy.owner / policy.repo_name

    worktree_manager = WorktreeManager(base_repo_path, worktrees_dir)
    command_runner = DockerCommandRunner(policy.sandbox)
    visual_probe = DockerPlaywrightProbe(policy.sandbox)

    output_fn(
        f"Starting AI Software Factory for {policy.repo}#{args.issue} "
        f"(provider={settings.llm_provider}, model={settings.llm_model}, "
        f"dry_run={args.dry_run})"
    )

    with RestGitHubClient(
        owner=policy.owner,
        repo=policy.repo_name,
        token=settings.github_token,
    ) as github_client:
        deps = FactoryDependencies(
            policy=policy,
            github_client=github_client,
            worktree_manager=worktree_manager,
            command_runner=command_runner,
            spec_model=model,
            builder_model=model,
            review_model=model,
            visual_probe=visual_probe,
            model_name=settings.llm_model,
            github_token=settings.github_token,
            base_ref=f"origin/{policy.default_branch}",
            dry_run=args.dry_run,
        )
        graph = build_factory_graph(deps, checkpointer=build_memory_checkpointer())
        thread_config = {"configurable": {"thread_id": f"issue-{args.issue}"}}

        initial = graph.invoke({"issue_number": args.issue}, config=thread_config)
        final_state = _handle_interrupts(
            graph,
            initial,
            thread_config=thread_config,
            auto_approve_spec=args.auto_approve_spec,
            input_fn=input_fn,
            output_fn=output_fn,
        )

    status = final_state.get("status", "escalated")
    pr = final_state.get("pr")
    error = final_state.get("error")
    worktree_str = final_state.get("worktree_path")

    cost_report = final_state.get("cost_report")
    if cost_report is not None and cost_report.entries:
        output_fn(
            f"LLM usage: {cost_report.total_input_tokens:,} in / "
            f"{cost_report.total_output_tokens:,} out tokens, "
            f"{cost_report.total_latency_s:.1f}s, "
            f"${cost_report.total_cost_usd:.4f}"
        )
    try:
        append_run_audit_log(
            workspace_root / "factory_runs.jsonl",
            repo=policy.repo,
            issue_number=args.issue,
            status=status,
            rework_iterations=final_state.get("rework_iteration", 0),
            cost_report=cost_report,
        )
    except OSError as exc:
        output_fn(f"Warning: Failed to write audit log: {exc}")

    if status == "pr_opened":
        if args.dry_run:
            output_fn(
                "Dry run PASSED all deterministic checks (skipping push & PR creation)."
            )
        elif pr is not None:
            output_fn(f"Draft PR opened: {pr.url} (branch: {pr.branch})")
        if worktree_str and not args.keep_worktree and not args.dry_run:
            try:
                worktree_manager.remove_worktree(Path(worktree_str))
            except SandboxError as exc:
                output_fn(f"Warning: Failed to clean up worktree: {exc}")
        elif worktree_str:
            output_fn(f"Worktree preserved for inspection: {worktree_str}")
        return 0

    if status == "needs_clarification":
        action = "Dry run: would post" if args.dry_run else "Posted"
        output_fn(f"{action} clarifying questions on issue #{args.issue}.")
        return 0

    if status == "rejected":
        output_fn(f"Rejected: {error or 'Intake or sign-off rejected.'}")
        return 2

    output_fn(f"Escalated: {error or 'Workflow requires human attention.'}")
    if pr is not None:
        output_fn(f"Escalation Draft PR: {pr.url}")
    if worktree_str:
        output_fn(f"Worktree preserved for inspection: {worktree_str}")
    return 1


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

    return 0 if ok else 1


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
    if args.command == "doctor":
        return _doctor_command(args, output_fn=output_fn)

    output_fn(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
