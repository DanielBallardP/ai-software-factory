"""Stage 3.5 hard deterministic gate (non-LLM).

Runs linting, formatting, tests, secret scanning (gitleaks), and SAST (bandit)
inside the sandbox via CommandRunner before any LLM reviewer or PR delivery step.
"""

from pathlib import Path

from software_factory.config import DeterministicGatePolicy
from software_factory.sandbox import CommandRunner
from software_factory.state import CommandResult, GateReport

GITLEAKS_COMMAND = "gitleaks detect --no-git --source . --redact"
BANDIT_COMMAND = "bandit -r src -q -ll"


def _has_tool(commands: list[str], tool_name: str) -> bool:
    """Return True if tool_name already appears as a command token."""
    return any(tool_name in cmd.split() for cmd in commands)


def build_gate_commands(policy: DeterministicGatePolicy) -> list[str]:
    """Assemble the ordered deterministic gate commands from repo policy."""
    gate_commands = list(policy.commands)

    if policy.enable_gitleaks and not _has_tool(gate_commands, "gitleaks"):
        gate_commands.append(GITLEAKS_COMMAND)
    if policy.enable_bandit and not _has_tool(gate_commands, "bandit"):
        gate_commands.append(BANDIT_COMMAND)
    return gate_commands


def run_deterministic_gate(
    *,
    runner: CommandRunner,
    policy: DeterministicGatePolicy,
    workdir: Path,
    timeout_s: int,
    fail_fast: bool = False,
) -> GateReport:
    """Execute every configured gate command in the sandbox and return a GateReport."""
    gate_commands = build_gate_commands(policy)
    command_results: list[CommandResult] = []

    for command in gate_commands:
        command_result = runner.run(command, workdir=workdir, timeout_s=timeout_s)
        command_results.append(command_result)

        if fail_fast and not command_result.passed:
            break

    return GateReport(checks=command_results)


def format_gate_markdown(report: GateReport) -> str:
    """Render a compact Markdown audit table suitable for GitHub PR descriptions."""
    if not report.checks:
        return "_No deterministic gate checks were executed._"

    lines = [
        "| Check | Status | Duration |",
        "|---|---|---|",
    ]
    for check in report.checks:
        if check.passed:
            status = "PASS"
        elif check.timed_out:
            status = "TIMED OUT"
        else:
            status = f"FAIL (exit {check.exit_code})"

        escaped_cmd = check.command.replace("|", "\\|")
        lines.append(f"| `{escaped_cmd}` | {status} | {check.duration_s:.1f}s |")

    return "\n".join(lines)
