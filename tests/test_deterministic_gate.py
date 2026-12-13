from pathlib import Path

from software_factory.config import DeterministicGatePolicy
from software_factory.deterministic_gate import (
    BANDIT_COMMAND,
    GITLEAKS_COMMAND,
    build_gate_commands,
    format_gate_markdown,
    run_deterministic_gate,
)
from software_factory.state import CommandResult, GateReport


class FakeCommandRunner:
    """Offline CommandRunner test double returning scripted CommandResults."""

    def __init__(self, results_by_command: dict[str, CommandResult]) -> None:
        self._results = results_by_command
        self.calls: list[tuple[str, Path, int]] = []

    def run(
        self,
        command: str,
        *,
        workdir: Path,
        timeout_s: int,
    ) -> CommandResult:
        self.calls.append((command, workdir, timeout_s))
        return self._results[command]


# --- build_gate_commands ---


def test_build_gate_commands_appends_gitleaks_and_bandit_when_enabled() -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run ruff check .", "uv run pytest -v"],
        enable_gitleaks=True,
        enable_bandit=True,
    )
    assert build_gate_commands(policy) == [
        "uv run ruff check .",
        "uv run pytest -v",
        GITLEAKS_COMMAND,
        BANDIT_COMMAND,
    ]


def test_build_gate_commands_omits_disabled_scanners() -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run pytest -v"],
        enable_gitleaks=False,
        enable_bandit=False,
    )
    assert build_gate_commands(policy) == ["uv run pytest -v"]


def test_build_gate_commands_avoids_duplicates_without_false_substring_match() -> None:
    policy = DeterministicGatePolicy(
        commands=[
            "uv run pytest tests/test_bandit.py",
            "gitleaks detect --source .",
        ],
        enable_gitleaks=True,
        enable_bandit=True,
    )
    commands = build_gate_commands(policy)

    # Custom gitleaks command is NOT duplicated.
    assert sum("gitleaks" in cmd for cmd in commands) == 1
    # `tests/test_bandit.py` does NOT suppress appending the real bandit check.
    assert BANDIT_COMMAND in commands


# --- run_deterministic_gate ---


def test_run_deterministic_gate_all_pass(tmp_path: Path) -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run ruff check .", "uv run pytest -v"],
        enable_gitleaks=True,
        enable_bandit=False,
    )
    runner = FakeCommandRunner(
        {
            "uv run ruff check .": CommandResult(
                command="uv run ruff check .", exit_code=0, duration_s=0.3
            ),
            "uv run pytest -v": CommandResult(
                command="uv run pytest -v", exit_code=0, duration_s=1.2
            ),
            GITLEAKS_COMMAND: CommandResult(
                command=GITLEAKS_COMMAND, exit_code=0, duration_s=0.5
            ),
        }
    )

    report = run_deterministic_gate(
        runner=runner,
        policy=policy,
        workdir=tmp_path,
        timeout_s=90,
    )

    assert report.passed is True
    assert len(report.checks) == 3
    assert runner.calls == [
        ("uv run ruff check .", tmp_path, 90),
        ("uv run pytest -v", tmp_path, 90),
        (GITLEAKS_COMMAND, tmp_path, 90),
    ]


def test_run_deterministic_gate_runs_all_checks_by_default_on_failure(
    tmp_path: Path,
) -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run ruff check .", "uv run pytest -v"],
        enable_gitleaks=False,
        enable_bandit=True,
    )
    runner = FakeCommandRunner(
        {
            "uv run ruff check .": CommandResult(
                command="uv run ruff check .", exit_code=1, stdout="F401 unused import"
            ),
            "uv run pytest -v": CommandResult(
                command="uv run pytest -v", exit_code=1, stdout="1 failed"
            ),
            BANDIT_COMMAND: CommandResult(command=BANDIT_COMMAND, exit_code=0),
        }
    )

    report = run_deterministic_gate(
        runner=runner,
        policy=policy,
        workdir=tmp_path,
        timeout_s=60,
    )

    assert report.passed is False
    # All 3 checks ran so the Builder sees every failure in one rework iteration.
    assert [cmd for cmd, _, _ in runner.calls] == [
        "uv run ruff check .",
        "uv run pytest -v",
        BANDIT_COMMAND,
    ]


def test_run_deterministic_gate_fail_fast_stops_at_first_failure(
    tmp_path: Path,
) -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run ruff check .", "uv run pytest -v"],
        enable_gitleaks=False,
        enable_bandit=True,
    )
    runner = FakeCommandRunner(
        {
            "uv run ruff check .": CommandResult(
                command="uv run ruff check .", exit_code=1
            ),
            "uv run pytest -v": CommandResult(command="uv run pytest -v", exit_code=0),
            BANDIT_COMMAND: CommandResult(command=BANDIT_COMMAND, exit_code=0),
        }
    )

    report = run_deterministic_gate(
        runner=runner,
        policy=policy,
        workdir=tmp_path,
        timeout_s=60,
        fail_fast=True,
    )

    assert report.passed is False
    assert [cmd for cmd, _, _ in runner.calls] == ["uv run ruff check ."]


def test_run_deterministic_gate_handles_timeout(tmp_path: Path) -> None:
    policy = DeterministicGatePolicy(
        commands=["uv run pytest -v"],
        enable_gitleaks=False,
        enable_bandit=False,
    )
    runner = FakeCommandRunner(
        {
            "uv run pytest -v": CommandResult(
                command="uv run pytest -v",
                exit_code=None,
                timed_out=True,
                duration_s=120.0,
            )
        }
    )

    report = run_deterministic_gate(
        runner=runner,
        policy=policy,
        workdir=tmp_path,
        timeout_s=120,
    )

    assert report.passed is False
    markdown = format_gate_markdown(report)
    assert "TIMED OUT" in markdown
    assert "120.0s" in markdown


# --- format_gate_markdown ---


def test_format_gate_markdown_renders_table_and_escapes_pipes() -> None:
    report = GateReport(
        checks=[
            CommandResult(
                command="uv run ruff check .",
                exit_code=0,
                duration_s=0.42,
            ),
            CommandResult(
                command="cmd1 | cmd2",
                exit_code=2,
                duration_s=1.5,
            ),
            CommandResult(
                command="sleep 999",
                exit_code=None,
                timed_out=True,
                duration_s=60.0,
            ),
        ]
    )

    markdown = format_gate_markdown(report)

    assert "| Check | Status | Duration |" in markdown
    assert "| `uv run ruff check .` | PASS | 0.4s |" in markdown
    assert "| `cmd1 \\| cmd2` | FAIL (exit 2) | 1.5s |" in markdown
    assert "| `sleep 999` | TIMED OUT | 60.0s |" in markdown


def test_format_gate_markdown_handles_empty_report() -> None:
    assert (
        format_gate_markdown(GateReport(checks=[]))
        == "_No deterministic gate checks were executed._"
    )
