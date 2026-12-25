import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.types import Command

from software_factory import cli as cli_module
from software_factory.cli import _handle_interrupts, main
from software_factory.config import (
    DeterministicGatePolicy,
    IntakePolicy,
    RepoPolicyConfig,
    RuntimeSettings,
    SandboxPolicy,
)
from software_factory.state import RunCostReport, StageUsage


def _sample_policy() -> RepoPolicyConfig:
    return RepoPolicyConfig(
        repo="DanielBallardP/project-assistant",
        default_branch="main",
        intake=IntakePolicy(
            trigger_label="ai-factory",
            allowed_actors=["DanielBallardP"],
            require_spec_approval=True,
        ),
        sandbox=SandboxPolicy(image="asf-test:latest"),
        deterministic_gate=DeterministicGatePolicy(
            commands=["uv run pytest -v"],
            enable_gitleaks=False,
            enable_bandit=False,
        ),
    )


def test_cli_run_rejects_non_positive_issue() -> None:
    output: list[str] = []
    code = main(["run", "--issue", "0"], output_fn=output.append)
    assert code == 2
    assert any("positive integer" in line for line in output)


def test_cli_run_requires_github_token_and_valid_llm_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: _sample_policy())

    # Missing token
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(github_token="", _env_file=None),
    )
    out_tok: list[str] = []
    assert (
        main(["run", "--issue", "1", "--config", str(cfg)], output_fn=out_tok.append)
        == 1
    )
    assert any("ASF_GITHUB_TOKEN" in line for line in out_tok)

    # Blank LLM model
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(github_token="ghp_ok", llm_model="   ", _env_file=None),
    )
    out_llm: list[str] = []
    assert (
        main(["run", "--issue", "1", "--config", str(cfg)], output_fn=out_llm.append)
        == 1
    )
    assert any("Configuration error" in line for line in out_llm)


def test_cli_handle_interrupts_approve_reject_eof_auto_and_unknown() -> None:
    class _FakeInterruptGraph:
        def __init__(self) -> None:
            self.resumed: list[Any] = []

        def invoke(
            self, cmd: Command[Any], *, config: dict[str, Any]
        ) -> dict[str, Any]:
            self.resumed.append(cmd.resume)
            return {"status": "pr_opened" if cmd.resume is True else "rejected"}

    interrupt_payload = {
        "__interrupt__": [
            SimpleNamespace(
                value={
                    "kind": "spec_approval",
                    "issue_number": 7,
                    "issue_title": "Test",
                    "spec_markdown": "### Spec",
                }
            )
        ]
    }
    thread_cfg = {"configurable": {"thread_id": "issue-7"}}

    g_yes = _FakeInterruptGraph()
    res_yes = _handle_interrupts(
        g_yes,
        interrupt_payload,
        thread_config=thread_cfg,
        auto_approve_spec=False,
        input_fn=lambda _: "yes",
        output_fn=lambda _: None,
    )
    assert res_yes["status"] == "pr_opened"
    assert g_yes.resumed == [True]

    g_eof = _FakeInterruptGraph()

    def _raise_eof(_: str) -> str:
        raise EOFError

    res_eof = _handle_interrupts(
        g_eof,
        interrupt_payload,
        thread_config=thread_cfg,
        auto_approve_spec=False,
        input_fn=_raise_eof,
        output_fn=lambda _: None,
    )
    assert res_eof["status"] == "rejected"
    assert g_eof.resumed == [False]

    g_auto = _FakeInterruptGraph()
    res_auto = _handle_interrupts(
        g_auto,
        interrupt_payload,
        thread_config=thread_cfg,
        auto_approve_spec=True,
        input_fn=lambda _: pytest.fail("input_fn should not be called"),
        output_fn=lambda _: None,
    )
    assert res_auto["status"] == "pr_opened"
    assert g_auto.resumed == [True]

    g_unknown = _FakeInterruptGraph()
    res_unknown = _handle_interrupts(
        g_unknown,
        {"__interrupt__": [SimpleNamespace(value={"kind": "something_else"})]},
        thread_config=thread_cfg,
        auto_approve_spec=True,
        input_fn=lambda _: "y",
        output_fn=lambda _: None,
    )
    assert res_unknown["status"] == "rejected"
    assert g_unknown.resumed == [False]


def test_cli_run_dry_run_preserves_worktree_and_prints_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: _sample_policy())
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(
            github_token="ghp_ok",
            workspace_dir=tmp_path / "ws",
            _env_file=None,
        ),
    )
    monkeypatch.setattr(cli_module, "build_chat_model", lambda _: object())
    monkeypatch.setattr(cli_module, "DockerCommandRunner", lambda _: object())
    monkeypatch.setattr(cli_module, "DockerPlaywrightProbe", lambda _: object())

    class _DummyGH:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_DummyGH":
            return self

        def __exit__(self, *_: object) -> None:
            pass

    class _DummyGraph:
        def invoke(self, state: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            return {
                "status": "pr_opened",
                "worktree_path": str(tmp_path / "ws" / "wt-42"),
                "cost_report": RunCostReport(
                    entries=[
                        StageUsage(
                            stage="spec_writer",
                            model="gemini-3.5-flash",
                            input_tokens=1000,
                            output_tokens=200,
                            latency_s=1.5,
                            cost_usd=0.0008,
                        )
                    ]
                ),
            }

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyGH)
    monkeypatch.setattr(
        cli_module, "build_factory_graph", lambda deps, **kw: _DummyGraph()
    )

    output: list[str] = []
    code = main(
        ["run", "--issue", "42", "--config", str(cfg), "--dry-run"],
        output_fn=output.append,
    )
    assert code == 0
    assert any("LLM usage: 1,000 in / 200 out" in line for line in output)
    assert any("Dry run PASSED" in line for line in output)
    assert any("Worktree preserved for inspection" in line for line in output)

    audit_file = tmp_path / "ws" / "factory_runs.jsonl"
    assert audit_file.exists()
    record = json.loads(audit_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["issue_number"] == 42
    assert record["status"] == "pr_opened"
    assert record["total_input_tokens"] == 1000


def test_cli_doctor_reports_ok_and_missing_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: _sample_policy())
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(github_token="ghp_ok", _env_file=None),
    )
    monkeypatch.setattr(cli_module, "_check_cli_command", lambda cmd: (True, "ok"))

    ok_out: list[str] = []
    assert main(["doctor", "--config", str(cfg)], output_fn=ok_out.append) == 0
    assert all(line.startswith("[OK]") for line in ok_out)

    # Missing sandbox image -> exit 1
    def _missing_image(cmd: list[str]) -> tuple[bool, str]:
        if cmd[:3] == ["docker", "image", "inspect"]:
            return False, "No such image"
        return True, "ok"

    monkeypatch.setattr(cli_module, "_check_cli_command", _missing_image)
    fail_out: list[str] = []
    assert main(["doctor", "--config", str(cfg)], output_fn=fail_out.append) == 1
    assert any("[FAIL] Sandbox image missing" in line for line in fail_out)
