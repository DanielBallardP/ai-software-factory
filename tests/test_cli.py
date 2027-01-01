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
    RiskPolicy,
    RuntimeSettings,
    SandboxPolicy,
    UIReviewPolicy,
)
from software_factory.state import (
    PullRequestResult,
    RiskDecision,
    RunCostReport,
    StageUsage,
)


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


def test_cli_handle_interrupts_spec_high_risk_no_wait_and_unknown() -> None:
    class _FakeInterruptGraph:
        def __init__(self) -> None:
            self.resumed: list[Any] = []

        def invoke(
            self, cmd: Command[Any], *, config: dict[str, Any]
        ) -> dict[str, Any]:
            self.resumed.append(cmd.resume)
            approved = (
                cmd.resume.get("approved") is True
                if isinstance(cmd.resume, dict)
                else cmd.resume is True
            )
            return {"status": "pr_opened" if approved else "rejected"}

    spec_interrupt = {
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
    high_risk_interrupt = {
        "__interrupt__": [
            SimpleNamespace(
                value={
                    "kind": "high_risk_approval",
                    "issue_number": 7,
                    "issue_title": "Auth tweak",
                    "pr_number": 99,
                    "pr_url": "https://github.com/DanielBallardP/project-assistant/pull/99",
                    "risk_markdown": "**Risk Tier:** HIGH RISK",
                }
            )
        ]
    }
    thread_cfg = {"configurable": {"thread_id": "issue-7"}}

    g_yes = _FakeInterruptGraph()
    res_yes, paused_yes = _handle_interrupts(
        g_yes,
        spec_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=False,
        no_wait=False,
        input_fn=lambda _: "yes",
        output_fn=lambda _: None,
    )
    assert paused_yes is False
    assert res_yes["status"] == "pr_opened"
    assert g_yes.resumed == [{"approved": True, "auto_approved": False}]

    g_eof = _FakeInterruptGraph()

    def _raise_eof(_: str) -> str:
        raise EOFError

    res_eof, paused_eof = _handle_interrupts(
        g_eof,
        spec_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=False,
        no_wait=False,
        input_fn=_raise_eof,
        output_fn=lambda _: None,
    )
    assert paused_eof is False
    assert res_eof["status"] == "rejected"
    assert g_eof.resumed == [{"approved": False, "auto_approved": False}]

    g_auto = _FakeInterruptGraph()
    res_auto, paused_auto = _handle_interrupts(
        g_auto,
        spec_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=True,
        no_wait=False,
        input_fn=lambda _: pytest.fail("input_fn should not be called"),
        output_fn=lambda _: None,
    )
    assert paused_auto is False
    assert res_auto["status"] == "pr_opened"
    assert g_auto.resumed == [
        {"approved": True, "actor": "auto", "auto_approved": True}
    ]

    # --auto-approve-spec must NOT bypass human sign-off when spec requests deps
    dep_spec_interrupt = {
        "__interrupt__": [
            SimpleNamespace(
                value={
                    "kind": "spec_approval",
                    "issue_number": 7,
                    "issue_title": "Add httpx",
                    "requested_dependencies": ["httpx"],
                    "spec_markdown": "### Spec",
                }
            )
        ]
    }
    g_dep = _FakeInterruptGraph()
    dep_prompts: list[str] = []
    dep_out: list[str] = []
    res_dep, paused_dep = _handle_interrupts(
        g_dep,
        dep_spec_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=True,
        no_wait=False,
        input_fn=lambda p: (dep_prompts.append(p), "y")[1],
        output_fn=dep_out.append,
    )
    assert paused_dep is False
    assert res_dep["status"] == "pr_opened"
    assert g_dep.resumed == [{"approved": True, "auto_approved": False}]
    assert len(dep_prompts) == 1
    assert any("Cannot auto-approve" in ln for ln in dep_out)

    # Critical safety invariant: --auto-approve-spec NEVER bypasses Stage 5 HIGH RISK
    g_hr = _FakeInterruptGraph()
    hr_prompts: list[str] = []

    def _hr_input(prompt: str) -> str:
        hr_prompts.append(prompt)
        return "y"

    res_hr, paused_hr = _handle_interrupts(
        g_hr,
        high_risk_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=True,
        no_wait=False,
        input_fn=_hr_input,
        output_fn=lambda _: None,
    )
    assert paused_hr is False
    assert res_hr["status"] == "pr_opened"
    assert g_hr.resumed == [{"approved": True, "auto_approved": False}]
    assert len(hr_prompts) == 1
    assert "HIGH RISK" in hr_prompts[0]

    # --no-wait exits cleanly without invoking resume and prints resume instructions
    g_nw = _FakeInterruptGraph()
    nw_out: list[str] = []
    res_nw, paused_nw = _handle_interrupts(
        g_nw,
        high_risk_interrupt,
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=True,
        no_wait=True,
        input_fn=lambda _: pytest.fail("input_fn should not be called with --no-wait"),
        output_fn=nw_out.append,
    )
    assert paused_nw is True
    assert res_nw is high_risk_interrupt
    assert g_nw.resumed == []
    assert any("factory resume --thread issue-7 --approve" in ln for ln in nw_out)

    g_unknown = _FakeInterruptGraph()
    res_unknown, paused_unknown = _handle_interrupts(
        g_unknown,
        {"__interrupt__": [SimpleNamespace(value={"kind": "something_else"})]},
        thread_config=thread_cfg,
        thread_id="issue-7",
        auto_approve_spec=True,
        no_wait=False,
        input_fn=lambda _: "y",
        output_fn=lambda _: None,
    )
    assert paused_unknown is False
    assert res_unknown["status"] == "rejected"
    assert g_unknown.resumed == [{"approved": False, "auto_approved": False}]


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
    assert (tmp_path / "ws" / "checkpoints.sqlite3").exists()
    record = json.loads(audit_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["issue_number"] == 42
    assert record["status"] == "pr_opened"
    assert record["dry_run"] is True
    assert record["total_input_tokens"] == 1000


def test_cli_run_no_wait_pauses_cleanly_without_writing_audit_log(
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

    class _PausingGraph:
        def invoke(self, state: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            return {
                "__interrupt__": [
                    SimpleNamespace(
                        value={
                            "kind": "high_risk_approval",
                            "issue_number": 42,
                            "issue_title": "Auth change",
                            "pr_url": "https://github.com/DanielBallardP/project-assistant/pull/99",
                            "risk_markdown": "**Risk Tier:** HIGH RISK",
                        }
                    )
                ]
            }

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyGH)
    monkeypatch.setattr(
        cli_module, "build_factory_graph", lambda deps, **kw: _PausingGraph()
    )

    output: list[str] = []
    code = main(
        [
            "run",
            "--issue",
            "42",
            "--thread-id",
            "issue-42",
            "--config",
            str(cfg),
            "--no-wait",
        ],
        output_fn=output.append,
    )
    assert code == 0
    assert any("factory resume --thread issue-42 --approve" in ln for ln in output)
    assert not (tmp_path / "ws" / "factory_runs.jsonl").exists()


def test_cli_run_generates_unique_default_thread_ids_across_runs(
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

    seen_threads: list[str] = []

    class _RecordingGraph:
        def invoke(self, state: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            seen_threads.append(config["configurable"]["thread_id"])
            return {"status": "pr_opened"}

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyGH)
    monkeypatch.setattr(
        cli_module, "build_factory_graph", lambda deps, **kw: _RecordingGraph()
    )

    assert (
        main(
            ["run", "--issue", "42", "--config", str(cfg), "--dry-run"],
            output_fn=lambda _: None,
        )
        == 0
    )
    assert (
        main(
            ["run", "--issue", "42", "--config", str(cfg), "--dry-run"],
            output_fn=lambda _: None,
        )
        == 0
    )
    assert len(seen_threads) == 2
    assert all(tid.startswith("issue-42-") for tid in seen_threads)
    assert seen_threads[0] != seen_threads[1]


def test_cli_run_routes_per_stage_models_and_reuses_identical_instances(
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
            llm_model="gemini-3.5-flash",
            builder_model="gemini-3.5-pro",
            workspace_dir=tmp_path / "ws",
            _env_file=None,
        ),
    )
    built_calls: list[str | None] = []

    def _fake_build_model(
        settings: RuntimeSettings, *, model_override: str | None = None
    ) -> object:
        built_calls.append(model_override)
        return {"model": model_override or settings.llm_model}

    monkeypatch.setattr(cli_module, "build_chat_model", _fake_build_model)
    monkeypatch.setattr(cli_module, "DockerCommandRunner", lambda _: object())
    monkeypatch.setattr(cli_module, "DockerPlaywrightProbe", lambda _: object())

    class _DummyGH:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_DummyGH":
            return self

        def __exit__(self, *_: object) -> None:
            pass

    captured_deps: list[Any] = []

    class _DummyGraph:
        def invoke(self, state: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            return {"status": "pr_opened"}

    def _capture_graph(deps: Any, **kw: Any) -> _DummyGraph:
        captured_deps.append(deps)
        return _DummyGraph()

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyGH)
    monkeypatch.setattr(cli_module, "build_factory_graph", _capture_graph)

    output: list[str] = []
    code = main(
        ["run", "--issue", "42", "--config", str(cfg), "--dry-run"],
        output_fn=output.append,
    )
    assert code == 0
    # Flash built once (reused for spec, review, approver) + Pro built once for builder
    assert built_calls == [None, "gemini-3.5-pro"]
    deps = captured_deps[0]
    assert deps.spec_model is deps.review_model
    assert deps.spec_model is deps.approver_model
    assert deps.builder_model is not deps.spec_model
    assert deps.builder_model_name == "gemini-3.5-pro"
    assert deps.review_model_name == "gemini-3.5-flash"
    assert deps.trace_path is not None
    assert any("builder=gemini-3.5-pro" in line for line in output)


def test_cli_resume_handles_missing_db_non_paused_approve_and_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    ws_dir = tmp_path / "ws"
    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: _sample_policy())
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(
            github_token="ghp_ok",
            workspace_dir=ws_dir,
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

        def get_authenticated_user(self) -> str:
            return "DanielBallardP"

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyGH)

    # 1. Missing SQLite DB -> exit 1
    out_missing: list[str] = []
    assert (
        main(
            ["resume", "--thread", "issue-42", "--approve", "--config", str(cfg)],
            output_fn=out_missing.append,
        )
        == 1
    )
    assert any("No checkpoint database found" in ln for ln in out_missing)

    # Create DB file so subsequent cases reach graph.get_state()
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "checkpoints.sqlite3").touch()

    # 2. Thread has no pending interrupt -> exit 1
    class _IdleGraph:
        def get_state(self, config: dict[str, Any]) -> Any:
            return SimpleNamespace(next=())

    monkeypatch.setattr(
        cli_module, "build_factory_graph", lambda deps, **kw: _IdleGraph()
    )
    out_idle: list[str] = []
    assert (
        main(
            ["resume", "--thread", "issue-42", "--approve", "--config", str(cfg)],
            output_fn=out_idle.append,
        )
        == 1
    )
    assert any("no pending HITL interrupt" in ln for ln in out_idle)

    # 3. Resume --approve -> exit 0, prints PR URL & writes audit log
    class _ResumableGraph:
        def __init__(self) -> None:
            self.resumed_values: list[Any] = []

        def get_state(self, config: dict[str, Any]) -> Any:
            return SimpleNamespace(next=("hitl_approval",))

        def invoke(
            self, cmd: Command[Any], *, config: dict[str, Any]
        ) -> dict[str, Any]:
            self.resumed_values.append(cmd.resume)
            is_approved = (
                cmd.resume.get("approved") is True
                if isinstance(cmd.resume, dict)
                else cmd.resume is True
            )
            if is_approved:
                return {
                    "issue_number": 42,
                    "status": "pr_opened",
                    "pr": PullRequestResult(
                        number=99,
                        url="https://github.com/DanielBallardP/project-assistant/pull/99",
                        branch="factory/issue-42-auth",
                        draft=False,
                        node_id="PR_99",
                    ),
                    "risk_decision": RiskDecision(
                        tier="high",
                        decided_by="deterministic_policy",
                        reasons=["Touches auth.py"],
                        auto_merge_eligible=False,
                    ),
                }
            return {
                "issue_number": 42,
                "status": "rejected",
                "error": "High-risk PR rejected during human sign-off.",
            }

    resumable = _ResumableGraph()
    monkeypatch.setattr(cli_module, "build_factory_graph", lambda deps, **kw: resumable)

    out_ok: list[str] = []
    code_ok = main(
        [
            "resume",
            "--thread",
            "issue-42",
            "--approve",
            "--reason",
            "Reviewed diff",
            "--config",
            str(cfg),
        ],
        output_fn=out_ok.append,
    )
    assert code_ok == 0
    assert resumable.resumed_values == [
        {
            "approved": True,
            "actor": "DanielBallardP",
            "reason": "Reviewed diff",
            "auto_approved": False,
        }
    ]
    assert any("PR opened: https://github.com" in ln for ln in out_ok)
    assert not any("[Auto-Merge enabled]" in ln for ln in out_ok)

    # 4. Resume --reject -> exit 2
    out_rej: list[str] = []
    code_rej = main(
        [
            "resume",
            "--thread",
            "issue-42",
            "--reject",
            "--reason",
            "Needs rework",
            "--config",
            str(cfg),
        ],
        output_fn=out_rej.append,
    )
    assert code_rej == 2
    assert resumable.resumed_values[1] == {
        "approved": False,
        "actor": "DanielBallardP",
        "reason": "Needs rework",
        "auto_approved": False,
    }
    assert any("Rejected: High-risk PR rejected" in ln for ln in out_rej)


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


def test_cli_doctor_warns_on_unmatched_policy_globs_when_base_clone_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    ws_dir = tmp_path / "ws"
    base_repo = ws_dir / "repos" / "DanielBallardP" / "project-assistant"
    (base_repo / ".git").mkdir(parents=True)

    policy = _sample_policy().model_copy(
        update={
            "risk_policy": RiskPolicy(
                max_low_risk_files=5,
                max_low_risk_lines=250,
                high_risk_paths=[
                    "src/project_assistant/auth.py",
                    "src/project_assistant/guardrails.py",
                ],
            ),
            "ui_review": UIReviewPolicy(
                watch_paths=["src/project_assistant/nonexistent_static/**"],
                start_cmd="uv run uvicorn app:app --port 8000",
                urls=["http://127.0.0.1:8000/"],
            ),
        }
    )

    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: policy)
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(
            github_token="ghp_ok",
            workspace_dir=ws_dir,
            _env_file=None,
        ),
    )
    monkeypatch.setattr(cli_module, "_check_cli_command", lambda cmd: (True, "ok"))
    monkeypatch.setattr(
        cli_module,
        "_list_git_tracked_files",
        lambda repo: ["src/project_assistant/auth.py", "README.md"],
    )

    out: list[str] = []
    # Warnings must not fail offline doctor checks
    assert main(["doctor", "--config", str(cfg)], output_fn=out.append) == 0
    assert any("[WARN]" in line and "guardrails.py" in line for line in out)
    assert any("[WARN]" in line and "nonexistent_static/**" in line for line in out)
    assert not any("auth.py" in line and "[WARN]" in line for line in out)


def test_cli_reconcile_prints_outcome_economics_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "policy.yaml"
    cfg.write_text("placeholder", encoding="utf-8")
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ledger = ws_dir / "factory_runs.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "record_type": "run",
                "timestamp_utc": "2027-01-01T10:00:00+00:00",
                "thread_id": "issue-42-abc",
                "repo": "DanielBallardP/project-assistant",
                "issue_number": 42,
                "status": "pr_opened",
                "rework_iterations": 1,
                "pr_number": 99,
                "pr_url": "https://github.com/DanielBallardP/project-assistant/pull/99",
                "cost_usd": 0.25,
                "total_cost_usd": 0.25,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(cli_module, "load_repo_policy", lambda _: _sample_policy())
    monkeypatch.setattr(
        cli_module,
        "RuntimeSettings",
        lambda: RuntimeSettings(
            github_token="ghp_ok",
            workspace_dir=ws_dir,
            _env_file=None,
        ),
    )

    from software_factory.state import PullRequestStatus

    class _DummyReconcileGH:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_DummyReconcileGH":
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def get_pull_request(self, pr_number: int) -> PullRequestStatus:
            return PullRequestStatus(
                number=pr_number,
                url=f"https://github.com/DanielBallardP/project-assistant/pull/{pr_number}",
                state="closed",
                merged=True,
                merged_at="2027-01-01T10:30:00Z",
                merge_commit_sha="abc123",
            )

        def list_branch_commits(
            self, branch: str, *, since: str | None = None
        ) -> list[dict[str, str]]:
            return []

    monkeypatch.setattr(cli_module, "RestGitHubClient", _DummyReconcileGH)

    out: list[str] = []
    assert main(["reconcile", "--config", str(cfg)], output_fn=out.append) == 0
    rendered = "\n".join(out)
    assert "Outcome Economics (DanielBallardP/project-assistant)" in rendered
    assert "Cost per merged PR:" in rendered
    assert "$0.2500" in rendered
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 2
