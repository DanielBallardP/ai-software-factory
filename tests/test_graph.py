import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import Command
from pydantic import BaseModel

from software_factory.config import (
    BudgetPolicy,
    DeterministicGatePolicy,
    IntakePolicy,
    RepoPolicyConfig,
    SandboxPolicy,
)
from software_factory.graph import (
    FactoryDependencies,
    build_factory_graph,
    build_memory_checkpointer,
)
from software_factory.sandbox import WorktreeManager
from software_factory.state import (
    CommandResult,
    IssueInput,
    PullRequestResult,
    SpecDocument,
)


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "base-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return repo


def _make_policy(
    *,
    require_spec_approval: bool = False,
    max_rework_iterations: int = 2,
) -> RepoPolicyConfig:
    return RepoPolicyConfig(
        repo="DanielBallardP/project-assistant",
        default_branch="main",
        intake=IntakePolicy(
            trigger_label="ai-factory",
            allowed_actors=["DanielBallardP"],
            require_spec_approval=require_spec_approval,
        ),
        budgets=BudgetPolicy(
            max_rework_iterations=max_rework_iterations,
            max_builder_steps=10,
            command_timeout_s=30,
        ),
        sandbox=SandboxPolicy(image="asf-test:latest"),
        deterministic_gate=DeterministicGatePolicy(
            commands=["uv run ruff check .", "uv run pytest -v"],
            enable_gitleaks=False,
            enable_bandit=False,
        ),
    )


def _make_issue(**overrides: Any) -> IssueInput:
    defaults: dict[str, Any] = {
        "number": 42,
        "title": "Bump VALUE to 2",
        "body": "Update VALUE in src/app.py to 2.",
        "author": "DanielBallardP",
        "labels": ["ai-factory"],
        "url": "https://github.com/DanielBallardP/project-assistant/issues/42",
        "trigger_actor": "DanielBallardP",
    }
    defaults.update(overrides)
    return IssueInput(**defaults)


def _ready_spec() -> SpecDocument:
    return SpecDocument(
        status="ready",
        summary="Update VALUE from 1 to 2 in src/app.py",
        affected_files=["src/app.py"],
        technical_plan=["Edit VALUE = 1 to VALUE = 2 in src/app.py"],
        acceptance_criteria=["src/app.py defines VALUE = 2"],
        test_plan=["Run pytest"],
        ui_impact=False,
    )


class FakeGitHubClient:
    def __init__(self, issue: IssueInput) -> None:
        self._issue = issue
        self.comments: list[tuple[int, str]] = []
        self.created_prs: list[dict[str, Any]] = []

    def fetch_issue(self, issue_number: int, *, trigger_label: str) -> IssueInput:
        assert issue_number == self._issue.number
        return self._issue

    def post_issue_comment(self, issue_number: int, body: str) -> None:
        self.comments.append((issue_number, body))

    def create_pull_request(
        self,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool = True,
    ) -> PullRequestResult:
        self.created_prs.append(
            {
                "title": title,
                "body": body,
                "head": head,
                "base": base,
                "draft": draft,
            }
        )
        return PullRequestResult(
            number=99,
            url="https://github.com/DanielBallardP/project-assistant/pull/99",
            branch=head,
            draft=draft,
        )


class LocalWorktreeManager(WorktreeManager):
    """Uses a real temp git repo for worktrees/diffs/commits, faking clone & push."""

    def __init__(self, base_repo: Path, worktrees_dir: Path) -> None:
        super().__init__(base_repo, worktrees_dir)
        self.clone_calls = 0
        self.pushed: list[tuple[str, str | None]] = []

    def ensure_base_clone(
        self, clone_url: str, *, default_branch: str = "main"
    ) -> Path:
        self.clone_calls += 1
        return self._base_repo

    def push_branch(
        self, worktree_path: Path, branch: str, *, token: str | None = None
    ) -> None:
        self.pushed.append((branch, token))


class FakeCommandRunner:
    def __init__(self, results: list[CommandResult]) -> None:
        self._results = list(results)
        self.calls: list[str] = []

    def run(self, command: str, *, workdir: Path, timeout_s: int) -> CommandResult:
        self.calls.append(command)
        if not self._results:
            raise AssertionError(f"Unexpected command: {command}")
        return self._results.pop(0)


class _ScriptedInvokable:
    def __init__(self, responses: list[Any], recorded: list[list[BaseMessage]]) -> None:
        self._responses = responses
        self._recorded = recorded

    def invoke(self, input: list[BaseMessage], **kwargs: Any) -> Any:
        self._recorded.append(list(input))
        if not self._responses:
            raise AssertionError("Scripted responses exhausted")
        return self._responses.pop(0)


class FakeSpecModel:
    def __init__(self, spec: SpecDocument) -> None:
        self._tool_responses: list[Any] = [AIMessage(content="Inspected.")]
        self._structured_responses: list[Any] = [spec]
        self.tool_calls: list[list[BaseMessage]] = []
        self.structured_calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> _ScriptedInvokable:
        return _ScriptedInvokable(self._tool_responses, self.tool_calls)

    def with_structured_output(
        self, schema: type[BaseModel], **kwargs: Any
    ) -> _ScriptedInvokable:
        return _ScriptedInvokable(self._structured_responses, self.structured_calls)


class FakeBuilderModel:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> _ScriptedInvokable:
        return _ScriptedInvokable(self._responses, self.calls)


def _edit_value_responses(new_value: int) -> list[AIMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"path": "src/app.py", "content": f"VALUE = {new_value}\n"},
                    "id": f"edit-{new_value}",
                }
            ],
        ),
        AIMessage(content=f"Updated VALUE to {new_value}."),
    ]


def _passing_gate() -> list[CommandResult]:
    return [
        CommandResult(command="uv run ruff check .", exit_code=0, duration_s=0.1),
        CommandResult(command="uv run pytest -v", exit_code=0, duration_s=0.2),
    ]


def _failing_gate(error_msg: str) -> list[CommandResult]:
    return [
        CommandResult(
            command="uv run ruff check .", exit_code=1, stdout=error_msg, duration_s=0.1
        ),
        CommandResult(command="uv run pytest -v", exit_code=0, duration_s=0.2),
    ]


# --- Tests ---


def test_graph_rejects_unauthorized_and_invalid_issue_numbers(
    git_repo: Path, tmp_path: Path
) -> None:
    gh = FakeGitHubClient(_make_issue(trigger_actor="intruder"))
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    spec_model = FakeSpecModel(_ready_spec())
    builder_model = FakeBuilderModel([])
    deps = FactoryDependencies(
        policy=_make_policy(),
        github_client=gh,
        worktree_manager=wt,
        command_runner=FakeCommandRunner([]),
        spec_model=spec_model,
        builder_model=builder_model,
    )
    graph = build_factory_graph(deps, checkpointer=build_memory_checkpointer())

    for bad_issue in (0, True):
        res = graph.invoke(
            {"issue_number": bad_issue},
            config={"configurable": {"thread_id": f"bad-{bad_issue}"}},
        )
        assert res["status"] == "rejected"

    unauth = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "issue-42"}},
    )
    assert unauth["status"] == "rejected"
    assert "not authorized" in unauth["error"]
    assert wt.clone_calls == 0
    assert spec_model.tool_calls == []
    assert builder_model.calls == []


def test_graph_needs_clarification_posts_comment_and_stops(
    git_repo: Path, tmp_path: Path
) -> None:
    clarification = SpecDocument(
        status="needs_clarification",
        summary="Target value unclear",
        clarifying_questions=["Should VALUE be 2 or 3?"],
    )
    gh = FakeGitHubClient(_make_issue())
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    builder_model = FakeBuilderModel([])
    deps = FactoryDependencies(
        policy=_make_policy(),
        github_client=gh,
        worktree_manager=wt,
        command_runner=FakeCommandRunner([]),
        spec_model=FakeSpecModel(clarification),
        builder_model=builder_model,
    )
    graph = build_factory_graph(deps)

    res = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "issue-42"}},
    )

    assert res["status"] == "needs_clarification"
    assert len(gh.comments) == 1
    assert "Should VALUE be 2 or 3?" in gh.comments[0][1]
    assert "worktree_path" not in res
    assert builder_model.calls == []


def test_graph_spec_approval_interrupt_reject_and_approve(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enforce strict msgpack deserialization so unregistered types fail loudly
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")

    # 1. Reject path
    gh_rej = FakeGitHubClient(_make_issue())
    wt_rej = LocalWorktreeManager(git_repo, tmp_path / "wt-rej")
    spec_rej = FakeSpecModel(_ready_spec())
    builder_rej = FakeBuilderModel([])
    graph_rej = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(require_spec_approval=True),
            github_client=gh_rej,
            worktree_manager=wt_rej,
            command_runner=FakeCommandRunner([]),
            spec_model=spec_rej,
            builder_model=builder_rej,
        ),
        checkpointer=build_memory_checkpointer(),
    )
    cfg_rej = {"configurable": {"thread_id": "rej-42"}}

    paused = graph_rej.invoke({"issue_number": 42}, config=cfg_rej)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["kind"] == "spec_approval"
    assert payload["issue_number"] == 42

    res_rej = graph_rej.invoke(Command(resume=False), config=cfg_rej)
    assert res_rej["status"] == "rejected"
    assert len(spec_rej.structured_calls) == 1
    assert builder_rej.calls == []

    # 2. Approve path -> resumes without re-running Spec-Writer
    gh_ok = FakeGitHubClient(_make_issue())
    wt_ok = LocalWorktreeManager(git_repo, tmp_path / "wt-ok")
    spec_ok = FakeSpecModel(_ready_spec())
    graph_ok = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(require_spec_approval=True),
            github_client=gh_ok,
            worktree_manager=wt_ok,
            command_runner=FakeCommandRunner(_passing_gate()),
            spec_model=spec_ok,
            builder_model=FakeBuilderModel(_edit_value_responses(2)),
            github_token="ghp_test_token",
        ),
        checkpointer=build_memory_checkpointer(),
    )
    cfg_ok = {"configurable": {"thread_id": "ok-42"}}

    paused_ok = graph_ok.invoke({"issue_number": 42}, config=cfg_ok)
    assert "__interrupt__" in paused_ok

    res_ok = graph_ok.invoke(Command(resume=True), config=cfg_ok)
    assert res_ok["status"] == "pr_opened"
    assert len(spec_ok.structured_calls) == 1
    assert wt_ok.pushed == [("factory/issue-42-bump-value-to-2", "ghp_test_token")]
    assert len(gh_ok.created_prs) == 1
    pr_req = gh_ok.created_prs[0]
    assert pr_req["draft"] is True
    assert "Closes #42" in pr_req["body"]
    assert "PASS" in pr_req["body"]


def test_graph_rework_loop_fixes_gate_failure_and_opens_pr(
    git_repo: Path, tmp_path: Path
) -> None:
    gh = FakeGitHubClient(_make_issue())
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    builder_model = FakeBuilderModel(
        [*_edit_value_responses(99), *_edit_value_responses(2)]
    )
    runner = FakeCommandRunner([*_failing_gate("F401 unused import"), *_passing_gate()])
    graph = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(max_rework_iterations=2),
            github_client=gh,
            worktree_manager=wt,
            command_runner=runner,
            spec_model=FakeSpecModel(_ready_spec()),
            builder_model=builder_model,
        )
    )

    res = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "rework-42"}},
    )

    assert res["status"] == "pr_opened"
    assert res["rework_iteration"] == 1
    assert len(gh.created_prs) == 1
    assert "rework iterations: 1" in gh.created_prs[0]["body"]
    # Second builder run received the gate failure summary as rework feedback
    second_run_prompt = str(builder_model.calls[2][1].content)
    assert "<rework_feedback>" in second_run_prompt
    assert "F401 unused import" in second_run_prompt


def test_graph_exhausted_rework_escalates_with_draft_pr(
    git_repo: Path, tmp_path: Path
) -> None:
    gh = FakeGitHubClient(_make_issue())
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    builder_model = FakeBuilderModel(
        [*_edit_value_responses(10), *_edit_value_responses(20)]
    )
    runner = FakeCommandRunner(
        [*_failing_gate("E501 line too long"), *_failing_gate("E501 still too long")]
    )
    graph = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(max_rework_iterations=1),
            github_client=gh,
            worktree_manager=wt,
            command_runner=runner,
            spec_model=FakeSpecModel(_ready_spec()),
            builder_model=builder_model,
        )
    )

    res = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "esc-42"}},
    )

    assert res["status"] == "escalated"
    assert res["rework_iteration"] == 1
    assert len(wt.pushed) == 1
    assert len(gh.created_prs) == 1
    pr_req = gh.created_prs[0]
    assert pr_req["title"].startswith("[Escalated]")
    assert pr_req["draft"] is True
    assert "E501 still too long" in pr_req["body"]


def test_graph_empty_diff_escalates_without_opening_pr(
    git_repo: Path, tmp_path: Path
) -> None:
    gh = FakeGitHubClient(_make_issue())
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    graph = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(),
            github_client=gh,
            worktree_manager=wt,
            command_runner=FakeCommandRunner(_passing_gate()),
            spec_model=FakeSpecModel(_ready_spec()),
            builder_model=FakeBuilderModel([AIMessage(content="Nothing to change.")]),
        )
    )
    res = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "empty-42"}},
    )
    assert res["status"] == "escalated"
    assert "no file changes" in res["error"]
    assert wt.pushed == []
    assert gh.created_prs == []


def test_graph_dry_run_skips_remote_writes(git_repo: Path, tmp_path: Path) -> None:
    gh = FakeGitHubClient(_make_issue())
    wt = LocalWorktreeManager(git_repo, tmp_path / "wt")
    graph = build_factory_graph(
        FactoryDependencies(
            policy=_make_policy(),
            github_client=gh,
            worktree_manager=wt,
            command_runner=FakeCommandRunner(_passing_gate()),
            spec_model=FakeSpecModel(_ready_spec()),
            builder_model=FakeBuilderModel(_edit_value_responses(2)),
            dry_run=True,
        )
    )
    res = graph.invoke(
        {"issue_number": 42},
        config={"configurable": {"thread_id": "dry-42"}},
    )
    assert res["status"] == "pr_opened", res.get("error")
    assert "pr" not in res
    assert wt.pushed == []
    assert gh.created_prs == []
