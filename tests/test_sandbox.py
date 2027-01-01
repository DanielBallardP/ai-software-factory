import shutil
import subprocess
from pathlib import Path

import pytest

from software_factory import sandbox as sandbox_module
from software_factory.config import SandboxPolicy
from software_factory.sandbox import (
    DockerCommandRunner,
    SandboxError,
    SandboxSecurityError,
    WorktreeManager,
    branch_name_for_issue,
    build_dependency_sync_command,
    build_docker_command,
    resolve_safe_path,
    venv_volume_name,
)

# --- 1. resolve_safe_path security boundary ---


def test_resolve_safe_path_allows_valid_relative_paths(tmp_path: Path) -> None:
    resolved = resolve_safe_path(tmp_path, "src/software_factory/app.py")
    assert resolved == (tmp_path / "src" / "software_factory" / "app.py").resolve()
    assert resolved.is_relative_to(tmp_path.resolve())


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../secret.env",
        "src/../../outside.txt",
        ".git",
        ".git/HEAD",
        ".GIT/config",
        "subdir/.git/hooks/pre-commit",
    ],
)
def test_resolve_safe_path_blocks_traversal_and_git_access(
    tmp_path: Path, bad_path: str
) -> None:
    with pytest.raises(SandboxSecurityError):
        resolve_safe_path(tmp_path, bad_path)


def test_resolve_safe_path_blocks_absolute_path(tmp_path: Path) -> None:
    absolute = str((tmp_path / "file.py").resolve())
    with pytest.raises(SandboxSecurityError, match="Absolute"):
        resolve_safe_path(tmp_path, absolute)


# --- 2. branch_name_for_issue ---


def test_branch_name_for_issue_normal_and_german_umlauts() -> None:
    assert (
        branch_name_for_issue(42, "Add Hybrid Search")
        == "factory/issue-42-add-hybrid-search"
    )
    assert (
        branch_name_for_issue(7, "Prüfdruck für Größe ß")
        == "factory/issue-7-pruefdruck-fuer-groesse-ss"
    )


def test_branch_name_for_issue_truncates_long_titles_and_handles_symbols() -> None:
    long_branch = branch_name_for_issue(123, "A very long issue title " * 10)
    assert long_branch.startswith("factory/issue-123-")
    assert len(long_branch) <= 60
    assert not long_branch.endswith("-")

    assert branch_name_for_issue(9, "!!! ??? ---") == "factory/issue-9"


def test_branch_name_for_issue_rejects_non_positive_issue_number() -> None:
    with pytest.raises(ValueError, match="issue_number"):
        branch_name_for_issue(0, "Invalid issue")


# --- 3. build_docker_command security flags ---


def test_build_docker_command_enforces_hardened_flags(tmp_path: Path) -> None:
    policy = SandboxPolicy(
        image="asf-project-assistant-sandbox:latest",
        network_disabled=True,
        memory_limit="2g",
        cpu_limit=2.0,
    )

    cmd = build_docker_command(
        policy=policy,
        workdir=tmp_path,
        command="uv run pytest -v",
        container_name="asf-test123",
    )

    assert cmd[:6] == ["docker", "run", "--rm", "--init", "--name", "asf-test123"]
    assert "--user" in cmd
    assert cmd[cmd.index("--user") + 1] == "1000:1000"
    assert "--cap-drop" in cmd
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in cmd
    assert cmd[cmd.index("--security-opt") + 1] == "no-new-privileges:true"
    assert "--pids-limit" in cmd
    assert cmd[cmd.index("--pids-limit") + 1] == "256"
    assert "--network" in cmd
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--memory") + 1] == "2g"
    assert cmd[cmd.index("--cpus") + 1] == "2.0"
    assert cmd[cmd.index("-v") + 1] == f"{tmp_path.resolve()}:/workspace:rw"
    assert cmd[-3:] == ["sh", "-c", "uv run pytest -v"]
    assert "-lc" not in cmd
    assert "-e" not in cmd


def test_build_docker_command_omits_network_none_when_disabled(tmp_path: Path) -> None:
    policy = SandboxPolicy(image="asf-test:latest", network_disabled=False)
    cmd = build_docker_command(
        policy=policy,
        workdir=tmp_path,
        command="echo hi",
        container_name="asf-net",
    )
    assert "--network" not in cmd


def test_dependency_sync_command_and_runner_policy_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vol = venv_volume_name(tmp_path)
    assert vol.startswith("asf-venv-")
    assert vol == venv_volume_name(tmp_path)

    disabled_runner = DockerCommandRunner(
        SandboxPolicy(image="asf-test:latest", allow_dependency_install=False)
    )
    with pytest.raises(SandboxError, match="allow_dependency_install"):
        disabled_runner.sync_dependencies(workdir=tmp_path, timeout_s=60)

    enabled_policy = SandboxPolicy(
        image="asf-test:latest",
        network_disabled=True,
        allow_dependency_install=True,
    )
    sync_cmd = build_dependency_sync_command(
        policy=enabled_policy,
        workdir=tmp_path,
        container_name="asf-deps-1",
        venv_volume=vol,
    )
    assert "--network" not in sync_cmd
    assert "UV_OFFLINE=0" in sync_cmd
    assert "UV_NO_SYNC=0" in sync_cmd
    assert f"{vol}:/opt/venv:rw" in sync_cmd
    assert sync_cmd[-3:] == ["sh", "-c", "uv sync --no-install-project --inexact"]

    recorded: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd, returncode=0, stdout="synced\n", stderr=""
        )

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_run)
    enabled_runner = DockerCommandRunner(enabled_policy)

    sync_res = enabled_runner.sync_dependencies(workdir=tmp_path, timeout_s=120)
    assert sync_res.passed is True
    assert "--network" not in recorded[0]

    # Normal run() still uses --network=none while sharing the per-worktree venv volume
    run_res = enabled_runner.run("uv run pytest -v", workdir=tmp_path, timeout_s=60)
    assert run_res.passed is True
    assert "--network" in recorded[1]
    assert f"{vol}:/opt/venv:rw" in recorded[1]


# --- 4. DockerCommandRunner (offline via monkeypatched subprocess.run) ---


def test_docker_runner_returns_passed_and_failed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = SandboxPolicy(image="asf-test:latest")
    runner = DockerCommandRunner(policy)

    def fake_ok(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_ok)
    ok_res = runner.run("echo ok", workdir=tmp_path, timeout_s=30)
    assert ok_res.passed is True
    assert ok_res.exit_code == 0
    assert ok_res.stdout == "ok\n"

    def fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_fail)
    fail_res = runner.run("pytest", workdir=tmp_path, timeout_s=30)
    assert fail_res.passed is False
    assert fail_res.exit_code == 1
    assert fail_res.stderr == "boom"


def test_docker_runner_force_removes_container_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = SandboxPolicy(image="asf-test:latest")
    runner = DockerCommandRunner(policy)
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded_cmds.append(list(cmd))
        if len(recorded_cmds) == 1:
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=5,
                output=b"partial stdout",
                stderr=b"partial stderr",
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_run)

    result = runner.run("sleep 999", workdir=tmp_path, timeout_s=5)

    assert len(recorded_cmds) == 2
    run_cmd, cleanup_cmd = recorded_cmds
    container_name = run_cmd[run_cmd.index("--name") + 1]
    assert cleanup_cmd == ["docker", "rm", "-f", container_name]

    assert result.timed_out is True
    assert result.exit_code is None
    assert result.passed is False
    assert result.stdout == "partial stdout"
    assert result.stderr == "partial stderr"


def test_docker_runner_raises_sandbox_error_when_docker_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_binary(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(sandbox_module.subprocess, "run", missing_binary)
    runner = DockerCommandRunner(SandboxPolicy(image="asf-test:latest"))

    with pytest.raises(SandboxError, match="Docker CLI not found"):
        runner.run("echo hi", workdir=tmp_path, timeout_s=10)


# --- 5. WorktreeManager (offline against real temporary local git repo) ---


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
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial commit")
    return repo


def test_worktree_lifecycle_diff_commit_and_cleanup(
    git_repo: Path, tmp_path: Path
) -> None:
    worktrees_dir = tmp_path / "worktrees"
    manager = WorktreeManager(git_repo, worktrees_dir)

    wt = manager.create_worktree(42, "Fix bug")
    assert wt.branch == "factory/issue-42-fix-bug"
    assert wt.path == worktrees_dir / "issue-42"
    assert wt.path.exists()
    assert _git(wt.path, "branch", "--show-current") == wt.branch

    # Clean tree has empty diff and commit_all returns False
    assert manager.get_diff(wt.path) == ""
    assert manager.commit_all(wt.path, "should not commit") is False

    # Modify a tracked file AND create a brand-new untracked file
    (wt.path / "README.md").write_text("# Demo\nUpdated\n", encoding="utf-8")
    (wt.path / "new_module.py").write_text("VALUE = 1\n", encoding="utf-8")

    # Base repo remains completely untouched
    assert (git_repo / "README.md").read_text(encoding="utf-8") == "# Demo\n"
    assert not (git_repo / "new_module.py").exists()

    # get_diff captures BOTH tracked edits and newly created files
    diff = manager.get_diff(wt.path)
    assert "README.md" in diff
    assert "Updated" in diff
    assert "new_module.py" in diff
    assert "VALUE = 1" in diff

    # commit_all commits once, then returns False on clean tree
    assert manager.commit_all(wt.path, "feat: implement issue #42") is True
    assert manager.commit_all(wt.path, "noop") is False

    # remove_worktree deletes the directory cleanly
    manager.remove_worktree(wt.path)
    assert not wt.path.exists()


def test_create_worktree_recovers_from_existing_stale_directory(
    git_repo: Path, tmp_path: Path
) -> None:
    manager = WorktreeManager(git_repo, tmp_path / "worktrees")

    first = manager.create_worktree(42, "First attempt")
    (first.path / "junk.txt").write_text("leftover", encoding="utf-8")

    second = manager.create_worktree(42, "Second attempt")
    assert second.path.exists()
    assert not (second.path / "junk.txt").exists()
    assert second.branch == "factory/issue-42-second-attempt"

    manager.remove_worktree(second.path)


def test_create_worktree_prunes_stale_metadata_after_manual_directory_deletion(
    git_repo: Path, tmp_path: Path
) -> None:
    manager = WorktreeManager(git_repo, tmp_path / "worktrees")

    first = manager.create_worktree(42, "Same Title")
    assert first.path.exists()

    # Simulate manual out-of-band deletion of the worktree folder without git prune
    shutil.rmtree(first.path)
    assert not first.path.exists()

    recreated = manager.create_worktree(42, "Same Title")
    assert recreated.path.exists()
    assert recreated.branch == first.branch

    manager.remove_worktree(recreated.path)


def test_create_worktree_keyed_by_thread_id_isolates_concurrent_issue_runs(
    git_repo: Path, tmp_path: Path
) -> None:
    """Concurrent runs for the same issue with distinct thread_ids stay isolated."""
    manager = WorktreeManager(git_repo, tmp_path / "worktrees")

    wt1 = manager.create_worktree(42, "Fix race", thread_id="issue-42-aaa11111")
    (wt1.path / "file_a.txt").write_text("from thread 1\n", encoding="utf-8")

    wt2 = manager.create_worktree(42, "Fix race", thread_id="issue-42-bbb22222")
    (wt2.path / "file_b.txt").write_text("from thread 2\n", encoding="utf-8")

    assert wt1.path != wt2.path
    assert wt1.path.name == "issue-42-aaa11111"
    assert wt2.path.name == "issue-42-bbb22222"
    assert wt1.branch == wt2.branch == "factory/issue-42-fix-race"
    assert venv_volume_name(wt1.path) != venv_volume_name(wt2.path)

    # First worktree is completely intact and both can commit independently
    assert (wt1.path / "file_a.txt").read_text(encoding="utf-8") == "from thread 1\n"
    assert not (wt1.path / "file_b.txt").exists()
    assert (wt2.path / "file_b.txt").read_text(encoding="utf-8") == "from thread 2\n"
    assert manager.commit_all(wt1.path, "feat: thread 1") is True
    assert manager.commit_all(wt2.path, "feat: thread 2") is True
    assert manager.get_head_sha(wt1.path) != manager.get_head_sha(wt2.path)

    manager.remove_worktree(wt1.path)
    manager.remove_worktree(wt2.path)


def test_push_branch_disables_credential_helper_and_redacts_token_on_error(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "ghp_super_secret_push_token"
    captured_cmds: list[list[str]] = []
    captured_env: dict[str, str] = {}

    def fake_git(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        captured_env.update(kwargs.get("env") or {})
        # Simulate git echoing the command/auth header in stderr on failure
        return subprocess.CompletedProcess(
            cmd,
            returncode=128,
            stdout="",
            stderr=f"fatal: failed with {' '.join(cmd)} and {secret_token}",
        )

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_git)
    manager = WorktreeManager(git_repo, tmp_path / "worktrees")

    with pytest.raises(SandboxError) as exc_info:
        manager.push_branch(git_repo, "factory/issue-1", token=secret_token)

    # First call queries live remote tip via ls-remote; second pushes with lease
    assert len(captured_cmds) == 2
    ls_cmd, push_cmd = captured_cmds
    assert "ls-remote" in ls_cmd
    assert push_cmd[:3] == ["git", "-c", "credential.helper="]
    assert "--force-with-lease=refs/heads/factory/issue-1:" in push_cmd
    assert captured_env.get("GIT_TERMINAL_PROMPT") == "0"

    error_text = str(exc_info.value)
    assert error_text.startswith("git push failed (exit code 128):")
    assert secret_token not in error_text
    assert "***" in error_text


def test_push_branch_handles_existing_and_deleted_remote_branches_without_stale_info(
    tmp_path: Path,
) -> None:
    """Pushing must work for both existing remote branches and stale deleted refs."""
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare", "-b", "main")

    seed = tmp_path / "seed"
    _git(tmp_path, "clone", str(origin), str(seed))
    _git(seed, "checkout", "-b", "main")
    _git(seed, "config", "user.name", "Test Bot")
    _git(seed, "config", "user.email", "test@example.com")
    (seed / "app.py").write_text("V = 1\n", encoding="utf-8")
    _git(seed, "add", "app.py")
    _git(seed, "commit", "-m", "initial")
    _git(seed, "push", "-u", "origin", "main")

    # Case 1: Pre-existing remote factory branch never fetched by local base clone
    _git(seed, "checkout", "-b", "factory/issue-1-retest")
    (seed / "app.py").write_text("V = 2\n", encoding="utf-8")
    _git(seed, "add", "app.py")
    _git(seed, "commit", "-m", "prior attempt")
    _git(seed, "push", "origin", "factory/issue-1-retest")

    base_repo = tmp_path / "base"
    manager = WorktreeManager(base_repo, tmp_path / "worktrees")
    manager.ensure_base_clone(str(origin), default_branch="main")
    _git(base_repo, "config", "user.name", "Test Bot")
    _git(base_repo, "config", "user.email", "test@example.com")

    wt = manager.create_worktree(1, "retest", base_ref="origin/main")
    (wt.path / "app.py").write_text("V = 3\n", encoding="utf-8")
    assert manager.commit_all(wt.path, "feat: overwrite existing remote") is True
    manager.push_branch(wt.path, wt.branch)

    # Case 2: Remote branch is deleted on origin while a stale local tracking ref
    # `refs/remotes/origin/factory/issue-1-retest` still exists locally.
    _git(base_repo, "fetch", "origin", "factory/issue-1-retest")
    _git(seed, "push", "origin", "--delete", "factory/issue-1-retest")

    (wt.path / "app.py").write_text("V = 4\n", encoding="utf-8")
    assert manager.commit_all(wt.path, "feat: recreate after remote delete") is True
    manager.push_branch(wt.path, wt.branch)
    manager.remove_worktree(wt.path)


def test_ensure_base_clone_syncs_working_tree_with_origin(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare", "-b", "main")

    seed = tmp_path / "seed"
    _git(tmp_path, "clone", str(origin), str(seed))
    _git(seed, "checkout", "-b", "main")
    _git(seed, "config", "user.name", "Test Bot")
    _git(seed, "config", "user.email", "test@example.com")
    (seed / "version.txt").write_text("v1\n", encoding="utf-8")
    _git(seed, "add", "version.txt")
    _git(seed, "commit", "-m", "v1")
    _git(seed, "push", "-u", "origin", "main")

    base_repo = tmp_path / "base"
    manager = WorktreeManager(base_repo, tmp_path / "worktrees")
    manager.ensure_base_clone(str(origin), default_branch="main")
    assert (base_repo / "version.txt").read_text(encoding="utf-8") == "v1\n"

    # Advance origin and verify ensure_base_clone syncs the base clone working tree
    (seed / "version.txt").write_text("v2\n", encoding="utf-8")
    _git(seed, "add", "version.txt")
    _git(seed, "commit", "-m", "v2")
    _git(seed, "push", "origin", "main")

    manager.ensure_base_clone(str(origin), default_branch="main")
    assert (base_repo / "version.txt").read_text(encoding="utf-8") == "v2\n"
