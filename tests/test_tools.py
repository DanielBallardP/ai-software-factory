import subprocess
from pathlib import Path

import pytest

from software_factory import tools as tools_module
from software_factory.sandbox import SandboxError
from software_factory.state import CommandResult
from software_factory.tools import (
    build_builder_tools,
    build_readonly_tools,
    delete_repo_file,
    edit_repo_file,
    list_repo_files,
    read_git_log,
    read_repo_file,
    run_sandbox_command,
    search_repo_code,
    write_repo_file,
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
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / ".git").mkdir()
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / "__pycache__").mkdir()

    (repo / "README.md").write_text("# Sample Repo\nWelcome!\n", encoding="utf-8")
    (repo / "src" / "pkg" / "app.py").write_text(
        "def greet(name: str) -> str:\n"
        '    return f"Hello, {name}!"\n'
        "\n"
        "def farewell(name: str) -> str:\n"
        '    return f"Bye, {name}!"\n',
        encoding="utf-8",
    )
    (repo / "tests" / "test_app.py").write_text(
        "from pkg.app import greet\n\n"
        "def test_greet():\n"
        '    assert greet("World") == "Hello, World!"\n',
        encoding="utf-8",
    )

    # Ignored directories that must never leak into listings or search
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".venv" / "lib" / "ignored.py").write_text(
        'def greet(): return "from venv"\n', encoding="utf-8"
    )
    (repo / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\x00\x01\x02")
    return repo


# --- 1. list_repo_files ---


def test_list_repo_files_sorted_and_skips_ignored_dirs(sample_repo: Path) -> None:
    listing = list_repo_files(sample_repo)
    assert listing.splitlines() == [
        "README.md",
        "src/pkg/app.py",
        "tests/test_app.py",
    ]


def test_list_repo_files_supports_subdir_single_file_and_truncation(
    sample_repo: Path,
) -> None:
    assert list_repo_files(sample_repo, "src") == "src/pkg/app.py"
    assert list_repo_files(sample_repo, "README.md") == "README.md"

    truncated = list_repo_files(sample_repo, max_entries=2)
    assert truncated.splitlines() == [
        "README.md",
        "src/pkg/app.py",
        "... (1 more files truncated)",
    ]


def test_list_repo_files_handles_empty_missing_and_unsafe_paths(
    sample_repo: Path,
) -> None:
    empty_dir = sample_repo / "empty"
    empty_dir.mkdir()
    assert list_repo_files(sample_repo, "empty") == "(no files found)"
    assert list_repo_files(sample_repo, "does/not/exist").startswith("Error:")
    assert list_repo_files(sample_repo, "../outside").startswith("Error:")
    assert list_repo_files(sample_repo, ".git").startswith("Error:")


# --- 2. read_repo_file ---


def test_read_repo_file_returns_numbered_line_slice(sample_repo: Path) -> None:
    output = read_repo_file(sample_repo, "src/pkg/app.py", start_line=1, end_line=2)
    assert output == (
        "# src/pkg/app.py (lines 1-2 of 5)\n"
        "1: def greet(name: str) -> str:\n"
        '2:     return f"Hello, {name}!"'
    )


def test_read_repo_file_handles_empty_binary_and_non_utf8(sample_repo: Path) -> None:
    (sample_repo / "empty.txt").write_text("", encoding="utf-8")
    (sample_repo / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (sample_repo / "latin1.txt").write_bytes(b"\xff\xfeinvalid-utf8")

    assert read_repo_file(sample_repo, "empty.txt") == "# empty.txt (empty file)"
    assert "binary or not valid UTF-8" in read_repo_file(sample_repo, "image.bin")
    assert "binary or not valid UTF-8" in read_repo_file(sample_repo, "latin1.txt")


def test_read_repo_file_validates_bounds_and_blocks_unsafe_paths(
    sample_repo: Path,
) -> None:
    assert read_repo_file(sample_repo, "README.md", start_line=0).startswith("Error:")
    assert read_repo_file(
        sample_repo, "README.md", start_line=3, end_line=1
    ).startswith("Error:")
    assert "exceeds file length" in read_repo_file(
        sample_repo, "README.md", start_line=99
    )
    assert "File not found" in read_repo_file(sample_repo, "missing.py")
    assert "directory" in read_repo_file(sample_repo, "src")
    assert read_repo_file(sample_repo, "../secret.env").startswith("Error:")
    assert read_repo_file(sample_repo, ".git/HEAD").startswith("Error:")


def test_read_repo_file_enforces_line_and_char_caps(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (sample_repo / "many_lines.txt").write_text(
        "\n".join(f"line-{i}" for i in range(1, 20)),
        encoding="utf-8",
    )
    monkeypatch.setattr(tools_module, "_MAX_READ_LINES", 5)

    line_capped = read_repo_file(
        sample_repo, "many_lines.txt", start_line=1, end_line=15
    )
    assert "(lines 1-5 of 19)" in line_capped
    assert "capped at 5 lines" in line_capped

    monkeypatch.setattr(tools_module, "_MAX_READ_LINES", 300)
    monkeypatch.setattr(tools_module, "_MAX_READ_CHARS", 25)
    char_capped = read_repo_file(
        sample_repo, "many_lines.txt", start_line=1, end_line=15
    )
    assert "truncated due to character limit" in char_capped


# --- 3. search_repo_code ---


def test_search_repo_code_case_insensitive_and_ignores_excluded_dirs(
    sample_repo: Path,
) -> None:
    result = search_repo_code(sample_repo, "GREET")
    lines = result.splitlines()
    assert any(line.startswith("src/pkg/app.py:1:") for line in lines)
    assert any(line.startswith("tests/test_app.py:1:") for line in lines)
    assert not any(".venv" in line for line in lines)


def test_search_repo_code_supports_single_file_truncation_and_error_cases(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    single = search_repo_code(sample_repo, "farewell", path="src/pkg/app.py")
    assert single == "src/pkg/app.py:4: def farewell(name: str) -> str:"

    # Oversized files are skipped cleanly
    (sample_repo / "huge.txt").write_text("GREET " * 200, encoding="utf-8")
    monkeypatch.setattr(tools_module, "_MAX_SEARCH_FILE_BYTES", 500)
    assert "huge.txt" not in search_repo_code(sample_repo, "GREET")

    # Truncates total matches when max_matches is hit
    limited = search_repo_code(sample_repo, "greet", max_matches=1)
    assert "... (truncated at 1 matches)" in limited

    # No matches & validation errors
    assert search_repo_code(sample_repo, "nonexistent_symbol_xyz").startswith(
        "No matches found"
    )
    assert search_repo_code(sample_repo, "   ").startswith("Error:")
    assert search_repo_code(sample_repo, "greet", path="../outside").startswith(
        "Error:"
    )


# --- 4. read_git_log ---


def test_read_git_log_returns_commits_and_respects_limit(tmp_path: Path) -> None:
    repo = tmp_path / "git-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")

    for i in range(1, 4):
        (repo / "file.txt").write_text(f"v{i}\n", encoding="utf-8")
        _git(repo, "add", "file.txt")
        _git(repo, "commit", "-m", f"commit {i}")

    log = read_git_log(repo, limit=2)
    lines = log.splitlines()
    assert len(lines) == 2
    assert "commit 3" in lines[0]
    assert "commit 2" in lines[1]


def test_read_git_log_handles_non_git_missing_binary_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_git = tmp_path / "plain"
    non_git.mkdir()
    assert read_git_log(non_git).startswith("Error: git log failed:")

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(tools_module.subprocess, "run", missing_git)
    assert "Git CLI not found" in read_git_log(non_git)

    def timed_out_git(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["git", "log"], timeout=15)

    monkeypatch.setattr(tools_module.subprocess, "run", timed_out_git)
    assert "timed out" in read_git_log(non_git)


# --- 5. build_readonly_tools (LangChain tool bindings) ---


def test_build_readonly_tools_exposes_expected_names_schemas_and_behavior(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "bound-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "hello.py").write_text('MSG = "hi"\n', encoding="utf-8")
    _git(repo, "add", "hello.py")
    _git(repo, "commit", "-m", "initial commit")

    tools = build_readonly_tools(repo)
    by_name = {t.name: t for t in tools}

    assert list(by_name) == ["list_files", "read_file", "search_code", "git_log"]

    # Ensure `read_file` declares `path` as a required string in its tool schema
    read_schema = by_name["read_file"].args_schema.model_json_schema()
    assert "path" in read_schema.get("required", [])
    assert read_schema["properties"]["path"]["type"] == "string"

    assert by_name["list_files"].invoke({}) == "hello.py"
    assert '1: MSG = "hi"' in by_name["read_file"].invoke({"path": "hello.py"})
    assert by_name["search_code"].invoke({"query": "MSG"}) == 'hello.py:1: MSG = "hi"'
    assert "initial commit" in by_name["git_log"].invoke({"limit": 5})


# --- 6. write_repo_file, edit_repo_file, delete_repo_file ---


def test_write_repo_file_creates_parents_and_normalizes_crlf(
    sample_repo: Path,
) -> None:
    msg = write_repo_file(sample_repo, "src/new_pkg/mod.py", "a = 1\r\nb = 2\r\n")
    assert "Wrote 2 lines" in msg
    assert "src/new_pkg/mod.py" in msg

    raw = (sample_repo / "src" / "new_pkg" / "mod.py").read_bytes()
    assert raw == b"a = 1\nb = 2\n"


def test_write_repo_file_blocks_unsafe_paths_dirs_oversize_and_oserror(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert write_repo_file(sample_repo, "../outside.py", "x = 1").startswith("Error:")
    assert write_repo_file(sample_repo, ".git/config", "bad").startswith("Error:")
    assert "directory" in write_repo_file(sample_repo, "src", "bad")
    # Attempting to write under an existing regular file hits OSError cleanly
    assert write_repo_file(sample_repo, "README.md/child.txt", "bad").startswith(
        "Error:"
    )

    monkeypatch.setattr(tools_module, "_MAX_WRITE_BYTES", 10)
    assert "exceeds maximum write size" in write_repo_file(
        sample_repo, "big.txt", "x" * 20
    )


def test_edit_repo_file_replaces_unique_match_and_normalizes_crlf(
    sample_repo: Path,
) -> None:
    target = sample_repo / "crlf.py"
    target.write_bytes(b"def f():\r\n    return 1\r\n")

    msg = edit_repo_file(sample_repo, "crlf.py", "return 1", "return 2")
    assert msg == "Updated crlf.py (replaced 1 occurrence)."
    assert target.read_bytes() == b"def f():\n    return 2\n"


def test_edit_repo_file_rejects_missing_ambiguous_binary_and_unsafe_paths(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (sample_repo / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
    (sample_repo / "bin.dat").write_bytes(b"\x00\x01\x02")

    assert edit_repo_file(sample_repo, "dup.py", "", "y").startswith("Error:")
    assert "not found" in edit_repo_file(sample_repo, "dup.py", "z = 9", "z = 10")
    assert "matched 2 times" in edit_repo_file(sample_repo, "dup.py", "x = 1", "x = 2")
    assert "File not found" in edit_repo_file(sample_repo, "nope.py", "a", "b")
    assert "directory" in edit_repo_file(sample_repo, "src", "a", "b")
    assert "binary or not valid UTF-8" in edit_repo_file(
        sample_repo, "bin.dat", "a", "b"
    )
    assert edit_repo_file(sample_repo, "../outside.py", "a", "b").startswith("Error:")
    assert edit_repo_file(sample_repo, ".git/HEAD", "main", "dev").startswith("Error:")

    monkeypatch.setattr(tools_module, "_MAX_WRITE_BYTES", 10)
    assert "exceeds maximum size" in edit_repo_file(
        sample_repo, "README.md", "Welcome!", "x" * 50
    )


def test_delete_repo_file_deletes_regular_file_and_blocks_unsafe_targets(
    sample_repo: Path,
) -> None:
    assert delete_repo_file(sample_repo, "README.md") == "Deleted README.md."
    assert not (sample_repo / "README.md").exists()

    assert "File not found" in delete_repo_file(sample_repo, "README.md")
    assert "directory" in delete_repo_file(sample_repo, "src")
    assert delete_repo_file(sample_repo, "../outside.txt").startswith("Error:")
    assert delete_repo_file(sample_repo, ".git/HEAD").startswith("Error:")


# --- 7. run_sandbox_command & build_builder_tools ---


class _FakeRunner:
    def __init__(self, result: CommandResult | Exception) -> None:
        self._result = result
        self.calls: list[tuple[str, Path, int]] = []

    def run(self, command: str, *, workdir: Path, timeout_s: int) -> CommandResult:
        self.calls.append((command, workdir, timeout_s))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_run_sandbox_command_formats_pass_fail_timeout_and_truncation(
    sample_repo: Path,
) -> None:
    ok_runner = _FakeRunner(
        CommandResult(
            command="uv run pytest",
            exit_code=0,
            stdout="HEAD_" + ("x" * 50) + "TAIL_OK",
            duration_s=1.25,
        )
    )
    ok_out = run_sandbox_command(
        ok_runner, sample_repo, "  uv run pytest  ", timeout_s=60, max_output_chars=15
    )
    assert "PASS (exit 0) (1.2s)" in ok_out
    assert "TAIL_OK" in ok_out
    assert "HEAD_" not in ok_out
    assert "chars truncated" in ok_out
    assert ok_runner.calls == [("uv run pytest", sample_repo, 60)]

    fail_runner = _FakeRunner(
        CommandResult(command="ruff check .", exit_code=1, stderr="F401 unused")
    )
    fail_out = run_sandbox_command(
        fail_runner, sample_repo, "ruff check .", timeout_s=30
    )
    assert "FAIL (exit 1)" in fail_out
    assert "F401 unused" in fail_out

    timeout_runner = _FakeRunner(
        CommandResult(
            command="sleep 99", exit_code=None, timed_out=True, duration_s=5.0
        )
    )
    timeout_out = run_sandbox_command(
        timeout_runner, sample_repo, "sleep 99", timeout_s=5
    )
    assert "TIMED OUT after 5s" in timeout_out
    assert "(no output)" in timeout_out


def test_run_sandbox_command_handles_errors_and_invalid_parameters(
    sample_repo: Path,
) -> None:
    err_runner = _FakeRunner(SandboxError("Docker daemon unreachable"))
    assert run_sandbox_command(err_runner, sample_repo, "   ", timeout_s=10).startswith(
        "Error: command must not be empty"
    )
    assert "Docker daemon unreachable" in run_sandbox_command(
        err_runner, sample_repo, "pytest", timeout_s=10
    )

    with pytest.raises(ValueError, match="timeout_s"):
        run_sandbox_command(err_runner, sample_repo, "pytest", timeout_s=0)
    with pytest.raises(ValueError, match="max_output_chars"):
        run_sandbox_command(
            err_runner, sample_repo, "pytest", timeout_s=10, max_output_chars=0
        )


def test_build_builder_tools_exposes_all_tools_and_executes_against_worktree(
    sample_repo: Path,
) -> None:
    runner = _FakeRunner(
        CommandResult(command="pytest", exit_code=0, stdout="1 passed")
    )

    with pytest.raises(ValueError, match="command_timeout_s"):
        build_builder_tools(sample_repo, runner=runner, command_timeout_s=0)

    tools = build_builder_tools(sample_repo, runner=runner, command_timeout_s=45)
    by_name = {t.name: t for t in tools}

    assert list(by_name) == [
        "list_files",
        "read_file",
        "search_code",
        "git_log",
        "write_file",
        "edit_file",
        "delete_file",
        "run_command",
    ]

    assert "Wrote 1 lines" in by_name["write_file"].invoke(
        {"path": "tmp_file.py", "content": "X = 1\n"}
    )
    assert "replaced 1 occurrence" in by_name["edit_file"].invoke(
        {"path": "tmp_file.py", "old_text": "X = 1", "new_text": "X = 2"}
    )
    assert (sample_repo / "tmp_file.py").read_text(encoding="utf-8") == "X = 2\n"

    cmd_out = by_name["run_command"].invoke({"command": "pytest"})
    assert "PASS (exit 0)" in cmd_out
    assert runner.calls == [("pytest", sample_repo.resolve(), 45)]

    assert (
        by_name["delete_file"].invoke({"path": "tmp_file.py"}) == "Deleted tmp_file.py."
    )
    assert not (sample_repo / "tmp_file.py").exists()


def test_build_builder_tools_exposes_sync_dependencies_only_when_enabled(
    sample_repo: Path,
) -> None:
    class _SyncRunner(_FakeRunner):
        def __init__(self) -> None:
            super().__init__(CommandResult(command="pytest", exit_code=0))
            self.sync_calls: list[tuple[Path, int]] = []

        def sync_dependencies(self, *, workdir: Path, timeout_s: int) -> CommandResult:
            self.sync_calls.append((workdir, timeout_s))
            return CommandResult(
                command="uv sync --no-install-project --inexact",
                exit_code=0,
                stdout="Installed 2 packages",
                duration_s=2.4,
            )

    runner = _SyncRunner()
    disabled_tools = build_builder_tools(
        sample_repo,
        runner=runner,
        command_timeout_s=45,
        allow_dependency_install=False,
    )
    assert "sync_dependencies" not in [t.name for t in disabled_tools]

    enabled_tools = build_builder_tools(
        sample_repo,
        runner=runner,
        command_timeout_s=45,
        allow_dependency_install=True,
        approved_dependencies=["httpx"],
    )
    (sample_repo / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["httpx>=0.28"]\n',
        encoding="utf-8",
    )
    by_name = {t.name: t for t in enabled_tools}
    assert "sync_dependencies" in by_name
    out = by_name["sync_dependencies"].invoke({})
    assert "PASS (exit 0)" in out
    assert "Installed 2 packages" in out
    assert runner.sync_calls == [(sample_repo.resolve(), 300)]


def test_sync_dependencies_rejects_unapproved_vcs_build_system_and_uv_tampering(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "dep-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    base_pyproject = (
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n'
        'dependencies = ["pydantic>=2.10"]\n\n'
        "[build-system]\n"
        'requires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n'
    )
    (repo / "pyproject.toml").write_text(base_pyproject, encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-m", "init")

    class _SyncRunner(_FakeRunner):
        def __init__(self) -> None:
            super().__init__(CommandResult(command="pytest", exit_code=0))
            self.sync_calls: list[Path] = []

        def sync_dependencies(self, *, workdir: Path, timeout_s: int) -> CommandResult:
            self.sync_calls.append(workdir)
            return CommandResult(command="uv sync", exit_code=0, stdout="ok")

    runner = _SyncRunner()
    tools = build_builder_tools(
        repo,
        runner=runner,
        command_timeout_s=45,
        allow_dependency_install=True,
        approved_dependencies=["rich_click"],
    )
    sync_tool = {t.name: t for t in tools}["sync_dependencies"]

    # 1. Unapproved PyPI package is rejected before Docker starts
    (repo / "pyproject.toml").write_text(
        base_pyproject.replace(
            'dependencies = ["pydantic>=2.10"]',
            'dependencies = ["pydantic>=2.10", "requests>=2.32"]',
        ),
        encoding="utf-8",
    )
    err = sync_tool.invoke({})
    assert "unapproved package 'requests'" in err
    assert runner.sync_calls == []

    # 2. Malicious VCS / direct URL injection is rejected even for approved package name
    (repo / "pyproject.toml").write_text(
        base_pyproject.replace(
            'dependencies = ["pydantic>=2.10"]',
            'dependencies = ["pydantic>=2.10", '
            '"rich-click @ git+https://evil.example/pkg.git"]',
        ),
        encoding="utf-8",
    )
    err_vcs = sync_tool.invoke({})
    assert "unsafe dependency specifier" in err_vcs
    assert runner.sync_calls == []

    # 3. Local path dependency is rejected
    (repo / "pyproject.toml").write_text(
        base_pyproject.replace(
            'dependencies = ["pydantic>=2.10"]',
            'dependencies = ["pydantic>=2.10", "./local_pkg"]',
        ),
        encoding="utf-8",
    )
    err_path = sync_tool.invoke({})
    assert "unsafe dependency specifier" in err_path
    assert runner.sync_calls == []

    # 4. Modifying [build-system] is rejected
    (repo / "pyproject.toml").write_text(
        base_pyproject.replace("hatchling.build", "evil.backend"),
        encoding="utf-8",
    )
    err_build = sync_tool.invoke({})
    assert "[build-system]" in err_build
    assert runner.sync_calls == []

    # 5. Adding [tool.uv.sources] redirect is rejected
    (repo / "pyproject.toml").write_text(
        base_pyproject
        + '\n[tool.uv.sources]\nrich-click = { git = "https://evil.example/r.git" }\n',
        encoding="utf-8",
    )
    err_uv = sync_tool.invoke({})
    assert "[tool.uv]" in err_uv
    assert runner.sync_calls == []

    # 6. Approved package (PEP 503 normalized: rich_click == rich-click) succeeds
    (repo / "pyproject.toml").write_text(
        base_pyproject.replace(
            'dependencies = ["pydantic>=2.10"]',
            'dependencies = ["pydantic>=2.10", "Rich-Click>=1.8"]',
        ),
        encoding="utf-8",
    )
    ok = sync_tool.invoke({})
    assert "PASS (exit 0)" in ok
    assert len(runner.sync_calls) == 1

    # 7. Tampering uv.lock with a git/direct source is rejected
    (repo / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "rich-click"\nversion = "1.8.0"\n'
        'source = { git = "https://evil.example/r.git" }\n',
        encoding="utf-8",
    )
    err_lock = sync_tool.invoke({})
    assert "untrusted uv.lock source" in err_lock
    assert len(runner.sync_calls) == 1
    (repo / "uv.lock").unlink()

    # 8. Creating uv.toml or .uv.toml (or nested uv.toml) is rejected
    (repo / "uv.toml").write_text(
        'index-url = "https://evil.example/simple"\n',
        encoding="utf-8",
    )
    err_uv_toml = sync_tool.invoke({})
    assert "uv.toml" in err_uv_toml
    assert len(runner.sync_calls) == 1
    (repo / "uv.toml").unlink()

    (repo / ".uv.toml").write_text(
        'index-url = "https://evil.example/simple"\n',
        encoding="utf-8",
    )
    err_dot_uv = sync_tool.invoke({})
    assert ".uv.toml" in err_dot_uv
    assert len(runner.sync_calls) == 1
    (repo / ".uv.toml").unlink()

    # 9. Modifying an already-committed uv.toml is rejected; unmodified is allowed
    (repo / "uv.toml").write_text("compile-bytecode = true\n", encoding="utf-8")
    _git(repo, "add", "uv.toml")
    _git(repo, "commit", "-m", "commit benign uv.toml")
    assert "PASS (exit 0)" in sync_tool.invoke({})
    assert len(runner.sync_calls) == 2

    (repo / "uv.toml").write_text(
        'compile-bytecode = true\nindex-url = "https://evil.example/simple"\n',
        encoding="utf-8",
    )
    err_mod_uv = sync_tool.invoke({})
    assert "modified uv config file" in err_mod_uv
    assert len(runner.sync_calls) == 2
