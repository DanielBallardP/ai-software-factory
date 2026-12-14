import subprocess
from pathlib import Path

import pytest

from software_factory import tools as tools_module
from software_factory.tools import (
    build_readonly_tools,
    list_repo_files,
    read_git_log,
    read_repo_file,
    search_repo_code,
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
