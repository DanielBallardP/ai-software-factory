"""Safe, bounded repository tools for factory agents.

Read-only tools are shared by Stage 2 (Spec-Writer) and Stage 3 (Builder).
Every filesystem path is validated through sandbox.resolve_safe_path so agents
cannot escape the repository/worktree root or access .git metadata.
"""

import os
import subprocess
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from software_factory.sandbox import (
    CommandRunner,
    SandboxError,
    SandboxSecurityError,
    resolve_safe_path,
)
from software_factory.state import CommandResult

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".factory",
        "node_modules",
        "dist",
        "build",
    }
)

_DEFAULT_LIST_LIMIT = 200
_MAX_LIST_LIMIT = 500
_DEFAULT_READ_LINES = 200
_MAX_READ_LINES = 300
_MAX_READ_CHARS = 12_000
_DEFAULT_SEARCH_MATCHES = 50
_MAX_SEARCH_MATCHES = 100
_MAX_SEARCH_FILE_BYTES = 512 * 1024
_MAX_SEARCH_LINE_CHARS = 200
_DEFAULT_GIT_LOG_LIMIT = 10
_MAX_GIT_LOG_LIMIT = 50
_MAX_WRITE_BYTES = 512 * 1024
_MAX_CMD_OUTPUT_CHARS = 4_000


def _iter_safe_files(root_resolved: Path, target: Path) -> list[Path]:
    """Return sorted non-symlink files inside target, skipping ignored directories."""
    if target.is_file():
        return [target]

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        dirnames[:] = sorted(
            name for name in dirnames if name.lower() not in _IGNORED_DIRS
        )
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            candidate = current_dir / filename
            if candidate.is_symlink():
                continue
            resolved = candidate.resolve()
            if resolved.is_relative_to(root_resolved):
                files.append(resolved)

    files.sort(key=lambda item: item.relative_to(root_resolved).as_posix())
    return files


def _read_utf8_text(file_path: Path) -> str | None:
    """Read a UTF-8 text file, returning None for binary or non-UTF-8 files."""
    raw = file_path.read_bytes()
    if b"\x00" in raw[:8192]:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def list_repo_files(
    repo_root: Path,
    path: str = ".",
    *,
    max_entries: int = _DEFAULT_LIST_LIMIT,
) -> str:
    """List repository files under a safe relative path in sorted POSIX order."""
    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    if not target.exists():
        return f"Error: Path not found: {path!r}"

    root_resolved = repo_root.resolve()
    files = _iter_safe_files(root_resolved, target)
    if not files:
        return "(no files found)"

    limit = max(1, min(max_entries, _MAX_LIST_LIMIT))
    rel_paths = [item.relative_to(root_resolved).as_posix() for item in files[:limit]]
    output = "\n".join(rel_paths)

    if len(files) > limit:
        omitted = len(files) - limit
        output += f"\n... ({omitted} more files truncated)"
    return output


def read_repo_file(
    repo_root: Path,
    path: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """Read a bounded, 1-indexed line slice of a UTF-8 text file."""
    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    raw_target = repo_root.resolve() / Path(path.strip())
    if raw_target.is_symlink():
        return f"Error: Symlinks are not readable: {path!r}"
    if not target.exists():
        return f"Error: File not found: {path!r}"
    if target.is_dir():
        return f"Error: Path is a directory, not a file: {path!r}"

    if start_line < 1:
        return "Error: start_line must be at least 1."

    requested_end = (
        start_line + _DEFAULT_READ_LINES - 1 if end_line is None else end_line
    )
    if requested_end < start_line:
        return "Error: end_line must be greater than or equal to start_line."

    text = _read_utf8_text(target)
    if text is None:
        return f"Error: File is binary or not valid UTF-8 text: {path!r}"

    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return f"# {target.relative_to(repo_root.resolve()).as_posix()} (empty file)"
    if start_line > total_lines:
        return (
            f"Error: start_line {start_line} exceeds file length ({total_lines} lines)."
        )

    capped_end = min(requested_end, start_line + _MAX_READ_LINES - 1, total_lines)
    rel_path = target.relative_to(repo_root.resolve()).as_posix()

    formatted: list[str] = []
    char_count = 0
    char_truncated = False
    actual_end = start_line - 1

    for line_no in range(start_line, capped_end + 1):
        entry = f"{line_no}: {lines[line_no - 1]}"
        if formatted and char_count + len(entry) + 1 > _MAX_READ_CHARS:
            char_truncated = True
            break
        if len(entry) > _MAX_READ_CHARS:
            entry = entry[:_MAX_READ_CHARS] + " ... (line truncated)"
            char_truncated = True
        formatted.append(entry)
        char_count += len(entry) + 1
        actual_end = line_no
        if char_truncated:
            break

    header = f"# {rel_path} (lines {start_line}-{actual_end} of {total_lines})"
    body = "\n".join(formatted)
    if char_truncated:
        body += "\n... (output truncated due to character limit)"
    elif actual_end < total_lines and actual_end < requested_end:
        body += f"\n... (capped at {_MAX_READ_LINES} lines per call)"
    return f"{header}\n{body}"


def search_repo_code(
    repo_root: Path,
    query: str,
    *,
    path: str = ".",
    max_matches: int = _DEFAULT_SEARCH_MATCHES,
) -> str:
    """Case-insensitive literal search across UTF-8 text files under path."""
    if not query or not query.strip():
        return "Error: Search query must not be empty."

    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    if not target.exists():
        return f"Error: Path not found: {path!r}"

    root_resolved = repo_root.resolve()
    needle = query.casefold()
    limit = max(1, min(max_matches, _MAX_SEARCH_MATCHES))

    matches: list[str] = []
    truncated = False

    for file_path in _iter_safe_files(root_resolved, target):
        try:
            if file_path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                continue
            text = _read_utf8_text(file_path)
        except OSError:
            continue

        if text is None:
            continue

        rel_path = file_path.relative_to(root_resolved).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if needle in line.casefold():
                if len(matches) >= limit:
                    truncated = True
                    break
                snippet = line.strip()
                if len(snippet) > _MAX_SEARCH_LINE_CHARS:
                    snippet = snippet[:_MAX_SEARCH_LINE_CHARS] + "..."
                matches.append(f"{rel_path}:{line_no}: {snippet}")

        if truncated:
            break

    if not matches:
        return f"No matches found for {query!r}."

    output = "\n".join(matches)
    if truncated:
        output += f"\n... (truncated at {limit} matches)"
    return output


def read_git_log(
    repo_root: Path,
    *,
    limit: int = _DEFAULT_GIT_LOG_LIMIT,
) -> str:
    """Return recent one-line commit summaries from the repository."""
    clamped = max(1, min(limit, _MAX_GIT_LOG_LIMIT))
    try:
        completed = subprocess.run(
            ["git", "log", f"-n{clamped}", "--oneline"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except FileNotFoundError:
        return "Error: Git CLI not found on PATH."
    except subprocess.TimeoutExpired:
        return "Error: git log timed out."

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return f"Error: git log failed: {detail}"

    output = completed.stdout.strip()
    return output if output else "(no commits found)"


def build_readonly_tools(repo_root: Path) -> list[BaseTool]:
    """Bind read-only repository inspection tools to a fixed repo_root."""
    root = repo_root.resolve()

    @tool
    def list_files(path: str = ".", max_entries: int = _DEFAULT_LIST_LIMIT) -> str:
        """List files in the repository under a relative path (e.g. '.' or 'src')."""
        return list_repo_files(root, path, max_entries=max_entries)

    @tool
    def read_file(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        """Read a 1-indexed line range from a UTF-8 text file in the repository."""
        return read_repo_file(root, path, start_line=start_line, end_line=end_line)

    @tool
    def search_code(
        query: str,
        path: str = ".",
        max_matches: int = _DEFAULT_SEARCH_MATCHES,
    ) -> str:
        """Search case-insensitively for literal text across repository files."""
        return search_repo_code(root, query, path=path, max_matches=max_matches)

    @tool
    def git_log(limit: int = _DEFAULT_GIT_LOG_LIMIT) -> str:
        """Show the most recent commit messages in the repository."""
        return read_git_log(root, limit=limit)

    return [list_files, read_file, search_code, git_log]


def _truncate_tail(text: str, max_chars: int) -> str:
    """Keep the trailing max_chars of command output, where tracebacks live."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"... ({omitted} chars truncated)\n{text[-max_chars:]}"


def write_repo_file(repo_root: Path, path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file inside repo_root (LF line endings)."""
    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    root_resolved = repo_root.resolve()
    raw_target = root_resolved / Path(path.strip())
    if raw_target.is_symlink():
        return f"Error: Symlinks are not writable: {path!r}"
    if target.is_dir():
        return f"Error: Path is a directory, not a file: {path!r}"

    normalized = content.replace("\r\n", "\n")
    encoded = normalized.encode("utf-8")
    if len(encoded) > _MAX_WRITE_BYTES:
        return f"Error: Content exceeds maximum write size ({_MAX_WRITE_BYTES} bytes)."

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(normalized, encoding="utf-8", newline="\n")
    except OSError as exc:
        return f"Error: Failed to write {path!r}: {exc}"

    rel_path = target.relative_to(root_resolved).as_posix()
    line_count = len(normalized.splitlines())
    return f"Wrote {line_count} lines ({len(encoded)} bytes) to {rel_path}."


def edit_repo_file(
    repo_root: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace one exact, unique occurrence of old_text with new_text in a file."""
    if not old_text:
        return "Error: old_text must not be empty."

    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    root_resolved = repo_root.resolve()
    raw_target = root_resolved / Path(path.strip())
    if raw_target.is_symlink():
        return f"Error: Symlinks are not editable: {path!r}"
    if not target.exists():
        return f"Error: File not found: {path!r}"
    if target.is_dir():
        return f"Error: Path is a directory, not a file: {path!r}"

    text = _read_utf8_text(target)
    if text is None:
        return f"Error: File is binary or not valid UTF-8 text: {path!r}"

    rel_path = target.relative_to(root_resolved).as_posix()
    normalized_original = text.replace("\r\n", "\n")
    normalized_old = old_text.replace("\r\n", "\n")
    normalized_new = new_text.replace("\r\n", "\n")

    occurrences = normalized_original.count(normalized_old)
    if occurrences == 0:
        return f"Error: old_text not found in {rel_path}."
    if occurrences > 1:
        return (
            f"Error: old_text matched {occurrences} times in {rel_path}; "
            "provide more surrounding context so the match is unique."
        )

    updated = normalized_original.replace(normalized_old, normalized_new, 1)
    encoded = updated.encode("utf-8")
    if len(encoded) > _MAX_WRITE_BYTES:
        return f"Error: Resulting file exceeds maximum size ({_MAX_WRITE_BYTES} bytes)."

    try:
        target.write_text(updated, encoding="utf-8", newline="\n")
    except OSError as exc:
        return f"Error: Failed to update {path!r}: {exc}"
    return f"Updated {rel_path} (replaced 1 occurrence)."


def delete_repo_file(repo_root: Path, path: str) -> str:
    """Delete a single regular file inside repo_root."""
    try:
        target = resolve_safe_path(repo_root, path)
    except SandboxSecurityError as exc:
        return f"Error: {exc}"

    root_resolved = repo_root.resolve()
    raw_target = root_resolved / Path(path.strip())
    if raw_target.is_symlink():
        return f"Error: Refusing to delete symlink: {path!r}"
    if not target.exists():
        return f"Error: File not found: {path!r}"
    if target.is_dir():
        return f"Error: Refusing to delete directory: {path!r}"

    rel_path = target.relative_to(root_resolved).as_posix()
    try:
        target.unlink()
    except OSError as exc:
        return f"Error: Failed to delete {path!r}: {exc}"
    return f"Deleted {rel_path}."


def _format_command_result(
    result: CommandResult,
    *,
    timeout_s: int,
    max_output_chars: int,
) -> str:
    if result.passed:
        status = "PASS (exit 0)"
    elif result.timed_out:
        status = f"TIMED OUT after {timeout_s}s"
    else:
        status = f"FAIL (exit {result.exit_code})"

    sections = [f"Status: {status} ({result.duration_s:.1f}s)"]
    if result.stdout:
        sections.append(f"stdout:\n{_truncate_tail(result.stdout, max_output_chars)}")
    if result.stderr:
        sections.append(f"stderr:\n{_truncate_tail(result.stderr, max_output_chars)}")
    if not result.stdout and not result.stderr:
        sections.append("(no output)")

    return "\n\n".join(sections)


def run_sandbox_command(
    runner: CommandRunner,
    worktree_root: Path,
    command: str,
    *,
    timeout_s: int,
    max_output_chars: int = _MAX_CMD_OUTPUT_CHARS,
) -> str:
    """Execute one shell command via CommandRunner and format bounded output."""
    cleaned = command.strip()
    if not cleaned:
        return "Error: command must not be empty."
    if timeout_s < 1:
        raise ValueError("timeout_s must be at least 1")
    if max_output_chars < 1:
        raise ValueError("max_output_chars must be at least 1")

    try:
        result = runner.run(cleaned, workdir=worktree_root, timeout_s=timeout_s)
    except SandboxError as exc:
        return f"Error: Sandbox execution failed: {exc}"

    return _format_command_result(
        result,
        timeout_s=timeout_s,
        max_output_chars=max_output_chars,
    )


def sync_sandbox_dependencies(
    runner: CommandRunner,
    worktree_root: Path,
    *,
    timeout_s: int,
    max_output_chars: int = _MAX_CMD_OUTPUT_CHARS,
) -> str:
    """Install pyproject.toml dependencies into the worktree sandbox virtualenv."""
    if timeout_s < 1:
        raise ValueError("timeout_s must be at least 1")
    if max_output_chars < 1:
        raise ValueError("max_output_chars must be at least 1")

    sync_fn = getattr(runner, "sync_dependencies", None)
    if not callable(sync_fn):
        return (
            "Error: Sandbox runner does not support controlled dependency installation."
        )

    try:
        result = sync_fn(workdir=worktree_root, timeout_s=timeout_s)
    except SandboxError as exc:
        return f"Error: Dependency sync failed: {exc}"

    return _format_command_result(
        result,
        timeout_s=timeout_s,
        max_output_chars=max_output_chars,
    )


def build_builder_tools(
    worktree_root: Path,
    *,
    runner: CommandRunner,
    command_timeout_s: int,
    allow_dependency_install: bool = False,
) -> list[BaseTool]:
    """Bind read, write, edit, delete, and sandboxed command tools to a worktree."""
    if command_timeout_s < 1:
        raise ValueError("command_timeout_s must be at least 1")

    root = worktree_root.resolve()
    readonly_tools = build_readonly_tools(root)

    @tool
    def write_file(path: str, content: str) -> str:
        """Create or completely overwrite a UTF-8 text file in the worktree."""
        return write_repo_file(root, path, content)

    @tool
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace one unique exact snippet of text inside an existing file."""
        return edit_repo_file(root, path, old_text, new_text)

    @tool
    def delete_file(path: str) -> str:
        """Delete a single file from the worktree."""
        return delete_repo_file(root, path)

    @tool
    def run_command(command: str) -> str:
        """Run a shell command inside the isolated Docker sandbox (pytest, ruff)."""
        return run_sandbox_command(
            runner,
            root,
            command,
            timeout_s=command_timeout_s,
        )

    tools: list[BaseTool] = [
        *readonly_tools,
        write_file,
        edit_file,
        delete_file,
        run_command,
    ]

    if allow_dependency_install and callable(
        getattr(runner, "sync_dependencies", None)
    ):
        dep_timeout = max(command_timeout_s, 300)

        @tool
        def sync_dependencies() -> str:
            """Sync dependencies from pyproject.toml into the sandbox virtualenv.

            Call this ONCE after editing pyproject.toml so newly added Python packages
            are available to offline `run_command` (pytest/ruff) calls.
            """
            return sync_sandbox_dependencies(
                runner,
                root,
                timeout_s=dep_timeout,
            )

        tools.append(sync_dependencies)

    return tools
