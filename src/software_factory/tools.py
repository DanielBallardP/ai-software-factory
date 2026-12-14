"""Safe, bounded repository tools for factory agents.

Read-only tools are shared by Stage 2 (Spec-Writer) and Stage 3 (Builder).
Every filesystem path is validated through sandbox.resolve_safe_path so agents
cannot escape the repository/worktree root or access .git metadata.
"""

import os
import subprocess
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from software_factory.sandbox import SandboxSecurityError, resolve_safe_path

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
