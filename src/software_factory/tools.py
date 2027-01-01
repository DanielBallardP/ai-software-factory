"""Safe, bounded repository tools for factory agents.

Read-only tools are shared by Stage 2 (Spec-Writer) and Stage 3 (Builder).
Every filesystem path is validated through sandbox.resolve_safe_path so agents
cannot escape the repository/worktree root or access .git metadata.
"""

import os
import re
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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

_PEP503_SEP_RE = re.compile(r"[-_.]+")
_PEP508_SAFE_RE = re.compile(
    r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\s*\[\s*[A-Za-z0-9._-]+(?:\s*,\s*[A-Za-z0-9._-]+)*\s*\])?"
    r"(?:\s*(?:(?:===|==|!=|<=|>=|<|>|~=)\s*[^;@]+(?:,\s*(?:===|==|!=|<=|>=|<|>|~=)\s*[^;@]+)*))?"
    r"(?:\s*;\s*[^@]+)?\s*$"
)
_UNSAFE_DEP_SUBSTRINGS = (
    "@",
    "://",
    "git+",
    "hg+",
    "svn+",
    "bzr+",
    "file:",
    "http:",
    "https:",
)
_DANGEROUS_UV_KEYS = frozenset(
    {
        "sources",
        "index",
        "default-index",
        "index-url",
        "extra-index-url",
        "find-links",
        "override-dependencies",
        "constraint-dependencies",
    }
)
_FORBIDDEN_LOCK_SOURCE_KEYS = frozenset(
    {"git", "direct", "path", "directory", "editable", "url"}
)
_DEFAULT_PYPI_REGISTRIES = frozenset(
    {
        "https://pypi.org/simple",
        "https://pypi.org/simple/",
    }
)
_UV_CONFIG_FILENAMES = frozenset({"uv.toml", ".uv.toml"})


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


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return _PEP503_SEP_RE.sub("-", name.strip()).lower()


def parse_safe_dependency_name(specifier: str) -> str | None:
    """Return PEP 503 package name, or None for URL/VCS/path/invalid specs."""
    cleaned = specifier.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if cleaned.startswith((".", "/", "\\", "~")):
        return None
    if any(token in lowered for token in _UNSAFE_DEP_SUBSTRINGS):
        return None
    match = _PEP508_SAFE_RE.match(cleaned)
    if match is None:
        return None
    return normalize_package_name(match.group(1))


def _read_git_head_file(worktree_root: Path, rel_path: str) -> str | None:
    """Read a file's contents from Git HEAD, returning None if absent or unavailable."""
    try:
        completed = subprocess.run(
            ["git", "show", f"HEAD:{rel_path}"],
            cwd=worktree_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _extract_uv_index_config(parsed: dict[str, Any]) -> dict[str, Any]:
    tool_cfg = parsed.get("tool")
    if not isinstance(tool_cfg, dict):
        return {}
    uv_cfg = tool_cfg.get("uv")
    if not isinstance(uv_cfg, dict):
        return {}
    return {key: uv_cfg[key] for key in _DANGEROUS_UV_KEYS if key in uv_cfg}


def _extract_pyproject_dependencies(
    parsed: dict[str, Any],
) -> tuple[list[str], str | None]:
    """Collect dependency specifiers from pyproject.toml, rejecting bad entries."""
    deps: list[str] = []

    project = parsed.get("project")
    if isinstance(project, dict):
        raw_deps = project.get("dependencies", [])
        if not isinstance(raw_deps, list):
            return [], "Error: [project].dependencies must be a list of strings."
        for item in raw_deps:
            if not isinstance(item, str):
                return [], (
                    "Error: [project].dependencies contains a non-string entry."
                )
            deps.append(item.strip())

        opt_deps = project.get("optional-dependencies", {})
        if not isinstance(opt_deps, dict):
            return [], "Error: [project.optional-dependencies] must be a table."
        for group_name, group_items in opt_deps.items():
            if not isinstance(group_items, list):
                return [], (
                    f"Error: [project.optional-dependencies].{group_name} "
                    "must be a list."
                )
            for item in group_items:
                if not isinstance(item, str):
                    return [], (
                        f"Error: [project.optional-dependencies].{group_name} "
                        "contains a non-string entry."
                    )
                deps.append(item.strip())

    dep_groups = parsed.get("dependency-groups", {})
    if dep_groups:
        if not isinstance(dep_groups, dict):
            return [], "Error: [dependency-groups] must be a table."
        for group_name, group_items in dep_groups.items():
            if not isinstance(group_items, list):
                return [], f"Error: [dependency-groups].{group_name} must be a list."
            for item in group_items:
                if isinstance(item, str):
                    deps.append(item.strip())
                elif (
                    isinstance(item, dict)
                    and set(item.keys()) == {"include-group"}
                    and isinstance(item["include-group"], str)
                ):
                    continue
                else:
                    return [], (
                        f"Error: [dependency-groups].{group_name} contains an "
                        "unsupported entry."
                    )

    return [d for d in deps if d], None


def _validate_uv_lock_sources(worktree_root: Path) -> str | None:
    """Reject untrusted git/path/url/custom-registry sources introduced in uv.lock."""
    lock_path = worktree_root / "uv.lock"
    if lock_path.is_symlink():
        return "Error: Symlink uv.lock is not allowed during dependency sync."
    if not lock_path.exists():
        return None

    head_lock = _read_git_head_file(worktree_root, "uv.lock")
    try:
        current_raw = lock_path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error: Could not read uv.lock: {exc}"

    if head_lock is not None and current_raw == head_lock:
        return None

    try:
        current_parsed = tomllib.loads(current_raw)
    except tomllib.TOMLDecodeError as exc:
        return f"Error: uv.lock is not valid TOML: {exc}"

    base_registries: set[str] = set(_DEFAULT_PYPI_REGISTRIES)
    base_non_registry_packages: set[tuple[str, str]] = set()
    if head_lock is not None:
        try:
            base_parsed = tomllib.loads(head_lock)
        except tomllib.TOMLDecodeError:
            base_parsed = {}
        for pkg in base_parsed.get("package", []):
            if not isinstance(pkg, dict):
                continue
            source = pkg.get("source")
            name = str(pkg.get("name", ""))
            if isinstance(source, dict):
                reg = source.get("registry")
                if isinstance(reg, str):
                    base_registries.add(reg)
                for key in _FORBIDDEN_LOCK_SOURCE_KEYS:
                    if key in source:
                        base_non_registry_packages.add(
                            (normalize_package_name(name), f"{key}:{source[key]}")
                        )

    for pkg in current_parsed.get("package", []):
        if not isinstance(pkg, dict):
            continue
        source = pkg.get("source")
        if not isinstance(source, dict):
            continue
        name = str(pkg.get("name", "unknown"))
        norm_name = normalize_package_name(name)
        for key in _FORBIDDEN_LOCK_SOURCE_KEYS:
            if key in source and (norm_name, f"{key}:{source[key]}") not in (
                base_non_registry_packages
            ):
                return (
                    f"Error: Dependency sync rejected untrusted uv.lock source "
                    f"({key!r}) for package {name!r}."
                )
        reg = source.get("registry")
        if isinstance(reg, str) and reg not in base_registries:
            return (
                f"Error: Dependency sync rejected unapproved custom registry "
                f"{reg!r} in uv.lock for package {name!r}."
            )
    return None


def _validate_uv_config_files(worktree_root: Path) -> str | None:
    """Reject created, modified, or symlinked uv.toml / .uv.toml files."""
    root_resolved = worktree_root.resolve()
    candidates: list[Path] = []
    seen: set[Path] = set()

    for root_name in sorted(_UV_CONFIG_FILENAMES):
        direct = root_resolved / root_name
        if direct.is_symlink() or direct.exists():
            candidates.append(direct)
            seen.add(direct)

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames[:] = sorted(
            name for name in dirnames if name.lower() not in _IGNORED_DIRS
        )
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if filename.lower() in _UV_CONFIG_FILENAMES:
                cand = current_dir / filename
                if cand not in seen:
                    candidates.append(cand)
                    seen.add(cand)

    for candidate in candidates:
        rel_path = candidate.relative_to(root_resolved).as_posix()
        if candidate.is_symlink():
            return (
                f"Error: Dependency sync rejected symlink uv config file {rel_path!r}."
            )
        head_text = _read_git_head_file(root_resolved, rel_path)
        if head_text is None:
            return (
                f"Error: Dependency sync rejected untracked/new uv config file "
                f"{rel_path!r} (uv.toml/.uv.toml overrides are forbidden)."
            )
        try:
            current_text = candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"Error: Could not read uv config file {rel_path!r}: {exc}"
        if current_text != head_text:
            return (
                f"Error: Dependency sync rejected modified uv config file "
                f"{rel_path!r} (uv.toml/.uv.toml overrides are forbidden)."
            )
    return None


def validate_dependency_sync(
    worktree_root: Path,
    *,
    approved_dependencies: Sequence[str] = (),
) -> str | None:
    """Deterministically validate pyproject.toml, uv.lock, and uv.toml before sync.

    Returns None when safe to run `uv sync`, or a fail-closed 'Error: ...' message.
    """
    uv_cfg_err = _validate_uv_config_files(worktree_root)
    if uv_cfg_err is not None:
        return uv_cfg_err

    pyproject_path = worktree_root / "pyproject.toml"
    if pyproject_path.is_symlink():
        return "Error: Symlink pyproject.toml is not allowed during dependency sync."
    if not pyproject_path.exists():
        return "Error: pyproject.toml not found in worktree."

    try:
        current_text = pyproject_path.read_text(encoding="utf-8")
        current_parsed = tomllib.loads(current_text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return f"Error: Failed to parse pyproject.toml: {exc}"

    head_text = _read_git_head_file(worktree_root, "pyproject.toml")
    if head_text is not None:
        try:
            base_parsed = tomllib.loads(head_text)
        except tomllib.TOMLDecodeError as exc:
            return f"Error: Failed to parse HEAD pyproject.toml: {exc}"
    else:
        base_parsed = {}

    if current_parsed.get("build-system") != base_parsed.get("build-system"):
        return (
            "Error: Dependency sync rejected: modifying [build-system] in "
            "pyproject.toml is forbidden."
        )

    if _extract_uv_index_config(current_parsed) != _extract_uv_index_config(
        base_parsed
    ):
        return (
            "Error: Dependency sync rejected: modifying [tool.uv] sources, indexes, "
            "or overrides in pyproject.toml is forbidden."
        )

    current_deps, cur_err = _extract_pyproject_dependencies(current_parsed)
    if cur_err is not None:
        return cur_err
    base_deps, base_err = _extract_pyproject_dependencies(base_parsed)
    if base_err is not None:
        return base_err

    base_dep_set = set(base_deps)
    added_or_changed = [dep for dep in current_deps if dep not in base_dep_set]

    approved_names = {
        parsed_name
        for raw_dep in approved_dependencies
        if (parsed_name := parse_safe_dependency_name(raw_dep)) is not None
    }

    for dep in added_or_changed:
        pkg_name = parse_safe_dependency_name(dep)
        if pkg_name is None:
            return (
                "Error: Dependency sync rejected unsafe dependency specifier "
                f"{dep!r} (VCS URLs, direct URLs, and local paths are forbidden)."
            )
        if pkg_name not in approved_names:
            return (
                f"Error: Dependency sync rejected unapproved package {pkg_name!r} "
                f"(from specifier {dep!r}). Only packages explicitly approved by a "
                "human in SpecDocument.requested_dependencies or "
                "sandbox.allowed_dependencies may be installed."
            )

    return _validate_uv_lock_sources(worktree_root)


def sync_sandbox_dependencies(
    runner: CommandRunner,
    worktree_root: Path,
    *,
    timeout_s: int,
    approved_dependencies: Sequence[str] = (),
    max_output_chars: int = _MAX_CMD_OUTPUT_CHARS,
) -> str:
    """Validate and install approved pyproject.toml dependencies into sandbox venv."""
    if timeout_s < 1:
        raise ValueError("timeout_s must be at least 1")
    if max_output_chars < 1:
        raise ValueError("max_output_chars must be at least 1")

    sync_fn = getattr(runner, "sync_dependencies", None)
    if not callable(sync_fn):
        return (
            "Error: Sandbox runner does not support controlled dependency installation."
        )

    validation_error = validate_dependency_sync(
        worktree_root,
        approved_dependencies=approved_dependencies,
    )
    if validation_error is not None:
        return validation_error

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
    approved_dependencies: Sequence[str] = (),
) -> list[BaseTool]:
    """Bind read, write, edit, delete, and sandboxed command tools to a worktree."""
    if command_timeout_s < 1:
        raise ValueError("command_timeout_s must be at least 1")

    root = worktree_root.resolve()
    approved_tuple = tuple(approved_dependencies)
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
            """Sync human-approved dependencies from pyproject.toml into sandbox venv.

            Call this ONCE after editing pyproject.toml to add packages explicitly
            approved in the specification's requested_dependencies. Unapproved
            packages, VCS/HTTP URLs, local paths, and build-system edits are rejected.
            """
            return sync_sandbox_dependencies(
                runner,
                root,
                timeout_s=dep_timeout,
                approved_dependencies=approved_tuple,
            )

        tools.append(sync_dependencies)

    return tools
