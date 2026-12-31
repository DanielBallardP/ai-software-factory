"""Host-side Git worktree isolation and ephemeral Docker command execution.

Security boundary:
- All Git operations (clone, fetch, worktree, diff, commit, push) run on the
  trusted host/orchestrator via WorktreeManager.
- All untrusted code execution (Builder commands, linters, tests, scanners) runs
  inside an ephemeral, non-root, network-disabled Docker container via
  DockerCommandRunner with ONLY the isolated worktree mounted at /workspace.
"""

import base64
import os
import re
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from software_factory.config import SandboxPolicy
from software_factory.state import CommandResult

_GERMAN_TRANSLITERATION = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
        "Ä": "ae",
        "Ö": "oe",
        "Ü": "ue",
    }
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MAX_BRANCH_LEN = 60


class SandboxError(Exception):
    """Raised when operational failures occur in Git or Docker."""


class SandboxSecurityError(SandboxError):
    """Raised when path-escape or .git tampering attempts occur."""


def resolve_safe_path(root: Path, relative_path: str) -> Path:
    """Resolve a path relative to root, blocking traversal and .git access."""
    cleaned = relative_path.strip()
    if not cleaned:
        raise SandboxSecurityError("Path must not be empty.")

    candidate = Path(cleaned)
    if candidate.is_absolute() or candidate.drive:
        raise SandboxSecurityError(f"Absolute paths are not allowed: {relative_path!r}")

    root_resolved = root.resolve()
    resolved = (root_resolved / candidate).resolve()

    if not resolved.is_relative_to(root_resolved):
        raise SandboxSecurityError(f"Path escapes worktree boundary: {relative_path!r}")

    rel_parts = resolved.relative_to(root_resolved).parts
    if any(part.lower() == ".git" for part in rel_parts):
        raise SandboxSecurityError(
            f"Access to .git metadata is forbidden: {relative_path!r}"
        )

    return resolved


def branch_name_for_issue(issue_number: int, title: str) -> str:
    """Build a deterministic, Git-safe branch name for a GitHub issue."""
    if issue_number < 1:
        raise ValueError("issue_number must be at least 1")

    prefix = f"factory/issue-{issue_number}"
    normalized = (
        unicodedata.normalize("NFKD", title.translate(_GERMAN_TRANSLITERATION))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = _NON_ALNUM_RE.sub("-", normalized).strip("-")
    if not slug:
        return prefix

    max_slug_len = _MAX_BRANCH_LEN - len(prefix) - 1
    slug = slug[:max_slug_len].rstrip("-")
    return f"{prefix}-{slug}" if slug else prefix


class CommandRunner(Protocol):
    def run(
        self,
        command: str,
        *,
        workdir: Path,
        timeout_s: int,
    ) -> CommandResult: ...


def build_docker_command(
    *,
    policy: SandboxPolicy,
    workdir: Path,
    command: str,
    container_name: str,
) -> list[str]:
    """Build a hardened, secret-free `docker run` invocation for one command."""
    if not command.strip():
        raise ValueError("command must not be empty")
    if not container_name.strip():
        raise ValueError("container_name must not be empty")

    args = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        container_name,
        "--user",
        "1000:1000",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        "256",
        "--memory",
        policy.memory_limit,
        "--cpus",
        str(policy.cpu_limit),
    ]
    if policy.network_disabled:
        args.extend(["--network", "none"])

    args.extend(
        [
            "-v",
            f"{workdir.resolve()}:/workspace:rw",
            "-w",
            "/workspace",
            policy.image,
            "sh",
            "-c",
            command,
        ]
    )
    return args


def _decode_stream(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream


class DockerCommandRunner:
    """Executes shell commands inside an ephemeral Docker sandbox container."""

    def __init__(self, policy: SandboxPolicy) -> None:
        self._policy = policy

    def run(
        self,
        command: str,
        *,
        workdir: Path,
        timeout_s: int,
    ) -> CommandResult:
        if timeout_s < 1:
            raise ValueError("timeout_s must be at least 1")

        container_name = f"asf-{uuid4().hex[:12]}"
        docker_cmd = build_docker_command(
            policy=self._policy,
            workdir=workdir,
            command=command,
            container_name=container_name,
        )

        started = time.monotonic()
        try:
            completed = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxError("Docker CLI not found on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            # Killing the local `docker run` CLI does not always terminate the
            # container daemon-side, so explicitly force-remove it by name.
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                check=False,
            )
            return CommandResult(
                command=command,
                exit_code=None,
                stdout=_decode_stream(exc.stdout),
                stderr=_decode_stream(exc.stderr),
                timed_out=True,
                duration_s=round(time.monotonic() - started, 3),
            )

        return CommandResult(
            command=command,
            exit_code=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            timed_out=False,
            duration_s=round(time.monotonic() - started, 3),
        )


class WorktreeInfo(BaseModel):
    issue_number: int = Field(ge=1)
    branch: str = Field(min_length=1)
    path: Path


class WorktreeManager:
    """Manages per-issue Git worktrees and trusted host-side Git operations."""

    def __init__(self, base_repo_path: Path, worktrees_dir: Path) -> None:
        self._base_repo = base_repo_path
        self._worktrees_dir = worktrees_dir

    @staticmethod
    def _git_subcommand(args: list[str]) -> str:
        """Return the git subcommand name, skipping leading `-c key=val` pairs."""
        idx = 0
        while idx < len(args):
            if args[idx] == "-c":
                idx += 2
                continue
            return args[idx]
        return args[0] if args else ""

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        redacted_secrets: tuple[str, ...] = (),
        env: dict[str, str] | None = None,
    ) -> str:
        run_env = {**os.environ, **env} if env is not None else None
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=cwd,
                env=run_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxError("Git CLI not found on PATH.") from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            for secret in redacted_secrets:
                if secret:
                    detail = detail.replace(secret, "***")
            subcmd = self._git_subcommand(args)
            raise SandboxError(
                f"git {subcmd} failed (exit code {completed.returncode}): {detail}"
            )
        return completed.stdout

    def ensure_base_clone(
        self, clone_url: str, *, default_branch: str = "main"
    ) -> Path:
        """Clone the target repo once, or fetch and sync the latest default branch."""
        if (self._base_repo / ".git").exists():
            self._run_git(
                ["fetch", "origin", default_branch],
                cwd=self._base_repo,
            )
            self._run_git(
                ["reset", "--hard", f"origin/{default_branch}"],
                cwd=self._base_repo,
            )
            return self._base_repo

        self._base_repo.parent.mkdir(parents=True, exist_ok=True)
        self._run_git(
            ["clone", "--branch", default_branch, clone_url, str(self._base_repo)]
        )
        return self._base_repo

    def create_worktree(
        self,
        issue_number: int,
        title: str,
        *,
        base_ref: str = "HEAD",
    ) -> WorktreeInfo:
        """Create an isolated worktree and branch for one GitHub issue."""
        branch = branch_name_for_issue(issue_number, title)
        target = self._worktrees_dir / f"issue-{issue_number}"
        self._worktrees_dir.mkdir(parents=True, exist_ok=True)

        if target.exists():
            self.remove_worktree(target)
        else:
            # Prune stale worktree metadata if the directory was deleted out-of-band.
            self._run_git(["worktree", "prune"], cwd=self._base_repo)

        self._run_git(
            ["worktree", "add", "-B", branch, str(target), base_ref],
            cwd=self._base_repo,
        )
        return WorktreeInfo(issue_number=issue_number, branch=branch, path=target)

    def get_diff(self, worktree_path: Path) -> str:
        """Return unified diff vs HEAD, including newly created untracked files."""
        self._run_git(["add", "-N", "."], cwd=worktree_path)
        return self._run_git(["diff", "HEAD"], cwd=worktree_path)

    def commit_all(self, worktree_path: Path, message: str) -> bool:
        """Stage and commit all worktree changes; return False if tree is clean."""
        if not message.strip():
            raise ValueError("commit message must not be empty")

        self._run_git(["add", "-A"], cwd=worktree_path)
        status = self._run_git(["status", "--porcelain"], cwd=worktree_path).strip()
        if not status:
            return False

        self._run_git(["commit", "-m", message], cwd=worktree_path)
        return True

    def push_branch(
        self,
        worktree_path: Path,
        branch: str,
        *,
        token: str | None = None,
    ) -> None:
        """Push the issue branch to origin without persisting tokens in .git/config."""
        if not branch.strip():
            raise ValueError("branch must not be empty")

        args: list[str] = []
        redacted: tuple[str, ...] = ()
        if token and token.strip():
            raw_token = token.strip()
            encoded = base64.b64encode(f"x-access-token:{raw_token}".encode()).decode(
                "ascii"
            )
            args.extend(
                [
                    # Clear inherited system/global credential helpers (e.g. Windows
                    # Git Credential Manager) so ASF_GITHUB_TOKEN is used exclusively.
                    "-c",
                    "credential.helper=",
                    "-c",
                    "http.https://github.com/.extraHeader="
                    f"AUTHORIZATION: basic {encoded}",
                ]
            )
            redacted = (raw_token, encoded)

        args.extend(
            ["push", "--force-with-lease", "origin", f"HEAD:refs/heads/{branch}"]
        )
        self._run_git(
            args,
            cwd=worktree_path,
            redacted_secrets=redacted,
            env={"GIT_TERMINAL_PROMPT": "0"},
        )

    def remove_worktree(self, worktree_path: Path) -> None:
        """Force-remove a worktree directory and prune stale Git metadata."""
        try:
            self._run_git(
                ["worktree", "remove", "--force", str(worktree_path)],
                cwd=self._base_repo,
            )
        except SandboxError:
            if worktree_path.exists():
                shutil.rmtree(worktree_path)
        self._run_git(["worktree", "prune"], cwd=self._base_repo)
