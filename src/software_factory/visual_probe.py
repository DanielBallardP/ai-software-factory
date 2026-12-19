"""Stage 4c conditional visual UI probe (Playwright + ephemeral Docker app container).

Determines whether a git diff touches UI watch paths, starts the target web app
inside an ephemeral read-only container bound strictly to loopback 127.0.0.1,
captures desktop (1280x800) and mobile (390x844) PNG screenshots plus browser
console/network errors, and always tears down the container on exit.
"""

import base64
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from software_factory.config import SandboxPolicy, UIReviewPolicy
from software_factory.state import VisualProbeReport, VisualScreenshot

ViewportName = Literal["desktop", "mobile"]
ViewportSpec = tuple[ViewportName, int, int]

DEFAULT_VIEWPORTS: tuple[ViewportSpec, ...] = (
    ("desktop", 1280, 800),
    ("mobile", 390, 844),
)

_MAX_CAPTURED_ERRORS = 30
_MAX_ERROR_CHARS = 400
_POLL_INTERVAL_S = 0.5
_DEFAULT_PAGE_TIMEOUT_MS = 15_000

_DIFF_GIT_RE = re.compile(r'^diff --git (?:"a/(.+?)"|a/(\S+)) (?:"b/(.+?)"|b/(\S+))$')
_BIND_HOST_RE = re.compile(r"(--host(?:=|\s+))(?:127\.0\.0\.1|localhost)\b")


def _normalize_repo_path(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def extract_changed_files(diff: str) -> list[str]:
    """Extract sorted, deduplicated repo-relative file paths from a unified git diff."""
    changed: set[str] = set()
    for line in diff.splitlines():
        match = _DIFF_GIT_RE.match(line)
        if match:
            old_path = match.group(1) or match.group(2)
            new_path = match.group(3) or match.group(4)
            if old_path:
                changed.add(_normalize_repo_path(old_path))
            if new_path:
                changed.add(_normalize_repo_path(new_path))
            continue

        if line.startswith(("+++ b/", "--- a/")):
            changed.add(_normalize_repo_path(line[6:]))

    return sorted(path for path in changed if path)


def matches_path_patterns(paths: Sequence[str], patterns: Sequence[str]) -> bool:
    """Return True if any repo-relative path matches any glob pattern (supports **)."""
    normalized_patterns = [
        _normalize_repo_path(pattern) for pattern in patterns if pattern.strip()
    ]
    if not normalized_patterns:
        return False

    for raw_path in paths:
        normalized = _normalize_repo_path(raw_path)
        if not normalized:
            continue
        posix_path = PurePosixPath(normalized)
        if any(posix_path.full_match(pattern) for pattern in normalized_patterns):
            return True
    return False


def should_run_ui_review(diff: str, ui_policy: UIReviewPolicy | None) -> bool:
    """Return True only when ui_policy is set and the diff touches watch_paths."""
    if ui_policy is None or not diff.strip():
        return False
    changed_files = extract_changed_files(diff)
    return matches_path_patterns(changed_files, ui_policy.watch_paths)


def _rewrite_container_bind_host(start_cmd: str) -> str:
    """Bind server to 0.0.0.0 inside the container so host 127.0.0.1 publish works."""
    return _BIND_HOST_RE.sub(r"\g<1>0.0.0.0", start_cmd)


def _extract_target_ports(urls: Sequence[str]) -> list[int]:
    ports: list[int] = []
    for url in urls:
        parsed = urlparse(url)
        port = parsed.port
        if port is None:
            port = 443 if parsed.scheme == "https" else 80
        if port not in ports:
            ports.append(port)
    return ports


def build_app_docker_command(
    *,
    sandbox_policy: SandboxPolicy,
    ui_policy: UIReviewPolicy,
    workdir: Path,
    container_name: str,
) -> list[str]:
    """Build a hardened detached `docker run` serving worktree read-only on loopback."""
    if not container_name.strip():
        raise ValueError("container_name must not be empty")

    args = [
        "docker",
        "run",
        "-d",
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
        sandbox_policy.memory_limit,
        "--cpus",
        str(sandbox_policy.cpu_limit),
    ]

    for port in _extract_target_ports(ui_policy.urls):
        args.extend(["-p", f"127.0.0.1:{port}:{port}"])

    container_cmd = _rewrite_container_bind_host(ui_policy.start_cmd)
    args.extend(
        [
            "-v",
            f"{workdir.resolve()}:/workspace:ro",
            "-w",
            "/workspace",
            sandbox_policy.image,
            "sh",
            "-c",
            container_cmd,
        ]
    )
    return args


def _truncate_error(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) <= _MAX_ERROR_CHARS:
        return cleaned
    return cleaned[: _MAX_ERROR_CHARS - 3].rstrip() + "..."


def wait_for_http_ready(
    url: str,
    *,
    timeout_s: int,
    poll_interval_s: float = _POLL_INTERVAL_S,
    http_get: Callable[[str, float], httpx.Response] | None = None,
) -> bool:
    """Poll a local URL until an HTTP response (<500) arrives or timeout expires."""
    getter = (
        http_get
        if http_get is not None
        else lambda target, timeout: httpx.get(
            target, timeout=timeout, follow_redirects=True
        )
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            response = getter(url, min(2.0, max(0.2, deadline - time.monotonic())))
            if response.status_code < 500:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(poll_interval_s)
    return False


def capture_urls_with_playwright(
    urls: Sequence[str],
    *,
    viewports: Sequence[ViewportSpec] = DEFAULT_VIEWPORTS,
    page_timeout_ms: int = _DEFAULT_PAGE_TIMEOUT_MS,
) -> VisualProbeReport:
    """Capture desktop/mobile PNG screenshots and browser errors via Playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return VisualProbeReport(
            probe_error=(
                "Playwright is not installed. Run `uv add playwright` and "
                "`uv run playwright install chromium` to enable live UI probing."
            )
        )

    screenshots: list[VisualScreenshot] = []
    console_errors: list[str] = []
    network_errors: list[str] = []

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                for viewport_name, width, height in viewports:
                    context = browser.new_context(
                        viewport={"width": width, "height": height}
                    )
                    page = context.new_page()

                    def _on_console(
                        msg: object, vp: ViewportName = viewport_name
                    ) -> None:
                        if (
                            getattr(msg, "type", None) == "error"
                            and len(console_errors) < _MAX_CAPTURED_ERRORS
                        ):
                            console_errors.append(
                                _truncate_error(f"[{vp}] {getattr(msg, 'text', msg)}")
                            )

                    def _on_page_error(
                        exc: object, vp: ViewportName = viewport_name
                    ) -> None:
                        if len(console_errors) < _MAX_CAPTURED_ERRORS:
                            console_errors.append(
                                _truncate_error(f"[{vp}] PageError: {exc}")
                            )

                    def _on_response(
                        resp: object, vp: ViewportName = viewport_name
                    ) -> None:
                        status = getattr(resp, "status", 0)
                        if (
                            isinstance(status, int)
                            and status >= 400
                            and len(network_errors) < _MAX_CAPTURED_ERRORS
                        ):
                            resp_url = getattr(resp, "url", "")
                            network_errors.append(
                                _truncate_error(f"[{vp}] HTTP {status} {resp_url}")
                            )

                    def _on_request_failed(
                        req: object, vp: ViewportName = viewport_name
                    ) -> None:
                        if len(network_errors) < _MAX_CAPTURED_ERRORS:
                            req_url = getattr(req, "url", "")
                            failure = getattr(req, "failure", "request failed")
                            network_errors.append(
                                _truncate_error(f"[{vp}] FAILED {req_url}: {failure}")
                            )

                    page.on("console", _on_console)
                    page.on("pageerror", _on_page_error)
                    page.on("response", _on_response)
                    page.on("requestfailed", _on_request_failed)

                    for url in urls:
                        page.goto(
                            url,
                            wait_until="networkidle",
                            timeout=page_timeout_ms,
                        )
                        png_bytes = page.screenshot(full_page=True, type="png")
                        screenshots.append(
                            VisualScreenshot(
                                viewport=viewport_name,
                                url=url,
                                width=width,
                                height=height,
                                image_base64=base64.b64encode(png_bytes).decode(
                                    "ascii"
                                ),
                            )
                        )
                    context.close()
            finally:
                browser.close()
    except Exception as exc:
        return VisualProbeReport(
            screenshots=screenshots,
            console_errors=console_errors,
            network_errors=network_errors,
            probe_error=f"Playwright capture failed: {exc}",
        )

    return VisualProbeReport(
        screenshots=screenshots,
        console_errors=console_errors,
        network_errors=network_errors,
    )


class VisualProbe(Protocol):
    """Protocol satisfied by DockerPlaywrightProbe and offline test fakes."""

    def capture(
        self,
        *,
        workdir: Path,
        ui_policy: UIReviewPolicy,
    ) -> VisualProbeReport: ...


CaptureFn = Callable[[Sequence[str]], VisualProbeReport]
ReadyFn = Callable[[str, int], bool]


class DockerPlaywrightProbe:
    """Starts the target app in an ephemeral read-only container and runs Playwright."""

    def __init__(
        self,
        sandbox_policy: SandboxPolicy,
        *,
        capture_fn: CaptureFn | None = None,
        ready_fn: ReadyFn | None = None,
    ) -> None:
        self._sandbox_policy = sandbox_policy
        self._capture_fn = capture_fn or capture_urls_with_playwright
        self._ready_fn = ready_fn or (
            lambda url, timeout_s: wait_for_http_ready(url, timeout_s=timeout_s)
        )

    def _force_remove(self, container_name: str) -> None:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            check=False,
        )

    def _container_logs(self, container_name: str) -> str:
        completed = subprocess.run(
            ["docker", "logs", "--tail", "40", container_name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return (completed.stderr or completed.stdout or "").strip()

    def capture(
        self,
        *,
        workdir: Path,
        ui_policy: UIReviewPolicy,
    ) -> VisualProbeReport:
        container_name = f"asf-ui-{uuid4().hex[:12]}"
        docker_cmd = build_app_docker_command(
            sandbox_policy=self._sandbox_policy,
            ui_policy=ui_policy,
            workdir=workdir,
            container_name=container_name,
        )

        try:
            started = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
        except FileNotFoundError:
            return VisualProbeReport(probe_error="Docker CLI not found on PATH.")
        except subprocess.TimeoutExpired:
            self._force_remove(container_name)
            return VisualProbeReport(probe_error="Timed out starting UI app container.")

        if started.returncode != 0:
            detail = (started.stderr or started.stdout or "").strip()
            return VisualProbeReport(
                probe_error=(
                    f"Failed to start UI app container (exit {started.returncode}): "
                    f"{detail}"
                )
            )

        try:
            ready_url = ui_policy.urls[0]
            if not self._ready_fn(ready_url, ui_policy.startup_timeout_s):
                logs = self._container_logs(container_name)
                suffix = f"\nContainer logs:\n{logs}" if logs else ""
                return VisualProbeReport(
                    probe_error=(
                        f"UI app did not become ready at {ready_url} within "
                        f"{ui_policy.startup_timeout_s}s.{suffix}"
                    )
                )
            return self._capture_fn(ui_policy.urls)
        finally:
            self._force_remove(container_name)
