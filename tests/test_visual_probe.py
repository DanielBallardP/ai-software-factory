import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from software_factory import visual_probe as vp_module
from software_factory.config import SandboxPolicy, UIReviewPolicy
from software_factory.state import VisualProbeReport, VisualScreenshot
from software_factory.visual_probe import (
    DockerPlaywrightProbe,
    build_app_docker_command,
    capture_urls_with_playwright,
    extract_changed_files,
    matches_path_patterns,
    should_run_ui_review,
    wait_for_http_ready,
)


def _ui_policy(**overrides) -> UIReviewPolicy:
    defaults = {
        "watch_paths": ["src/project_assistant/static/**"],
        "start_cmd": (
            "uv run uvicorn project_assistant.main:app --host 127.0.0.1 --port 8000"
        ),
        "urls": ["http://127.0.0.1:8000/"],
        "startup_timeout_s": 10,
    }
    defaults.update(overrides)
    return UIReviewPolicy(**defaults)


# --- 1. Diff file extraction & glob matching ---


def test_extract_changed_files_handles_edits_renames_deletes_and_quotes() -> None:
    diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "diff --git a/old/name.js b/src/project_assistant/static/new.js\n"
        'diff --git "a/docs/my file.md" "b/docs/my file.md"\n'
        "--- a/removed.txt\n"
        "+++ /dev/null\n"
    )
    assert extract_changed_files(diff) == [
        "docs/my file.md",
        "old/name.js",
        "removed.txt",
        "src/app.py",
        "src/project_assistant/static/new.js",
    ]


def test_matches_path_patterns_and_should_run_ui_review() -> None:
    patterns = ["src/project_assistant/static/**", "Dockerfile"]
    assert matches_path_patterns(["src/project_assistant/static/app.js"], patterns)
    assert matches_path_patterns(
        ["src\\project_assistant\\static\\css\\theme.css"], patterns
    )
    assert matches_path_patterns(["Dockerfile"], patterns)
    assert not matches_path_patterns(["src/project_assistant/main.py"], patterns)
    assert not matches_path_patterns(["src/app.py"], [])

    ui_diff = (
        "diff --git a/src/project_assistant/static/index.html "
        "b/src/project_assistant/static/index.html\n"
    )
    backend_diff = (
        "diff --git a/src/project_assistant/main.py b/src/project_assistant/main.py\n"
    )

    assert should_run_ui_review(ui_diff, _ui_policy()) is True
    assert should_run_ui_review(backend_diff, _ui_policy()) is False
    assert should_run_ui_review(ui_diff, None) is False
    assert should_run_ui_review("   ", _ui_policy()) is False


# --- 2. Hardened Docker command builder ---


def test_build_app_docker_command_hardens_container_and_rewrites_bind_host(
    tmp_path: Path,
) -> None:
    sandbox = SandboxPolicy(
        image="asf-sandbox:latest", memory_limit="2g", cpu_limit=2.0
    )
    cmd = build_app_docker_command(
        sandbox_policy=sandbox,
        ui_policy=_ui_policy(),
        workdir=tmp_path,
        container_name="asf-ui-test",
    )

    assert cmd[:7] == ["docker", "run", "-d", "--rm", "--init", "--name", "asf-ui-test"]
    assert cmd[cmd.index("--user") + 1] == "1000:1000"
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert cmd[cmd.index("--security-opt") + 1] == "no-new-privileges:true"
    assert cmd[cmd.index("-p") + 1] == "127.0.0.1:8000:8000"
    # Worktree mounted read-only!
    assert cmd[cmd.index("-v") + 1] == f"{tmp_path.resolve()}:/workspace:ro"
    assert "--host 0.0.0.0 --port 8000" in cmd[-1]
    assert "-e" not in cmd

    with pytest.raises(ValueError, match="container_name"):
        build_app_docker_command(
            sandbox_policy=sandbox,
            ui_policy=_ui_policy(),
            workdir=tmp_path,
            container_name="   ",
        )


# --- 3. Readiness polling & Playwright missing-dependency handling ---


def test_wait_for_http_ready_retries_until_healthy_or_times_out() -> None:
    attempts = 0

    def flaky_get(url: str, timeout: float) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("connection refused")
        if attempts == 2:
            return httpx.Response(503)
        return httpx.Response(200)

    assert (
        wait_for_http_ready(
            "http://127.0.0.1:8000/",
            timeout_s=5,
            poll_interval_s=0.01,
            http_get=flaky_get,
        )
        is True
    )
    assert attempts == 3

    def always_down(url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("down")

    assert (
        wait_for_http_ready(
            "http://127.0.0.1:8000/",
            timeout_s=0,
            poll_interval_s=0.01,
            http_get=always_down,
        )
        is False
    )


def test_capture_urls_with_playwright_reports_clean_error_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)

    report = capture_urls_with_playwright(["http://127.0.0.1:8000/"])
    assert report.has_errors is True
    assert report.probe_error is not None
    assert "Playwright is not installed" in report.probe_error


# --- 4. DockerPlaywrightProbe lifecycle (offline) ---


def test_docker_playwright_probe_happy_path_and_guaranteed_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd, returncode=0, stdout="cid123\n", stderr=""
        )

    monkeypatch.setattr(vp_module.subprocess, "run", fake_run)

    fake_report = VisualProbeReport(
        screenshots=[
            VisualScreenshot(
                viewport="desktop",
                url="http://127.0.0.1:8000/",
                width=1280,
                height=800,
                image_base64="AAAA",
            )
        ]
    )
    probe = DockerPlaywrightProbe(
        SandboxPolicy(image="asf-sandbox:latest"),
        ready_fn=lambda url, timeout_s: True,
        capture_fn=lambda urls: fake_report,
    )

    result = probe.capture(workdir=tmp_path, ui_policy=_ui_policy())
    assert result == fake_report
    assert len(recorded_cmds) == 2
    container_name = recorded_cmds[0][recorded_cmds[0].index("--name") + 1]
    assert recorded_cmds[1] == ["docker", "rm", "-f", container_name]


def test_docker_playwright_probe_collects_logs_on_readiness_timeout_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        recorded_cmds.append(list(cmd))
        if cmd[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr="ModuleNotFoundError: uvicorn"
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="cid\n", stderr="")

    monkeypatch.setattr(vp_module.subprocess, "run", fake_run)

    probe = DockerPlaywrightProbe(
        SandboxPolicy(image="asf-sandbox:latest"),
        ready_fn=lambda url, timeout_s: False,
        capture_fn=lambda urls: pytest.fail("capture_fn should not run on timeout"),
    )

    result = probe.capture(workdir=tmp_path, ui_policy=_ui_policy())
    assert result.has_errors is True
    assert result.probe_error is not None
    assert "did not become ready" in result.probe_error
    assert "ModuleNotFoundError: uvicorn" in result.probe_error
    assert recorded_cmds[-1][:3] == ["docker", "rm", "-f"]


def test_docker_playwright_probe_handles_docker_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = DockerPlaywrightProbe(SandboxPolicy(image="asf-sandbox:latest"))

    def missing_docker(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(vp_module.subprocess, "run", missing_docker)
    res_missing = probe.capture(workdir=tmp_path, ui_policy=_ui_policy())
    assert res_missing.probe_error == "Docker CLI not found on PATH."

    def start_failed(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=125, stdout="", stderr="image not found"
        )

    monkeypatch.setattr(vp_module.subprocess, "run", start_failed)
    res_fail = probe.capture(workdir=tmp_path, ui_policy=_ui_policy())
    assert res_fail.probe_error is not None
    assert "image not found" in res_fail.probe_error
