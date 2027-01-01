import pytest

from software_factory.config import RiskPolicy
from software_factory.risk_policy import (
    DiffStats,
    compute_diff_stats,
    evaluate_deterministic_risk,
    find_unmatched_policy_patterns,
    format_risk_markdown,
    is_test_file,
)
from software_factory.state import (
    CommandResult,
    GateReport,
    ReviewFinding,
    RiskDecision,
    SpecDocument,
    SynthesizedReview,
)


def _policy(**overrides) -> RiskPolicy:
    defaults = {
        "max_low_risk_files": 5,
        "max_low_risk_lines": 250,
        "high_risk_paths": [
            "src/project_assistant/auth.py",
            "src/project_assistant/config.py",
            ".github/workflows/**",
            "deploy/**",
            "Dockerfile",
        ],
    }
    defaults.update(overrides)
    return RiskPolicy(**defaults)


def _passing_gate() -> GateReport:
    return GateReport(
        checks=[CommandResult(command="uv run pytest -v", exit_code=0, duration_s=0.4)]
    )


def _clean_review() -> SynthesizedReview:
    return SynthesizedReview(
        summary="No blocking issues found.",
        blocking_findings=[],
        non_blocking_findings=[],
    )


def _make_diff(path: str, *, added: int = 2, deleted: int = 1) -> str:
    body = [
        *(f"+added_{i}" for i in range(added)),
        *(f"-del_{i}" for i in range(deleted)),
    ]
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,1 +1,1 @@\n" + "\n".join(body) + "\n"
    )


# --- 1. compute_diff_stats ---


def test_compute_diff_stats_counts_hunk_lines_and_ignores_headers() -> None:
    diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,4 @@\n"
        " # Title\n"
        "+---\n"
        "+Added line\n"
        "----\n"
        "diff --git a/tests/test_util.py b/tests/test_util.py\n"
        "--- a/tests/test_util.py\n"
        "+++ b/tests/test_util.py\n"
        "@@ -1,1 +1,2 @@\n"
        "+def test_ok(): assert True\n"
    )
    stats = compute_diff_stats(diff)
    assert stats.changed_files == ["README.md", "tests/test_util.py"]
    assert stats.lines_added == 3
    assert stats.lines_deleted == 1
    assert stats.total_changed_lines == 4

    empty = compute_diff_stats("")
    assert empty.changed_files == []
    assert empty.total_changed_lines == 0


# --- 2. evaluate_deterministic_risk ---


def test_evaluate_deterministic_risk_low_risk_candidate_at_exact_boundaries() -> None:
    # Exactly 5 files, 250 changed lines (5 * 50), 1 rework -> still candidate
    diff = "".join(
        _make_diff(f"tests/test_mod_{i}.py", added=40, deleted=10) for i in range(5)
    )
    decision = evaluate_deterministic_risk(
        diff=diff,
        policy=_policy(),
        rework_iterations=1,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )

    assert decision.tier == "low"
    assert decision.decided_by == "deterministic_policy"
    assert decision.auto_merge_eligible is False
    assert "Low-risk candidate" in decision.reasons[0]


@pytest.mark.parametrize(
    "sensitive_path",
    [
        "src/project_assistant/auth.py",
        ".github/workflows/ci.yml",
        "deploy/cloudrun/service.yaml",
        "Dockerfile",
    ],
)
def test_evaluate_deterministic_risk_forces_high_on_sensitive_paths(
    sensitive_path: str,
) -> None:
    decision = evaluate_deterministic_risk(
        diff=_make_diff(sensitive_path, added=1, deleted=0),
        policy=_policy(),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )

    assert decision.tier == "high"
    assert decision.decided_by == "deterministic_policy"
    assert decision.auto_merge_eligible is False
    assert any(sensitive_path in reason for reason in decision.reasons)


@pytest.mark.parametrize("dep_path", ["requirements.txt", "uv.toml", ".uv.toml"])
def test_evaluate_deterministic_risk_flags_unlisted_dependency_manifest(
    dep_path: str,
) -> None:
    decision = evaluate_deterministic_risk(
        diff=_make_diff(dep_path, added=1, deleted=0),
        policy=_policy(high_risk_paths=[]),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )

    assert decision.tier == "high"
    assert any("dependency manifest" in reason for reason in decision.reasons)


def test_evaluate_deterministic_risk_forces_high_on_blast_radius_and_rework() -> None:
    # Too many files (6 > 5)
    many_files = "".join(
        _make_diff(f"tests/t_{i}.py", added=1, deleted=0) for i in range(6)
    )
    d_files = evaluate_deterministic_risk(
        diff=many_files,
        policy=_policy(),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )
    assert d_files.tier == "high"
    assert any("Changed 6 files" in reason for reason in d_files.reasons)

    # Too many lines (251 > 250)
    d_lines = evaluate_deterministic_risk(
        diff=_make_diff("tests/test_big.py", added=251, deleted=0),
        policy=_policy(),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )
    assert d_lines.tier == "high"
    assert any("Changed 251 lines" in reason for reason in d_lines.reasons)

    # Rework iterations >= 2
    d_rework = evaluate_deterministic_risk(
        diff=_make_diff("tests/test_small.py", added=2, deleted=0),
        policy=_policy(),
        rework_iterations=2,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )
    assert d_rework.tier == "high"
    assert any("2 rework iterations" in reason for reason in d_rework.reasons)


def test_evaluate_deterministic_risk_collects_all_triggers_and_fails_closed() -> None:
    failed_gate = GateReport(
        checks=[CommandResult(command="pytest", exit_code=1, stdout="1 failed")]
    )
    blocking_review = SynthesizedReview(
        summary="1 blocker",
        blocking_findings=[
            ReviewFinding(
                reviewer="security",
                severity="blocking",
                file="src/project_assistant/auth.py",
                line=1,
                title="Bypass",
                explanation="Auth bypassed.",
                suggested_fix="Enforce auth.",
            )
        ],
    )
    diff = _make_diff(
        "src/project_assistant/auth.py", added=260, deleted=0
    ) + _make_diff("pyproject.toml", added=1, deleted=0)

    decision = evaluate_deterministic_risk(
        diff=diff,
        policy=_policy(),
        rework_iterations=2,
        gate_report=failed_gate,
        synthesized_review=blocking_review,
    )

    assert decision.tier == "high"
    assert decision.auto_merge_eligible is False
    # All 6 triggers reported without short-circuiting
    assert len(decision.reasons) == 6

    # Empty diff fails closed
    empty_decision = evaluate_deterministic_risk(
        diff="   ",
        policy=_policy(),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
    )
    assert empty_decision.tier == "high"
    assert any("empty" in reason.lower() for reason in empty_decision.reasons)

    with pytest.raises(ValueError, match="rework_iterations"):
        evaluate_deterministic_risk(
            diff=_make_diff("a.py"),
            policy=_policy(),
            rework_iterations=-1,
            gate_report=_passing_gate(),
            synthesized_review=_clean_review(),
        )


# --- 3. format_risk_markdown ---


def test_format_risk_markdown_renders_all_tiers() -> None:
    assert format_risk_markdown(None) == "_Stage 5 risk evaluation was not executed._"

    high = RiskDecision(
        tier="high",
        decided_by="deterministic_policy",
        reasons=["Touches high-risk path(s): `src/project_assistant/auth.py`."],
        auto_merge_eligible=False,
    )
    high_md = format_risk_markdown(
        high,
        diff_stats=DiffStats(
            changed_files=["src/project_assistant/auth.py"],
            lines_added=10,
            lines_deleted=2,
        ),
    )
    assert "HIGH RISK (Human Sign-Off Required)" in high_md
    assert "`deterministic_policy`" in high_md
    assert "1 file(s), +10 / -2 lines" in high_md

    auto_ok = RiskDecision(
        tier="low",
        decided_by="approver_agent",
        reasons=["Confirmed safe isolated test addition."],
        auto_merge_eligible=True,
    )
    auto_md = format_risk_markdown(auto_ok)
    assert "LOW RISK (Auto-Merge Eligible)" in auto_md
    assert "**Auto-Merge Eligible:** Yes" in auto_md


# --- 4. Spec-to-diff coherence & policy glob lint ---


def _sample_spec(affected_files: list[str]) -> SpecDocument:
    return SpecDocument(
        status="ready",
        summary="Update helper module",
        affected_files=affected_files,
        technical_plan=["Edit helper module"],
        acceptance_criteria=["Helper works"],
        test_plan=["Add unit tests"],
    )


def test_evaluate_deterministic_risk_escalates_unexpected_non_test_files() -> None:
    spec = _sample_spec(["src/app.py"])

    # Matching spec file + unlisted test file -> still low-risk candidate by default
    in_scope_diff = _make_diff("src/app.py", added=3, deleted=1) + _make_diff(
        "tests/test_app.py", added=5, deleted=0
    )
    ok_decision = evaluate_deterministic_risk(
        diff=in_scope_diff,
        policy=_policy(allow_unlisted_test_files=True),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
        spec=spec,
    )
    assert ok_decision.tier == "low"

    # Disabling allow_unlisted_test_files escalates unlisted test files too
    strict_decision = evaluate_deterministic_risk(
        diff=in_scope_diff,
        policy=_policy(allow_unlisted_test_files=False),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
        spec=spec,
    )
    assert strict_decision.tier == "high"
    assert any("tests/test_app.py" in reason for reason in strict_decision.reasons)

    # Touching a non-test file outside spec.affected_files forces HIGH RISK
    drift_diff = _make_diff("src/app.py", added=2, deleted=0) + _make_diff(
        "src/unplanned_module.py", added=2, deleted=0
    )
    drift_decision = evaluate_deterministic_risk(
        diff=drift_diff,
        policy=_policy(),
        rework_iterations=0,
        gate_report=_passing_gate(),
        synthesized_review=_clean_review(),
        spec=spec,
    )
    assert drift_decision.tier == "high"
    assert drift_decision.decided_by == "deterministic_policy"
    assert drift_decision.auto_merge_eligible is False
    assert any(
        "outside approved spec affected_files" in r and "src/unplanned_module.py" in r
        for r in drift_decision.reasons
    )


def test_is_test_file_and_find_unmatched_policy_patterns() -> None:
    assert is_test_file("tests/test_util.py") is True
    assert is_test_file("src/pkg/test_helper.py") is True
    assert is_test_file("src/pkg/conftest.py") is True
    assert is_test_file("frontend/src/app.test.ts") is True
    assert is_test_file("src/pkg/app.py") is False

    tracked = [
        "src/project_assistant/auth.py",
        "src/project_assistant/static/app.js",
        "pyproject.toml",
    ]
    unmatched = find_unmatched_policy_patterns(
        tracked,
        [
            "src/project_assistant/auth.py",
            "src/project_assistant/guardrails.py",
            "src/project_assistant/static/**",
            "deploy/**",
        ],
    )
    assert unmatched == ["src/project_assistant/guardrails.py", "deploy/**"]
