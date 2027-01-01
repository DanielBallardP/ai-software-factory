"""Stage 5a deterministic risk policy (authoritative fail-closed floor).

Evaluates pure git diff metadata, rework history, and prior stage verdicts against
RepoPolicyConfig.risk_policy. Any high-risk trigger forces tier='high' and can NEVER
be downgraded by an LLM. Passing Step 5a only marks the PR as a low-risk candidate
for Stage 5b (Approver Agent) semantic confirmation.
"""

from collections.abc import Sequence
from pathlib import PurePosixPath

from pydantic import BaseModel, Field

from software_factory.config import RiskPolicy
from software_factory.state import (
    GateReport,
    RiskDecision,
    SpecDocument,
    SynthesizedReview,
)
from software_factory.visual_probe import extract_changed_files

# Blueprint Stage 5a: >= 2 rework iterations forces HIGH RISK.
HIGH_RISK_REWORK_THRESHOLD = 2

_TEST_FILE_PATTERNS: tuple[str, ...] = (
    "tests/**",
    "test/**",
    "**/test_*.py",
    "**/*_test.py",
    "**/conftest.py",
    "**/__tests__/**",
    "**/*.test.*",
    "**/*.spec.*",
)

# Always treat dependency manifests/lockfiles as high-risk even if omitted from YAML.
DEPENDENCY_MANIFEST_PATTERNS: tuple[str, ...] = (
    "pyproject.toml",
    "uv.lock",
    "uv.toml",
    ".uv.toml",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "requirements.txt",
    "requirements-*.txt",
    "requirements/*.txt",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "Cargo.toml",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "**/pyproject.toml",
    "**/uv.lock",
    "**/uv.toml",
    "**/.uv.toml",
    "**/requirements*.txt",
    "**/package.json",
)


class DiffStats(BaseModel):
    """Deterministic blast-radius metrics extracted from a unified git diff."""

    changed_files: list[str] = Field(default_factory=list)
    lines_added: int = Field(default=0, ge=0)
    lines_deleted: int = Field(default=0, ge=0)

    @property
    def total_changed_lines(self) -> int:
        return self.lines_added + self.lines_deleted


def compute_diff_stats(diff: str) -> DiffStats:
    """Count changed files and added/deleted lines inside unified diff hunks."""
    changed_files = extract_changed_files(diff)
    lines_added = 0
    lines_deleted = 0
    in_hunk = False

    for line in diff.splitlines():
        if line.startswith(
            ("diff --git ", "--- a/", "+++ b/", "--- /dev/null", "+++ /dev/null")
        ):
            in_hunk = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            lines_added += 1
        elif line.startswith("-"):
            lines_deleted += 1

    return DiffStats(
        changed_files=changed_files,
        lines_added=lines_added,
        lines_deleted=lines_deleted,
    )


def _normalize_path(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _matching_paths(
    paths: list[str],
    patterns: list[str] | tuple[str, ...],
) -> list[str]:
    normalized_patterns = [
        _normalize_path(pattern) for pattern in patterns if pattern.strip()
    ]
    if not normalized_patterns:
        return []

    matched: list[str] = []
    for raw_path in paths:
        cleaned = _normalize_path(raw_path)
        if not cleaned:
            continue
        posix = PurePosixPath(cleaned)
        if any(posix.full_match(pattern) for pattern in normalized_patterns):
            matched.append(cleaned)
    return matched


def is_test_file(path: str) -> bool:
    """Return True if path matches standard unit/integration test file conventions."""
    cleaned = _normalize_path(path)
    if not cleaned:
        return False
    posix = PurePosixPath(cleaned)
    return any(posix.full_match(pattern) for pattern in _TEST_FILE_PATTERNS)


def find_unmatched_policy_patterns(
    tracked_files: Sequence[str],
    patterns: Sequence[str],
) -> list[str]:
    """Return policy glob patterns that match zero tracked repository files."""
    normalized_files = [
        PurePosixPath(cleaned)
        for raw in tracked_files
        if (cleaned := _normalize_path(raw))
    ]
    unmatched: list[str] = []
    for raw_pattern in patterns:
        cleaned_pattern = _normalize_path(raw_pattern)
        if not cleaned_pattern:
            continue
        if not any(
            posix_file.full_match(cleaned_pattern) for posix_file in normalized_files
        ):
            unmatched.append(raw_pattern.strip())
    return unmatched


def evaluate_deterministic_risk(
    *,
    diff: str,
    policy: RiskPolicy,
    rework_iterations: int,
    gate_report: GateReport | None,
    synthesized_review: SynthesizedReview | None,
    spec: SpecDocument | None = None,
) -> RiskDecision:
    """Evaluate deterministic blast-radius and safety rules (fail-closed).

    Returns tier='high' on any trigger, or tier='low' (with auto_merge_eligible=False)
    meaning the PR is a low-risk candidate eligible for Stage 5b Approver review.
    """
    if isinstance(rework_iterations, bool) or rework_iterations < 0:
        raise ValueError("rework_iterations must be a non-negative integer")

    reasons: list[str] = []

    if gate_report is None or not gate_report.passed:
        reasons.append("Stage 3.5 deterministic gate did not pass.")

    if synthesized_review is None:
        reasons.append("Stage 4 multi-agent review was not completed.")
    elif synthesized_review.has_blocking:
        reasons.append(
            f"Stage 4 review still has {len(synthesized_review.blocking_findings)} "
            "blocking finding(s)."
        )

    stats = compute_diff_stats(diff)
    if not diff.strip() or not stats.changed_files:
        reasons.append("Diff is empty or changed files could not be parsed.")

    sensitive_hits = _matching_paths(stats.changed_files, policy.high_risk_paths)
    if sensitive_hits:
        joined = ", ".join(f"`{path}`" for path in sensitive_hits)
        reasons.append(f"Touches high-risk path(s): {joined}.")

    dep_hits = _matching_paths(stats.changed_files, DEPENDENCY_MANIFEST_PATTERNS)
    if dep_hits:
        joined = ", ".join(f"`{path}`" for path in dep_hits)
        reasons.append(f"Modifies dependency manifest/lockfile(s): {joined}.")

    if spec is not None and stats.changed_files:
        normalized_spec_files = {
            _normalize_path(path) for path in spec.affected_files if path.strip()
        }
        unexpected_files = [
            cleaned
            for raw_path in stats.changed_files
            if (cleaned := _normalize_path(raw_path))
            and cleaned not in normalized_spec_files
            and not (policy.allow_unlisted_test_files and is_test_file(cleaned))
        ]
        if unexpected_files:
            joined = ", ".join(f"`{path}`" for path in unexpected_files)
            reasons.append(
                f"Modifies file(s) outside approved spec affected_files: {joined}."
            )

    if len(stats.changed_files) > policy.max_low_risk_files:
        reasons.append(
            f"Changed {len(stats.changed_files)} files "
            f"(exceeds low-risk limit of {policy.max_low_risk_files})."
        )

    if stats.total_changed_lines > policy.max_low_risk_lines:
        reasons.append(
            f"Changed {stats.total_changed_lines} lines "
            f"(+{stats.lines_added}/-{stats.lines_deleted}, exceeds low-risk limit "
            f"of {policy.max_low_risk_lines})."
        )

    if rework_iterations >= HIGH_RISK_REWORK_THRESHOLD:
        reasons.append(
            f"Required {rework_iterations} rework iterations "
            f"(threshold >= {HIGH_RISK_REWORK_THRESHOLD} forces high risk)."
        )

    if reasons:
        return RiskDecision(
            tier="high",
            decided_by="deterministic_policy",
            reasons=reasons,
            auto_merge_eligible=False,
        )

    return RiskDecision(
        tier="low",
        decided_by="deterministic_policy",
        reasons=[
            f"Low-risk candidate: {len(stats.changed_files)} file(s), "
            f"{stats.total_changed_lines} line(s) "
            f"(+{stats.lines_added}/-{stats.lines_deleted}), "
            f"{rework_iterations} rework iteration(s), no sensitive paths or "
            "dependency changes."
        ],
        auto_merge_eligible=False,
    )


def format_risk_markdown(
    decision: RiskDecision | None,
    *,
    diff_stats: DiffStats | None = None,
) -> str:
    """Render Stage 5 risk governance verdict for GitHub PR descriptions."""
    if decision is None:
        return "_Stage 5 risk evaluation was not executed._"

    if decision.tier == "high":
        tier_label = "HIGH RISK (Human Sign-Off Required)"
    elif decision.auto_merge_eligible:
        tier_label = "LOW RISK (Auto-Merge Eligible)"
    else:
        tier_label = "LOW RISK (Candidate — Pending Approver)"
    lines = [
        f"**Risk Tier:** {tier_label}",
        f"**Decided By:** `{decision.decided_by}`",
        f"**Auto-Merge Eligible:** {'Yes' if decision.auto_merge_eligible else 'No'}",
    ]
    if diff_stats is not None:
        lines.append(
            f"**Blast Radius:** {len(diff_stats.changed_files)} file(s), "
            f"+{diff_stats.lines_added} / -{diff_stats.lines_deleted} lines"
        )
    lines.append("\n**Reasons:**")
    lines.extend(f"- {reason}" for reason in decision.reasons)
    return "\n".join(lines)
