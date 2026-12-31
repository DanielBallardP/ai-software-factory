"""Per-issue LLMOps observability: token usage, latency, USD cost, and JSONL audit logs.

All calculations run locally without mandatory external services, while keeping
the data contracts (StageUsage, RunCostReport) cleanly exportable to e.g. Langfuse or
OpenTelemetry later.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from software_factory.state import RunCostReport, StageUsage


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1,000,000 input and output tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Reference USD rates per 1M tokens (override via pricing_table as rates evolve).
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-4-carbon": ModelPricing(input_per_1m_usd=4.00, output_per_1m_usd=20.00),
    "gemini-4-helium": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-helium": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-3.8-flash": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-3.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m_usd=0.10, output_per_1m_usd=0.40
    ),
    "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-2.5-flash-lite": ModelPricing(
        input_per_1m_usd=0.10, output_per_1m_usd=0.40
    ),
    "gemini-2.5-pro": ModelPricing(input_per_1m_usd=1.25, output_per_1m_usd=10.00),
    "gpt-4o-mini": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gpt-4o": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
}


def _normalize_model_name(model: str) -> str:
    cleaned = model.strip().lower()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def lookup_model_pricing(
    model: str,
    *,
    pricing_table: Mapping[str, ModelPricing] | None = None,
) -> ModelPricing | None:
    """Resolve pricing by exact name or longest matching versioned prefix."""
    table = pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
    normalized = _normalize_model_name(model)
    if not normalized:
        return None

    normalized_table = {
        _normalize_model_name(key): price for key, price in table.items()
    }
    if normalized in normalized_table:
        return normalized_table[normalized]

    # Longest-prefix match handles versioned snapshots like "gemini-2.5-flash-001"
    best_match: tuple[int, ModelPricing] | None = None
    for key, price in normalized_table.items():
        if normalized.startswith(f"{key}-") and (
            best_match is None or len(key) > best_match[0]
        ):
            best_match = (len(key), price)
    return best_match[1] if best_match is not None else None


def estimate_cost_usd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    fallback_pricing: ModelPricing | None = None,
) -> tuple[float, bool]:
    """Return (cost_usd, cost_estimated) for one model invocation.

    Unknown or local models return (0.0, True) unless fallback_pricing is provided.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("input_tokens and output_tokens must be non-negative")

    pricing = lookup_model_pricing(model, pricing_table=pricing_table)
    estimated = False
    if pricing is None:
        estimated = True
        if fallback_pricing is None:
            return 0.0, True
        pricing = fallback_pricing

    cost = (input_tokens / 1_000_000) * pricing.input_per_1m_usd + (
        output_tokens / 1_000_000
    ) * pricing.output_per_1m_usd
    return round(cost, 6), estimated


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def extract_token_usage(message: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a LangChain AIMessage or metadata."""
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, Mapping):
        inp = _non_negative_int(usage_meta.get("input_tokens"))
        out = _non_negative_int(usage_meta.get("output_tokens"))
        if inp is not None or out is not None:
            return inp or 0, out or 0

    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, Mapping):
        token_usage = response_meta.get("token_usage")
        if isinstance(token_usage, Mapping):
            inp = _non_negative_int(token_usage.get("prompt_tokens"))
            out = _non_negative_int(token_usage.get("completion_tokens"))
            if inp is not None or out is not None:
                return inp or 0, out or 0

        genai_usage = response_meta.get("usage_metadata")
        if isinstance(genai_usage, Mapping):
            inp = _non_negative_int(genai_usage.get("prompt_token_count"))
            out = _non_negative_int(genai_usage.get("candidates_token_count"))
            if inp is not None or out is not None:
                return inp or 0, out or 0

    return 0, 0


def sum_token_usage(messages: Sequence[Any]) -> tuple[int, int]:
    """Sum (input_tokens, output_tokens) across a sequence of LLM messages."""
    total_in = 0
    total_out = 0
    for msg in messages:
        inp, out = extract_token_usage(msg)
        total_in += inp
        total_out += out
    return total_in, total_out


def build_stage_usage(
    *,
    stage: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_s: float,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    fallback_pricing: ModelPricing | None = None,
) -> StageUsage:
    """Build a StageUsage record with computed USD cost."""
    cost_usd, estimated = estimate_cost_usd(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        pricing_table=pricing_table,
        fallback_pricing=fallback_pricing,
    )
    return StageUsage(
        stage=stage,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=round(max(0.0, latency_s), 3),
        cost_usd=cost_usd,
        cost_estimated=estimated,
    )


class StageMeter:
    """Accumulates tokens and wall-clock latency across multi-turn stage calls."""

    def __init__(self, *, stage: str, model: str) -> None:
        cleaned_stage = stage.strip()
        cleaned_model = model.strip()
        if not cleaned_stage or not cleaned_model:
            raise ValueError("stage and model must be non-empty")
        self._stage = cleaned_stage
        self._model = cleaned_model
        self._started = time.monotonic()
        self._input_tokens = 0
        self._output_tokens = 0

    def record_message(self, message: Any) -> None:
        """Add token counts from one LLM response message."""
        inp, out = extract_token_usage(message)
        self._input_tokens += inp
        self._output_tokens += out

    def record_tokens(self, *, input_tokens: int, output_tokens: int) -> None:
        """Manually add non-negative token counts."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("input_tokens and output_tokens must be non-negative")
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens

    def finish(
        self,
        *,
        pricing_table: Mapping[str, ModelPricing] | None = None,
        fallback_pricing: ModelPricing | None = None,
    ) -> StageUsage:
        """Finalize elapsed latency and return a StageUsage snapshot."""
        elapsed = time.monotonic() - self._started
        return build_stage_usage(
            stage=self._stage,
            model=self._model,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            latency_s=elapsed,
            pricing_table=pricing_table,
            fallback_pricing=fallback_pricing,
        )


def append_stage_usage(
    report: RunCostReport | None,
    entry: StageUsage,
) -> RunCostReport:
    """Return a new RunCostReport with entry appended (immutable copy)."""
    existing = list(report.entries) if report is not None else []
    existing.append(entry)
    return RunCostReport(entries=existing)


def merge_cost_reports(reports: Sequence[RunCostReport | None]) -> RunCostReport:
    """Combine multiple RunCostReports in order (useful after parallel fan-in)."""
    entries: list[StageUsage] = []
    for report in reports:
        if report is not None:
            entries.extend(report.entries)
    return RunCostReport(entries=entries)


def is_cost_budget_exceeded(
    report: RunCostReport | None,
    max_issue_cost_usd: float,
) -> bool:
    """Fail-closed check returning True once cumulative USD cost hits the cap."""
    if max_issue_cost_usd <= 0.0:
        raise ValueError("max_issue_cost_usd must be positive")
    if report is None:
        return False
    return report.total_cost_usd >= max_issue_cost_usd


def format_cost_markdown(report: RunCostReport | None) -> str:
    """Render a per-issue LLMOps usage and cost audit table for PR descriptions."""
    if report is None or not report.entries:
        return "_No LLM usage recorded._"

    lines = [
        "| Stage | Model | Input Tokens | Output Tokens | Latency | Cost (USD) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    any_estimated = False
    for entry in report.entries:
        stage = entry.stage.replace("|", "\\|")
        model = entry.model.replace("|", "\\|")
        suffix = "*" if entry.cost_estimated else ""
        if entry.cost_estimated:
            any_estimated = True
        lines.append(
            f"| `{stage}` | `{model}` | {entry.input_tokens:,} | "
            f"{entry.output_tokens:,} | {entry.latency_s:.1f}s | "
            f"${entry.cost_usd:.4f}{suffix} |"
        )

    total_suffix = "*" if any_estimated else ""
    lines.append(
        f"| **Total** | | **{report.total_input_tokens:,}** | "
        f"**{report.total_output_tokens:,}** | **{report.total_latency_s:.1f}s** | "
        f"**${report.total_cost_usd:.4f}{total_suffix}** |"
    )
    if any_estimated:
        lines.append(
            "\n_*One or more stages used an unpriced/local model or fallback estimate._"
        )
    return "\n".join(lines)


def append_run_audit_log(
    log_path: Path,
    *,
    repo: str,
    issue_number: int,
    status: str,
    rework_iterations: int,
    cost_report: RunCostReport | None,
) -> None:
    """Append one structured JSONL telemetry record for an issue run."""
    if issue_number < 1:
        raise ValueError("issue_number must be at least 1")
    report = cost_report if cost_report is not None else RunCostReport()
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "repo": repo,
        "issue_number": issue_number,
        "status": status,
        "rework_iterations": rework_iterations,
        "total_input_tokens": report.total_input_tokens,
        "total_output_tokens": report.total_output_tokens,
        "total_latency_s": report.total_latency_s,
        "total_cost_usd": report.total_cost_usd,
        "stages": [entry.model_dump() for entry in report.entries],
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")
