import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from software_factory.observability import (
    ModelPricing,
    StageMeter,
    append_run_audit_log,
    append_stage_usage,
    build_stage_usage,
    estimate_cost_usd,
    extract_token_usage,
    format_cost_markdown,
    is_cost_budget_exceeded,
    lookup_model_pricing,
    merge_cost_reports,
    sum_token_usage,
)
from software_factory.state import RunCostReport

# --- 1. Model pricing lookup & cost estimation ---


def test_lookup_model_pricing_handles_prefix_stripping_and_longest_match() -> None:
    flash = lookup_model_pricing("models/gemini-2.5-flash")
    assert flash is not None
    assert flash.input_per_1m_usd == 0.30

    # Longest-prefix match picks gemini-2.5-flash-lite over gemini-2.5-flash
    lite_snapshot = lookup_model_pricing("gemini-2.5-flash-lite-001")
    assert lite_snapshot is not None
    assert lite_snapshot.input_per_1m_usd == 0.10
    assert lite_snapshot.output_per_1m_usd == 0.40

    assert lookup_model_pricing("   ") is None
    assert lookup_model_pricing("google/gemma-4-12b-qat") is None

    helium = lookup_model_pricing("gemini-4-helium")
    assert helium is not None
    assert helium.input_per_1m_usd == 1.50
    assert helium.output_per_1m_usd == 7.50

    carbon = lookup_model_pricing("gemini-4-carbon")
    assert carbon is not None
    assert carbon.input_per_1m_usd == 4.00
    assert carbon.output_per_1m_usd == 20.00


def test_estimate_cost_usd_known_unknown_fallback_and_validation() -> None:
    cost, estimated = estimate_cost_usd(
        model="gemini-3.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
    )
    assert estimated is False
    assert cost == pytest.approx(0.55)

    local_cost, local_estimated = estimate_cost_usd(
        model="google/gemma-4-12b-qat",
        input_tokens=5000,
        output_tokens=1000,
    )
    assert local_cost == 0.0
    assert local_estimated is True

    fb_cost, fb_estimated = estimate_cost_usd(
        model="custom-model",
        input_tokens=1_000_000,
        output_tokens=0,
        fallback_pricing=ModelPricing(input_per_1m_usd=1.0, output_per_1m_usd=2.0),
    )
    assert fb_cost == pytest.approx(1.0)
    assert fb_estimated is True

    with pytest.raises(ValueError, match="non-negative"):
        estimate_cost_usd(model="gemini-3.5-flash", input_tokens=-1, output_tokens=0)


# --- 2. Token usage extraction across provider metadata shapes ---


def test_extract_token_usage_across_langchain_openai_and_gemini_shapes() -> None:
    lc_msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
    )
    assert extract_token_usage(lc_msg) == (120, 45)

    openai_msg = SimpleNamespace(
        response_metadata={
            "token_usage": {"prompt_tokens": 200, "completion_tokens": 80}
        }
    )
    assert extract_token_usage(openai_msg) == (200, 80)

    gemini_msg = SimpleNamespace(
        response_metadata={
            "usage_metadata": {"prompt_token_count": 300, "candidates_token_count": 90}
        }
    )
    assert extract_token_usage(gemini_msg) == (300, 90)

    # Ignores booleans, negative ints, and missing metadata
    bad_msg = SimpleNamespace(
        usage_metadata={"input_tokens": True, "output_tokens": -5}
    )
    assert extract_token_usage(bad_msg) == (0, 0)
    assert extract_token_usage(object()) == (0, 0)

    assert sum_token_usage([lc_msg, openai_msg, gemini_msg]) == (620, 215)


# --- 3. StageMeter, RunCostReport helpers & budget cap ---


def test_stage_meter_accumulates_messages_and_manual_tokens() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        StageMeter(stage="  ", model="gemini-3.5-flash")

    meter = StageMeter(stage="builder", model="gemini-3.5-flash")
    meter.record_message(
        AIMessage(
            content="step 1",
            usage_metadata={
                "input_tokens": 500,
                "output_tokens": 100,
                "total_tokens": 600,
            },
        )
    )
    meter.record_tokens(input_tokens=500, output_tokens=100)

    with pytest.raises(ValueError, match="non-negative"):
        meter.record_tokens(input_tokens=-1, output_tokens=0)

    usage = meter.finish()
    assert usage.stage == "builder"
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 200
    assert usage.latency_s >= 0.0
    assert usage.cost_usd > 0.0
    assert usage.cost_estimated is False


def test_cost_report_immutability_merge_and_budget_guard() -> None:
    e1 = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=100_000,
        output_tokens=20_000,
        latency_s=1.5,
    )
    e2 = build_stage_usage(
        stage="security_reviewer",
        model="gemini-3.5-flash",
        input_tokens=100_000,
        output_tokens=20_000,
        latency_s=1.0,
    )

    r1 = append_stage_usage(None, e1)
    r2 = append_stage_usage(r1, e2)
    # Original report was not mutated
    assert len(r1.entries) == 1
    assert len(r2.entries) == 2

    merged = merge_cost_reports([r1, None, RunCostReport(entries=[e2])])
    assert len(merged.entries) == 2
    assert merged.total_cost_usd == r2.total_cost_usd

    assert is_cost_budget_exceeded(None, 2.0) is False
    assert is_cost_budget_exceeded(r2, 2.0) is False
    assert is_cost_budget_exceeded(r2, r2.total_cost_usd) is True

    with pytest.raises(ValueError, match="positive"):
        is_cost_budget_exceeded(r2, 0.0)


# --- 4. Markdown formatting & JSONL audit trail ---


def test_format_cost_markdown_renders_table_footnote_and_empty_state() -> None:
    assert format_cost_markdown(None) == "_No LLM usage recorded._"
    assert format_cost_markdown(RunCostReport()) == "_No LLM usage recorded._"

    e1 = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=10_000,
        output_tokens=2_000,
        latency_s=2.34,
    )
    e2 = build_stage_usage(
        stage="builder|1",
        model="google/gemma-4-12b-qat",
        input_tokens=5_000,
        output_tokens=1_000,
        latency_s=4.5,
    )
    md = format_cost_markdown(RunCostReport(entries=[e1, e2]))

    assert (
        "| Stage | Model | Input Tokens | Output Tokens | Latency | Cost (USD) |" in md
    )
    assert "| `spec_writer` | `gemini-3.5-flash` | 10,000 | 2,000 | 2.3s |" in md
    assert "`builder\\|1`" in md
    assert "**Total**" in md
    assert "**15,000**" in md
    assert "*One or more stages used an unpriced/local model" in md


def test_append_run_audit_log_writes_jsonl_records(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "factory_runs.jsonl"
    entry = build_stage_usage(
        stage="spec_writer",
        model="gemini-3.5-flash",
        input_tokens=1000,
        output_tokens=200,
        latency_s=1.2,
    )
    report = RunCostReport(entries=[entry])

    append_run_audit_log(
        log_file,
        repo="DanielBallardP/project-assistant",
        issue_number=7,
        status="pr_opened",
        rework_iterations=1,
        cost_report=report,
    )
    append_run_audit_log(
        log_file,
        repo="DanielBallardP/project-assistant",
        issue_number=8,
        status="rejected",
        rework_iterations=0,
        cost_report=None,
    )

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])

    assert first["issue_number"] == 7
    assert first["status"] == "pr_opened"
    assert first["total_input_tokens"] == 1000
    assert len(first["stages"]) == 1
    assert second["issue_number"] == 8
    assert second["total_cost_usd"] == 0.0

    with pytest.raises(ValueError, match="issue_number"):
        append_run_audit_log(
            log_file,
            repo="o/r",
            issue_number=0,
            status="rejected",
            rework_iterations=0,
            cost_report=None,
        )
