# AI Software Factory

An autonomous, security-hardened **multi-agent Software Development Life Cycle (SDLC) harness** built with **LangGraph**, **Docker**, and **Python 3.13**.

Given an authorized GitHub issue, the factory inspects the target repository read-only, writes a structured technical specification (with optional human sign-off), implements the change and tests inside an isolated Git worktree + offline Docker sandbox, enforces hard deterministic gates (`ruff`, `pytest`, `gitleaks`, `bandit`), fans out parallel specialist LLM reviewers (Security, Code Quality, and conditional multimodal Playwright UI/UX) with bounded rework and USD cost caps, and opens an auditable **Draft Pull Request**.

The engine is **repository-agnostic** — all target-specific rules (allowed actors, budgets, sandbox image, deterministic commands, UI watch paths, and high-risk paths) live in declarative YAML under `configs/` (initially targeting [`DanielBallardP/project-assistant`](https://github.com/DanielBallardP/project-assistant)).

---

## Buildout Progress

- [x] **Slice 1 — Safe MVP:** Authorized GitHub Intake → Read-only Spec-Writer + LangGraph `interrupt()` Human Sign-Off → Git Worktree + Offline Docker Builder → Hard Deterministic Gate (bounded rework) → Auditable Draft PR + `factory` CLI (`run`, `doctor`).
- [x] **Slice 2 — Adversarial Multi-Agent Review & LLMOps:** Parallel Specialist Reviewers (`Security`, `Code Quality`, conditional multimodal `Playwright UI/UX`) → `Review Synthesizer` (deduplication + `BLOCKING` vs `NON-BLOCKING`) → cost- and retry-capped rework loop → per-issue token/latency/USD cost audit table in PR descriptions & `.jsonl` telemetry.
- [ ] **Slice 3 — Risk-Tiered Approver & HITL Governance (Next):** Deterministic fail-closed Risk Policy floor (`risk_policy.py`) + escalate-only Semantic Approver Agent (`approver.py`) + durable SQLite checkpointer (`factory resume`) + GitHub Auto-Merge for verified `LOW RISK` PRs.

---

## How the Multi-Agent Factory Flows

```mermaid
flowchart TD
    START(["1. Authorized Intake\nGitHub Issue: trigger label + allowed actor"])
    SPEC["2. Spec-Writer Agent\nRead-only tools: list, read, search, git log"]
    CLARIFY["Post clarifying questions to Issue\nand stop cleanly"]
    SIGN_OFF["Optional Spec Sign-Off\nLangGraph interrupt() HITL pause"]
    WORKTREE["3. Setup Isolated Git Worktree\nBranch: factory/issue-N-slug"]
    BUILDER["3. Builder Agent\nWorktree edits + ephemeral Docker sandbox\n(--network=none, non-root UID 1000)"]
    GATE["3.5 Hard Deterministic Gate (Non-LLM)\nruff check, ruff format, pytest, gitleaks, bandit"]

    SEC["4a. Security Reviewer\nAuth, injection, SSRF, fail-open"]
    QUAL["4b. Code Quality Reviewer\nArchitecture, edge cases, real tests"]
    UI["4c. UI/UX Reviewer (Conditional)\nPlaywright desktop + mobile screenshots\n+ console/network error logs"]
    SYNTH["Review Synthesizer\nDeduplicate & classify:\nBLOCKING vs NON-BLOCKING"]

    CAP{"Within retry cap\n& USD cost budget?"}
    PR["Open Auditable Draft PR\nSpec + Gate Table + Review Verdicts + Cost Table"]
    ESC["Escalate to Human\nPush partial work to [Escalated] Draft PR"]
    SLICE3["5. Risk Policy + Approver + Auto-Merge\n(Planned in Slice 3)"]

    START -->|"Authorized"| SPEC
    START -->|"Unauthorized / invalid"| STOP_REJ(["Stop (Rejected)"])

    SPEC -->|"needs_clarification"| CLARIFY --> END_CL(["End"])
    SPEC -->|"ready"| SIGN_OFF

    SIGN_OFF -->|"Rejected"| STOP_REJ
    SIGN_OFF -->|"Approved"| WORKTREE --> BUILDER --> GATE

    GATE -->|"Fail (within cap & budget)"| BUILDER
    GATE -->|"Fail (cap/budget hit or empty diff)"| ESC

    GATE -->|"Pass"| SEC
    GATE -->|"Pass"| QUAL
    GATE -->|"Pass + UI files changed"| UI

    SEC --> SYNTH
    QUAL --> SYNTH
    UI --> SYNTH

    SYNTH -->|"BLOCKING findings"| CAP
    CAP -->|"Yes -> Rework feedback"| BUILDER
    CAP -->|"No -> Cap/budget hit"| ESC
    SYNTH -->|"0 BLOCKING"| PR -.->|"Slice 3"| SLICE3
```

---

## What Has Been Built So Far

### Stage 1 — Fail-Closed GitHub Intake & Delivery (`github_client.py`)
* Verifies via the GitHub Issue Events API **who actually applied** the opt-in trigger label (`ai-factory`), never trusting arbitrary external issue authors on public repos.
* Rejects closed issues, pull requests, missing labels, and unauthorized actors before cloning code or spending LLM tokens.
* Handles issue comment posting and Draft PR creation over `httpx` with zero token leakage in error messages.

### Stage 2 — Spec-Writer Agent & Human Sign-Off (`agents/spec_writer.py`, `tools.py`)
* Wraps all issue-derived fields (`title`, `body`, `author`, `labels`, `url`) in sanitized `<untrusted_github_issue>` delimiters to resist prompt injection.
* Uses strictly **read-only**, path-sandboxed tools (`list_files`, `read_file`, `search_code`, `git_log`) to explore the target repo before emitting a Pydantic-validated `SpecDocument` (`ready` or `needs_clarification`).
* Pauses via LangGraph `interrupt()` for optional human spec sign-off before spinning up the Builder; resuming via `Command(resume=True)` continues from the checkpoint without re-running intake or Spec-Writer.

### Stage 3 — Isolated Worktree & Ephemeral Docker Builder (`sandbox.py`, `agents/builder.py`, `docker/sandbox.Dockerfile`)
* **Host-side Git isolation (`WorktreeManager`):** Keeps a clean base clone synced to `origin/<default_branch>` and isolates each issue in its own worktree and branch (`factory/issue-<N>-<slug>`). All `git commit` / `git push` operations happen only on the trusted host — GitHub tokens are never mounted into containers.
* **Ephemeral Docker execution (`DockerCommandRunner`):** Runs every shell, lint, and test command inside a short-lived non-root (`1000:1000`) container with `--network=none`, `--cap-drop ALL`, `--security-opt no-new-privileges:true`, `--pids-limit 256`, CPU/RAM limits, and forced container cleanup on timeout.
* **Surgical file tools (`tools.py`):** Bounded `write_file`, `edit_file` (unique-match enforced, LF-normalized), `delete_file`, and `run_command`, all guarded by `resolve_safe_path()` against traversal, symlinks, and `.git` tampering.

### Stage 3.5 — Hard Deterministic Gate (`deterministic_gate.py`)
* Runs non-LLM verification inside the offline sandbox before spending any tokens on Stage 4 LLM reviewers: `ruff check`, `ruff format --check`, `pytest`, `gitleaks`, and `bandit`.
* Fails closed on empty check suites or command timeouts, feeding truncated tail tracebacks back to Builder on rework.

### Stage 4 — Parallel Specialist Reviewers, Visual UI Probe & Synthesizer (`agents/reviewers.py`, `visual_probe.py`)
* **Parallel LangGraph fan-out:** Runs `Security Reviewer` and `Code Quality Reviewer` concurrently after Stage 3.5 passes, plus conditionally fans out `UI/UX Reviewer` only when the git diff touches `ui_review.watch_paths`.
* **Sandboxed Playwright visual probe (`DockerPlaywrightProbe`):** Starts the target web app inside an ephemeral **read-only** Docker container published strictly to loopback (`127.0.0.1`), captures desktop (`1280×800`) and mobile (`390×844`) PNG screenshots plus browser console/network errors, and sends the images + logs to a multimodal vision model.
* **Review Synthesizer:** Consolidates and deduplicates findings into strict `BLOCKING` (triggers bounded rework) vs `NON-BLOCKING` (informational PR comments only) buckets, with a zero-token fast path when all reviewers report 0 findings.

### Per-Issue LLMOps Observability (`observability.py`)
* Tracks real input/output tokens (via LangChain `usage_metadata` and `include_raw=True` on structured outputs), wall-clock latency, and USD cost across every stage using parallel-safe LangGraph state reducers.
* Enforces `max_issue_cost_usd` before every rework loop, renders a Markdown usage & cost audit table directly into every PR description, and appends structured JSONL telemetry to `.factory/factory_runs.jsonl`.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Language & Packaging** | Python 3.13, `uv` (`uv_build`) |
| **Multi-Agent Orchestration** | LangGraph (`StateGraph`, parallel fan-out/fan-in, `Annotated` reducers, `interrupt()` / `Command(resume=...)`, strict `JsonPlusSerializer` allow-list) |
| **LLM Providers** | LangChain (`langchain-google-genai` for Google Gemini, `langchain-openai` for OpenAI / LM Studio local models) |
| **Validation & Config** | Pydantic v2, `pydantic-settings`, PyYAML (`extra="forbid"` fail-closed repo policies) |
| **HTTP & GitHub API** | `httpx` (REST v3 + `MockTransport` offline testing) |
| **Sandboxing & Static Gates** | Docker (`python:3.13-slim` non-root offline image), Git Worktrees, `ruff`, `pytest`, `gitleaks`, `bandit` |
| **Multimodal Visual QA** | Playwright (headless Chromium, desktop & mobile screenshots + console/network error capture, lazy-imported) |

---

## Core Safety Invariants

1. **Never push directly to `main`:** Every run delivers through a Pull Request gated by GitHub Branch Protection and CI.
2. **Authorized intake only:** Public repo runs require both an allow-listed `trigger_actor` (verified via GitHub label events) and the configured `trigger_label`.
3. **Zero secrets inside containers:** GitHub tokens and API keys stay strictly in the host orchestrator — never mounted or passed into Docker sandboxes, and never stored inside LangGraph checkpoints.
4. **Strict filesystem boundaries:** Every agent file read/write/edit/delete passes through `resolve_safe_path()` (blocking path traversal, symlinks, and `.git/**` access).
5. **Bounded execution & cost caps:** Hard limits on Builder steps (`max_builder_steps`), rework loops (`max_rework_iterations`), container wall-clock time (`command_timeout_s`), and spend (`max_issue_cost_usd`), escalating cleanly to a `[Escalated]` Draft PR on cap hit.
6. **100% offline testability:** Every module is unit-tested offline using `Protocol` interfaces, `httpx.MockTransport`, real temporary Git repos, and scripted fake LLMs (**164 passing unit tests**).

---

## Repository Layout

```text
ai-software-factory/
├── configs/
│   └── project-assistant.yaml      # Target repo policy (actors, budgets, gates, UI watch paths, risk rules)
├── docker/
│   └── sandbox.Dockerfile          # Hardened non-root offline execution image (uv, ruff, pytest, bandit, gitleaks)
├── src/software_factory/
│   ├── cli.py                      # `factory run` & `factory doctor` CLI entrypoint
│   ├── config.py                   # Fail-closed RepoPolicyConfig (YAML) & RuntimeSettings (.env)
│   ├── state.py                    # Typed FactoryState, parallel reducers, and stage Pydantic contracts
│   ├── llm.py                      # Provider-agnostic chat model factory (Gemini / OpenAI-compatible)
│   ├── github_client.py            # Authorized intake, issue comments, and Draft PR client
│   ├── sandbox.py                  # Host WorktreeManager & ephemeral offline DockerCommandRunner
│   ├── tools.py                    # Path-sandboxed read-only & Builder file/command tools
│   ├── deterministic_gate.py       # Stage 3.5 runner (ruff, pytest, gitleaks, bandit) & PR table formatter
│   ├── visual_probe.py             # Diff matcher & containerized loopback Playwright screenshot/log probe
│   ├── observability.py            # Token/latency/USD cost metering, budget guard, PR table & JSONL log
│   ├── graph.py                    # LangGraph StateGraph wiring Stages 1–4, parallel fan-out & HITL interrupt
│   └── agents/
│       ├── spec_writer.py          # Stage 2 read-only Spec-Writer agent
│       ├── builder.py              # Stage 3 worktree + Docker Builder agent
│       └── reviewers.py            # Stage 4 Security, Code Quality, Multimodal UI/UX & Synthesizer
└── tests/                          # 164 offline unit tests covering every module and graph path
```

---

## Quick Start

### 1. Install dependencies & configure `.env`
```powershell
uv sync
Copy-Item env.example .env
# Edit .env: set ASF_GITHUB_TOKEN and either Gemini or OpenAI-compatible (LM Studio) LLM settings
```

*(Optional — only needed for live Stage 4c Playwright screenshots on UI diffs:)*
```powershell
uv add playwright
uv run playwright install chromium
```

### 2. Build the offline sandbox image & verify prerequisites
```powershell
docker build -f docker/sandbox.Dockerfile -t asf-project-assistant-sandbox:latest .
uv run factory doctor
```

### 3. Dry-run on an authorized GitHub issue
```powershell
# Runs Stages 1 -> 4 locally (including worktree, Docker gate, and parallel reviewers)
# without pushing branches, posting comments, or opening a PR:
uv run factory run --issue 1 --dry-run
```

### 4. Run the offline test & lint suite
```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```
