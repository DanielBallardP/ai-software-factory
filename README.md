# AI Software Factory

Autonomous multi-agent SDLC harness (LangGraph + Docker) turning GitHub issues into tested, security-reviewed PRs with deterministic gates and risk-tiered HITL approval.

## Buildout Progress

- **Slice 1 (Done):** Authorized Intake → Spec-Writer (+ LangGraph `interrupt()` Sign-Off) → Git Worktree + Docker Sandbox Builder → Hard Deterministic Gate (bounded rework) → Draft PR / Escalation + `factory` CLI (`run`, `doctor`)
- **Slice 2 (Next):** Parallel Specialist Reviewers (Security, Code Quality, conditional Playwright UI/UX) + Review Synthesizer + Bounded Rework + Per-Issue Cost Tracing
- **Slice 3 (Planned):** Fail-Closed Risk Policy + Approver Agent + SQLite Checkpointer HITL Gateway + GitHub Auto-Merge

## Quick Start (Slice 1)

```powershell
# 1. Build the offline sandbox image matching the target repository
docker build -f docker/sandbox.Dockerfile -t asf-project-assistant-sandbox:latest .

# 2. Configure .env from env.example and verify prerequisites
uv run factory doctor

# 3. Dry-run on an authorized issue (skips git push & PR creation)
uv run factory run --issue 1 --dry-run
```

