# Localizer Development Log

## Idea

**Localize-First N**: the validated N agent (official sample prompt, 31B QAT, 8 min,
28 calls, thinking 4096) with one mandatory first call to a deterministic BM25/AST
localizer skill. The skill ranks repository functions/classes against the issue text
before the agent reads files.

Why: the agent's 28-call budget is spent on navigation before the first edit. A ranking
that is computed in one local call can move budget into editing and verification.

## v1 (evaluated)

Files:
- `submission_localizer/agent.yaml` — N tools + `skills: [skills/localize-code]`
- `submission_localizer/prompts/system.md` — mandatory first action with the exact
  `run_skill_script` arguments, one call only, grep fallback
- `submission_localizer/skills/localize-code/` — upstream BM25/AST skill (stdlib only)

Validation:
- `adk_submission.validate_directory` passes.
- `compile_submission` builds an `LlmAgent` with the 9 tools plus `SkillToolset`.
- Standalone ranking on a real repo put `config.py:get_model_config` first for a
  model-configuration issue.
- Packaged at `dist/submission_localizer.zip` (`sha256=9033605ea6b942c9`).
- 72-task paired eval running: `krisshah123/gemma4-agent-localizer-eval-72`.

## v2 (developed, not yet evaluated)

Gap found: the upstream skill excludes `docs_src/`, but 15 published tasks edit
executable documentation code under `docs_src/`. A synthetic FastAPI license task proves
v1 returns no docs_src hit while v2 ranks the exact file first.

Change: index `docs_src/` only when the issue mentions `docs_src`, `documentation`,
`tutorial` or `example`; otherwise keep the original skip list. This avoids adding
documentation noise to library tasks.

Tests: `dev/test_localizer_docs.py` — 3/3 passing:
1. v1 skips docs_src.
2. v2 indexes docs_src for documentation issues.
3. v2 still skips docs_src for library issues.

Bundle validated: `dist/submission_localizer_v2.zip`
(`sha256=f8547b1b1a527d64`).

## Integration contract

The agent calls exactly once:

```
run_skill_script(
  skill_name="localize-code",
  file_path="scripts/localize.py",
  args={"query": "<issue title verbatim + identifiers + error strings>"}
)
```

The script also accepts `--query`, positional text, and `--` before positional args. It
reads only `/workspace`, writes nothing, and caps output at 4,000 characters.

## Risks

| Risk | Mitigation |
| --- | --- |
| Agent ignores the skill | Mandatory first action in the system prompt |
| Malformed `run_skill_script` args | Exact call shape in the prompt; harness coerces single-element lists |
| Skill fails or returns nothing | One `git grep -n -F` fallback, then continue |
| Localization is not the bottleneck | Treat as a budget saver; require a paired resolve gain to ship |
| Single 72-task run is noisy | Compare paired discordant tasks, not raw means; keep N if no win |

## Ship gate

Ship Localize-First N only if the paired 72-task run resolves **more than N's 28/72**.
If it ties or loses, ship N. v2 is held for a later run and is not substituted into an
evaluated slot.
