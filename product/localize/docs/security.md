# Security and Data Handling — Localize

## Design guarantees

- **Read-only.** The package never writes to the repository.
- **Offline.** No network calls, telemetry, model downloads or licence checks.
- **No execution.** Source files are parsed with `ast`; they are never imported or run.
- **Standard library only.** No third-party runtime dependencies.
- **Bounded.** Files over 1 MB are skipped; output is capped; the caller sets top-k.

## Threat model

| Threat | Vector | Control | Residual risk |
| --- | --- | --- | --- |
| Code execution | Malicious repository code | `ast.parse` only; no import/exec | Parser bugs remain possible |
| Path traversal | Crafted `--root` | Root is resolved and used as the walk base; no writes | Symlinked trees are not followed |
| Resource exhaustion | Huge or deeply nested files | 1 MB per-file cap; top-k caps; text cap | Many medium files can still be slow |
| Data exfiltration | Query or source leaves the machine | No network code; no telemetry | Caller may log queries |
| Prompt injection | Comments/docstrings in ranked output | Output is evidence, not instructions | The consuming agent must treat it as untrusted |
| Supply chain | Dependency compromise | Stdlib only | Python itself |

## Data handling

- The query may contain issue text; it is held in memory and not persisted by the package.
- The ranked source snippets are returned to the caller; retention is the caller's policy.
- No analytics, crash reporting or model-provider calls exist in this package.

## MCP server

`localize mcp` speaks JSON-RPC 2.0 over stdin/stdout. It has the same guarantees as
the CLI, with two additional notes:

- The `root` argument is caller-controlled. The server reads whatever the process
  can read; run it as a low-privilege user and mount only the repository it needs.
- There is no authentication layer. MCP transports are local by design here; do not
  expose the stdio process through a network bridge without adding authentication
  and path allow-lists.

## Non-goals

- Not a sandbox for executing untrusted code.
- Not a patch validator or test runner.
- Not a substitute for a security review of the consuming agent.
