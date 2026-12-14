# Did not complete

This run has no referee result. The Codex session was interrupted from outside the harness while the model was
still working on the task. It is not a pass and not a fail.

- Codex ran `gpt-6.3-astra` at effort `ultra`. The adapter checks Codex's own session record when a session
  starts, and it confirmed that model and effort, so the effort level was available.
- The model worked for 8.9 minutes and finished 31 tool calls (`step-001` to `step-031`). The cube was still on
  the table where it started. No falls, no resets.
- At 22:06:06 local time (21:06:06 UTC), 3.9 s into tool call 32, the Codex process was interrupted. Codex's
  session log records that call as "aborted by user" and the turn as ended with reason "interrupted", and Codex
  then exited with status 1. The persistent run, which was running at the same time, was interrupted within the
  same few milliseconds. Nothing in the harness sends interrupts, and the logs do not say why it happened.
- It was not a rate limit, an unavailable effort level or a crash. Codex wrote nothing to stderr, logged no
  error event, and its last usage record was far below the plan's limits. (Codex's local session log is not
  published. It also holds account usage data and encrypted reasoning.)
- run.py stopped at the Codex error before its referee step, so run.json has no referee block and no
  trajectory was saved. `agent_transcript.jsonl` ends with the unfinished call 32. The status `cancelled` in
  run.json, on the run and on step 32, was written after the interrupt. No harness code writes that value.
- `docs/astra-6.3-effort-sweep.md` takes this run's numbers from the ground-truth snapshot the harness saved
  after call 31.
