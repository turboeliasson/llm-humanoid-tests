# Contributing

Thanks for looking. This is a small simulation experiment, and the most useful contributions are the ones that make
it harder to fool: more runs, stricter checks, and reports of where the method is wrong.

Before you start, read [docs/methodology.md](docs/methodology.md) (what the tests actually do and their known flaws)
and [docs/run-format.md](docs/run-format.md) (what a run folder holds). To set up a machine and add a model, see
[docs/quickstart-local.md](docs/quickstart-local.md) and [docs/adding-a-model.md](docs/adding-a-model.md).

## Submit a new model run

Open a pull request that adds the run folder, and fill in the "New run result" issue form or the pull request
template.

Include:

- **The whole run folder as the code wrote it.** For test 2: `run.json`, `agent_transcript.jsonl`, `system.md` and
  every `step-NNN/` folder. For test 1: `run.json`, `system.md`, every `step-NN/` folder with its `events.jsonl`, and
  `agent_transcript.jsonl` for continuous runs. Keep the folder name the code generated.
- **Every run you started for that cell,** including failures, crashes and runs you stopped. If a run is missing a
  file because something broke, say so instead of leaving it out.
- **A `RUN_INFO.md` in the run folder** with: the repository commit you ran, a diff of any local changes to code or
  prompts, the plant's launch flags, the model id, effort setting and CLI or API version, whether Jev was reachable,
  and the machines used.

Logs must be complete and unedited. Do not change `run.json`, outputs, code or transcripts by hand, not even to fix a
status. If you want to add a remark, put it in a `NOTES.md` next to them. (Some existing runs have hand-edited
statuses; [docs/methodology.md](docs/methodology.md#threats-to-validity) lists them. New runs should not.)

### Redacting secrets

Redact only secrets and private details: keys, tokens, passwords, email addresses, home-directory paths, real names.
Never redact code, outputs or numbers.

1. Replace the exact text with `[REDACTED:<kind>]`, for example `[REDACTED:api-key]` or `[REDACTED:home-path]`.
   Keep JSON files valid.
2. List every redaction in `REDACTIONS.md` in the run folder: file, line number or JSON path, kind, and one sentence on
   why.
3. If an image shows something private, remove the file and list it the same way.

A run with an unlisted change is treated as edited and will not be merged.

## Propose a new task or a stricter referee

Open a "Task idea" or "Method or referee flaw" issue before writing code. Say:

- the exact task text the model would get, and any scene change;
- the pass rule with exact thresholds, and which simulator state it reads;
- what the current referee lets through that the new one would catch, ideally with a run that shows it;
- whether the published logs are enough to re-score old runs (often they are not, because trajectories are not
  published).

A stricter referee is added next to the old one, as a new field in `referee`, so old and new runs stay comparable.
Published `run.json` files are never rewritten; re-scores go in a separate file or table with the script that made
them.

## Report a flaw in the method

Use the "Method or referee flaw" issue form. Point to the file and line, name the runs it affects if any, and say how
you checked. A clear "this number in the README is computed wrong, here is the script" is exactly what this repo
needs. For anything that is a security problem (for example AI-written code escaping its sandbox, or a secret in a
log), follow [SECURITY.md](SECURITY.md) instead.

## Review rules

The maintainer applies these when reviewing:

1. Every number in the README or the docs can be recomputed from files in the repository, and the text says which
   file and how.
2. Published run folders never change. New run folders are complete and unedited apart from listed redactions.
3. Only the referee's verdict counts. A model printing `TASK_COMPLETE` is recorded, not counted.
4. All runs of a cell are reported, failures included, and each table says how many runs a cell has.
5. A change to a prompt, SDK, harness, plant or referee gets a [CHANGELOG.md](CHANGELOG.md) entry that says which
   published runs it would have affected. A prompt that published runs used is not edited in place; a new version is
   added next to it.
6. Files under `vendor/` and `ref/` stay unmodified and keep their own licenses.
7. Nothing private: no keys, tokens, email addresses, home-directory paths, company names or real people's names.
8. Plain writing that keeps the caveats. Everything here is simulation, and the docs say so.
