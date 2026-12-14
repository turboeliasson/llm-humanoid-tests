# Contributing

Thanks for looking. This is a small simulation experiment, and the most useful contributions are the ones that make
it harder to fool: more runs, stricter checks, and reports of where the method is wrong.

Before you start, read [docs/methodology.md](docs/methodology.md) (what the tests actually do and their known flaws)
and [docs/run-format.md](docs/run-format.md) (what a run folder holds). To set up a machine and add a model, see
[docs/quickstart-local.md](docs/quickstart-local.md) and [docs/adding-a-model.md](docs/adding-a-model.md).

## Submit a new model run

Open a pull request that adds the run folder, and fill in the "New run result" issue form or the pull request
template. Make the run with the current code from a clean checkout, so that its `provenance` says exactly what it ran.

Include, for test 2:

- **The whole run folder as `controller/run.py` wrote it.** That is `run.json`, `system.md`, `prompt.txt`,
  `agent_transcript.jsonl`, every `step-NNN/` folder, and the files your adapter adds (Codex: `codex.log`,
  `answer.txt`, `verified.json`). Keep the folder name the code generated. `run.json` must have the `provenance` block
  and a `referee` block with the strict verdict, both written by the code
  ([docs/run-format.md](docs/run-format.md#test-2)).
- **The trajectory**, `traj.npz`: on a pod copy it from `/srv/out/<run id>/` into the run folder; a `--pod local` run
  already has it there. The strict verdict of later re-scores depends on it.
- **The output of `python3 tools/verify_run.py runs/<run id>`** in the pull request. Every file should read `same`
  against the commit you name. If `provenance.git_dirty` is `true`, include the diff of your changes.
- **Every run you started for that cell,** including failures, crashes and runs you stopped. If a run is missing a
  file because something broke, say so instead of leaving it out.
- **A `RUN_INFO.md` in the run folder** with what `provenance` does not record: the operating system and CPU of the
  machine the plant ran on (results differ in the last digits between machines,
  [docs/quickstart-local.md](docs/quickstart-local.md#same-verdicts-different-last-digits)), the package versions in
  the programs' own Python, whether the run used a pod or `--pod local`, and whether Jev was reachable.

For test 1, whose controllers record no provenance: `run.json`, `system.md`, every `step-NN/` folder with its
`events.jsonl`, `agent_transcript.jsonl` for continuous runs, and a `RUN_INFO.md` with the repository commit, a diff
of any local changes, the plant's launch flags (`--vision_noise_m`, `--hand_start`), the controller's flags, the model
id, effort setting and CLI or API version, and the machines used.

A model run in local mode is not comparable with the published runs: its programs run as you, without the pod's
sandbox ([SECURITY.md](SECURITY.md#local-mode-is-not-a-sandbox)). Say so if you submit one. `run.py` writes local runs
into `runs/` too, so check what you commit.

Logs must be complete and unedited. Do not change `run.json`, outputs, code or transcripts by hand, not even to fix a
status. If you want to add a remark, put it in a `NOTE.md` next to them, as the two interrupted Astra runs do. (Some
existing runs have hand-edited statuses; [docs/methodology.md](docs/methodology.md#threats-to-validity) lists them. New
runs should not.)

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

## Before you open a pull request

Run the same checks as CI, from the repository root (no simulator, GPU, network or model needed):

```
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest
python tools/effort_sweep.py --check
python tools/build_site.py --check
python tools/doc_links.py
```

`tools/doc_links.py` checks that every code link in the docs still points at the code its sentence is about. If you
changed code that the docs link to, `python tools/doc_links.py --fix` moves the links whose code moved; then reread
the sentences around them.

If you changed anything under `test2-freestanding-mujoco/`, also run the local quickstart
([docs/quickstart-local.md](docs/quickstart-local.md), steps 1 to 3): build the model with
`plant/export_model.py --mjb-only`, then the stand and pick checks with `controller/run_scripted.py`. CI runs these
on Linux. With a Python that has MuJoCo, `LLMH_SIM_PYTHON=.venv/bin/python python -m pytest tests/test_strict_episodes.py`
runs three more episodes through both referees.

## Review rules

The maintainer applies these when reviewing:

1. Every number in the README or the docs can be recomputed from files in the repository, and the text says which
   file and how. Every code link carries the text it is about as its title, and `tools/doc_links.py` passes.
2. Published run folders never change. New run folders are complete and unedited apart from listed redactions.
3. Only the referee's verdicts count. A model printing `TASK_COMPLETE` is recorded, not counted. Where a run has a
   strict verdict, a result names both.
4. All runs of a cell are reported, failures included, and each table says how many runs a cell has.
5. A change to a prompt, SDK, harness, plant or referee gets a [CHANGELOG.md](CHANGELOG.md) entry that says which
   published runs it would have affected. A prompt that published runs used is not edited in place; a new version is
   added next to it.
6. Files under `vendor/` and `ref/` stay unmodified and keep their own licenses.
7. Nothing private: no keys, tokens, email addresses, home-directory paths, company names or real people's names.
8. Plain writing that keeps the caveats. Everything here is simulation, and the docs say so.
