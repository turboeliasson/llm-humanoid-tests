## What this changes

<!-- One or two sentences. Link the issue if there is one. -->

## Kind of change

- [ ] New run logs
- [ ] Referee, prompt, SDK, harness or plant change
- [ ] Docs only
- [ ] Other

## For new run logs

- Model, effort and CLI or API version:
- Repository commit the runs used:
- Runs added (id, referee `success`, `status`), including failed and stopped ones:

- [ ] Each run folder is complete, as the code wrote it, with a `RUN_INFO.md`.
- [ ] Nothing was edited by hand. Remarks are in `NOTES.md`, redactions are marked `[REDACTED:<kind>]` and listed in `REDACTIONS.md`.
- [ ] Every run I started for these cells is included.

## For changes to how runs behave or are judged

- [ ] [CHANGELOG.md](https://github.com/turboeliasson/llm-humanoid-tests/blob/main/CHANGELOG.md) has an entry under Unreleased.
- [ ] The entry says which published runs the change would have affected.
- [ ] Prompts that published runs used are unchanged; a changed prompt is a new file.
- [ ] [docs/methodology.md](https://github.com/turboeliasson/llm-humanoid-tests/blob/main/docs/methodology.md) is updated with the new behaviour and its file and line.

## For everyone

- [ ] Every number I added to the README or docs can be recomputed from files in the repo, and I said how.
- [ ] No keys, tokens, email addresses, home-directory paths, company names or real names.
- [ ] Nothing under `runs/`, `vendor/` or `ref/` that already existed was changed.
