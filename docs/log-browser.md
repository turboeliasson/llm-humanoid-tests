# Log browser

`tools/build_site.py` turns the run folders of both tests into a static site: one results table per
test and setup, and one page per run with every program the model wrote, what it printed, any camera
frames, and the referee's numbers, including the strict verdict for the runs that have one
([strict-referee.md](strict-referee.md)). It needs only Python 3.9 or newer, no packages.

Build it and open it from disk (no server needed):

```sh
python3 tools/build_site.py          # writes _site/
open _site/index.html                # macOS; use xdg-open on Linux
```

Check it the way CI does:

```sh
python3 tools/build_site.py --check
```

This builds into a temporary folder and exits non-zero if a run folder failed to render, a page is not
well formed, an internal link or anchor is broken, or a page loads anything from another site.

`.github/workflows/pages.yml` runs both on every push to `main` and publishes `_site/` with GitHub
Pages. `_site/` is build output and is not committed. The index page explains how each number in the
tables is read from `run.json`.
