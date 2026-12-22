See [AGENTS.md](AGENTS.md) for setup, workflows and repository rules. The most important ones:

* Run one model process at a time (the paper ran on a 16 GB Mac), and run `--dry-run` before any GPU command.
* Quick CPU tests: `python -m pytest tests/test_cli.py tests/test_scan.py tests/test_packaging.py tests/test_hub_nudge.py tests/test_paper_splits.py`.
* Never commit data, weights, vectors or outputs; `tests/test_scan.py` enforces it.
* Treat `src/sand_steer/_research/` as read-only vendored research code.
