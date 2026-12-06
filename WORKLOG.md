# Work log

## December 4, 2026 (Pacific): Recover development forecast explorer

- Initially recovered the unpublished Antigravity explorer into isolated branch `milestone/forecast-explorer-recovery`, preserving the original workspace. A fresh remote check then found the original explorer published as `832a33f5d6f89c8db83760a1381239ac1311fedc`. Reconciled onto that commit in `milestone/forecast-explorer-safeguards`, preserving its README and sample report. The original recovery branch is superseded; do not replay it onto main.
- Added the station/date JSON CLI with cross-method hourly predictions, calibrated intervals, cutoff metadata and daily error metrics. Corrected scoring of excluded observations, checked both source-date fields independently, rejected duplicate hours and dates outside validation folds, and clarified that final holdout evaluation is separate.
- Validation: `../subway-ridership-forecast/.venv/bin/python -B -m unittest -v` passed all 35 tests (3.494 seconds); CLI `--help` and `git diff --check` passed. No new measured real-data forecast results are claimed. Full explorer evaluation and final holdout remain unfinished.
- Publication recovery: normal terminal Git cannot resolve `github.com`; the available Mac node fallback reports `Managed execution requires a usable CODEX_CLI_PATH`. On December 4 the user instructed trying another publication method after those failures; use the connected GitHub integration as a fallback. Publication and CI success must be separately verified.
- Next: publish this tested branch using an available authorized path, open a PR and verify its CI, then finish the development explorer and separate frozen final evaluation according to the study plan.
