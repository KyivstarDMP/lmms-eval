# OmniDocBench v1.6

End-to-end document parsing on the 1,651 pages of
[OmniDocBench v1.6](https://github.com/opendatalab/OmniDocBench): the model
converts a page image to Markdown, and the official evaluator matches its blocks
to the annotation and scores text, display formulas, tables and reading order.

The evaluator is not reimplemented. `_official/` is a copy of the official
package at a pinned commit (see `THIRD_PARTY_NOTICES.md`), and `_runner.py` runs
its end-to-end pipeline with the official `configs/end2end.yaml` settings.

## Metrics

| Metric                              | Meaning                                                  |
| ----------------------------------- | -------------------------------------------------------- |
| `omnidocbench_edit`                 | mean of the four edit distances below (lower is better)  |
| `omnidocbench_text_edit`            | text blocks, normalized edit distance, page average      |
| `omnidocbench_formula_edit`         | display formulas                                         |
| `omnidocbench_table_edit`           | tables                                                   |
| `omnidocbench_reading_order_edit`   | reading order                                            |
| `omnidocbench_text_edit_en` / `_zh` | text blocks on English / Simplified Chinese pages        |
| `omnidocbench_table_teds`           | table TEDS (higher is better)                            |
| `omnidocbench_match_fallback_pages` | pages whose matching hit the evaluator's timeout         |

Formula CDM, and therefore the leaderboard's `Overall`, is not computed: CDM
renders formulas with TeX Live and ImageMagick. Use the official evaluator for
it. The full official metric file is saved next to the results as
`omnidocbench_v1_6_official_metrics.json`.

## How the evaluator is run

- **In its own process, as a script, without `filelock`.** `_runner.py` does not
  import lmms-eval, and the vendored code imports the `evaluate` package only
  inside BLEU and METEOR, which are not computed. `evaluate` loads `filelock`,
  whose fork hooks refuse concurrent forks; the evaluator forks a child per
  formula and per table, records a refused fork as a score of 0 and does not
  fail.
- **Page matching is timed out by killing a process.** The official code stops
  a page's matching after 420 s by raising an exception inside its thread
  (`func_timeout`). A thread interrupted while it holds the logging lock leaves
  it locked, and the evaluator hangs. `_match_timeout.py` runs the matching in
  a forked child and kills the child instead.
- **One worker per stage** instead of 13. The matching timeout counts wall-clock
  time and pages run slower side by side: with 13 workers 12 pages of a
  1,355-page run fell back instead of 2, which changes their scores. A full run
  scores in about half an hour on CPU.
- **Matching timeouts.** A page whose matching exceeds 420 s is scored by the
  evaluator's fallback matcher, so a slow or loaded machine can change a few
  pages. `omnidocbench_match_fallback_pages` reports how many.

Run this way, the scores equal those of the official package in its own
environment (Python 3.10, its pinned dependencies, one worker): every per-page
edit distance is identical on 1,651 real model outputs, and aggregated TEDS
differs by at most 6e-5.

## Installation

```bash
pip install "lmms-eval[omnidocbench]"
```
