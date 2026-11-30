# Third-party notices

`_official/` is copied from the `src/` package of
[opendatalab/OmniDocBench](https://github.com/opendatalab/OmniDocBench) at
commit `baf13e5a009cb3bc7400ab7891b6a05d7fd330b7` (package `omnidocbench-eval`
1.6.0), licensed under Apache-2.0. The license text is in
`LICENSE-OMNIDOCBENCH`.

The copy differs from the original only in import paths: `src.` became
`_official.`.

Not copied: `metrics/cdm/`, `metrics/cdm_metric.py`, `core/pipeline.py`,
`core/pipeline_eval.py`, `runtime/eval_report.py`, `cli.py`.

The table metric in `_official/metrics/table_metric.py` derives from IBM's
PubTabNet TEDS implementation (Apache-2.0) and keeps its header.
