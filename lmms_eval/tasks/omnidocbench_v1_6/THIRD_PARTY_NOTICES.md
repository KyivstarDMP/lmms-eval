# Third-party notices

`_official/` is copied from the `src/` package of
[opendatalab/OmniDocBench](https://github.com/opendatalab/OmniDocBench) at
commit `baf13e5a009cb3bc7400ab7891b6a05d7fd330b7` (package `omnidocbench-eval`
1.6.0), licensed under Apache-2.0. The license text is in
`LICENSE-OMNIDOCBENCH`.

The copy differs from the original only in:

- import paths: `src.` became `_official.`;
- `__init__.py`: the import of `cli.py`, which is not copied, is removed;
- `metrics/cal_metric.py`: the imports of the CDM implementation are replaced by
  stubs that raise, because `metrics/cdm/` is not copied;
- `core/registry.py`: the import of `core/pipeline_eval.py` is removed, because
  the run report it builds depends on the CDM runtime. `_runner.py` repeats that
  file's evaluation loop;
- `metrics/cal_metric.py`, `core/matching/match_quick.py`: the module-level
  `import evaluate` is moved into the BLEU and METEOR metrics, its only users;
- `dataset/end2end_dataset.py`: `func_timeout` is imported from
  `_match_timeout.py` instead of the `func_timeout` package.

Not copied: `metrics/cdm/`, `metrics/cdm_metric.py`, `core/pipeline.py`,
`core/pipeline_eval.py`, `runtime/eval_report.py`, `cli.py`.

`prompt.txt` is the prompt of `tools/model_infer/gemini3_flash_img2md.py` of the
same commit.

The table metric in `_official/metrics/table_metric.py` derives from IBM's
PubTabNet TEDS implementation (Apache-2.0) and keeps its header.
