"""Official scores of one run, computed once.

lmms-eval loads `utils.py` anew for every `!function` reference, so a cache there would run the half-hour evaluator
once per metric. This module is imported normally and keeps one result per set of answers.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

DATASET_REPO_ID = "opendatalab/OmniDocBench"
DATASET_REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
RUNNER = Path(__file__).parent / "_runner.py"

_SCORES: dict[str, dict] = {}


def _run_official_evaluator(pages: list[dict]) -> dict:
    ground_truth_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="OmniDocBench.json", repo_type="dataset", revision=DATASET_REVISION)
    with open(ground_truth_path, encoding="utf-8") as handle:
        ground_truth = json.load(handle)
    predicted = {page["image_path"]: page["prediction"] for page in pages}

    with tempfile.TemporaryDirectory(prefix="omnidocbench_") as work:
        work = Path(work)
        predictions = work / "predictions"
        predictions.mkdir()
        for image_path, prediction in predicted.items():
            (predictions / f"{image_path[: image_path.rfind('.')]}.md").write_text(prediction, encoding="utf-8")
        # The evaluator scores every ground-truth page; under --limit only the evaluated pages may count.
        subset = [page for page in ground_truth if page["page_info"]["image_path"] in predicted]
        (work / "ground_truth.json").write_text(json.dumps(subset, ensure_ascii=False), encoding="utf-8")

        command = [sys.executable, str(RUNNER)]
        command += ["--ground-truth", str(work / "ground_truth.json"), "--predictions", str(predictions), "--output", str(work / "metrics.json")]
        environment = {**os.environ, "MPLCONFIGDIR": str(work / "matplotlib")}
        completed = subprocess.run(command, cwd=work, env=environment, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(f"OmniDocBench evaluator failed:\n{completed.stderr[-4000:]}")
        return json.loads((work / "metrics.json").read_text(encoding="utf-8"))


def official_scores(pages: list[dict], args=None) -> dict:
    digest = hashlib.sha256()
    for page in sorted(pages, key=lambda page: page["image_path"]):
        digest.update(page["image_path"].encode("utf-8") + b"\0" + page["prediction"].encode("utf-8") + b"\0")
    key = digest.hexdigest()
    if key not in _SCORES:
        _SCORES[key] = _run_official_evaluator(pages)
        if args is not None:
            path = generate_submission_file("omnidocbench_v1_6_official_metrics.json", args, subpath="results")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(_SCORES[key], handle, ensure_ascii=False, indent=1)
            eval_logger.info(f"OmniDocBench v1.6 official metrics saved to {path}")
    return _SCORES[key]
