"""Run the vendored OmniDocBench end-to-end evaluation on a folder of page markdown files.

Run as a script in its own process, never imported: the evaluator writes under ./result of its working directory,
starts worker pools, and forks a child per formula and per table. The loop below is `End2EndEval` of the official
`src/core/pipeline_eval.py` without its run report.
"""

import argparse
import json
import os
import sys

from _official.core.metrics import get_full_labels_results, get_page_split
from _official.core.registry import DATASET_REGISTRY, METRIC_REGISTRY, load_default_registrations

# configs/end2end.yaml of the official repository, without CDM and with one worker per stage instead of 13:
# the matching timeout counts wall-clock time, and side by side more pages hit it and change their scores.
WORKERS = 1
METRICS = {
    "text_block": {"metric": ["Edit_dist"]},
    "display_formula": {"metric": ["Edit_dist"]},
    "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": WORKERS},
    "reading_order": {"metric": ["Edit_dist"]},
}
DATASET = {
    "dataset_name": "end2end_dataset",
    "match_method": "quick_match",
    "match_workers": WORKERS,
    "quick_match_truncated_timeout_sec": 300,
    "match_timeout_sec": 420,
    "timeout_fallback_max_chunk_span": 10,
    "timeout_fallback_order_penalty": 0.10,
}


def evaluate(ground_truth: str, predictions: str, save_name: str = "lmms_eval") -> dict:
    load_default_registrations()
    task = {"metrics": METRICS, "dataset": {**DATASET, "ground_truth": {"data_path": ground_truth}, "prediction": {"data_path": predictions}}}
    dataset = DATASET_REGISTRY.get("end2end_dataset")(task)

    with open(ground_truth, encoding="utf-8") as handle:
        page_info = {os.path.basename(page["page_info"]["image_path"]): page["page_info"]["page_attribute"] for page in json.load(handle)}

    os.makedirs("./result", exist_ok=True)
    result_all = {}
    for element, metric_cfg in METRICS.items():
        result = {}
        samples = dataset.samples[element]
        for metric in metric_cfg["metric"]:
            samples, scores = METRIC_REGISTRY.get(metric)(samples, metric_cfg).evaluate(metric_cfg.get("group", []), f"{save_name}_{element}")
            if scores:
                result.update(scores)
        result_all[element] = {
            "all": result,
            "group": get_full_labels_results(samples),
            "page": get_page_split(
                samples,
                page_info,
                gt_page_names=getattr(dataset, "gt_pages_by_element", {}).get(element),
                expected_metrics=metric_cfg.get("metric", []),
            ),
        }
    result_all["match_debug"] = getattr(dataset, "match_debug_info", {})
    return result_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metrics = evaluate(args.ground_truth, args.predictions)
    # filelock's fork hooks refuse concurrent forks, and the evaluator records a refused fork as a score of 0.
    assert "filelock" not in sys.modules, "filelock was imported into the evaluator process"
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False)
