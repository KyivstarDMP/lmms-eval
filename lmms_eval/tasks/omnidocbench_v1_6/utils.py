"""OmniDocBench v1.6, end-to-end document parsing, scored by the vendored official evaluator."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from lmms_eval.tasks.omnidocbench_v1_6.scoring import DATASET_REPO_ID, DATASET_REVISION, official_scores

# tools/model_infer/gemini3_flash_img2md.py of the official repository; the GPT, Gemini, Qwen and InternVL scripts share it.
PROMPT = (Path(__file__).parent / "prompt.txt").read_text(encoding="utf-8")

_ELEMENTS = {
    "omnidocbench_text_edit": "text_block",
    "omnidocbench_formula_edit": "display_formula",
    "omnidocbench_table_edit": "table",
    "omnidocbench_reading_order_edit": "reading_order",
}
_TEXT_LANGUAGES = {
    "omnidocbench_text_edit_en": "language: english",
    "omnidocbench_text_edit_zh": "language: simplified_chinese",
}


def omnidocbench_process_docs(dataset):
    return dataset.map(lambda page_info: {"image_path": page_info["image_path"]}, input_columns=["page_info"], remove_columns=dataset.column_names)


def omnidocbench_doc_to_visual(doc):
    path = hf_hub_download(repo_id=DATASET_REPO_ID, filename=f"images/{doc['image_path']}", repo_type="dataset", revision=DATASET_REVISION)
    return [Image.open(path).convert("RGB")]


def omnidocbench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return PROMPT


def omnidocbench_process_results(doc, results):
    page = {"image_path": doc["image_path"], "prediction": results[0] or ""}
    return {metric: page for metric in _METRICS}


def _page_edit(scores: dict, element: str, group: str = "ALL") -> float:
    value = scores.get(element, {}).get("page", {}).get("Edit_dist", {}).get(group)
    return float("nan") if value is None else float(value)


def _aggregate(metric: str, pages: list[dict], args=None) -> float:
    scores = official_scores(pages, args)
    if metric in _ELEMENTS:
        return _page_edit(scores, _ELEMENTS[metric])
    if metric in _TEXT_LANGUAGES:
        return _page_edit(scores, "text_block", _TEXT_LANGUAGES[metric])
    if metric == "omnidocbench_edit":
        edits = [_page_edit(scores, element) for element in _ELEMENTS.values()]
        return sum(edits) / len(edits)
    if metric == "omnidocbench_table_teds":
        value = scores.get("table", {}).get("page", {}).get("TEDS", {}).get("ALL")
        return float("nan") if value is None else float(value)
    if metric == "omnidocbench_match_fallback_pages":
        return float(sum(scores.get("match_debug", {}).get("text_match_fallback_counts", {}).values()))
    raise KeyError(metric)


_METRICS = ["omnidocbench_edit", *_ELEMENTS, *_TEXT_LANGUAGES, "omnidocbench_table_teds", "omnidocbench_match_fallback_pages"]


def omnidocbench_aggregate_edit(results, args=None):
    return _aggregate("omnidocbench_edit", results, args)


def omnidocbench_aggregate_text_edit(results, args=None):
    return _aggregate("omnidocbench_text_edit", results, args)


def omnidocbench_aggregate_formula_edit(results, args=None):
    return _aggregate("omnidocbench_formula_edit", results, args)


def omnidocbench_aggregate_table_edit(results, args=None):
    return _aggregate("omnidocbench_table_edit", results, args)


def omnidocbench_aggregate_reading_order_edit(results, args=None):
    return _aggregate("omnidocbench_reading_order_edit", results, args)


def omnidocbench_aggregate_text_edit_en(results, args=None):
    return _aggregate("omnidocbench_text_edit_en", results, args)


def omnidocbench_aggregate_text_edit_zh(results, args=None):
    return _aggregate("omnidocbench_text_edit_zh", results, args)


def omnidocbench_aggregate_table_teds(results, args=None):
    return _aggregate("omnidocbench_table_teds", results, args)


def omnidocbench_aggregate_match_fallback_pages(results, args=None):
    return _aggregate("omnidocbench_match_fallback_pages", results, args)
