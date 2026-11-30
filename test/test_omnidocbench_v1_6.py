import json
import subprocess
import sys
import time

import pytest

pytest.importorskip("pylatexenc")
pytest.importorskip("bs4")

from lmms_eval.tasks.omnidocbench_v1_6 import scoring, utils  # noqa: E402

sys.path.insert(0, str(scoring.RUNNER.parent))
from _match_timeout import FunctionTimedOut, func_timeout  # noqa: E402

OFFICIAL = {
    "text_block": {"page": {"Edit_dist": {"ALL": 0.2, "language: english": 0.1, "language: simplified_chinese": 0.3}}},
    "display_formula": {"page": {"Edit_dist": {"ALL": 0.4}}},
    "table": {"page": {"Edit_dist": {"ALL": 0.6}, "TEDS": {"ALL": 0.7}}},
    "reading_order": {"page": {"Edit_dist": {"ALL": 0.0}}},
    "match_debug": {"text_match_fallback_counts": {"timeout": 2, "truncated": 1}},
}
PAGES = [{"image_path": "a.png", "prediction": "# A"}, {"image_path": "b.jpg", "prediction": ""}]


def test_prompt_is_the_official_one():
    assert utils.PROMPT.startswith("You are an AI assistant specialized in converting PDF images to Markdown format.")
    assert "Convert tables to HTML format." in utils.PROMPT
    assert utils.omnidocbench_doc_to_text({"image_path": "a.png"}) == utils.PROMPT


def test_each_metric_reads_its_value_from_the_official_result(monkeypatch):
    calls = []
    monkeypatch.setattr(scoring, "_SCORES", {})
    monkeypatch.setattr(scoring, "_run_official_evaluator", lambda pages: calls.append(len(pages)) or OFFICIAL)

    assert utils.omnidocbench_aggregate_text_edit(PAGES) == 0.2
    assert utils.omnidocbench_aggregate_formula_edit(PAGES) == 0.4
    assert utils.omnidocbench_aggregate_table_edit(PAGES) == 0.6
    assert utils.omnidocbench_aggregate_reading_order_edit(PAGES) == 0.0
    assert utils.omnidocbench_aggregate_edit(PAGES) == pytest.approx(0.3)
    assert utils.omnidocbench_aggregate_text_edit_en(PAGES) == 0.1
    assert utils.omnidocbench_aggregate_text_edit_zh(PAGES) == 0.3
    assert utils.omnidocbench_aggregate_table_teds(PAGES) == 0.7
    assert utils.omnidocbench_aggregate_match_fallback_pages(PAGES) == 3
    assert calls == [2]  # the evaluator runs once for all metrics


def test_every_metric_gets_the_page_and_its_answer():
    out = utils.omnidocbench_process_results({"image_path": "a.png"}, [None])
    assert set(out) == set(utils._METRICS)
    assert out["omnidocbench_edit"] == {"image_path": "a.png", "prediction": ""}


def _page(name, text):
    block = {
        "category_type": "text_block",
        "poly": [0, 0, 100, 0, 100, 20, 0, 20],
        "ignore": False,
        "order": 1,
        "anno_id": 0,
        "text": text,
        "line_with_spans": [],
        "attribute": {"text_language": "text_english", "text_background": "white", "text_rotate": "normal"},
    }
    info = {"page_no": 0, "height": 100, "width": 100, "image_path": name, "page_attribute": {"data_source": "book", "language": "english", "layout": "single_column", "special_issue": []}}
    return {"layout_dets": [block], "page_info": info, "extra": {"relation": []}}


def test_the_vendored_evaluator_scores_an_exact_and_a_wrong_page(tmp_path):
    (tmp_path / "predictions").mkdir()
    (tmp_path / "ground_truth.json").write_text(json.dumps([_page("exact.png", "The quick brown fox jumps over the lazy dog."), _page("wrong.png", "A completely different sentence appears here.")]))
    (tmp_path / "predictions" / "exact.md").write_text("The quick brown fox jumps over the lazy dog.")
    (tmp_path / "predictions" / "wrong.md").write_text("zzzz")
    command = [sys.executable, str(scoring.RUNNER), "--ground-truth", str(tmp_path / "ground_truth.json")]
    command += ["--predictions", str(tmp_path / "predictions"), "--output", str(tmp_path / "metrics.json")]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "unsafe while filelock" not in completed.stdout + completed.stderr

    per_page = json.loads((tmp_path / "result" / "lmms_eval_text_block_per_page_edit.json").read_text())
    assert per_page["exact.png"] == 0
    assert per_page["wrong.png"] > 0.8


def test_matching_timeout_returns_raises_and_times_out():
    assert func_timeout(30, sorted, args=([3, 1, 2],)) == [1, 2, 3]
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        func_timeout(30, divmod, args=(1, 0))
    start = time.monotonic()
    with pytest.raises(FunctionTimedOut):
        func_timeout(0.5, time.sleep, args=(60,))
    assert time.monotonic() - start < 10
