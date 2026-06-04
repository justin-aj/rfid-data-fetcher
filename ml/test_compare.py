import json
import os

import pytest
import compare
from compare import build_fe_rows, build_rows, fmt_native, fmt_num, row_cells, fe_row_cells


def lang_result(lang, model_overrides=None):
    """Minimal benchmark result dict for one language."""
    results = [
        {
            "model": "Decision Tree", "load_ms": 10.0, "train_ms": 5.0,
            "infer_batch_ms": 1.0, "infer_single_us": 2.0, "accuracy": 95.0,
            "native_accuracy": None, "native_label": None,
        },
        {
            "model": "Random Forest", "load_ms": 10.0, "train_ms": None,
            "infer_batch_ms": 3.0, "infer_single_us": 6.0, "accuracy": 97.0,
            "native_accuracy": None, "native_label": None,
        },
    ]
    if model_overrides:
        for r in results:
            r.update(model_overrides.get(r["model"], {}))
    return {
        "language": lang, "dataset": "rfid_tags_detection",
        "n_train": 100, "n_test": 20, "n_features": 10,
        "results": results,
    }


def fe_result():
    return {
        "pipeline": "feature_engineering",
        "language": "Python",
        "datasets": [
            {
                "dataset": "rfid_reading_dataset",
                "task": "movement type (5-class)",
                "n_raw_reads": 53067, "n_sessions": 90, "n_features": 11,
                "n_train": 824, "n_test": 206,
                "load_ms": 52.0, "feature_eng_ms": 43.0,
                "results": [
                    {"model": "Decision Tree", "train_ms": 3.0,
                     "infer_batch_ms": 0.1, "infer_single_us": 22.0, "accuracy": 84.95},
                    {"model": "Random Forest", "train_ms": 68.0,
                     "infer_batch_ms": 2.4, "infer_single_us": 1415.0, "accuracy": 88.35},
                ],
            },
        ],
    }


# --- fmt_num ---

def test_fmt_num_none_returns_na():
    assert fmt_num(None) == "n/a"


def test_fmt_num_formats_to_given_decimal_places():
    assert fmt_num(1.2345, 2) == "1.23"
    assert fmt_num(1.2345, 1) == "1.2"


def test_fmt_num_zero():
    assert fmt_num(0.0, 1) == "0.0"


# --- fmt_native ---

def test_fmt_native_none_returns_dash():
    assert fmt_native({"native_accuracy": None}) == "—"


def test_fmt_native_formats_with_label():
    r = {"native_accuracy": 95.5, "native_label": "linfa"}
    assert fmt_native(r) == "95.50% (linfa)"


# --- build_rows ---

def test_build_rows_model_order():
    """Decision Tree rows must appear before Random Forest rows."""
    runs = {"Python": lang_result("Python"), "Rust": lang_result("Rust")}
    rows = build_rows(runs)
    models = [r[0] for r in rows]
    assert models.index("Decision Tree") < models.index("Random Forest")


def test_build_rows_language_order_within_model():
    """Within each model group, languages follow LANG_ORDER (Python, Rust, Go)."""
    runs = {
        "Go": lang_result("Go"),
        "Python": lang_result("Python"),
        "Rust": lang_result("Rust"),
    }
    rows = build_rows(runs)
    dt_langs = [r[1] for r in rows if r[0] == "Decision Tree"]
    assert dt_langs == ["Python", "Rust", "Go"]


def test_build_rows_missing_language_omitted():
    """Languages absent from runs should simply not appear in output."""
    runs = {"Python": lang_result("Python")}
    rows = build_rows(runs)
    langs = {r[1] for r in rows}
    assert langs == {"Python"}


def test_build_rows_accuracy_formatted_as_percent():
    runs = {"Python": lang_result("Python")}
    rows = build_rows(runs)
    dt_row = next(r for r in rows if r[0] == "Decision Tree")
    assert dt_row[6] == "95.00%"


# --- load_runs: pipeline key filtering ---

def test_load_runs_excludes_feature_engineer_json(tmp_path, monkeypatch):
    """Files with a 'pipeline' key must be skipped in the cross-language table."""
    (tmp_path / "python.json").write_text(json.dumps(lang_result("Python")))
    (tmp_path / "feature_engineer.json").write_text(json.dumps(fe_result()))

    monkeypatch.setattr(compare, "RESULTS_DIR", str(tmp_path))
    runs = compare.load_runs()

    assert "Python" in runs
    assert runs["Python"]["dataset"] == "rfid_tags_detection"
    assert len(runs) == 1


def test_load_runs_handles_multiple_languages(tmp_path, monkeypatch):
    for lang in ["Python", "Rust", "Go"]:
        (tmp_path / f"{lang.lower()}.json").write_text(json.dumps(lang_result(lang)))

    monkeypatch.setattr(compare, "RESULTS_DIR", str(tmp_path))
    runs = compare.load_runs()

    assert set(runs.keys()) == {"Python", "Rust", "Go"}


def test_load_runs_skips_malformed_json(tmp_path, monkeypatch):
    (tmp_path / "python.json").write_text(json.dumps(lang_result("Python")))
    (tmp_path / "broken.json").write_text("not json {{{")

    monkeypatch.setattr(compare, "RESULTS_DIR", str(tmp_path))
    runs = compare.load_runs()

    assert set(runs.keys()) == {"Python"}


# --- build_fe_rows ---

def test_build_fe_rows_strips_rfid_prefix():
    rows = build_fe_rows(fe_result())
    assert rows[0][0] == "reading_dataset"


def test_build_fe_rows_one_row_per_model():
    rows = build_fe_rows(fe_result())
    assert len(rows) == 2
    models = [r[1] for r in rows]
    assert "Decision Tree" in models
    assert "Random Forest" in models


def test_build_fe_rows_accuracy_formatted():
    rows = build_fe_rows(fe_result())
    dt_row = next(r for r in rows if r[1] == "Decision Tree")
    assert dt_row[6] == "84.95%"


# --- row_cells ---

def _result_dict(**overrides):
    base = {
        "load_ms": 100.0, "train_ms": 50.0, "infer_batch_ms": 1.5,
        "infer_single_us": 3.14, "accuracy": 98.84,
        "native_accuracy": None, "native_label": None,
    }
    base.update(overrides)
    return base


def test_row_cells_positions():
    cells = row_cells("Decision Tree", "Rust", _result_dict())
    assert cells[0] == "Decision Tree"
    assert cells[1] == "Rust"
    assert cells[2] == "100.0"   # load_ms, 1 dp
    assert cells[3] == "50.0"    # train_ms, 1 dp
    assert cells[4] == "1.5"     # infer_batch_ms, 1 dp
    assert cells[5] == "3.14"    # infer_single_us, 2 dp
    assert cells[6] == "98.84%"  # accuracy


def test_row_cells_none_train_ms_renders_na():
    cells = row_cells("Random Forest", "Rust", _result_dict(train_ms=None))
    assert cells[3] == "n/a"


def test_row_cells_native_accuracy_formatted():
    cells = row_cells("Decision Tree", "Rust", _result_dict(
        native_accuracy=95.5, native_label="linfa"
    ))
    assert cells[7] == "95.50% (linfa)"


def test_row_cells_no_native_renders_dash():
    cells = row_cells("Decision Tree", "Python", _result_dict())
    assert cells[7] == "—"


# --- fe_row_cells ---

def _fe_ds(feat_eng_ms=43.0):
    return {"feature_eng_ms": feat_eng_ms}


def _fe_result_dict(**overrides):
    base = {
        "model": "Decision Tree",
        "train_ms": 3.0, "infer_batch_ms": 0.1,
        "infer_single_us": 22.17, "accuracy": 84.95,
    }
    base.update(overrides)
    return base


def test_fe_row_cells_positions():
    cells = fe_row_cells("reading_dataset", _fe_ds(), _fe_result_dict())
    assert cells[0] == "reading_dataset"
    assert cells[1] == "Decision Tree"
    assert cells[2] == "43.0"    # feature_eng_ms, 1 dp
    assert cells[3] == "3.0"     # train_ms, 1 dp
    assert cells[4] == "0.1"     # infer_batch_ms, 1 dp
    assert cells[5] == "22.17"   # infer_single_us, 2 dp
    assert cells[6] == "84.95%"  # accuracy


def test_fe_row_cells_dataset_name_preserved():
    cells = fe_row_cells("customer_behavior", _fe_ds(), _fe_result_dict())
    assert cells[0] == "customer_behavior"


# --- load_fe_results ---

def test_load_fe_results_returns_data_when_file_exists(tmp_path, monkeypatch):
    path = tmp_path / "feature_engineer.json"
    path.write_text(json.dumps(fe_result()))
    monkeypatch.setattr(compare, "FE_RESULTS_PATH", str(path))
    result = compare.load_fe_results()
    assert result is not None
    assert result["pipeline"] == "feature_engineering"
    assert len(result["datasets"]) == 1


def test_load_fe_results_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "FE_RESULTS_PATH", str(tmp_path / "nonexistent.json"))
    assert compare.load_fe_results() is None


def test_load_fe_results_returns_none_for_malformed_json(tmp_path, monkeypatch):
    path = tmp_path / "feature_engineer.json"
    path.write_text("not valid json {{{")
    monkeypatch.setattr(compare, "FE_RESULTS_PATH", str(path))
    assert compare.load_fe_results() is None


# --- write_markdown ---

def test_write_markdown_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "COMPARISON_MD", str(tmp_path / "comparison.md"))
    runs = {"Python": lang_result("Python")}
    compare.write_markdown(runs, build_rows(runs), None, [])
    assert (tmp_path / "comparison.md").exists()


def test_write_markdown_cross_language_section_content(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "COMPARISON_MD", str(tmp_path / "comparison.md"))
    runs = {"Python": lang_result("Python"), "Rust": lang_result("Rust")}
    rows = build_rows(runs)
    compare.write_markdown(runs, rows, None, [])
    content = (tmp_path / "comparison.md").read_text()
    assert "rfid_tags_detection" in content
    assert "Decision Tree" in content
    assert "Random Forest" in content
    assert "Python" in content
    assert "Rust" in content


def test_write_markdown_omits_fe_section_when_no_fe_results(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "COMPARISON_MD", str(tmp_path / "comparison.md"))
    runs = {"Python": lang_result("Python")}
    compare.write_markdown(runs, build_rows(runs), None, [])
    content = (tmp_path / "comparison.md").read_text()
    assert "Raw Dataset Benchmarks" not in content


def test_write_markdown_includes_fe_section_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "COMPARISON_MD", str(tmp_path / "comparison.md"))
    runs = {"Python": lang_result("Python")}
    fe = fe_result()
    fe_rows = build_fe_rows(fe)
    compare.write_markdown(runs, build_rows(runs), fe, fe_rows)
    content = (tmp_path / "comparison.md").read_text()
    assert "Raw Dataset Benchmarks" in content
    assert "reading_dataset" in content
    assert "84.95%" in content
