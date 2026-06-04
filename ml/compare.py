"""Merge the per-language benchmark result JSONs into one unified table.

Reads ml/results/*.json (written by benchmark.py, ml_benchmark.rs, ml/go/main.go),
prints a combined table grouped by model, and writes ml/results/comparison.md.

Also reads ml/results/feature_engineer.json (written by feature_engineer.py) and
appends a separate section for the raw-dataset results.
"""
import glob
import json
import os

RESULTS_DIR = "ml/results"
COMPARISON_MD = "ml/results/comparison.md"
FE_RESULTS_PATH = "ml/results/feature_engineer.json"
LANG_ORDER = ["Python", "Rust", "Go"]
MODEL_ORDER = ["Decision Tree", "Random Forest"]

COLUMNS = [
    ("Model", 14),
    ("Language", 9),
    ("Load (ms)", 10),
    ("Train (ms)", 11),
    ("Batch (ms)", 11),
    ("Single (us)", 12),
    ("Accuracy", 9),
    ("Native", 18),
]

FE_COLUMNS = [
    ("Dataset", 24),
    ("Model", 14),
    ("FeatEng (ms)", 13),
    ("Train (ms)", 11),
    ("Batch (ms)", 11),
    ("Single (us)", 12),
    ("Accuracy", 9),
]


def fmt_num(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def fmt_native(r):
    if r.get("native_accuracy") is None:
        return "—"
    return f"{r['native_accuracy']:.2f}% ({r.get('native_label', '?')})"


def row_cells(model, lang, r):
    return [
        model,
        lang,
        fmt_num(r["load_ms"], 1),
        fmt_num(r["train_ms"], 1),
        fmt_num(r["infer_batch_ms"], 1),
        fmt_num(r["infer_single_us"], 2),
        f"{r['accuracy']:.2f}%",
        fmt_native(r),
    ]


def fe_row_cells(ds_name, ds, r):
    return [
        ds_name,
        r["model"],
        fmt_num(ds["feature_eng_ms"], 1),
        fmt_num(r["train_ms"], 1),
        fmt_num(r["infer_batch_ms"], 1),
        fmt_num(r["infer_single_us"], 2),
        f"{r['accuracy']:.2f}%",
    ]


def load_runs():
    """Load cross-language benchmark results, skipping feature_engineer.json."""
    runs = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*.json")):
        try:
            with open(path) as f:
                d = json.load(f)
            if d.get("pipeline"):  # feature_engineer.json — handled separately
                continue
            runs[d["language"]] = d
        except (json.JSONDecodeError, KeyError, OSError) as e:
            print(f"Warning: skipping {path}: {e}")
    return runs


def load_fe_results():
    """Load feature engineering results, or return None if not yet generated."""
    if not os.path.exists(FE_RESULTS_PATH):
        return None
    try:
        with open(FE_RESULTS_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Warning: could not load {FE_RESULTS_PATH}: {e}")
        return None


def build_rows(runs):
    """One row per (model, language), ordered by MODEL_ORDER then LANG_ORDER."""
    rows = []
    for model in MODEL_ORDER:
        for lang in LANG_ORDER:
            run = runs.get(lang)
            if not run:
                continue
            r = next((x for x in run["results"] if x["model"] == model), None)
            if r:
                rows.append(row_cells(model, lang, r))
    return rows


def build_fe_rows(fe):
    rows = []
    for ds in fe["datasets"]:
        short = ds["dataset"].replace("rfid_", "")
        for r in ds["results"]:
            rows.append(fe_row_cells(short, ds, r))
    return rows


def print_console(runs, rows):
    meta = next(iter(runs.values()))
    print("\n=== Unified Benchmark Comparison (rfid_tags_detection) ===")
    print(f"Dataset: {meta['dataset']} "
          f"({meta['n_train']} train / {meta['n_test']} test, {meta['n_features']} features)")
    print(f"Languages: {', '.join(l for l in LANG_ORDER if l in runs)}\n")

    header = "  ".join(f"{name:<{w}}" for name, w in COLUMNS)
    print(header)
    print("-" * len(header))
    prev_model = None
    for cells in rows:
        if prev_model is not None and cells[0] != prev_model:
            print()
        prev_model = cells[0]
        print("  ".join(f"{c:<{w}}" for c, (_, w) in zip(cells, COLUMNS)))


def print_fe_console(fe, fe_rows):
    print("\n=== Feature Engineering Benchmark (raw datasets, Python) ===")
    for ds in fe["datasets"]:
        print(f"  {ds['dataset']}: {ds['n_raw_reads']:,} reads → "
              f"{ds['n_train'] + ds['n_test']:,} feature rows  "
              f"({ds['n_features']} features, feat-eng: {ds['feature_eng_ms']:.0f}ms)")
    print()

    header = "  ".join(f"{name:<{w}}" for name, w in FE_COLUMNS)
    print(header)
    print("-" * len(header))
    prev_ds = None
    for cells in fe_rows:
        if prev_ds is not None and cells[0] != prev_ds:
            print()
        prev_ds = cells[0]
        print("  ".join(f"{c:<{w}}" for c, (_, w) in zip(cells, FE_COLUMNS)))


def write_markdown(runs, rows, fe, fe_rows):
    meta = next(iter(runs.values()))
    headers = [name for name, _ in COLUMNS]
    fe_headers = [name for name, _ in FE_COLUMNS]

    lines = [
        "# Unified Benchmark Comparison",
        "",
        "## rfid_tags_detection (pre-engineered features, cross-language)",
        "",
        f"**Dataset:** {meta['dataset']} — {meta['n_train']} train / "
        f"{meta['n_test']} test, {meta['n_features']} features  ",
        f"**Languages:** {', '.join(l for l in LANG_ORDER if l in runs)}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    lines.append("")
    lines.append("_Native = each language's own library model (sklearn is the "
                 "reference, so it has none); Random Forest is inference-only on "
                 "the shared exported sklearn forest, hence n/a training for Rust/Go._")
    lines.append("")
    lines.append("_Single (us) sample counts differ by language: Python uses 20k "
                 "iterations (DT) / 2k (RF) to keep wall time reasonable; "
                 "Rust and Go use 1M. Python timings are less statistically stable._")

    if fe and fe_rows:
        lines += [
            "",
            "## Raw Dataset Benchmarks (feature engineering + classification, Python)",
            "",
        ]
        for ds in fe["datasets"]:
            lines.append(
                f"- **{ds['dataset']}**: {ds['n_raw_reads']:,} raw reads → "
                f"{ds['n_train'] + ds['n_test']:,} feature rows, "
                f"{ds['n_features']} features, feat-eng: {ds['feature_eng_ms']:.0f}ms  "
            )
        lines += [
            "",
            "| " + " | ".join(fe_headers) + " |",
            "|" + "|".join("---" for _ in fe_headers) + "|",
        ]
        lines += ["| " + " | ".join(cells) + " |" for cells in fe_rows]
        lines.append("")
        lines.append("_FeatEng (ms) = time to aggregate raw reads into one feature row "
                     "per tag per session. These datasets are Python-only "
                     "(no cross-language inference path)._")

    os.makedirs(os.path.dirname(COMPARISON_MD), exist_ok=True)
    with open(COMPARISON_MD, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    runs = load_runs()
    if not runs:
        print(f"No result files found in {RESULTS_DIR}/. Run the benchmarks first.")
        return
    missing = [l for l in LANG_ORDER if l not in runs]
    if missing:
        print(f"Warning: missing results for {', '.join(missing)} "
              f"(showing {', '.join(runs)} only)")

    rows = build_rows(runs)
    print_console(runs, rows)

    fe = load_fe_results()
    fe_rows = build_fe_rows(fe) if fe else []
    if fe:
        print_fe_console(fe, fe_rows)
    else:
        print(f"\n(No feature engineering results found — run ml/feature_engineer.py to include them)")

    write_markdown(runs, rows, fe, fe_rows)
    print(f"\nMarkdown table written to {COMPARISON_MD}")


if __name__ == "__main__":
    main()
