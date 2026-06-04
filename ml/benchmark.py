import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATA_DIR = "rfid_datasets/rfid_tags_detection/data"
METADATA_COLS = ["run", "crossing_id", "EPC", "xstat", "xmoving", "keep_out"]
TARGET_COL = "actual"
# Python's per-call predict overhead is ~1000x the compiled tree-walk, so a
# smaller count keeps wall time reasonable; the reported metric is per-prediction.
N_SINGLE_RUNS = 20000
# A forest predict is ~60x slower than a single tree, so use far fewer runs to
# keep the forest single-inference loop from dominating total wall time.
N_SINGLE_RUNS_FOREST = 2000
N_ESTIMATORS = 100
MODEL_PATH = "ml/tree_model.json"
FOREST_PATH = "ml/forest_model.json"
RESULTS_PATH = "ml/results/python.json"

def load_data():
    t0 = time.perf_counter()
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    elapsed = (time.perf_counter() - t0) * 1000

    X_train = train.drop(columns=METADATA_COLS + [TARGET_COL]).fillna(0.0).values
    y_train = (train[TARGET_COL] == "moving").astype(int).values
    X_test = test.drop(columns=METADATA_COLS + [TARGET_COL]).fillna(0.0).values
    y_test = (test[TARGET_COL] == "moving").astype(int).values

    return X_train, y_train, X_test, y_test, elapsed

def tree_dict(t):
    return {
        "n_nodes": int(t.n_node_samples.shape[0]),
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        "feature": t.feature.tolist(),
        "threshold": t.threshold.tolist(),
        # value shape: (n_nodes, n_outputs, n_classes) — leaf class counts; the
        # walkers normalize these to probabilities (soft voting for the forest).
        "values": t.value[:, 0, :].tolist(),
    }

def export_tree(clf, path):
    with open(path, "w") as f:
        json.dump(tree_dict(clf.tree_), f)

def export_forest(clf, path):
    # A forest is just the list of its per-estimator trees plus class count.
    model = {
        "n_classes": int(clf.n_classes_),
        "n_trees": len(clf.estimators_),
        "trees": [tree_dict(est.tree_) for est in clf.estimators_],
    }
    with open(path, "w") as f:
        json.dump(model, f)

def export_preprocessed_csv(X, y, path):
    df = pd.DataFrame(X)
    df["label"] = y
    df.to_csv(path, index=False)

def bench_inference(clf, X_test, y_test, single_runs=N_SINGLE_RUNS):
    """Time batch + varied-row single inference and compute accuracy."""
    t0 = time.perf_counter()
    preds = clf.predict(X_test)
    batch_ms = (time.perf_counter() - t0) * 1000

    # Cycle through varied test rows so we measure realistic single-row
    # inference rather than one row repeatedly hot in cache.
    n_rows = X_test.shape[0]
    sink = 0
    t0 = time.perf_counter()
    for i in range(single_runs):
        idx = i % n_rows
        sink += int(clf.predict(X_test[idx:idx + 1])[0])
    single_us = (time.perf_counter() - t0) * 1_000_000 / single_runs

    accuracy = accuracy_score(y_test, preds) * 100
    return batch_ms, single_us, accuracy

def print_results(model_name, load_ms, train_ms, batch_ms, single_us, accuracy):
    print(f"\n--- {model_name} ---")
    print(f"{'Metric':<25} {'Python':>12}")
    print("-" * 40)
    print(f"{'Data loading':<25} {load_ms:>10.1f}ms")
    print(f"{'Training':<25} {train_ms:>10.1f}ms")
    print(f"{'Inference (batch)':<25} {batch_ms:>10.1f}ms")
    print(f"{'Inference (single)':<25} {single_us:>10.2f}μs")
    print(f"{'Test accuracy':<25} {accuracy:>10.2f}%")

def main():
    print("\n=== RFID Decision Tree / Random Forest Benchmark (Python) ===")

    X_train, y_train, X_test, y_test, load_ms = load_data()
    n_train, n_test, n_feat = X_train.shape[0], X_test.shape[0], X_train.shape[1]
    print(f"Dataset: rfid_tags_detection ({n_train} train / {n_test} test, {n_feat} features)")

    # --- Decision Tree ---
    dt = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)
    t0 = time.perf_counter()
    dt.fit(X_train, y_train)
    dt_train_ms = (time.perf_counter() - t0) * 1000
    export_tree(dt, MODEL_PATH)
    export_preprocessed_csv(X_train, y_train, "ml/train_preprocessed.csv")
    export_preprocessed_csv(X_test, y_test, "ml/test_preprocessed.csv")
    dt_batch_ms, dt_single_us, dt_acc = bench_inference(dt, X_test, y_test)

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=N_ESTIMATORS, criterion="gini", random_state=42)
    t0 = time.perf_counter()
    rf.fit(X_train, y_train)
    rf_train_ms = (time.perf_counter() - t0) * 1000
    export_forest(rf, FOREST_PATH)
    rf_batch_ms, rf_single_us, rf_acc = bench_inference(rf, X_test, y_test, N_SINGLE_RUNS_FOREST)

    print(f"\nExported: {MODEL_PATH}, {FOREST_PATH} ({N_ESTIMATORS} trees)")
    print_results("Decision Tree", load_ms, dt_train_ms, dt_batch_ms, dt_single_us, dt_acc)
    print_results(f"Random Forest ({N_ESTIMATORS} trees)", load_ms, rf_train_ms, rf_batch_ms, rf_single_us, rf_acc)

    # Machine-readable results for the unified cross-language comparison.
    # sklearn is the reference model, so there is no separate "native" accuracy.
    out = {
        "language": "Python",
        "dataset": "rfid_tags_detection",
        "n_train": int(n_train), "n_test": int(n_test), "n_features": int(n_feat),
        "results": [
            {"model": "Decision Tree", "load_ms": load_ms, "train_ms": dt_train_ms,
             "infer_batch_ms": dt_batch_ms, "infer_single_us": dt_single_us,
             "accuracy": dt_acc, "native_accuracy": None, "native_label": None},
            {"model": "Random Forest", "load_ms": load_ms, "train_ms": rf_train_ms,
             "infer_batch_ms": rf_batch_ms, "infer_single_us": rf_single_us,
             "accuracy": rf_acc, "native_accuracy": None, "native_label": None},
        ],
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults written to {RESULTS_PATH}")

if __name__ == "__main__":
    main()
