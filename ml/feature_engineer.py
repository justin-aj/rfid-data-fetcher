"""
Feature engineering + classification for rfid_reading_dataset and rfid_customer_behavior.

Both datasets contain raw RFID reads (one row per scan event) with no pre-built features.
We aggregate per (session file, tag_id) to produce one feature row per tag per session,
then train Decision Tree and Random Forest classifiers on those features.

Writes ml/results/feature_engineer.json for inclusion in the unified benchmark comparison.

Run from the project root:
    ml/.venv/bin/python ml/feature_engineer.py
"""

import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RAW_COLS = ["tag_id", "timestamp", "antenna", "read_count", "rssi", "label"]

DATASETS = {
    "rfid_reading_dataset": {
        "path": "rfid_datasets/rfid_reading_dataset/RFID_dataset",
        "task": "movement type (5-class)",
        "label_names": {0: "static", 1: "near_gate", 2: "turning_back", 3: "entering", 4: "exiting"},
    },
    "rfid_customer_behavior": {
        "path": "rfid_datasets/rfid_customer_behavior/combine",
        "task": "shopping behavior (binary)",
        "label_names": {0: "no_action", 1: "browsing"},
    },
}

FEATURE_COLS = [
    "mean_rssi", "max_rssi", "min_rssi", "std_rssi", "rssi_range",
    "n_reads", "read_count_sum", "n_antennas", "duration_s",
    "rssi_ant0", "rssi_ant1",
]

RESULTS_PATH = "ml/results/feature_engineer.json"
N_SINGLE_RUNS_DT = 10_000
N_SINGLE_RUNS_RF = 1_000


def load_raw(path: str) -> pd.DataFrame:
    """Load all session CSVs from a directory into one DataFrame."""
    frames = []
    for csv_path in sorted(glob.glob(os.path.join(path, "*.csv"))):
        df = pd.read_csv(csv_path, header=None, names=RAW_COLS)
        df["session"] = os.path.basename(csv_path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per (session, tag_id) into one feature row per tag per session.

    Drops rows with empty tag_id (unidentified reads) before aggregating.
    """
    df = df.copy()
    df = df[df["tag_id"].notna() & (df["tag_id"] != "")]

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["rssi"] = pd.to_numeric(df["rssi"], errors="coerce").fillna(0.0)
    df["read_count"] = pd.to_numeric(df["read_count"], errors="coerce").fillna(0)
    df["antenna"] = pd.to_numeric(df["antenna"], errors="coerce").fillna(0).astype(int)

    base = (
        df.groupby(["session", "tag_id"])
        .agg(
            mean_rssi=("rssi", "mean"),
            max_rssi=("rssi", "max"),
            min_rssi=("rssi", "min"),
            std_rssi=("rssi", "std"),
            n_reads=("rssi", "count"),
            read_count_sum=("read_count", "sum"),
            n_antennas=("antenna", "nunique"),
            ts_min=("timestamp", "min"),
            ts_max=("timestamp", "max"),
            label=("label", lambda x: x.mode().iloc[0]),
        )
        .reset_index()
    )

    base["rssi_range"] = base["max_rssi"] - base["min_rssi"]
    base["std_rssi"] = base["std_rssi"].fillna(0.0)
    base["duration_s"] = (
        (base["ts_max"] - base["ts_min"]).dt.total_seconds().fillna(0.0)
    )
    base = base.drop(columns=["ts_min", "ts_max"])

    ant_pivot = df.pivot_table(
        index=["session", "tag_id"],
        columns="antenna",
        values="rssi",
        aggfunc="mean",
        fill_value=0.0,
    ).reset_index()
    ant_pivot.columns = (
        ["session", "tag_id"] + [f"rssi_ant{int(c)}" for c in ant_pivot.columns[2:]]
    )
    for col in ["rssi_ant0", "rssi_ant1"]:
        if col not in ant_pivot.columns:
            ant_pivot[col] = 0.0

    return base.merge(
        ant_pivot[["session", "tag_id", "rssi_ant0", "rssi_ant1"]],
        on=["session", "tag_id"],
        how="left",
    ).fillna(0.0)


def bench_classifiers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_names: dict,
) -> list:
    """Train DT + RF, time each phase, print results, return list of result dicts."""
    class_labels = sorted(label_names.keys())
    target_names = [label_names[k] for k in class_labels]
    n_rows = len(X_test)
    output = []

    for model_name, clf, n_single in [
        ("Decision Tree", DecisionTreeClassifier(criterion="gini", random_state=42), N_SINGLE_RUNS_DT),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42), N_SINGLE_RUNS_RF),
    ]:
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        preds = clf.predict(X_test)
        batch_ms = (time.perf_counter() - t0) * 1000

        sink = 0
        t0 = time.perf_counter()
        for i in range(n_single):
            sink += int(clf.predict(X_test[i % n_rows : i % n_rows + 1])[0])
        single_us = (time.perf_counter() - t0) * 1_000_000 / n_single

        acc = float((preds == y_test).mean() * 100)

        print(f"\n  {model_name}  —  {acc:.2f}%  "
              f"(train: {train_ms:.0f}ms, single: {single_us:.2f}μs)")
        report = classification_report(y_test, preds, labels=class_labels, target_names=target_names)
        for line in report.splitlines():
            print(f"    {line}")

        output.append({
            "model": model_name,
            "train_ms": train_ms,
            "infer_batch_ms": batch_ms,
            "infer_single_us": single_us,
            "accuracy": acc,
        })

    return output


def main() -> None:
    print("=== RFID Feature Engineering + Classification ===\n")

    all_ds_results = []

    for ds_name, config in DATASETS.items():
        print(f"{'='*60}")
        print(f"Dataset : {ds_name}")
        print(f"Task    : {config['task']}\n")

        t0 = time.perf_counter()
        raw = load_raw(config["path"])
        load_ms = (time.perf_counter() - t0) * 1000
        n_sessions = int(raw["session"].nunique())
        print(f"  Raw reads   : {len(raw):,}  ({n_sessions} sessions)  [{load_ms:.0f}ms]")

        t0 = time.perf_counter()
        features = engineer_features(raw)
        eng_ms = (time.perf_counter() - t0) * 1000
        print(f"  Feature rows: {len(features):,}  [{eng_ms:.0f}ms]")

        X = features[FEATURE_COLS].values
        y = features["label"].values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        label_names = config["label_names"]
        counts = dict(zip(*np.unique(y_test, return_counts=True)))
        print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}  Features: {len(FEATURE_COLS)}")
        print(f"  Test labels: { {label_names.get(int(k), k): int(v) for k, v in counts.items()} }")

        clf_results = bench_classifiers(X_train, y_train, X_test, y_test, label_names)
        print()

        all_ds_results.append({
            "dataset": ds_name,
            "task": config["task"],
            "n_raw_reads": int(len(raw)),
            "n_sessions": n_sessions,
            "n_features": len(FEATURE_COLS),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "load_ms": load_ms,
            "feature_eng_ms": eng_ms,
            "results": clf_results,
        })

    out = {"pipeline": "feature_engineering", "language": "Python", "datasets": all_ds_results}
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
