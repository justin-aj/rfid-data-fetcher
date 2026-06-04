use anyhow::{Context, Result};
use csv::ReaderBuilder;
use linfa::prelude::*;
use linfa_trees::{DecisionTree, SplitQuality};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use std::time::Instant;

const TRAIN_PATH: &str = "rfid_datasets/rfid_tags_detection/data/train.csv";
const TEST_PATH: &str = "rfid_datasets/rfid_tags_detection/data/test.csv";
const MODEL_PATH: &str = "ml/tree_model.json";
const FOREST_PATH: &str = "ml/forest_model.json";
const RESULTS_PATH: &str = "ml/results/rust.json";
const N_FEATURES: usize = 183;
// Cycle through varied test rows so the single-inference loop can't be hoisted
// and doesn't just measure a single row sitting hot in L1.
const N_SINGLE_RUNS: u32 = 1_000_000;

// Columns 0-6: run, crossing_id, EPC, actual, xstat, xmoving, keep_out
// Columns 7-189: 183 feature columns
const TARGET_COL: usize = 3;
const FEATURE_START: usize = 7;

// Decision tree exported from scikit-learn (ml/tree_model.json). This is the
// shared model artifact used by the Python and Go benchmarks, so walking it
// here keeps the inference path apples-to-apples across all three languages.
#[derive(Deserialize)]
struct TreeModel {
    children_left: Vec<i64>,
    children_right: Vec<i64>,
    feature: Vec<i64>,
    threshold: Vec<f64>,
    values: Vec<Vec<f64>>,
}

impl TreeModel {
    // Walk to the leaf and return its class-count vector.
    fn leaf_values(&self, features: &[f64]) -> &[f64] {
        let mut node = 0usize;
        while self.children_left[node] != -1 {
            if features[self.feature[node] as usize] <= self.threshold[node] {
                node = self.children_left[node] as usize;
            } else {
                node = self.children_right[node] as usize;
            }
        }
        &self.values[node]
    }

    fn predict(&self, features: &[f64]) -> usize {
        argmax(self.leaf_values(features))
    }
}

// Random forest exported from scikit-learn (ml/forest_model.json): the list of
// its per-estimator trees. Prediction uses soft voting to match sklearn's
// RandomForestClassifier.predict (average per-tree class probabilities).
#[derive(Deserialize)]
struct ForestModel {
    n_classes: usize,
    trees: Vec<TreeModel>,
}

impl ForestModel {
    fn predict(&self, features: &[f64]) -> usize {
        let mut acc = vec![0.0f64; self.n_classes];
        for tree in &self.trees {
            let vals = tree.leaf_values(features);
            let total: f64 = vals.iter().sum();
            if total > 0.0 {
                for c in 0..self.n_classes {
                    acc[c] += vals[c] / total;
                }
            }
        }
        argmax(&acc)
    }
}

fn argmax(vals: &[f64]) -> usize {
    let mut best = 0usize;
    for i in 1..vals.len() {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    best
}

// Machine-readable result schema shared across the three benchmarks for the
// unified cross-language comparison (see ml/compare.py).
#[derive(Serialize)]
struct ModelResult {
    model: String,
    load_ms: f64,
    train_ms: Option<f64>,
    infer_batch_ms: f64,
    infer_single_us: f64,
    accuracy: f64,
    native_accuracy: Option<f64>,
    native_label: Option<String>,
}

#[derive(Serialize)]
struct BenchOutput {
    language: String,
    dataset: String,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    results: Vec<ModelResult>,
}

fn load_json<T: serde::de::DeserializeOwned>(path: &str) -> Result<T> {
    let s = std::fs::read_to_string(path).with_context(|| format!("Failed to read {}", path))?;
    serde_json::from_str(&s).with_context(|| format!("Failed to parse {}", path))
}

fn load_csv(path: &str) -> Result<(Array2<f64>, Array1<usize>)> {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .with_context(|| format!("Failed to open {}", path))?;

    let min_cols = FEATURE_START + N_FEATURES;
    let mut features: Vec<f64> = Vec::new();
    let mut targets: Vec<usize> = Vec::new();

    for record in rdr.records() {
        let row = record.context("Failed to read row")?;
        if row.len() < min_cols {
            anyhow::bail!(
                "{}: row has {} columns, need at least {} (FEATURE_START={} + N_FEATURES={})",
                path,
                row.len(),
                min_cols,
                FEATURE_START,
                N_FEATURES
            );
        }

        let label = match row.get(TARGET_COL).unwrap_or("") {
            "moving" => 1usize,
            _ => 0usize,
        };
        targets.push(label);

        for i in FEATURE_START..FEATURE_START + N_FEATURES {
            // Match the Python (fillna(0.0)) and Go (NaN -> 0.0) loaders:
            // empty cells AND non-finite values (Rust parses "NaN"/"inf") map to 0.0.
            let val: f64 = row
                .get(i)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            features.push(val);
        }
    }

    let n_rows = targets.len();
    let feat_array = Array2::from_shape_vec((n_rows, N_FEATURES), features)
        .context("Failed to build feature array")?;
    let target_array = Array1::from_vec(targets);

    Ok((feat_array, target_array))
}

// Time batch + hardened single-row inference and compute accuracy for any
// per-row predictor (the exported tree or the exported forest).
fn bench_inference<F: Fn(&[f64]) -> usize>(
    rows: &[Vec<f64>],
    y_test: &[usize],
    predict: F,
) -> (f64, f64, f64) {
    let t0 = Instant::now();
    let preds: Vec<usize> = rows.iter().map(|r| predict(r)).collect();
    let batch_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let n_rows = rows.len();
    let mut sink = 0usize;
    let t0 = Instant::now();
    for i in 0..N_SINGLE_RUNS {
        let row = std::hint::black_box(&rows[i as usize % n_rows]);
        sink = sink.wrapping_add(predict(row));
    }
    std::hint::black_box(sink);
    let single_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / N_SINGLE_RUNS as f64;

    let correct = preds
        .iter()
        .zip(y_test.iter())
        .filter(|(p, t)| p == t)
        .count();
    let accuracy = correct as f64 / y_test.len() as f64 * 100.0;
    (batch_ms, single_us, accuracy)
}

fn main() -> Result<()> {
    println!("\n=== RFID Decision Tree / Random Forest Benchmark (Rust) ===");

    let t0 = Instant::now();
    let (x_train, y_train) = load_csv(TRAIN_PATH).context("Failed to load training data")?;
    let (x_test, y_test) = load_csv(TEST_PATH).context("Failed to load test data")?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let n_train = x_train.nrows();
    let n_test = x_test.nrows();
    println!(
        "Dataset: rfid_tags_detection ({} train / {} test, {} features)",
        n_train, n_test, N_FEATURES
    );

    // Raw test rows for the exported-model inference path, and a plain Vec of
    // targets for accuracy scoring, before linfa consumes the arrays.
    let x_test_rows: Vec<Vec<f64>> = x_test.rows().into_iter().map(|r| r.to_vec()).collect();
    let y_test_vec: Vec<usize> = y_test.to_vec();

    // ===================== Decision Tree =====================
    // linfa-native training + accuracy (its own CART tree), reported alongside.
    let train_dataset = Dataset::new(x_train, y_train);
    let test_dataset = Dataset::new(x_test, y_test);

    let t0 = Instant::now();
    let model = DecisionTree::params()
        .split_quality(SplitQuality::Gini)
        .fit(&train_dataset)
        .context("Failed to train model")?;
    let dt_train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let linfa_preds = model.predict(&test_dataset);
    let linfa_correct = linfa_preds
        .iter()
        .zip(y_test_vec.iter())
        .filter(|(p, t)| p == t)
        .count();
    let linfa_accuracy = linfa_correct as f64 / n_test as f64 * 100.0;

    // Inference + accuracy on the shared exported sklearn tree.
    let tree: TreeModel = load_json(MODEL_PATH)?;
    let (dt_batch_ms, dt_single_us, dt_accuracy) =
        bench_inference(&x_test_rows, &y_test_vec, |r| tree.predict(r));

    // ===================== Random Forest =====================
    // Inference-only on the shared exported sklearn forest (no native Rust RF:
    // linfa has none). Soft voting matches sklearn's predict.
    let forest: ForestModel = load_json(FOREST_PATH)?;
    let (rf_batch_ms, rf_single_us, rf_accuracy) =
        bench_inference(&x_test_rows, &y_test_vec, |r| forest.predict(r));

    // ===================== Report =====================
    println!("\n--- Decision Tree ---");
    println!("{:<25} {:>12}", "Metric", "Rust");
    println!("{}", "-".repeat(40));
    println!("{:<25} {:>10.1}ms", "Data loading", load_ms);
    println!("{:<25} {:>10.1}ms", "Training (linfa)", dt_train_ms);
    println!("{:<25} {:>10.1}ms", "Inference (batch)", dt_batch_ms);
    println!("{:<25} {:>10.2}μs", "Inference (single)", dt_single_us);
    println!(
        "{:<25} {:>10.2}%  (linfa: {:.2}%)",
        "Test accuracy", dt_accuracy, linfa_accuracy
    );

    println!("\n--- Random Forest ({} trees) ---", forest.trees.len());
    println!("{:<25} {:>12}", "Metric", "Rust");
    println!("{}", "-".repeat(40));
    println!("{:<25} {:>10.1}ms", "Data loading", load_ms);
    println!("{:<25} {:>12}", "Training", "n/a");
    println!("{:<25} {:>10.1}ms", "Inference (batch)", rf_batch_ms);
    println!("{:<25} {:>10.2}μs", "Inference (single)", rf_single_us);
    println!("{:<25} {:>10.2}%", "Test accuracy", rf_accuracy);

    // Machine-readable results for the unified cross-language comparison.
    let output = BenchOutput {
        language: "Rust".to_string(),
        dataset: "rfid_tags_detection".to_string(),
        n_train,
        n_test,
        n_features: N_FEATURES,
        results: vec![
            ModelResult {
                model: "Decision Tree".to_string(),
                load_ms,
                train_ms: Some(dt_train_ms),
                infer_batch_ms: dt_batch_ms,
                infer_single_us: dt_single_us,
                accuracy: dt_accuracy,
                native_accuracy: Some(linfa_accuracy),
                native_label: Some("linfa".to_string()),
            },
            ModelResult {
                model: "Random Forest".to_string(),
                load_ms,
                train_ms: None,
                infer_batch_ms: rf_batch_ms,
                infer_single_us: rf_single_us,
                accuracy: rf_accuracy,
                native_accuracy: None,
                native_label: None,
            },
        ],
    };
    if let Some(parent) = std::path::Path::new(RESULTS_PATH).parent() {
        std::fs::create_dir_all(parent).context("Failed to create results directory")?;
    }
    std::fs::write(RESULTS_PATH, serde_json::to_string_pretty(&output)?)
        .with_context(|| format!("Failed to write {}", RESULTS_PATH))?;
    println!("\nResults written to {}", RESULTS_PATH);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- argmax ---

    #[test]
    fn argmax_picks_largest() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0, 1.0, 1.0]), 0);
        assert_eq!(argmax(&[0.0, 0.0, 1.0]), 2);
    }

    #[test]
    fn argmax_single_element() {
        assert_eq!(argmax(&[42.0]), 0);
    }

    #[test]
    fn argmax_tie_picks_first() {
        assert_eq!(argmax(&[1.0, 1.0, 0.5]), 0);
    }

    // --- TreeModel::predict ---
    //
    // Minimal 3-node tree: root splits on feature[0] <= 0.5.
    //   Left leaf  (node 1): counts [2.0, 0.0] → class 0
    //   Right leaf (node 2): counts [0.0, 3.0] → class 1

    fn tiny_tree() -> TreeModel {
        serde_json::from_str(
            r#"{
            "children_left":  [1, -1, -1],
            "children_right": [2, -1, -1],
            "feature":    [0, -2, -2],
            "threshold":  [0.5, -2.0, -2.0],
            "values": [[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]]
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn tree_predict_left_branch() {
        // feature[0] = 0.0 ≤ 0.5 → left leaf → class 0
        assert_eq!(tiny_tree().predict(&[0.0, 99.0]), 0);
    }

    #[test]
    fn tree_predict_right_branch() {
        // feature[0] = 1.0 > 0.5 → right leaf → class 1
        assert_eq!(tiny_tree().predict(&[1.0, 99.0]), 1);
    }

    #[test]
    fn tree_predict_on_threshold_goes_left() {
        // sklearn uses ≤, so exactly on threshold → left branch
        assert_eq!(tiny_tree().predict(&[0.5, 0.0]), 0);
    }

    #[test]
    fn tree_predict_ignores_unused_features() {
        // Second feature is irrelevant for this tree
        assert_eq!(tiny_tree().predict(&[0.0, -999.0]), 0);
        assert_eq!(tiny_tree().predict(&[1.0, -999.0]), 1);
    }

    // --- ForestModel::predict ---

    fn forest_json(trees: &[(&str, &str)]) -> String {
        // Each tuple: (class0_counts, class1_counts) for a single-leaf tree
        let tree_strs: Vec<String> = trees
            .iter()
            .map(|(c0, c1)| {
                format!(
                    r#"{{
                    "children_left": [-1], "children_right": [-1],
                    "feature": [-2], "threshold": [-2.0],
                    "values": [[{}, {}]]
                }}"#,
                    c0, c1
                )
            })
            .collect();
        format!(r#"{{"n_classes": 2, "trees": [{}]}}"#, tree_strs.join(","))
    }

    #[test]
    fn forest_predict_unanimous_class1() {
        let f: ForestModel = serde_json::from_str(&forest_json(&[
            ("0.0", "1.0"),
            ("0.0", "1.0"),
            ("0.0", "1.0"),
        ]))
        .unwrap();
        assert_eq!(f.predict(&[0.0]), 1);
    }

    #[test]
    fn forest_predict_majority_wins() {
        // Two trees predict class 1, one predicts class 0
        let f: ForestModel = serde_json::from_str(&forest_json(&[
            ("0.0", "1.0"),
            ("0.0", "1.0"),
            ("1.0", "0.0"),
        ]))
        .unwrap();
        assert_eq!(f.predict(&[0.0]), 1);
    }

    #[test]
    fn forest_predict_tie_picks_class0() {
        // Soft vote tie: argmax returns lowest index
        let f: ForestModel =
            serde_json::from_str(&forest_json(&[("1.0", "0.0"), ("0.0", "1.0")])).unwrap();
        assert_eq!(f.predict(&[0.0]), 0);
    }

    #[test]
    fn forest_predict_matches_single_tree_on_trivial_input() {
        // A one-tree forest should agree with the tree directly
        let f: ForestModel = serde_json::from_str(&forest_json(&[("0.0", "5.0")])).unwrap();
        assert_eq!(f.predict(&[0.0]), 1);
    }

    // --- load_csv ---

    /// Write a valid CSV with the schema load_csv expects:
    /// 7 metadata columns (col 3 = label) then N_FEATURES feature columns.
    fn make_benchmark_csv(rows: &[(&str, &[f64])]) -> tempfile::NamedTempFile {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        // Header
        let mut header = vec![
            "run",
            "crossing_id",
            "EPC",
            "actual",
            "xstat",
            "xmoving",
            "keep_out",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        header.extend((0..N_FEATURES).map(|i| format!("f{i}")));
        writeln!(f, "{}", header.join(",")).unwrap();
        // Data rows
        for (label, feats) in rows {
            let meta = format!("1,1,TAG,{label},0,0,0");
            let feat_str = feats
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            writeln!(f, "{meta},{feat_str}").unwrap();
        }
        f
    }

    #[test]
    fn load_csv_maps_moving_to_1_and_other_to_0() {
        let feats = vec![0.0; N_FEATURES];
        let f = make_benchmark_csv(&[
            ("moving", &feats),
            ("stationary", &feats),
            ("other", &feats),
        ]);
        let (_, y) = load_csv(f.path().to_str().unwrap()).unwrap();
        assert_eq!(y[0], 1);
        assert_eq!(y[1], 0);
        assert_eq!(y[2], 0);
    }

    #[test]
    fn load_csv_output_shape() {
        let feats = vec![1.0; N_FEATURES];
        let f = make_benchmark_csv(&[
            ("moving", &feats),
            ("stationary", &feats),
            ("moving", &feats),
        ]);
        let (x, y) = load_csv(f.path().to_str().unwrap()).unwrap();
        assert_eq!(x.nrows(), 3);
        assert_eq!(x.ncols(), N_FEATURES);
        assert_eq!(y.len(), 3);
    }

    #[test]
    fn load_csv_reads_feature_values() {
        let mut feats = vec![0.0; N_FEATURES];
        feats[0] = 42.0;
        feats[N_FEATURES - 1] = 99.0;
        let f = make_benchmark_csv(&[("moving", &feats)]);
        let (x, _) = load_csv(f.path().to_str().unwrap()).unwrap();
        assert_eq!(x[[0, 0]], 42.0);
        assert_eq!(x[[0, N_FEATURES - 1]], 99.0);
    }

    #[test]
    fn load_csv_replaces_empty_cell_with_zero() {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let mut header = vec![
            "run",
            "crossing_id",
            "EPC",
            "actual",
            "xstat",
            "xmoving",
            "keep_out",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        header.extend((0..N_FEATURES).map(|i| format!("f{i}")));
        writeln!(f, "{}", header.join(",")).unwrap();
        // First feature cell is empty, rest are 1.0
        let feat_str = std::iter::once(String::new())
            .chain(std::iter::repeat("1.0".to_string()).take(N_FEATURES - 1))
            .collect::<Vec<_>>()
            .join(",");
        writeln!(f, "1,1,TAG,moving,0,0,0,{feat_str}").unwrap();
        let (x, _) = load_csv(f.path().to_str().unwrap()).unwrap();
        assert_eq!(x[[0, 0]], 0.0);
        assert_eq!(x[[0, 1]], 1.0);
    }

    #[test]
    fn load_csv_errors_on_too_few_columns() {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, "run,crossing_id,EPC,actual").unwrap();
        writeln!(f, "1,1,TAG,moving").unwrap();
        assert!(load_csv(f.path().to_str().unwrap()).is_err());
    }
}
