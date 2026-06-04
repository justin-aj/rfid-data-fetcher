# Unified Benchmark Comparison

## rfid_tags_detection (pre-engineered features, cross-language)

**Dataset:** rfid_tags_detection — 23518 train / 5880 test, 183 features  
**Languages:** Python, Rust, Go

| Model | Language | Load (ms) | Train (ms) | Batch (ms) | Single (us) | Accuracy | Native |
|---|---|---|---|---|---|---|---|
| Decision Tree | Python | 125.9 | 358.7 | 1.1 | 22.96 | 98.84% | — |
| Decision Tree | Rust | 89.4 | 2971.1 | 0.6 | 0.02 | 98.84% | 95.82% (linfa) |
| Decision Tree | Go | 182.2 | 12499.0 | 0.2 | 0.03 | 98.84% | 98.91% (golearn) |
| Random Forest | Python | 125.9 | 1749.2 | 32.1 | 1434.64 | 99.32% | — |
| Random Forest | Rust | 89.4 | n/a | 47.8 | 7.62 | 99.32% | — |
| Random Forest | Go | 182.2 | n/a | 43.9 | 6.70 | 99.32% | — |

_Native = each language's own library model (sklearn is the reference, so it has none); Random Forest is inference-only on the shared exported sklearn forest, hence n/a training for Rust/Go._

_Single (us) sample counts differ by language: Python uses 20k iterations (DT) / 2k (RF) to keep wall time reasonable; Rust and Go use 1M. Python timings are less statistically stable._

## Raw Dataset Benchmarks (feature engineering + classification, Python)

- **rfid_reading_dataset**: 53,067 raw reads → 1,030 feature rows, 11 features, feat-eng: 43ms  
- **rfid_customer_behavior**: 19,252 raw reads → 117 feature rows, 11 features, feat-eng: 14ms  

| Dataset | Model | FeatEng (ms) | Train (ms) | Batch (ms) | Single (us) | Accuracy |
|---|---|---|---|---|---|---|
| reading_dataset | Decision Tree | 43.2 | 2.7 | 0.1 | 22.17 | 84.95% |
| reading_dataset | Random Forest | 43.2 | 67.7 | 2.4 | 1415.33 | 88.35% |
| customer_behavior | Decision Tree | 13.5 | 0.3 | 0.0 | 25.39 | 100.00% |
| customer_behavior | Random Forest | 13.5 | 27.1 | 1.5 | 1429.10 | 91.67% |

_FeatEng (ms) = time to aggregate raw reads into one feature row per tag per session. These datasets are Python-only (no cross-language inference path)._
