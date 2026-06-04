# RFID + ML Project Context

## Background

This project explores applying Machine Learning to RFID reader data. The conversation that led to this project covered:

- Programming language comparisons (Go, Rust, C, Python)
- TinyML and edge device ML
- RFID hardware fundamentals
- Dataset discovery and collection

---

## Hardware Used in Datasets

### RFID Tag — Alien ALN-9662 (Higgs-3)
- Type: Passive UHF adhesive label (sticker)
- Size: 70 x 19 mm
- Frequency: 840–960 MHz
- Protocol: EPC Class 1 Gen 2 / ISO 18000-6C
- Memory: 800 bits (~100 bytes) total
  - 96-bit EPC (the ID, extensible to 480-bit)
  - 512-bit user memory
  - 64-bit unique TID
- Power: None — fully passive, powered by reader's radio waves
- Read/write cycles: 100,000
- Operating temp: -25°C to +50°C

### RFID Reader — Alien ALR-9900+
- Type: Fixed enterprise UHF RFID reader
- Frequency: 902–928 MHz
- Antenna ports: Up to 4 external antennas
- Tag cache: 2,500 records (non-volatile), 6,000 in autonomous mode
- Connectivity: Ethernet, USB, RS-232
- Protocol: EPC Gen 2
- No CPU/RAM — not capable of running ML on device
- ML must run on a connected computer (Raspberry Pi, laptop, server)

---

## System Architecture

```
ALN-9662 sticker tags (on product boxes / assets)
        ↓ radio signal (UHF 902–928 MHz)
ALR-9900+ reader (fixed at gate / shelf)
        ↓ Ethernet
Laptop / Edge Computer (ML runs here)
        ↓
Decision / Prediction
```

---

## Datasets

All three datasets were collected using the same hardware:
- Reader: Alien ALR-9900+
- Tags: Alien H3 model 9662
- Antenna: ALR-9610-AL linear, 5.90 dBi gain

### Dataset 1 — rfid_reading_dataset
- **Source:** Academic research by Ganjar Alfian et al.
- **Paper:** Food Control journal (2020) — Improving efficiency of RFID-based traceability system for perishable food
- **Location:** `rfid_datasets/rfid_reading_dataset/`
- **Rows:** 52,977 across 86 CSV files
- **Environment:** Real warehouse gate
- **Purpose:** Track perishable food moving in/out of warehouse

**Columns:**
| Column | Description |
|---|---|
| `tag_id` | EPC code of the RFID tag |
| `timestamp` | Exact scan time |
| `antenna` | Which antenna read the tag |
| `read_count` | Number of times read |
| `rssi` | Signal strength |
| `label` | Direction (0=static, 3=entering/exiting) |

---

### Dataset 2 — rfid_tags_detection
- **Source:** Corentin Bouton — EMSE (École des Mines de Saint-Étienne, France)
- **Location:** `rfid_datasets/rfid_tags_detection/`
- **Rows:** 23,518 train / 5,880 test (already split)
- **Environment:** Controlled lab experiment
- **Purpose:** Classify tags as stationary or moving
- **ML results:** Random Forest 99% accuracy, Neural Network 98.98% accuracy

**Key Columns:**
| Column | Description |
|---|---|
| `EPC` | Unique tag ID |
| `actual` | Target label — `moving` or `stationary` |
| `xstat` | Position of stationary tag |
| `xmoving` | Speed/position of moving tag |
| `keep_out` | Keep-out zone distance |
| `max_[time]_[antenna]` | Max RSSI per antenna per time window (183 feature columns) |
| `max_window_Dainaout` | Final aggregated output feature |

Also includes pre-built Jupyter notebooks:
- `classic_ML.ipynb` — SVM and Random Forest
- `neural_network.ipynb` — Neural Network
- `data_visualization.ipynb` — Data analysis

---

### Dataset 3 — rfid_customer_behavior
- **Source:** Same research group as Dataset 1 (Ganjar Alfian et al.)
- **Paper:** Information journal (2023) — Customer Shopping Behavior Analysis Using RFID and ML
- **Location:** `rfid_datasets/rfid_customer_behavior/`
- **Rows:** 19,209 across 86 CSV files
- **Environment:** Retail store lab simulation
- **Purpose:** Detect customer shopping behavior

**Columns (same structure as Dataset 1):**
| Column | Description |
|---|---|
| `tag_id` | EPC code of the RFID tag |
| `timestamp` | Exact scan time |
| `antenna` | Which antenna read the tag |
| `read_count` | Number of times read |
| `rssi` | Signal strength |
| `label` | Behavior (0=no action, 1=browsing) |

---

## Dataset Compatibility

| | Dataset 1 | Dataset 2 | Dataset 3 |
|---|---|---|---|
| Same hardware | Yes | Different | Yes |
| Same columns | Yes | No (190 cols) | Yes |
| Can be merged | Yes (with Dataset 3) | No | Yes (with Dataset 1) |
| Ready for ML | Needs feature engineering | Yes | Needs feature engineering |

Datasets 1 and 3 can be merged directly — same hardware, same column structure, same research group.

---

## ML Applications on RFID Data

1. **Anomaly detection** — unusual tag movement patterns
2. **Clone/fraud detection** — signal fingerprinting
3. **Direction detection** — entering vs exiting
4. **Movement classification** — moving vs stationary
5. **Customer behavior** — browsing vs no action
6. **Inventory tracking** — product location and movement
7. **Predictive maintenance** — reader health monitoring

---

## Key Technical Notes

- The RFID tag stores only ~100 bytes — just an ID, no compute
- The reader has no CPU/RAM for ML — it only caches up to 6,000 records
- All ML in these studies ran on a separate connected computer
- RSSI (signal strength) is the primary ML feature across all datasets
- Each CSV file = one scanning session (named by timestamp)
- No memory/compute specs were published for the research computers used

---

## Language Stack Discussion

| Layer | Language | Purpose |
|---|---|---|
| Bare metal / microcontroller | C, C++, Rust | Hardware control, real-time |
| Edge gateway | Go | Networking, data routing |
| ML training | Python | Model development |
| ML inference (edge) | C, C++, Rust, TFLite | TinyML deployment |
| Cloud backend | Python, Go, Java | Heavy ML, storage, analytics |

---

## Data Fetcher

Rust program to download all datasets:
- Location: `src/main.rs`
- Downloads from GitHub as ZIP, extracts, removes ZIP
- Re-run safe — skips already downloaded datasets
- Run with: `~/.cargo/bin/cargo run`

---

## ML Benchmark Suite

Cross-language Decision Tree + Random Forest benchmark on `rfid_tags_detection`,
comparing Python, Rust, and Go. All three walk the *same* exported scikit-learn
model (`ml/tree_model.json`, `ml/forest_model.json`), so accuracy is identical
per model; each prints load/train/inference timings + accuracy.

- Python: `ml/benchmark.py` (trains both models, exports the shared model JSONs)
- Rust:   `src/bin/ml_benchmark.rs` (run with `cargo run --release --bin ml_benchmark`)
- Go:     `ml/go/main.go` (run with `go run .` from `ml/go/`)

Each benchmark writes machine-readable results to `ml/results/<lang>.json`.

### Run everything

```
./ml/run_all.sh
```

Runs all three benchmarks then `ml/compare.py`, which merges the per-language
JSONs into a unified table and writes `ml/results/comparison.md`. The script
prepends `~/.cargo/bin` and `/usr/local/go/bin` to `PATH` so `cargo`/`go`
resolve; override the interpreter with `PYTHON=... ./ml/run_all.sh`.

Python deps live in `ml/.venv` (`scikit-learn`, `pandas`, `numpy`). To run the
comparison alone after the benchmarks: `ml/.venv/bin/python ml/compare.py`.
