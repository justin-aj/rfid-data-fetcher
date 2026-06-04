import pandas as pd
import pytest
from feature_engineer import engineer_features, load_raw, FEATURE_COLS, RAW_COLS


def raw(**overrides):
    """Minimal single-session raw DataFrame with sensible defaults."""
    base = {
        "tag_id":     ["TAG1", "TAG1", "TAG2"],
        "timestamp":  ["2019-01-01 10:00:00", "2019-01-01 10:00:01", "2019-01-01 10:00:00"],
        "antenna":    [0, 0, 1],
        "read_count": [1, 2, 1],
        "rssi":       [100.0, 200.0, 150.0],
        "label":      [3, 3, 0],
        "session":    ["s.csv", "s.csv", "s.csv"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


# --- row count ---

def test_two_tags_produce_two_rows():
    assert len(engineer_features(raw())) == 2


def test_same_tag_across_two_sessions_produces_two_rows():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00", "2019-01-01 11:00:00"],
        "antenna":    [0, 0],
        "read_count": [1, 1],
        "rssi":       [100.0, 200.0],
        "label":      [1, 0],
        "session":    ["session_a.csv", "session_b.csv"],
    })
    assert len(engineer_features(df)) == 2


# --- empty / null tag_id filtering ---

def test_empty_string_tag_id_dropped():
    df = raw(
        tag_id=["TAG1", "", "TAG1", "TAG1"],
        timestamp=["2019-01-01 10:00:00"] * 4,
        antenna=[0, 0, 0, 0],
        read_count=[1, 1, 1, 1],
        rssi=[100.0, 999.0, 120.0, 130.0],
        label=[1, 1, 1, 1],
        session=["s.csv"] * 4,
    )
    result = engineer_features(df)
    assert len(result) == 1


def test_nan_tag_id_dropped():
    df = raw(
        tag_id=["TAG1", None, "TAG1"],
        timestamp=["2019-01-01 10:00:00"] * 3,
        antenna=[0, 0, 0],
        read_count=[1, 1, 1],
        rssi=[100.0, 999.0, 120.0],
        label=[1, 1, 1],
        session=["s.csv"] * 3,
    )
    result = engineer_features(df)
    assert len(result) == 1


# --- RSSI statistics ---

def test_mean_rssi():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 3,
        "antenna":    [0, 0, 0],
        "read_count": [1, 1, 1],
        "rssi":       [100.0, 200.0, 300.0],
        "label":      [1] * 3,
        "session":    ["s.csv"] * 3,
    })
    row = engineer_features(df).iloc[0]
    assert row["mean_rssi"] == pytest.approx(200.0)


def test_max_min_rssi_range():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00", "2019-01-01 10:00:01"],
        "antenna":    [0, 0],
        "read_count": [1, 1],
        "rssi":       [50.0, 150.0],
        "label":      [1, 1],
        "session":    ["s.csv", "s.csv"],
    })
    row = engineer_features(df).iloc[0]
    assert row["max_rssi"] == pytest.approx(150.0)
    assert row["min_rssi"] == pytest.approx(50.0)
    assert row["rssi_range"] == pytest.approx(100.0)


# --- read counts ---

def test_n_reads_counts_events_not_read_count_sum():
    """n_reads = number of scan-event rows; read_count_sum = sum of the read_count column."""
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 3,
        "antenna":    [0, 0, 0],
        "read_count": [5, 5, 5],
        "rssi":       [100.0] * 3,
        "label":      [1] * 3,
        "session":    ["s.csv"] * 3,
    })
    row = engineer_features(df).iloc[0]
    assert row["n_reads"] == 3
    assert row["read_count_sum"] == 15


# --- duration ---

def test_duration_s():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00", "2019-01-01 10:00:05"],
        "antenna":    [0, 0],
        "read_count": [1, 1],
        "rssi":       [100.0, 100.0],
        "label":      [1, 1],
        "session":    ["s.csv", "s.csv"],
    })
    row = engineer_features(df).iloc[0]
    assert row["duration_s"] == pytest.approx(5.0)


def test_duration_s_single_read_is_zero():
    df = pd.DataFrame({
        "tag_id":     ["T1"],
        "timestamp":  ["2019-01-01 10:00:00"],
        "antenna":    [0],
        "read_count": [1],
        "rssi":       [100.0],
        "label":      [1],
        "session":    ["s.csv"],
    })
    row = engineer_features(df).iloc[0]
    assert row["duration_s"] == pytest.approx(0.0)


# --- per-antenna RSSI ---

def test_per_antenna_rssi_values():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 3,
        "antenna":    [0, 0, 1],
        "read_count": [1, 1, 1],
        "rssi":       [100.0, 200.0, 50.0],
        "label":      [1] * 3,
        "session":    ["s.csv"] * 3,
    })
    row = engineer_features(df).iloc[0]
    assert row["rssi_ant0"] == pytest.approx(150.0)  # mean of 100, 200
    assert row["rssi_ant1"] == pytest.approx(50.0)


def test_missing_antenna_is_zero():
    """A tag only seen by antenna 0 should have rssi_ant1 == 0."""
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00", "2019-01-01 10:00:01"],
        "antenna":    [0, 0],
        "read_count": [1, 1],
        "rssi":       [100.0, 200.0],
        "label":      [0, 0],
        "session":    ["s.csv", "s.csv"],
    })
    row = engineer_features(df).iloc[0]
    assert row["rssi_ant1"] == pytest.approx(0.0)


# --- label ---

def test_label_majority_vote():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 3,
        "antenna":    [0, 0, 0],
        "read_count": [1, 1, 1],
        "rssi":       [100.0] * 3,
        "label":      [0, 1, 1],  # majority is 1
        "session":    ["s.csv"] * 3,
    })
    row = engineer_features(df).iloc[0]
    assert row["label"] == 1


# --- output schema ---

def test_all_feature_cols_present():
    result = engineer_features(raw())
    for col in FEATURE_COLS:
        assert col in result.columns, f"Missing column: {col}"


# --- n_antennas ---

def test_n_antennas_two_distinct_antennas():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 3,
        "antenna":    [0, 1, 0],
        "read_count": [1, 1, 1],
        "rssi":       [100.0, 200.0, 150.0],
        "label":      [1] * 3,
        "session":    ["s.csv"] * 3,
    })
    assert engineer_features(df).iloc[0]["n_antennas"] == 2


def test_n_antennas_single_antenna():
    df = pd.DataFrame({
        "tag_id":     ["T1", "T1"],
        "timestamp":  ["2019-01-01 10:00:00"] * 2,
        "antenna":    [0, 0],
        "read_count": [1, 1],
        "rssi":       [100.0, 200.0],
        "label":      [0, 0],
        "session":    ["s.csv"] * 2,
    })
    assert engineer_features(df).iloc[0]["n_antennas"] == 1


# --- load_raw ---

def csv_row(tag="TAG1", ts="2019-01-01 10:00:00", ant=0, rc=1, rssi=100.0, label=1):
    return f"{tag},{ts},{ant},{rc},{rssi},{label}\n"


def test_load_raw_concatenates_all_csv_files(tmp_path):
    (tmp_path / "a.csv").write_text(csv_row("T1") + csv_row("T2"))
    (tmp_path / "b.csv").write_text(csv_row("T3"))
    result = load_raw(str(tmp_path))
    assert len(result) == 3


def test_load_raw_assigns_raw_col_names(tmp_path):
    (tmp_path / "s.csv").write_text(csv_row("MYTAG", label=3))
    result = load_raw(str(tmp_path))
    assert list(result.columns[:6]) == list(RAW_COLS)
    assert result.iloc[0]["tag_id"] == "MYTAG"
    assert result.iloc[0]["label"] == 3


def test_load_raw_sets_session_to_filename(tmp_path):
    (tmp_path / "session_abc.csv").write_text(csv_row())
    result = load_raw(str(tmp_path))
    assert result.iloc[0]["session"] == "session_abc.csv"


def test_load_raw_files_loaded_in_sorted_order(tmp_path):
    (tmp_path / "z.csv").write_text(csv_row("Z"))
    (tmp_path / "a.csv").write_text(csv_row("A"))
    result = load_raw(str(tmp_path))
    # sorted order: a.csv first, z.csv second
    assert result.iloc[0]["tag_id"] == "A"
    assert result.iloc[1]["tag_id"] == "Z"
