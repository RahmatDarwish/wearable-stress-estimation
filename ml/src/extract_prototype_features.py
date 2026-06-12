from pathlib import Path

import numpy as np
import pandas as pd

from extract_features import WINDOW_SIZE_SECONDS, extract_basic_features, get_window


MIN_ROWS_PER_WINDOW = 10
MIN_VALID_PPG_RATIO = 0.8
MIN_VALID_PPG_VALUE = 50000

LABEL_MAP = {
    "baseline": ("no_stress", 1),
    "stress": ("stress", 2),
}

REQUIRED_COLUMNS = {
    "timestamp",
    "session_id",
    "label",
    "gsr_raw",
    "skin_temp_c",
    "red",
    "ir",
    "acc_x",
    "acc_y",
    "acc_z",
}


def add_time_seconds(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    start_time = data["timestamp"].min()
    data["time_seconds"] = (data["timestamp"] - start_time).dt.total_seconds()
    return data


def clean_prototype_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    numeric_columns = [
        "gsr_raw",
        "gsr_change_percent",
        "skin_temp_c",
        "heart_rate",
        "red",
        "ir",
        "acc_x",
        "acc_y",
        "acc_z",
    ]

    for column in numeric_columns:
        if column not in data.columns:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data[
        (data["skin_temp_c"] >= 20) &
        (data["skin_temp_c"] <= 45)
    ]

    data["valid_ppg"] = (
        (data["red"] >= MIN_VALID_PPG_VALUE) &
        (data["ir"] >= MIN_VALID_PPG_VALUE)
    )

    data["acc_magnitude"] = np.sqrt(
        data["acc_x"] ** 2 +
        data["acc_y"] ** 2 +
        data["acc_z"] ** 2
    )

    return data


def get_session_label(data: pd.DataFrame) -> tuple[str, int]:
    labels = data["label"].dropna().unique()

    if len(labels) != 1:
        raise ValueError(f"Expected exactly one label per session, got: {labels}")

    raw_label = str(labels[0])

    if raw_label not in LABEL_MAP:
        raise ValueError(f"Unsupported prototype label: {raw_label}")

    return LABEL_MAP[raw_label]


def extract_features_for_prototype_session(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)

    missing_columns = REQUIRED_COLUMNS - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = add_time_seconds(data)
    data = clean_prototype_data(data)

    label_name, label_code = get_session_label(data)
    session_id = str(data["session_id"].iloc[0])

    max_time = data["time_seconds"].max()
    feature_rows = []
    start = 0

    while start + WINDOW_SIZE_SECONDS <= max_time:
        end = start + WINDOW_SIZE_SECONDS
        window = get_window(data, start, end)

        if len(window) < MIN_ROWS_PER_WINDOW:
            start += WINDOW_SIZE_SECONDS
            continue

        valid_ppg_ratio = float(window["valid_ppg"].mean())

        if valid_ppg_ratio < MIN_VALID_PPG_RATIO:
            start += WINDOW_SIZE_SECONDS
            continue

        ppg_window = window[window["valid_ppg"]]

        row = {
            "subject_id": session_id,
            "source_file": csv_path.name,
            "window_start": start,
            "window_end": end,
            "label_code": label_code,
            "label": label_name,
            "label_ratio": 1.0,
            "valid_ppg_ratio": valid_ppg_ratio,
            "window_rows": len(window),
        }

        row.update(extract_basic_features(window, "gsr_raw", "eda"))
        row.update(extract_basic_features(window, "gsr_change_percent", "eda_change"))
        row.update(extract_basic_features(window, "skin_temp_c", "temp"))
        row.update(extract_basic_features(window, "heart_rate", "hr"))
        row.update(extract_basic_features(ppg_window, "ir", "bvp"))
        row.update(extract_basic_features(window, "acc_magnitude", "acc"))

        feature_rows.append(row)
        start += WINDOW_SIZE_SECONDS

    return pd.DataFrame(feature_rows)


def extract_features_for_prototype_dataset(raw_data_path: Path) -> pd.DataFrame:
    csv_files = sorted(raw_data_path.glob("session_*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No prototype session CSV files found in {raw_data_path}")

    session_features = []

    for csv_file in csv_files:
        try:
            features = extract_features_for_prototype_session(csv_file)
        except ValueError as error:
            print(f"Skipping {csv_file.name}: {error}")
            continue

        print(f"{csv_file.name}: {features.shape[0]} windows")

        if not features.empty:
            session_features.append(features)

    if not session_features:
        raise ValueError("No prototype feature windows were extracted.")

    return pd.concat(session_features, ignore_index=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    raw_data_path = repo_root / "python_app" / "data" / "raw"
    output_path = repo_root / "ml" / "data" / "processed" / "prototype_features.csv"

    features = extract_features_for_prototype_dataset(raw_data_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    print("\nSaved prototype features to:")
    print(output_path)
    print("\nShape:", features.shape)
    print("\nLabel counts:")
    print(features["label"].value_counts())


if __name__ == "__main__":
    main()
