from pathlib import Path
import pickle
import pandas as pd
import numpy as np

from load_sensor_data import load_sensor_csv, load_acc_csv


WINDOW_SIZE_SECONDS = 30
LABEL_SAMPLE_RATE = 700
MIN_LABEL_RATIO = 0.8

WESAD_WRIST_SAMPLE_RATES = {
    "ACC": 32,
    "BVP": 64,
    "EDA": 4,
    "TEMP": 4,
}

WESAD_TARGET_LABELS = {
    1: "no_stress",
    2: "stress",
}


def calculate_slope(values: pd.Series) -> float:
    values = values.dropna()

    if len(values) < 2:
        return 0.0

    x = np.arange(len(values))
    slope = np.polyfit(x, values, 1)[0]

    return float(slope)


def extract_basic_features(df: pd.DataFrame, value_column: str, prefix: str) -> dict:
    values = df[value_column].dropna()

    if len(values) == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_range": np.nan,
            f"{prefix}_slope": np.nan,
        }

    return {
        f"{prefix}_mean": values.mean(),
        f"{prefix}_std": values.std(),
        f"{prefix}_min": values.min(),
        f"{prefix}_max": values.max(),
        f"{prefix}_range": values.max() - values.min(),
        f"{prefix}_slope": calculate_slope(values),
    }


def add_acc_magnitude(acc: pd.DataFrame) -> pd.DataFrame:
    acc = acc.copy()

    acc["acc_magnitude"] = np.sqrt(
        acc["acc_x_g"] ** 2 +
        acc["acc_y_g"] ** 2 +
        acc["acc_z_g"] ** 2
    )

    return acc


def get_window(df: pd.DataFrame, start_time: float, end_time: float) -> pd.DataFrame:
    return df[
        (df["time_seconds"] >= start_time) &
        (df["time_seconds"] < end_time)
    ]


def extract_features_for_subject(subject_path: Path) -> pd.DataFrame:
    eda = load_sensor_csv(subject_path / "EDA.csv", ["eda"])
    temp = load_sensor_csv(subject_path / "TEMP.csv", ["temperature"])
    bvp = load_sensor_csv(subject_path / "BVP.csv", ["bvp"])
    hr = load_sensor_csv(subject_path / "HR.csv", ["heart_rate"])
    acc = load_acc_csv(subject_path / "ACC.csv")
    acc = add_acc_magnitude(acc)

    temp = temp[
        (temp["temperature"] >= 20) &
        (temp["temperature"] <= 45)
    ]

    max_time = min(
        eda["time_seconds"].max(),
        temp["time_seconds"].max(),
        bvp["time_seconds"].max(),
        hr["time_seconds"].max(),
        acc["time_seconds"].max(),
    )

    feature_rows = []

    start = 0

    while start + WINDOW_SIZE_SECONDS <= max_time:
        end = start + WINDOW_SIZE_SECONDS

        eda_window = get_window(eda, start, end)
        temp_window = get_window(temp, start, end)
        bvp_window = get_window(bvp, start, end)
        hr_window = get_window(hr, start, end)
        acc_window = get_window(acc, start, end)

        row = {
            "window_start": start,
            "window_end": end,
        }

        row.update(extract_basic_features(eda_window, "eda", "eda"))
        row.update(extract_basic_features(temp_window, "temperature", "temp"))
        row.update(extract_basic_features(bvp_window, "bvp", "bvp"))
        row.update(extract_basic_features(hr_window, "heart_rate", "hr"))
        row.update(extract_basic_features(acc_window, "acc_magnitude", "acc"))

        feature_rows.append(row)

        start += WINDOW_SIZE_SECONDS

    return pd.DataFrame(feature_rows)


def make_signal_frame(values: np.ndarray, columns: list[str], sample_rate: int) -> pd.DataFrame:
    data = pd.DataFrame(values, columns=columns)
    data["time_seconds"] = data.index / sample_rate
    return data


def get_window_label(labels: np.ndarray, start_time: float, end_time: float) -> tuple[int, str, float] | None:
    start_index = int(start_time * LABEL_SAMPLE_RATE)
    end_index = int(end_time * LABEL_SAMPLE_RATE)
    window_labels = labels[start_index:end_index]

    if len(window_labels) == 0:
        return None

    target_mask = np.isin(window_labels, list(WESAD_TARGET_LABELS.keys()))
    target_labels = window_labels[target_mask]

    if len(target_labels) == 0:
        return None

    values, counts = np.unique(target_labels, return_counts=True)
    majority_index = int(np.argmax(counts))
    label_code = int(values[majority_index])
    label_ratio = float(counts[majority_index] / len(window_labels))

    if label_ratio < MIN_LABEL_RATIO:
        return None

    return label_code, WESAD_TARGET_LABELS[label_code], label_ratio


def extract_features_for_wesad_subject(pkl_path: Path) -> pd.DataFrame:
    with open(pkl_path, "rb") as file:
        data = pickle.load(file, encoding="latin1")

    subject_id = str(data.get("subject", pkl_path.stem))
    wrist = data["signal"]["wrist"]
    labels = data["label"]

    eda = make_signal_frame(wrist["EDA"], ["eda"], WESAD_WRIST_SAMPLE_RATES["EDA"])
    temp = make_signal_frame(wrist["TEMP"], ["temperature"], WESAD_WRIST_SAMPLE_RATES["TEMP"])
    bvp = make_signal_frame(wrist["BVP"], ["bvp"], WESAD_WRIST_SAMPLE_RATES["BVP"])
    acc = make_signal_frame(
        wrist["ACC"],
        ["acc_x_g", "acc_y_g", "acc_z_g"],
        WESAD_WRIST_SAMPLE_RATES["ACC"],
    )
    acc[["acc_x_g", "acc_y_g", "acc_z_g"]] = acc[["acc_x_g", "acc_y_g", "acc_z_g"]] / 64
    acc = add_acc_magnitude(acc)

    temp = temp[
        (temp["temperature"] >= 20) &
        (temp["temperature"] <= 45)
    ]

    max_time = min(
        len(labels) / LABEL_SAMPLE_RATE,
        eda["time_seconds"].max(),
        temp["time_seconds"].max(),
        bvp["time_seconds"].max(),
        acc["time_seconds"].max(),
    )

    feature_rows = []
    start = 0

    while start + WINDOW_SIZE_SECONDS <= max_time:
        end = start + WINDOW_SIZE_SECONDS
        label = get_window_label(labels, start, end)

        if label is None:
            start += WINDOW_SIZE_SECONDS
            continue

        label_code, label_name, label_ratio = label

        eda_window = get_window(eda, start, end)
        temp_window = get_window(temp, start, end)
        bvp_window = get_window(bvp, start, end)
        acc_window = get_window(acc, start, end)

        row = {
            "subject_id": subject_id,
            "window_start": start,
            "window_end": end,
            "label_code": label_code,
            "label": label_name,
            "label_ratio": label_ratio,
        }

        row.update(extract_basic_features(eda_window, "eda", "eda"))
        row.update(extract_basic_features(temp_window, "temperature", "temp"))
        row.update(extract_basic_features(bvp_window, "bvp", "bvp"))
        row.update(extract_basic_features(acc_window, "acc_magnitude", "acc"))

        feature_rows.append(row)
        start += WINDOW_SIZE_SECONDS

    return pd.DataFrame(feature_rows)


def extract_features_for_wesad_dataset(wesad_path: Path) -> pd.DataFrame:
    pkl_files = sorted(wesad_path.glob("S*/S*.pkl"))

    if not pkl_files:
        raise FileNotFoundError(f"No WESAD .pkl files found in {wesad_path}")

    subject_features = []

    for pkl_file in pkl_files:
        features = extract_features_for_wesad_subject(pkl_file)
        print(f"{pkl_file.parent.name}: {features.shape[0]} labeled windows")
        subject_features.append(features)

    return pd.concat(subject_features, ignore_index=True)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    default_wesad_path = repo_root.parent / "WESAD"

    features = extract_features_for_wesad_dataset(default_wesad_path)

    print(features.head())
    print("\nShape:", features.shape)
    print("\nLabel counts:")
    print(features["label"].value_counts())

    output_path = repo_root / "ml" / "data" / "processed"
    output_path.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_path / "wesad_features.csv", index=False)

    print("\nSaved features to:")
    print(output_path / "wesad_features.csv")
