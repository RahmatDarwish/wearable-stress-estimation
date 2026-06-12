from pathlib import Path
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
SEQUENCE_LENGTH = 5
EPOCHS = 25
BATCH_SIZE = 8
TARGET_COLUMN = "label"
SESSION_COLUMN = "source_file"
POSITIVE_LABEL = "stress"

NON_FEATURE_COLUMNS = {
    "subject_id",
    "source_file",
    "window_start",
    "window_end",
    "label_code",
    "label",
    "label_ratio",
    "valid_ppg_ratio",
    "window_rows",
}

EDA_RAW_FEATURES = {
    "eda_mean",
    "eda_std",
    "eda_min",
    "eda_max",
    "eda_range",
    "eda_slope",
}


def set_random_seed() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)


def get_feature_columns(data: pd.DataFrame, use_normalized_eda: bool) -> list[str]:
    feature_columns = [
        column
        for column in data.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    if use_normalized_eda:
        feature_columns = [
            column
            for column in feature_columns
            if column not in EDA_RAW_FEATURES
        ]

    return feature_columns


def encode_labels(labels: pd.Series) -> np.ndarray:
    return (labels == POSITIVE_LABEL).astype(int).to_numpy()


def create_sequences(
    data: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    sequences = []
    labels = []

    for _, session_data in data.groupby(SESSION_COLUMN):
        session_data = session_data.sort_values("window_start")
        x_session = session_data[feature_columns].to_numpy(dtype=np.float32)
        y_session = encode_labels(session_data[TARGET_COLUMN])

        for start in range(0, len(session_data) - sequence_length + 1):
            end = start + sequence_length
            sequence_labels = y_session[start:end]

            if len(np.unique(sequence_labels)) != 1:
                continue

            sequences.append(x_session[start:end])
            labels.append(sequence_labels[-1])

    if not sequences:
        return (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def build_lstm_model(input_shape: tuple[int, int]) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.LSTM(16),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def prepare_train_test(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_data = train_data.copy()
    test_data = test_data.copy()

    train_data[feature_columns] = imputer.fit_transform(train_data[feature_columns])
    test_data[feature_columns] = imputer.transform(test_data[feature_columns])

    train_data[feature_columns] = scaler.fit_transform(train_data[feature_columns])
    test_data[feature_columns] = scaler.transform(test_data[feature_columns])

    x_train, y_train = create_sequences(train_data, feature_columns, SEQUENCE_LENGTH)
    x_test, y_test = create_sequences(test_data, feature_columns, SEQUENCE_LENGTH)

    return x_train, y_train, x_test, y_test


def evaluate_leave_one_session_out(
    data: pd.DataFrame,
    experiment_name: str,
    use_normalized_eda: bool,
) -> pd.DataFrame:
    feature_columns = get_feature_columns(data, use_normalized_eda)
    sessions = sorted(data[SESSION_COLUMN].unique())
    results = []

    for test_session in sessions:
        set_random_seed()

        train_data = data[data[SESSION_COLUMN] != test_session]
        test_data = data[data[SESSION_COLUMN] == test_session]

        if train_data[TARGET_COLUMN].nunique() < 2:
            continue

        x_train, y_train, x_test, y_test = prepare_train_test(
            train_data,
            test_data,
            feature_columns,
        )

        if len(x_train) == 0 or len(x_test) == 0:
            continue

        model = build_lstm_model((SEQUENCE_LENGTH, len(feature_columns)))
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=4,
            restore_best_weights=True,
        )

        model.fit(
            x_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=0,
        )

        probabilities = model.predict(x_test, verbose=0).ravel()
        predictions = (probabilities >= 0.5).astype(int)

        results.append(
            {
                "model": "lstm",
                "experiment": experiment_name,
                "test_session": test_session,
                "train_sequences": len(x_train),
                "test_sequences": len(x_test),
                "true_label": ",".join(sorted(test_data[TARGET_COLUMN].unique())),
                "predicted_stress_sequences": int((predictions == 1).sum()),
                "predicted_no_stress_sequences": int((predictions == 0).sum()),
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
            }
        )

    return pd.DataFrame(results)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics
        .groupby(["experiment", "model"])[["accuracy", "precision", "recall", "f1"]]
        .mean()
        .sort_values("f1", ascending=False)
        .reset_index()
    )


def main() -> None:
    set_random_seed()

    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "prototype_features.csv"
    metrics_path = ml_root / "data" / "processed" / "prototype_lstm_metrics.csv"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Prototype feature file not found: {feature_path}. "
            "Run ml/src/extract_prototype_features.py first."
        )

    data = pd.read_csv(feature_path)

    metrics = pd.concat(
        [
            evaluate_leave_one_session_out(
                data,
                experiment_name="all_features",
                use_normalized_eda=False,
            ),
            evaluate_leave_one_session_out(
                data,
                experiment_name="normalized_eda",
                use_normalized_eda=True,
            ),
        ],
        ignore_index=True,
    )

    summary = summarize_metrics(metrics)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)

    print("Leave-one-session-out prototype LSTM metrics:")
    print(summary.to_string(index=False))
    print("\nSaved per-session prototype LSTM metrics to:")
    print(metrics_path)
    print("\nSequences by session:")
    print(
        metrics[
            [
                "experiment",
                "test_session",
                "true_label",
                "test_sequences",
                "predicted_stress_sequences",
                "predicted_no_stress_sequences",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
