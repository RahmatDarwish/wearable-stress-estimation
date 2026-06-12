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
BATCH_SIZE = 16
TARGET_COLUMN = "label"
SUBJECT_COLUMN = "subject_id"
POSITIVE_LABEL = "stress"

NON_FEATURE_COLUMNS = {
    "subject_id",
    "window_start",
    "window_end",
    "label_code",
    "label",
    "label_ratio",
}


def set_random_seed() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)


def get_project_paths() -> tuple[Path, Path, Path]:
    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "wesad_features.csv"
    metrics_path = ml_root / "data" / "processed" / "lstm_metrics.csv"
    model_path = ml_root / "models" / "lstm_model.keras"
    return feature_path, metrics_path, model_path


def load_features(feature_path: Path) -> pd.DataFrame:
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_path}. "
            "Run ml/src/extract_features.py first."
        )

    data = pd.read_csv(feature_path)
    return data.sort_values([SUBJECT_COLUMN, "window_start"]).reset_index(drop=True)


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in data.columns
        if column not in NON_FEATURE_COLUMNS
    ]


def encode_labels(labels: pd.Series) -> np.ndarray:
    return (labels == POSITIVE_LABEL).astype(int).to_numpy()


def create_sequences(
    data: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    sequences = []
    labels = []

    for _, subject_data in data.groupby(SUBJECT_COLUMN):
        subject_data = subject_data.sort_values("window_start")
        x_subject = subject_data[feature_columns].to_numpy(dtype=np.float32)
        y_subject = encode_labels(subject_data[TARGET_COLUMN])

        for start in range(0, len(subject_data) - sequence_length + 1):
            end = start + sequence_length
            sequence_labels = y_subject[start:end]

            if len(np.unique(sequence_labels)) != 1:
                continue

            sequences.append(x_subject[start:end])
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
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(16, activation="relu"),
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


def evaluate_subject_independent(data: pd.DataFrame) -> pd.DataFrame:
    feature_columns = get_feature_columns(data)
    subjects = sorted(data[SUBJECT_COLUMN].unique())
    results = []

    for test_subject in subjects:
        set_random_seed()

        train_data = data[data[SUBJECT_COLUMN] != test_subject]
        test_data = data[data[SUBJECT_COLUMN] == test_subject]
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
                "test_subject": test_subject,
                "train_sequences": len(x_train),
                "test_sequences": len(x_test),
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
            }
        )

    return pd.DataFrame(results)


def train_final_model(data: pd.DataFrame, model_path: Path) -> None:
    feature_columns = get_feature_columns(data)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    prepared = data.copy()

    prepared[feature_columns] = imputer.fit_transform(prepared[feature_columns])
    prepared[feature_columns] = scaler.fit_transform(prepared[feature_columns])
    x_train, y_train = create_sequences(prepared, feature_columns, SEQUENCE_LENGTH)

    model = build_lstm_model((SEQUENCE_LENGTH, len(feature_columns)))
    model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)


def main() -> None:
    set_random_seed()
    feature_path, metrics_path, model_path = get_project_paths()
    data = load_features(feature_path)

    metrics = evaluate_subject_independent(data)
    summary = metrics[["accuracy", "precision", "recall", "f1"]].mean()

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    train_final_model(data, model_path)

    print("LSTM subject-independent average metrics:")
    print(summary.to_string())
    print("\nSaved per-subject LSTM metrics to:")
    print(metrics_path)
    print("\nSaved final LSTM model to:")
    print(model_path)


if __name__ == "__main__":
    main()
