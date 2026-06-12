from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
TARGET_COLUMN = "label"
SESSION_COLUMN = "source_file"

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


def get_feature_columns(data: pd.DataFrame, use_normalized_eda: bool = False) -> list[str]:
    feature_columns = [
        column
        for column in data.columns
        if column not in NON_FEATURE_COLUMNS and not data[column].isna().all()
    ]

    if use_normalized_eda:
        feature_columns = [
            column
            for column in feature_columns
            if column not in EDA_RAW_FEATURES
        ]

    return feature_columns


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        max_iter=1000,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_leave_one_session_out(
    data: pd.DataFrame,
    experiment_name: str,
    use_normalized_eda: bool,
) -> pd.DataFrame:
    feature_columns = get_feature_columns(data, use_normalized_eda)
    sessions = sorted(data[SESSION_COLUMN].unique())
    models = build_models()
    results = []

    for model_name, model in models.items():
        for test_session in sessions:
            train_data = data[data[SESSION_COLUMN] != test_session]
            test_data = data[data[SESSION_COLUMN] == test_session]

            if train_data[TARGET_COLUMN].nunique() < 2:
                continue

            x_train = train_data[feature_columns]
            y_train = train_data[TARGET_COLUMN]
            x_test = test_data[feature_columns]
            y_test = test_data[TARGET_COLUMN]

            model.fit(x_train, y_train)
            predictions = model.predict(x_test)

            results.append(
                {
                    "model": model_name,
                    "experiment": experiment_name,
                    "test_session": test_session,
                    "train_windows": len(train_data),
                    "test_windows": len(test_data),
                    "true_label": ",".join(sorted(test_data[TARGET_COLUMN].unique())),
                    "predicted_stress_windows": int((predictions == "stress").sum()),
                    "predicted_no_stress_windows": int((predictions == "no_stress").sum()),
                    "accuracy": accuracy_score(y_test, predictions),
                    "precision": precision_score(
                        y_test,
                        predictions,
                        pos_label="stress",
                        zero_division=0,
                    ),
                    "recall": recall_score(
                        y_test,
                        predictions,
                        pos_label="stress",
                        zero_division=0,
                    ),
                    "f1": f1_score(
                        y_test,
                        predictions,
                        pos_label="stress",
                        zero_division=0,
                    ),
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
    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "prototype_features.csv"
    metrics_path = ml_root / "data" / "processed" / "prototype_model_metrics.csv"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Prototype feature file not found: {feature_path}. "
            "Run ml/src/extract_prototype_features.py first."
        )

    data = pd.read_csv(feature_path)

    if data[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Prototype features must contain both stress and no_stress labels.")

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

    print("Leave-one-session-out prototype metrics:")
    print(summary.to_string(index=False))
    print("\nSaved per-session prototype metrics to:")
    print(metrics_path)
    print("\nWindows by session:")
    print(
        data
        .groupby([SESSION_COLUMN, TARGET_COLUMN])
        .size()
        .reset_index(name="windows")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
