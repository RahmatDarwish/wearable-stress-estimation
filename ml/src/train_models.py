from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
TARGET_COLUMN = "label"
SUBJECT_COLUMN = "subject_id"

NON_FEATURE_COLUMNS = {
    "subject_id",
    "window_start",
    "window_end",
    "label_code",
    "label",
    "label_ratio",
}


def get_project_paths() -> tuple[Path, Path, Path, Path]:
    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "wesad_features.csv"
    metrics_path = ml_root / "data" / "processed" / "model_metrics.csv"
    feature_importance_path = (
        ml_root / "data" / "processed" / "random_forest_feature_importance.csv"
    )
    model_path = ml_root / "models" / "best_model.joblib"
    return feature_path, metrics_path, feature_importance_path, model_path


def load_features(feature_path: Path) -> pd.DataFrame:
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_path}. "
            "Run ml/src/extract_features.py first."
        )

    data = pd.read_csv(feature_path)

    required_columns = {SUBJECT_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return data


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in data.columns
        if column not in NON_FEATURE_COLUMNS
    ]


def build_models() -> dict[str, Pipeline]:
    return {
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
    }


def evaluate_subject_independent(data: pd.DataFrame) -> pd.DataFrame:
    feature_columns = get_feature_columns(data)
    subjects = sorted(data[SUBJECT_COLUMN].unique())
    models = build_models()
    results = []

    for model_name, model in models.items():
        for test_subject in subjects:
            train_data = data[data[SUBJECT_COLUMN] != test_subject]
            test_data = data[data[SUBJECT_COLUMN] == test_subject]

            x_train = train_data[feature_columns]
            y_train = train_data[TARGET_COLUMN]
            x_test = test_data[feature_columns]
            y_test = test_data[TARGET_COLUMN]

            model.fit(x_train, y_train)
            predictions = model.predict(x_test)

            results.append(
                {
                    "model": model_name,
                    "test_subject": test_subject,
                    "train_windows": len(train_data),
                    "test_windows": len(test_data),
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
        .groupby("model")[["accuracy", "precision", "recall", "f1"]]
        .mean()
        .sort_values("f1", ascending=False)
        .reset_index()
    )


def train_and_save_best_model(
    data: pd.DataFrame,
    summary: pd.DataFrame,
    model_path: Path,
) -> str:
    feature_columns = get_feature_columns(data)
    best_model_name = str(summary.iloc[0]["model"])
    best_model = build_models()[best_model_name]

    best_model.fit(data[feature_columns], data[TARGET_COLUMN])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "feature_columns": feature_columns,
            "target_column": TARGET_COLUMN,
        },
        model_path,
    )

    return best_model_name


def save_random_forest_feature_importance(
    data: pd.DataFrame,
    feature_importance_path: Path,
) -> None:
    feature_columns = get_feature_columns(data)
    random_forest = build_models()["random_forest"]

    random_forest.fit(data[feature_columns], data[TARGET_COLUMN])
    classifier = random_forest.named_steps["classifier"]

    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": classifier.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
    feature_importance.to_csv(feature_importance_path, index=False)


def main() -> None:
    feature_path, metrics_path, feature_importance_path, model_path = get_project_paths()
    data = load_features(feature_path)

    metrics = evaluate_subject_independent(data)
    summary = summarize_metrics(metrics)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)

    best_model_name = train_and_save_best_model(data, summary, model_path)
    save_random_forest_feature_importance(data, feature_importance_path)

    print("Subject-independent average metrics:")
    print(summary.to_string(index=False))
    print("\nSaved per-subject metrics to:")
    print(metrics_path)
    print("\nSaved Random Forest feature importance to:")
    print(feature_importance_path)
    print("\nSaved best final model to:")
    print(model_path)
    print(f"\nBest model by average F1-score: {best_model_name}")


if __name__ == "__main__":
    main()
