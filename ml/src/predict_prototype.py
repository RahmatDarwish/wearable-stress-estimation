from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "prototype_features.csv"
    model_path = ml_root / "models" / "best_model.joblib"
    output_path = ml_root / "data" / "processed" / "prototype_predictions.csv"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Prototype feature file not found: {feature_path}. "
            "Run ml/src/extract_prototype_features.py first."
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run ml/src/train_models.py first."
        )

    features = pd.read_csv(feature_path)
    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    missing_columns = set(feature_columns) - set(features.columns)

    if missing_columns:
        raise ValueError(f"Missing model feature columns: {sorted(missing_columns)}")

    predictions = model.predict(features[feature_columns])

    output = features[
        [
            "subject_id",
            "source_file",
            "window_start",
            "window_end",
            "label",
            "valid_ppg_ratio",
            "window_rows",
        ]
    ].copy()
    output["prediction"] = predictions
    output["correct"] = output["label"] == output["prediction"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    print("Saved prototype predictions to:")
    print(output_path)
    print("\nPrediction counts:")
    print(output["prediction"].value_counts())
    print("\nResults by source file:")
    print(
        output
        .groupby(["source_file", "label", "prediction"])
        .size()
        .reset_index(name="windows")
        .to_string(index=False)
    )

    print("\nMetrics:")
    print(f"accuracy:  {accuracy_score(output['label'], output['prediction']):.3f}")
    print(
        "precision: "
        f"{precision_score(output['label'], output['prediction'], pos_label='stress', zero_division=0):.3f}"
    )
    print(
        "recall:    "
        f"{recall_score(output['label'], output['prediction'], pos_label='stress', zero_division=0):.3f}"
    )
    print(
        "f1:        "
        f"{f1_score(output['label'], output['prediction'], pos_label='stress', zero_division=0):.3f}"
    )


if __name__ == "__main__":
    main()
