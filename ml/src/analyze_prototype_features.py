from pathlib import Path

import pandas as pd


SUMMARY_FEATURES = [
    "eda_mean",
    "eda_std",
    "eda_range",
    "eda_slope",
    "temp_mean",
    "temp_slope",
    "bvp_mean",
    "bvp_std",
    "bvp_range",
    "acc_mean",
    "acc_std",
    "acc_range",
]


def summarize_by_group(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    summary = (
        data
        .groupby(group_columns)[SUMMARY_FEATURES]
        .mean()
        .reset_index()
    )

    counts = (
        data
        .groupby(group_columns)
        .size()
        .reset_index(name="windows")
    )

    return counts.merge(summary, on=group_columns)


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    feature_path = ml_root / "data" / "processed" / "prototype_features.csv"
    label_summary_path = ml_root / "data" / "processed" / "prototype_feature_summary_by_label.csv"
    session_summary_path = ml_root / "data" / "processed" / "prototype_feature_summary_by_session.csv"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Prototype feature file not found: {feature_path}. "
            "Run ml/src/extract_prototype_features.py first."
        )

    data = pd.read_csv(feature_path)

    missing_features = set(SUMMARY_FEATURES) - set(data.columns)

    if missing_features:
        raise ValueError(f"Missing summary features: {sorted(missing_features)}")

    label_summary = summarize_by_group(data, ["label"])
    session_summary = summarize_by_group(data, ["source_file", "label"])

    label_summary.to_csv(label_summary_path, index=False)
    session_summary.to_csv(session_summary_path, index=False)

    print("Saved label summary to:")
    print(label_summary_path)
    print("\nSaved session summary to:")
    print(session_summary_path)

    print("\nSummary by label:")
    print(label_summary.round(3).to_string(index=False))

    print("\nSummary by session:")
    print(session_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
