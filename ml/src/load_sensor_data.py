from pathlib import Path
import pandas as pd


def load_sensor_csv(file_path: str | Path, columns: list[str]) -> pd.DataFrame:

    file_path = Path(file_path)

    raw = pd.read_csv(file_path, header=None)

    start_time = float(raw.iloc[0, 0])
    sample_rate = float(raw.iloc[1, 0])

    data = raw.iloc[2:].reset_index(drop=True)
    data.columns = columns

    data["time_seconds"] = data.index / sample_rate
    data["timestamp"] = start_time + data["time_seconds"]

    return data


def load_acc_csv(file_path: str | Path) -> pd.DataFrame:

    df = load_sensor_csv(file_path, ["acc_x", "acc_y", "acc_z"])

    df["acc_x_g"] = df["acc_x"] / 64
    df["acc_y_g"] = df["acc_y"] / 64
    df["acc_z_g"] = df["acc_z"] / 64

    return df


def load_ibi_csv(file_path: str | Path) -> pd.DataFrame:

    df = pd.read_csv(file_path, header=None)
    df.columns = ["time_seconds", "ibi_seconds"]
    return df


def load_tags_csv(file_path: str | Path) -> pd.DataFrame:

    file_path = Path(file_path)

    if file_path.stat().st_size == 0:
        return pd.DataFrame(columns=["timestamp"])

    df = pd.read_csv(file_path, header=None)
    df.columns = ["timestamp"]

    return df


if __name__ == "__main__":
    subject_path = Path("data/raw/subject_1")

    eda = load_sensor_csv(subject_path / "EDA.csv", ["eda"])
    temp = load_sensor_csv(subject_path / "TEMP.csv", ["temperature"])
    bvp = load_sensor_csv(subject_path / "BVP.csv", ["bvp"])
    hr = load_sensor_csv(subject_path / "HR.csv", ["heart_rate"])
    acc = load_acc_csv(subject_path / "ACC.csv")
    ibi = load_ibi_csv(subject_path / "IBI.csv")
    tags = load_tags_csv(subject_path / "tags.csv")

    print("\nEDA:")
    print(eda.head())

    print("\nTEMP:")
    print(temp.head())

    print("\nBVP:")
    print(bvp.head())

    print("\nHR:")
    print(hr.head())

    print("\nACC:")
    print(acc.head())

    print("\nIBI:")
    print(ibi.head())

    print("\nTAGS:")
    print(tags.head())