from flask import Flask, render_template, jsonify
import pandas as pd
from pathlib import Path
from datetime import datetime
import json
import subprocess
import sys
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

app = Flask(__name__, template_folder="templates", static_folder="static")

APP_ROOT = Path(__file__).parent
ML_ROOT = Path(__file__).parent / "ml"
RAW_DATA_PATH = APP_ROOT / "python_app" / "data" / "raw"
BLE_STATUS_FILE = APP_ROOT / "python_app" / "data" / "ble_status.json"
BLE_RECEIVER_SCRIPT = APP_ROOT / "python_app" / "ble_receiver.py"
PREDICTIONS_FILE = ML_ROOT / "data" / "processed" / "prototype_predictions.csv"
METRICS_FILE = ML_ROOT / "data" / "processed" / "model_metrics.csv"
PROTOTYPE_METRICS_FILE = ML_ROOT / "data" / "processed" / "prototype_model_metrics.csv"
FEATURES_FILE = ML_ROOT / "data" / "processed" / "prototype_features.csv"
LSTM_FEATURES_FILE = ML_ROOT / "data" / "processed" / "wesad_features.csv"
LSTM_MODEL_FILE = ML_ROOT / "models" / "lstm_model.keras"
RANDOM_STATE = 42
TARGET_COLUMN = "label"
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
LIVE_WINDOW_SECONDS = 30
LIVE_MIN_WINDOW_ROWS = 5
LSTM_SEQUENCE_LENGTH = 5
LIVE_MIN_VALID_PPG_VALUE = 50000
GSR_STRESS_DROP_PERCENT = 5.0
GSR_STRESS_SLOPE_DROP = -10.0
_LIVE_MODEL_CACHE = {
    "mtime": None,
    "model": None,
    "feature_columns": None,
}
_LIVE_LSTM_CACHE = {
    "model_mtime": None,
    "features_mtime": None,
    "model": None,
    "feature_columns": None,
    "imputer": None,
    "scaler": None,
}
_COLLECTOR_PROCESS = None

def collector_status():
    global _COLLECTOR_PROCESS

    ble = read_ble_status()

    if _COLLECTOR_PROCESS is None:
        return {"running": False, "pid": None, "ble": ble}

    return_code = _COLLECTOR_PROCESS.poll()
    if return_code is None:
        return {"running": True, "pid": _COLLECTOR_PROCESS.pid, "ble": ble}

    status = {
        "running": False,
        "pid": None,
        "return_code": return_code,
        "ble": ble,
    }
    _COLLECTOR_PROCESS = None
    return status

def read_ble_status():
    if not BLE_STATUS_FILE.exists():
        return {
            "state": "unknown",
            "connected": False,
            "updated_at": None,
            "age_seconds": None,
        }

    try:
        with open(BLE_STATUS_FILE) as file:
            status = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        return {
            "state": "error",
            "connected": False,
            "updated_at": None,
            "age_seconds": None,
            "error": str(error),
        }

    updated_at = status.get("updated_at")
    age_seconds = None
    if updated_at:
        try:
            updated = datetime.fromisoformat(updated_at)
            age_seconds = float((datetime.now() - updated).total_seconds())
        except ValueError:
            pass

    state = status.get("state", "unknown")
    connected = state == "connected"

    status["connected"] = connected
    status["age_seconds"] = age_seconds

    return status

def load_predictions():
    if PREDICTIONS_FILE.exists():
        return pd.read_csv(PREDICTIONS_FILE)
    return pd.DataFrame()

def load_metrics():
    if PROTOTYPE_METRICS_FILE.exists():
        return pd.read_csv(PROTOTYPE_METRICS_FILE)
    if METRICS_FILE.exists():
        metrics = pd.read_csv(METRICS_FILE)
        metrics["experiment"] = "wesad"
        metrics = metrics.rename(columns={"test_subject": "test_session"})
        return metrics
    return pd.DataFrame()

def latest_raw_session_file():
    csv_files = list(RAW_DATA_PATH.glob("session_*.csv"))
    if not csv_files:
        return None

    files_with_rows = []
    for csv_file in csv_files:
        try:
            with open(csv_file) as file:
                has_data_rows = sum(1 for _ in file) > 1
        except OSError:
            has_data_rows = False

        if has_data_rows:
            files_with_rows.append(csv_file)

    candidates = files_with_rows or csv_files
    return max(candidates, key=lambda path: path.stat().st_mtime)

def clean_json_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value

def calculate_slope(values):
    values = values.dropna()
    if len(values) < 2:
        return 0.0

    import numpy as np
    x = np.arange(len(values))
    return float(np.polyfit(x, values, 1)[0])

def extract_basic_features(data, value_column, prefix):
    values = data[value_column].dropna()
    if len(values) == 0:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
            f"{prefix}_min": None,
            f"{prefix}_max": None,
            f"{prefix}_range": None,
            f"{prefix}_slope": None,
        }

    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
        f"{prefix}_range": float(values.max() - values.min()),
        f"{prefix}_slope": calculate_slope(values),
    }

def get_feature_columns(data):
    return [
        column
        for column in data.columns
        if column not in NON_FEATURE_COLUMNS and not data[column].isna().all()
    ]

def load_live_svm():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(f"Feature file not found: {FEATURES_FILE}")

    mtime = FEATURES_FILE.stat().st_mtime
    if _LIVE_MODEL_CACHE["model"] is not None and _LIVE_MODEL_CACHE["mtime"] == mtime:
        return _LIVE_MODEL_CACHE["model"], _LIVE_MODEL_CACHE["feature_columns"]

    features = pd.read_csv(FEATURES_FILE)
    if features.empty or features[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Need both stress and no_stress feature windows to train SVM.")

    feature_columns = get_feature_columns(features)
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    probability=True,
                ),
            ),
        ]
    )
    model.fit(features[feature_columns], features[TARGET_COLUMN])

    _LIVE_MODEL_CACHE["mtime"] = mtime
    _LIVE_MODEL_CACHE["model"] = model
    _LIVE_MODEL_CACHE["feature_columns"] = feature_columns
    return model, feature_columns

def load_live_lstm():
    if not LSTM_MODEL_FILE.exists():
        raise FileNotFoundError(f"LSTM model file not found: {LSTM_MODEL_FILE}")
    if not LSTM_FEATURES_FILE.exists():
        raise FileNotFoundError(f"LSTM feature file not found: {LSTM_FEATURES_FILE}")

    model_mtime = LSTM_MODEL_FILE.stat().st_mtime
    features_mtime = LSTM_FEATURES_FILE.stat().st_mtime
    if (
        _LIVE_LSTM_CACHE["model"] is not None
        and _LIVE_LSTM_CACHE["model_mtime"] == model_mtime
        and _LIVE_LSTM_CACHE["features_mtime"] == features_mtime
    ):
        return (
            _LIVE_LSTM_CACHE["model"],
            _LIVE_LSTM_CACHE["feature_columns"],
            _LIVE_LSTM_CACHE["imputer"],
            _LIVE_LSTM_CACHE["scaler"],
        )

    import tensorflow as tf

    features = pd.read_csv(LSTM_FEATURES_FILE)
    if features.empty or features[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Need both stress and no_stress feature windows for LSTM preprocessing.")

    feature_columns = get_feature_columns(features)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    imputed = imputer.fit_transform(features[feature_columns])
    scaler.fit(imputed)
    model = tf.keras.models.load_model(LSTM_MODEL_FILE)

    _LIVE_LSTM_CACHE["model_mtime"] = model_mtime
    _LIVE_LSTM_CACHE["features_mtime"] = features_mtime
    _LIVE_LSTM_CACHE["model"] = model
    _LIVE_LSTM_CACHE["feature_columns"] = feature_columns
    _LIVE_LSTM_CACHE["imputer"] = imputer
    _LIVE_LSTM_CACHE["scaler"] = scaler
    return model, feature_columns, imputer, scaler

def is_gsr_drop_stress(features):
    change_values = [
        features.get("eda_change_mean"),
        features.get("eda_change_min"),
        features.get("eda_change_max"),
    ]

    for value in change_values:
        if pd.notna(value) and float(value) <= -GSR_STRESS_DROP_PERCENT:
            return True, f"GSR dropped by at least {GSR_STRESS_DROP_PERCENT:.0f}% from baseline"

    slope = features.get("eda_slope")
    if pd.notna(slope) and float(slope) <= GSR_STRESS_SLOPE_DROP:
        return True, "GSR raw value is falling sharply"

    return False, None

def predict_live_feature_row(model, feature_columns, live_features):
    feature_frame = pd.DataFrame([live_features])
    prediction = model.predict(feature_frame[feature_columns])[0]
    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_frame[feature_columns])[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        probability = float(class_probabilities.get(prediction, 0.0))

    gsr_override, override_reason = is_gsr_drop_stress(live_features)
    if gsr_override:
        prediction = "stress"
        probability = max(probability or 0.0, 0.95)

    return str(prediction), probability, override_reason

def predict_live_lstm_sequence(model, feature_columns, imputer, scaler, live_features):
    if len(live_features) < LSTM_SEQUENCE_LENGTH:
        raise ValueError(
            f"Waiting for at least {LSTM_SEQUENCE_LENGTH} completed "
            f"{LIVE_WINDOW_SECONDS}-second windows for LSTM"
        )

    sequence_features = live_features[-LSTM_SEQUENCE_LENGTH:]
    feature_frame = pd.DataFrame(sequence_features)
    missing_columns = set(feature_columns) - set(feature_frame.columns)
    if missing_columns:
        raise ValueError(f"Missing live feature columns: {sorted(missing_columns)}")

    transformed = imputer.transform(feature_frame[feature_columns])
    transformed = scaler.transform(transformed)
    sequence = transformed.reshape(1, LSTM_SEQUENCE_LENGTH, len(feature_columns))
    stress_probability = float(model.predict(sequence, verbose=0).ravel()[0])
    prediction = "stress" if stress_probability >= 0.5 else "no_stress"
    confidence = stress_probability if prediction == "stress" else 1.0 - stress_probability

    gsr_override, override_reason = is_gsr_drop_stress(sequence_features[-1])
    if gsr_override:
        prediction = "stress"
        confidence = max(confidence, 0.95)

    return prediction, confidence, override_reason

def extract_latest_live_window_features(csv_file):
    data = pd.read_csv(csv_file)
    if data.empty:
        return None, "Latest raw session has no rows yet"

    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    if data.empty:
        return None, "Latest raw session has no valid timestamps"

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
            data[column] = None
        data[column] = pd.to_numeric(data[column], errors="coerce")

    start_time = data["timestamp"].min()
    data["time_seconds"] = (data["timestamp"] - start_time).dt.total_seconds()
    data = data[(data["skin_temp_c"] >= 20) & (data["skin_temp_c"] <= 45)]
    data["valid_ppg"] = (
        (data["red"] >= LIVE_MIN_VALID_PPG_VALUE) &
        (data["ir"] >= LIVE_MIN_VALID_PPG_VALUE)
    )
    data["acc_magnitude"] = (
        data["acc_x"] ** 2 +
        data["acc_y"] ** 2 +
        data["acc_z"] ** 2
    ) ** 0.5

    latest_time_seconds = float(data["time_seconds"].max())
    window_start = max(0.0, latest_time_seconds - LIVE_WINDOW_SECONDS)
    window = data[data["time_seconds"] >= window_start]

    if len(window) < LIVE_MIN_WINDOW_ROWS:
        return None, (
            f"Waiting for at least {LIVE_MIN_WINDOW_ROWS} rows in the latest "
            f"{LIVE_WINDOW_SECONDS}-second window"
        )

    window_end = window["time_seconds"].iloc[-1]

    valid_ppg_ratio = float(window["valid_ppg"].mean())
    row = {
        "subject_id": str(window["session_id"].iloc[-1]),
        "source_file": csv_file.name,
        "window_start": round(window_start, 3),
        "window_end": round(window_end, 3),
        "label": str(window["label"].iloc[-1]),
        "valid_ppg_ratio": valid_ppg_ratio,
        "window_rows": int(len(window)),
    }

    row.update(extract_basic_features(window, "gsr_raw", "eda"))
    row.update(extract_basic_features(window, "gsr_change_percent", "eda_change"))
    row.update(extract_basic_features(window, "skin_temp_c", "temp"))
    row.update(extract_basic_features(window, "heart_rate", "hr"))
    row.update(extract_basic_features(window, "ir", "bvp"))
    row.update(extract_basic_features(window, "acc_magnitude", "acc"))

    return row, None

def prepare_live_sensor_data(csv_file):
    data = pd.read_csv(csv_file)
    if data.empty:
        return None, "Latest raw session has no rows yet"

    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    if data.empty:
        return None, "Latest raw session has no valid timestamps"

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
            data[column] = None
        data[column] = pd.to_numeric(data[column], errors="coerce")

    start_time = data["timestamp"].min()
    data["time_seconds"] = (data["timestamp"] - start_time).dt.total_seconds()
    data = data[(data["skin_temp_c"] >= 20) & (data["skin_temp_c"] <= 45)]
    data["valid_ppg"] = (
        (data["red"] >= LIVE_MIN_VALID_PPG_VALUE) &
        (data["ir"] >= LIVE_MIN_VALID_PPG_VALUE)
    )
    data["acc_magnitude"] = (
        data["acc_x"] ** 2 +
        data["acc_y"] ** 2 +
        data["acc_z"] ** 2
    ) ** 0.5

    return data, None

def extract_window_features(window, csv_file, window_start, window_end):
    valid_ppg_ratio = float(window["valid_ppg"].mean())
    if len(window) < LIVE_MIN_WINDOW_ROWS:
        return None

    row = {
        "subject_id": str(window["session_id"].iloc[-1]),
        "source_file": csv_file.name,
        "window_start": round(float(window_start), 3),
        "window_end": round(float(window_end), 3),
        "label": str(window["label"].iloc[-1]),
        "valid_ppg_ratio": valid_ppg_ratio,
        "window_rows": int(len(window)),
    }

    row.update(extract_basic_features(window, "gsr_raw", "eda"))
    row.update(extract_basic_features(window, "gsr_change_percent", "eda_change"))
    row.update(extract_basic_features(window, "skin_temp_c", "temp"))
    row.update(extract_basic_features(window, "heart_rate", "hr"))
    row.update(extract_basic_features(window, "ir", "bvp"))
    row.update(extract_basic_features(window, "acc_magnitude", "acc"))
    return row

def extract_live_completed_window_features(csv_file):
    data, error = prepare_live_sensor_data(csv_file)
    if error:
        return [], error

    latest_time_seconds = float(data["time_seconds"].max())
    completed_windows = int(latest_time_seconds // LIVE_WINDOW_SECONDS)
    if completed_windows == 0:
        return [], f"Waiting for one completed {LIVE_WINDOW_SECONDS}-second window"

    feature_rows = []
    for window_index in range(completed_windows):
        start = window_index * LIVE_WINDOW_SECONDS
        end = start + LIVE_WINDOW_SECONDS
        window = data[
            (data["time_seconds"] >= start) &
            (data["time_seconds"] < end)
        ]
        row = extract_window_features(window, csv_file, start, end)
        if row is not None:
            feature_rows.append(row)

    if not feature_rows:
        return [], (
            f"Waiting for at least {LIVE_MIN_WINDOW_ROWS} valid rows in a "
            f"{LIVE_WINDOW_SECONDS}-second window"
        )

    return feature_rows, None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predictions")
def get_predictions():
    df = load_predictions()
    if df.empty:
        return jsonify({"error": "No predictions found"}), 404

    total_windows = int(len(df))
    correct = int((df["correct"] == True).sum())
    accuracy = correct / total_windows if total_windows > 0 else 0

    stress_count = int((df["prediction"] == "stress").sum())
    no_stress_count = int((df["prediction"] == "no_stress").sum())

    return jsonify({
        "total_windows": total_windows,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 4),
        "stress_predictions": stress_count,
        "no_stress_predictions": no_stress_count,
        "latest_sessions": df["subject_id"].unique()[-5:].tolist()
    })

@app.route("/api/metrics")
def get_metrics():
    df = load_metrics()
    if df.empty:
        return jsonify({"error": "No metrics found"}), 404

    df = df.copy()
    df["model_label"] = df["model"]
    if "experiment" in df.columns:
        df["model_label"] = df["model"] + " (" + df["experiment"] + ")"

    best_by_session = df.loc[df.groupby("test_session")["f1"].idxmax()].copy()
    best_by_session["test_subject"] = best_by_session["test_session"]
    best_by_session["model"] = best_by_session["model_label"]

    model_comparison = (
        df
        .groupby("model_label")[["accuracy", "precision", "recall", "f1"]]
        .mean()
        .round(4)
        .to_dict("index")
    )

    summary = {
        "best_models": best_by_session[["test_subject", "model", "accuracy", "precision", "recall", "f1"]].to_dict("records"),
        "model_comparison": model_comparison
    }

    return jsonify(summary)

@app.route("/api/live/latest")
def get_live_latest():
    csv_file = latest_raw_session_file()
    if csv_file is None:
        return jsonify({"error": "No raw sensor sessions found"}), 404

    df = pd.read_csv(csv_file)
    if df.empty:
        return jsonify({
            "error": "Latest raw session has no rows yet",
            "source_file": csv_file.name
        }), 404

    latest = df.iloc[-1].to_dict()
    latest = {key: clean_json_value(value) for key, value in latest.items()}

    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
    latest_timestamp = timestamps.iloc[-1]
    duration_seconds = None
    age_seconds = None

    if timestamps.notna().any() and pd.notna(latest_timestamp):
        duration_seconds = float((timestamps.max() - timestamps.min()).total_seconds())
        age_seconds = float((datetime.now() - latest_timestamp.to_pydatetime()).total_seconds())

    red = pd.to_numeric(df["red"], errors="coerce")
    ir = pd.to_numeric(df["ir"], errors="coerce")
    valid_ppg_rows = int(((red >= 50000) & (ir >= 50000)).sum())

    response = {
        "source_file": csv_file.name,
        "session_id": latest.get("session_id"),
        "label": latest.get("label"),
        "rows": int(len(df)),
        "duration_seconds": duration_seconds,
        "age_seconds": age_seconds,
        "valid_ppg_rows": valid_ppg_rows,
        "latest": latest
    }

    live_features, prediction_error = extract_live_completed_window_features(csv_file)
    if live_features:
        try:
            model, feature_columns, imputer, scaler = load_live_lstm()
            prediction, probability, override_reason = predict_live_lstm_sequence(
                model,
                feature_columns,
                imputer,
                scaler,
                live_features,
            )
            sequence_features = live_features[-LSTM_SEQUENCE_LENGTH:]

            response["live_prediction"] = {
                "model": "lstm",
                "prediction": prediction,
                "confidence": probability,
                "override_reason": override_reason,
                "window_start": sequence_features[0]["window_start"],
                "window_end": sequence_features[-1]["window_end"],
                "window_rows": int(sum(feature["window_rows"] for feature in sequence_features)),
                "sequence_windows": LSTM_SEQUENCE_LENGTH,
                "window_seconds": LIVE_WINDOW_SECONDS,
                "sequence_seconds": LSTM_SEQUENCE_LENGTH * LIVE_WINDOW_SECONDS,
                "valid_ppg_ratio": float(
                    sum(feature["valid_ppg_ratio"] for feature in sequence_features)
                    / LSTM_SEQUENCE_LENGTH
                ),
            }
        except Exception as error:
            prediction_error = str(error)

    if prediction_error:
        response["live_prediction"] = {
            "model": "lstm",
            "prediction": None,
            "error": prediction_error,
        }

    return jsonify(response)

@app.route("/api/live/summary")
def get_live_summary():
    csv_file = latest_raw_session_file()
    if csv_file is None:
        return jsonify({"error": "No raw sensor sessions found"}), 404

    live_features, error = extract_live_completed_window_features(csv_file)
    if error and not live_features:
        return jsonify({
            "model": "lstm",
            "source_file": csv_file.name,
            "total_windows": 0,
            "correct_predictions": 0,
            "accuracy": 0,
            "stress_predictions": 0,
            "no_stress_predictions": 0,
            "error": error,
        })

    if not live_features:
        return jsonify({
            "model": "lstm",
            "source_file": csv_file.name,
            "total_windows": 0,
            "correct_predictions": 0,
            "accuracy": 0,
            "stress_predictions": 0,
            "no_stress_predictions": 0,
        })

    if len(live_features) < LSTM_SEQUENCE_LENGTH:
        return jsonify({
            "model": "lstm",
            "source_file": csv_file.name,
            "total_windows": 0,
            "correct_predictions": 0,
            "accuracy": 0,
            "stress_predictions": 0,
            "no_stress_predictions": 0,
            "error": (
                f"Waiting for at least {LSTM_SEQUENCE_LENGTH} completed "
                f"{LIVE_WINDOW_SECONDS}-second windows for LSTM"
            ),
        })

    model, feature_columns, imputer, scaler = load_live_lstm()
    predictions = []
    labels = []
    for end_index in range(LSTM_SEQUENCE_LENGTH, len(live_features) + 1):
        sequence_features = live_features[:end_index]
        predictions.append(
            predict_live_lstm_sequence(
                model,
                feature_columns,
                imputer,
                scaler,
                sequence_features,
            )[0]
        )
        labels.append(sequence_features[-1]["label"])

    feature_frame = pd.DataFrame(live_features)

    total_windows = int(len(predictions))
    correct = int(sum(label == prediction for label, prediction in zip(labels, predictions)))
    stress_count = int(sum(prediction == "stress" for prediction in predictions))
    no_stress_count = int(sum(prediction == "no_stress" for prediction in predictions))

    return jsonify({
        "model": "lstm",
        "source_file": csv_file.name,
        "session_id": str(feature_frame["subject_id"].iloc[-1]),
        "total_windows": total_windows,
        "correct_predictions": correct,
        "accuracy": round(correct / total_windows if total_windows else 0, 4),
        "stress_predictions": stress_count,
        "no_stress_predictions": no_stress_count,
        "window_seconds": LIVE_WINDOW_SECONDS,
        "sequence_windows": LSTM_SEQUENCE_LENGTH,
        "sequence_seconds": LSTM_SEQUENCE_LENGTH * LIVE_WINDOW_SECONDS,
    })

@app.route("/api/collector/status")
def get_collector_status():
    return jsonify(collector_status())

@app.route("/api/collector/start", methods=["POST"])
def start_collector():
    global _COLLECTOR_PROCESS

    status = collector_status()
    if status["running"]:
        return jsonify(status)

    _COLLECTOR_PROCESS = subprocess.Popen(
        [sys.executable, str(BLE_RECEIVER_SCRIPT)],
        cwd=str(APP_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    return jsonify({
        "running": True,
        "pid": _COLLECTOR_PROCESS.pid,
        "ble": read_ble_status(),
    })

@app.route("/api/collector/stop", methods=["POST"])
def stop_collector():
    global _COLLECTOR_PROCESS

    status = collector_status()
    if not status["running"]:
        return jsonify(status)

    _COLLECTOR_PROCESS.terminate()
    try:
        _COLLECTOR_PROCESS.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _COLLECTOR_PROCESS.kill()
        _COLLECTOR_PROCESS.wait(timeout=5)

    _COLLECTOR_PROCESS = None
    return jsonify({"running": False, "pid": None, "ble": read_ble_status()})

@app.route("/api/predictions_by_session")
def get_predictions_by_session():
    df = load_predictions()
    if df.empty:
        return jsonify({"error": "No predictions found"}), 404

    sessions = []
    for session_id in df["subject_id"].unique():
        session_df = df[df["subject_id"] == session_id]
        sessions.append({
            "session_id": session_id,
            "total_windows": int(len(session_df)),
            "stress_windows": int((session_df["prediction"] == "stress").sum()),
            "accuracy": round(float((session_df["correct"] == True).sum() / len(session_df)), 3)
        })

    return jsonify(sorted(sessions, key=lambda x: x["session_id"], reverse=True))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
