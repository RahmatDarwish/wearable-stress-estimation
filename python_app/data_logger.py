import csv
import os
from datetime import datetime


class SensorDataLogger:
    def __init__(self, file_path):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        self.fieldnames = [
            "timestamp",
            "session_id",
            "label",
            "gsr_raw",
            "gsr_voltage",
            "gsr_change_percent",
            "skin_temp_c",
            "heart_rate",
            "spo2",
            "red",
            "ir",
            "acc_x",
            "acc_y",
            "acc_z",
            "gyro_x",
            "gyro_y",
            "gyro_z",
        ]

        self._create_file_if_missing()

    def _create_file_if_missing(self):
        if not os.path.exists(self.file_path):
            with open(self.file_path, "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.fieldnames)
                writer.writeheader()

    def save_row(self, data, session_id, label):
        row = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "session_id": session_id,
            "label": label,
            "gsr_raw": data.get("gsr_raw"),
            "gsr_voltage": data.get("gsr_voltage"),
            "gsr_change_percent": data.get("gsr_change_percent"),
            "skin_temp_c": data.get("skin_temp_c"),
            "heart_rate": data.get("heart_rate"),
            "spo2": data.get("spo2"),
            "red": data.get("red"),
            "ir": data.get("ir"),
            "acc_x": data.get("acc_x"),
            "acc_y": data.get("acc_y"),
            "acc_z": data.get("acc_z"),
            "gyro_x": data.get("gyro_x"),
            "gyro_y": data.get("gyro_y"),
            "gyro_z": data.get("gyro_z"),
        }

        with open(self.file_path, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writerow(row)
