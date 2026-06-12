from pathlib import Path


DEVICE_NAME = "StressWearable"

SENSOR_CHAR_UUID = "41b68faa-301d-4e7b-8023-0155aaa263ba"

DATA_FOLDER = Path(__file__).resolve().parent / "data" / "raw"
STATUS_FILE = Path(__file__).resolve().parent / "data" / "ble_status.json"
