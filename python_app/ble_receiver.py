import asyncio
import json
from datetime import datetime
import os

from bleak import BleakScanner, BleakClient

from config import DEVICE_NAME, SENSOR_CHAR_UUID, DATA_FOLDER, STATUS_FILE
from data_logger import SensorDataLogger


def write_ble_status(state, session_id=None, device_name=None, address=None, error=None):
    os.makedirs(STATUS_FILE.parent, exist_ok=True)
    status = {
        "state": state,
        "session_id": session_id,
        "device_name": device_name,
        "address": address,
        "error": error,
        "updated_at": datetime.now().isoformat(timespec="milliseconds"),
    }

    with open(STATUS_FILE, "w") as file:
        json.dump(status, file)


class BLEReceiver:
    def __init__(self, session_id, label):
        self.session_id = session_id
        self.label = label

        file_path = f"{DATA_FOLDER}/{session_id}_{label}.csv"
        self.logger = SensorDataLogger(file_path)
        print(f"Saving data to: {file_path}")

    async def find_device(self):
        print("Scanning for BLE devices...")
        write_ble_status("scanning", session_id=self.session_id, device_name=DEVICE_NAME)

        devices = await BleakScanner.discover(timeout=5)

        for device in devices:
            print(f"Found: {device.name} - {device.address}")

            if device.name == DEVICE_NAME:
                print(f"Target device found: {device.name}")
                write_ble_status(
                    "found",
                    session_id=self.session_id,
                    device_name=device.name,
                    address=device.address,
                )
                return device.address

        raise RuntimeError(f"Could not find BLE device: {DEVICE_NAME}")

    def parse_sensor_message(self, message):
        try:
            return json.loads(message)
        except json.JSONDecodeError:
            pass

        values = {}
        for item in message.split(","):
            if ":" not in item:
                continue

            key, value = item.split(":", 1)
            key = key.strip()
            value = value.strip()

            try:
                values[key] = float(value)
            except ValueError:
                values[key] = value

        if not values:
            raise ValueError(f"Unsupported sensor payload: {message}")

        return {
            "gsr_raw": values.get("GSR"),
            "gsr_change_percent": values.get("GSRChange"),
            "skin_temp_c": values.get("Temp"),
            "red": values.get("RED"),
            "ir": values.get("IR"),
            "heart_rate": values.get("BPM"),
            "acc_x": values.get("ACCX"),
            "acc_y": values.get("ACCY"),
            "acc_z": values.get("ACCZ"),
        }

    def notification_handler(self, sender, data):
        try:
            message = data.decode("utf-8").strip()
            sensor_data = self.parse_sensor_message(message)
            write_ble_status("connected", session_id=self.session_id, device_name=DEVICE_NAME)

            self.logger.save_row(
                data=sensor_data,
                session_id=self.session_id,
                label=self.label
            )

            print("Saved:", sensor_data)

        except ValueError as error:
            print(error)

        except Exception as error:
            print("Error:", error)

    async def run(self):
        try:
            address = await self.find_device()

            async with BleakClient(address) as client:
                print("Connected to ESP32.")
                write_ble_status(
                    "connected",
                    session_id=self.session_id,
                    device_name=DEVICE_NAME,
                    address=address,
                )

                await client.start_notify(
                    SENSOR_CHAR_UUID,
                    self.notification_handler
                )

                print("Receiving data. Press Ctrl+C to stop.")

                while True:
                    await asyncio.sleep(1)
        except asyncio.CancelledError:
            write_ble_status("stopped", session_id=self.session_id, device_name=DEVICE_NAME)
            raise
        except KeyboardInterrupt:
            write_ble_status("stopped", session_id=self.session_id, device_name=DEVICE_NAME)
            raise
        except Exception as error:
            write_ble_status(
                "error",
                session_id=self.session_id,
                device_name=DEVICE_NAME,
                error=str(error),
            )
            raise


if __name__ == "__main__":
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    label = "baseline"

    receiver = BLEReceiver(
        session_id=f"session_{session_time}",
        label=label
    )

    asyncio.run(receiver.run())
