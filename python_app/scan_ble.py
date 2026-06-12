import asyncio
from bleak import BleakScanner



async def main():
    print("Scanning for BLE devices...")

    devices = await BleakScanner.discover(timeout=10)

    print("\nFound devices:")
    for device in devices:
        print(f"Name: {device.name}, Address: {device.address}")



if __name__ == "__main__":
    asyncio.run(main())
