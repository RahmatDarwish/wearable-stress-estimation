#ifndef BLE_SERVER_H
#define BLE_SERVER_H

#include "esp_err.h"

esp_err_t ble_server_init(void);
void ble_server_update_sensor_data(const char *data);

#endif