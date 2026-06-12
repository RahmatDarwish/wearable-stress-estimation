#include "adxl345_sensor.h"

#include <stdint.h>

#include "driver/i2c.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "ADXL345_SENSOR";

#define ADXL345_I2C_PORT I2C_NUM_0
#define ADXL345_ADDR 0x53

#define ADXL345_REG_DEVID       0x00
#define ADXL345_REG_BW_RATE     0x2C
#define ADXL345_REG_POWER_CTL   0x2D
#define ADXL345_REG_DATA_FORMAT 0x31
#define ADXL345_REG_DATAX0      0x32

#define ADXL345_DEVID_EXPECTED 0xE5

#define ADXL345_FULL_RES_G_PER_LSB 0.0039f

static esp_err_t adxl345_write_reg(uint8_t reg, uint8_t value)
{
    uint8_t data[2] = {reg, value};

    return i2c_master_write_to_device(
        ADXL345_I2C_PORT,
        ADXL345_ADDR,
        data,
        sizeof(data),
        pdMS_TO_TICKS(1000)
    );
}

static esp_err_t adxl345_read_reg(uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_master_write_read_device(
        ADXL345_I2C_PORT,
        ADXL345_ADDR,
        &reg,
        1,
        data,
        len,
        pdMS_TO_TICKS(1000)
    );
}

esp_err_t adxl345_sensor_init(void)
{
    uint8_t device_id = 0;

    esp_err_t ret = adxl345_read_reg(ADXL345_REG_DEVID, &device_id, 1);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Could not read ADXL345 device ID. Check wiring/I2C address.");
        return ret;
    }

    ESP_LOGI(TAG, "ADXL345 device ID: 0x%02X", device_id);

    if (device_id != ADXL345_DEVID_EXPECTED) {
        ESP_LOGW(TAG, "Unexpected device ID. Expected 0x%02X.", ADXL345_DEVID_EXPECTED);
    }

    ESP_ERROR_CHECK(adxl345_write_reg(ADXL345_REG_BW_RATE, 0x0A));
    ESP_ERROR_CHECK(adxl345_write_reg(ADXL345_REG_DATA_FORMAT, 0x0B));
    ESP_ERROR_CHECK(adxl345_write_reg(ADXL345_REG_POWER_CTL, 0x08));

    ESP_LOGI(TAG, "ADXL345 initialized");

    return ESP_OK;
}

esp_err_t adxl345_sensor_read(adxl345_data_t *data)
{
    if (data == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    uint8_t raw[6] = {0};
    esp_err_t ret = adxl345_read_reg(ADXL345_REG_DATAX0, raw, sizeof(raw));

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to read acceleration data");
        return ret;
    }

    int16_t x_raw = (int16_t)((uint16_t)raw[1] << 8 | raw[0]);
    int16_t y_raw = (int16_t)((uint16_t)raw[3] << 8 | raw[2]);
    int16_t z_raw = (int16_t)((uint16_t)raw[5] << 8 | raw[4]);

    data->acc_x_g = x_raw * ADXL345_FULL_RES_G_PER_LSB;
    data->acc_y_g = y_raw * ADXL345_FULL_RES_G_PER_LSB;
    data->acc_z_g = z_raw * ADXL345_FULL_RES_G_PER_LSB;

    return ESP_OK;
}
