#include "max30102.h"

#include "driver/i2c.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#define I2C_PORT I2C_NUM_0
#define MAX30102_ADDR 0x57

#define REG_INTR_STATUS_1  0x00
#define REG_INTR_STATUS_2  0x01
#define REG_FIFO_WR_PTR    0x04
#define REG_OVF_COUNTER    0x05
#define REG_FIFO_RD_PTR    0x06
#define REG_FIFO_DATA      0x07
#define REG_FIFO_CONFIG    0x08
#define REG_MODE_CONFIG    0x09
#define REG_SPO2_CONFIG    0x0A
#define REG_LED1_PA        0x0C
#define REG_LED2_PA        0x0D
#define REG_PART_ID        0xFF

#define MAX30102_SPO2_ADC_RANGE_8192NA_100HZ_411US 0x47
#define MAX30102_LED_CURRENT_STRONG                0x60

static const char *TAG = "MAX30102";

static esp_err_t max30102_write_register(uint8_t reg, uint8_t value)
{
    uint8_t data[2] = {reg, value};

    return i2c_master_write_to_device(
        I2C_PORT,
        MAX30102_ADDR,
        data,
        sizeof(data),
        pdMS_TO_TICKS(1000)
    );
}

static esp_err_t max30102_read_register(uint8_t reg, uint8_t *value)
{
    return i2c_master_write_read_device(
        I2C_PORT,
        MAX30102_ADDR,
        &reg,
        1,
        value,
        1,
        pdMS_TO_TICKS(1000)
    );
}

static esp_err_t max30102_read_bytes(uint8_t reg, uint8_t *buffer, size_t length)
{
    return i2c_master_write_read_device(
        I2C_PORT,
        MAX30102_ADDR,
        &reg,
        1,
        buffer,
        length,
        pdMS_TO_TICKS(1000)
    );
}

esp_err_t max30102_init(void)
{
    uint8_t part_id = 0;

    esp_err_t ret = max30102_read_register(REG_PART_ID, &part_id);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Could not read MAX30102 PART ID");
        return ret;
    }

    ESP_LOGI(TAG, "MAX30102 PART ID: 0x%02X", part_id);

    if (part_id != 0x15) {
        ESP_LOGW(TAG, "Unexpected PART ID. Sensor may not be MAX30102.");
    }

    ret = max30102_write_register(REG_MODE_CONFIG, 0x40);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to reset MAX30102");
        return ret;
    }

    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_ERROR_CHECK(max30102_write_register(REG_FIFO_WR_PTR, 0x00));
    ESP_ERROR_CHECK(max30102_write_register(REG_OVF_COUNTER, 0x00));
    ESP_ERROR_CHECK(max30102_write_register(REG_FIFO_RD_PTR, 0x00));

    ESP_ERROR_CHECK(max30102_write_register(REG_FIFO_CONFIG, 0x4F));

    ESP_ERROR_CHECK(max30102_write_register(REG_MODE_CONFIG, 0x03));

    ESP_ERROR_CHECK(max30102_write_register(REG_SPO2_CONFIG, MAX30102_SPO2_ADC_RANGE_8192NA_100HZ_411US));

    ESP_ERROR_CHECK(max30102_write_register(REG_LED1_PA, MAX30102_LED_CURRENT_STRONG));
    ESP_ERROR_CHECK(max30102_write_register(REG_LED2_PA, MAX30102_LED_CURRENT_STRONG));

    uint8_t dummy = 0;
    max30102_read_register(REG_INTR_STATUS_1, &dummy);
    max30102_read_register(REG_INTR_STATUS_2, &dummy);

    ESP_LOGI(TAG, "MAX30102 initialized");

    return ESP_OK;
}

esp_err_t max30102_read_fifo(uint32_t *red_value, uint32_t *ir_value)
{
    if (red_value == NULL || ir_value == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    uint8_t data[6];

    esp_err_t ret = max30102_read_bytes(REG_FIFO_DATA, data, 6);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to read FIFO data");
        return ret;
    }

    *red_value = ((uint32_t)data[0] << 16) |
                 ((uint32_t)data[1] << 8) |
                 data[2];

    *ir_value = ((uint32_t)data[3] << 16) |
                ((uint32_t)data[4] << 8) |
                data[5];

    *red_value &= 0x03FFFF;
    *ir_value &= 0x03FFFF;

    return ESP_OK;
}
