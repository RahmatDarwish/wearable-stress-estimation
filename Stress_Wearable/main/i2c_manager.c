#include "i2c_manager.h"

#include "driver/i2c.h"
#include "esp_log.h"

#define I2C_PORT I2C_NUM_0

#define I2C_SDA_GPIO 5
#define I2C_SCL_GPIO 6

#define I2C_FREQ_HZ 100000

static const char *TAG = "I2C_MANAGER";

esp_err_t i2c_manager_init(void)
{
    i2c_config_t config = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = I2C_SDA_GPIO,
        .scl_io_num = I2C_SCL_GPIO,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = I2C_FREQ_HZ,
    };

    esp_err_t ret = i2c_param_config(I2C_PORT, &config);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to configure I2C");
        return ret;
    }

    ret = i2c_driver_install(I2C_PORT, I2C_MODE_MASTER, 0, 0, 0);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to install I2C driver");
        return ret;
    }

    ESP_LOGI(TAG, "I2C initialized: SDA GPIO%d, SCL GPIO%d",
             I2C_SDA_GPIO,
             I2C_SCL_GPIO);

    return ESP_OK;
}