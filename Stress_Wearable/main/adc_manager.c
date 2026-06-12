#include "adc_manager.h"

#include "esp_log.h"

static const char *TAG = "ADC_MANAGER";

static adc_oneshot_unit_handle_t adc1_handle = NULL;

esp_err_t adc_manager_init(void)
{
    adc_oneshot_unit_init_cfg_t init_config = {
        .unit_id = ADC_UNIT_1,
    };

    esp_err_t ret = adc_oneshot_new_unit(&init_config, &adc1_handle);

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create ADC unit");
        return ret;
    }

    ESP_LOGI(TAG, "ADC unit initialized");

    return ESP_OK;
}

adc_oneshot_unit_handle_t adc_manager_get_handle(void)
{
    return adc1_handle;
}