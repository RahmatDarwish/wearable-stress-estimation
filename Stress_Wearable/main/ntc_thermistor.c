#include "ntc_thermistor.h"

#include <math.h>

#include "esp_log.h"

#define NTC_ADC_CHANNEL ADC_CHANNEL_1

#define ADC_MAX_VALUE   4095.0f
#define VCC             3.3f

#define FIXED_RESISTOR  10000.0f
#define NTC_R0          10000.0f
#define NTC_BETA        3950.0f
#define T0_KELVIN       298.15f

static const char *TAG = "NTC_THERMISTOR";

static adc_oneshot_unit_handle_t adc1_handle = NULL;

float ntc_thermistor_raw_to_celsius(int raw_adc)
{
    float voltage = ((float)raw_adc / ADC_MAX_VALUE) * VCC;

    if (voltage <= 0.0f || voltage >= VCC) {
        ESP_LOGW(TAG, "Invalid voltage: %.2f", voltage);
        return -999.0f;
    }

    float ntc_resistance = FIXED_RESISTOR * voltage / (VCC - voltage);

    float temp_kelvin = 1.0f / (
        (1.0f / T0_KELVIN) +
        (1.0f / NTC_BETA) * logf(ntc_resistance / NTC_R0)
    );

    return temp_kelvin - 273.15f;
}

esp_err_t ntc_thermistor_init(adc_oneshot_unit_handle_t adc_handle)
{
    adc1_handle = adc_handle;

    adc_oneshot_chan_cfg_t config = {
        .bitwidth = ADC_BITWIDTH_12,
        .atten = ADC_ATTEN_DB_11,
    };

    esp_err_t ret = adc_oneshot_config_channel(
        adc1_handle,
        NTC_ADC_CHANNEL,
        &config
    );

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to configure NTC ADC channel");
        return ret;
    }

    ESP_LOGI(TAG, "NTC thermistor initialized on GPIO2 / A1");

    return ESP_OK;
}

int ntc_thermistor_read_raw(void)
{
    int raw_value = 0;

    esp_err_t ret = adc_oneshot_read(
        adc1_handle,
        NTC_ADC_CHANNEL,
        &raw_value
    );

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to read NTC ADC value");
        return -1;
    }

    return raw_value;
}

float ntc_thermistor_read_temperature_c(void)
{
    int raw_value = ntc_thermistor_read_raw();

    if (raw_value < 0) {
        return -999.0f;
    }

    return ntc_thermistor_raw_to_celsius(raw_value);
}
