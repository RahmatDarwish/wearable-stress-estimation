#include "gsr_sensor.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#define GSR_ADC_CHANNEL ADC_CHANNEL_0

#define NUM_SAMPLES 20
#define BASELINE_DURATION_MS 30000

static const char *TAG = "GSR_SENSOR";

static adc_oneshot_unit_handle_t adc1_handle = NULL;
static int baseline = 0;

esp_err_t gsr_sensor_init(adc_oneshot_unit_handle_t adc_handle)
{
    adc1_handle = adc_handle;

    adc_oneshot_chan_cfg_t config = {
        .bitwidth = ADC_BITWIDTH_12,
        .atten = ADC_ATTEN_DB_11,
    };

    esp_err_t ret = adc_oneshot_config_channel(
        adc1_handle,
        GSR_ADC_CHANNEL,
        &config
    );

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to configure GSR ADC channel");
        return ret;
    }

    ESP_LOGI(TAG, "GSR sensor initialized on GPIO1 / A0");

    return ESP_OK;
}

int gsr_sensor_read_average(void)
{
    int raw_value = 0;
    int sum = 0;

    for (int i = 0; i < NUM_SAMPLES; i++) {
        esp_err_t ret = adc_oneshot_read(
            adc1_handle,
            GSR_ADC_CHANNEL,
            &raw_value
        );

        if (ret != ESP_OK) {
            ESP_LOGE(TAG, "ADC read failed");
            return -1;
        }

        sum += raw_value;

        vTaskDelay(pdMS_TO_TICKS(10));
    }

    return sum / NUM_SAMPLES;
}

int gsr_sensor_calibrate_baseline(void)
{
    ESP_LOGI(TAG, "Starting GSR baseline calibration...");
    ESP_LOGI(TAG, "Keep your fingers still on the electrodes.");

    int baseline_sum = 0;
    int baseline_samples = 0;
    TickType_t started_at = xTaskGetTickCount();
    TickType_t duration_ticks = pdMS_TO_TICKS(BASELINE_DURATION_MS);

    while ((xTaskGetTickCount() - started_at) < duration_ticks) {
        int gsr_avg = gsr_sensor_read_average();

        if (gsr_avg < 0) {
            ESP_LOGE(TAG, "Calibration failed");
            return -1;
        }

        baseline_sum += gsr_avg;
        baseline_samples++;

        vTaskDelay(pdMS_TO_TICKS(100));
    }

    if (baseline_samples == 0) {
        ESP_LOGE(TAG, "Calibration failed: no baseline samples");
        return -1;
    }

    baseline = baseline_sum / baseline_samples;

    ESP_LOGI(TAG, "Baseline calibration complete");
    ESP_LOGI(TAG, "GSR baseline value: %d from %d averaged samples", baseline, baseline_samples);

    return baseline;
}

int gsr_sensor_get_baseline(void)
{
    return baseline;
}

float gsr_sensor_get_percentage_change(int current_value)
{
    if (baseline == 0) {
        return 0.0f;
    }

    return (((float)current_value - (float)baseline) / (float)baseline) * 100.0f;
}
