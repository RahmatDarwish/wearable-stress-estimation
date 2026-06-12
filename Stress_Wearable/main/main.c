#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_log.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "esp_adc/adc_oneshot.h"

#include "ble_server.h"
#include "adc_manager.h"
#include "i2c_manager.h"

#include "gsr_sensor.h"
#include "ntc_thermistor.h"
#include "max30102.h"
#include "adxl345_sensor.h"

static const char *TAG = "MAIN";

#define SENSOR_SAMPLE_INTERVAL_MS 1000
#define PPG_AVERAGE_INTERVAL_US (30LL * 1000000LL)

void app_main(void)
{
    ESP_ERROR_CHECK(adc_manager_init());
    ESP_ERROR_CHECK(i2c_manager_init());

    adc_oneshot_unit_handle_t adc_handle = adc_manager_get_handle();

    ESP_ERROR_CHECK(gsr_sensor_init(adc_handle));
    ESP_ERROR_CHECK(ntc_thermistor_init(adc_handle));
    ESP_ERROR_CHECK(max30102_init());
    ESP_ERROR_CHECK(adxl345_sensor_init());

    ESP_ERROR_CHECK(ble_server_init());

    int baseline = gsr_sensor_calibrate_baseline();

    if (baseline < 0) {
        ESP_LOGE(TAG, "Could not calibrate GSR baseline");
        return;
    }

    uint64_t ppg_red_sum = 0;
    uint64_t ppg_ir_sum = 0;
    uint32_t ppg_sample_count = 0;
    uint32_t averaged_red_value = 0;
    uint32_t averaged_ir_value = 0;
    bool ppg_average_ready = false;
    int64_t ppg_average_started_at = esp_timer_get_time();

    while (1) {
        int gsr_avg = gsr_sensor_read_average();

        if (gsr_avg < 0) {
            ESP_LOGE(TAG, "Could not read GSR value");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        int change_from_baseline = gsr_avg - gsr_sensor_get_baseline();
        float percentage_change = gsr_sensor_get_percentage_change(gsr_avg);

        int ntc_raw = ntc_thermistor_read_raw();

        if (ntc_raw < 0) {
            ESP_LOGE(TAG, "Could not read NTC value");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        float temperature = ntc_thermistor_raw_to_celsius(ntc_raw);

        if (temperature < -100.0f) {
            ESP_LOGW(TAG, "Invalid NTC temperature reading, skipping this sample");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        uint32_t red_value = 0;
        uint32_t ir_value = 0;

        esp_err_t max_ret = max30102_read_fifo(&red_value, &ir_value);

        if (max_ret != ESP_OK) {
            ESP_LOGW(TAG, "Could not read MAX30102 raw RED/IR values");
        } else {
            ppg_red_sum += red_value;
            ppg_ir_sum += ir_value;
            ppg_sample_count++;

            int64_t now = esp_timer_get_time();

            if ((now - ppg_average_started_at) >= PPG_AVERAGE_INTERVAL_US) {
                averaged_red_value = (uint32_t)(ppg_red_sum / ppg_sample_count);
                averaged_ir_value = (uint32_t)(ppg_ir_sum / ppg_sample_count);

                ppg_red_sum = 0;
                ppg_ir_sum = 0;
                ppg_sample_count = 0;
                ppg_average_ready = true;
                ppg_average_started_at = now;
            } else if (!ppg_average_ready && ppg_sample_count > 0) {
                averaged_red_value = (uint32_t)(ppg_red_sum / ppg_sample_count);
                averaged_ir_value = (uint32_t)(ppg_ir_sum / ppg_sample_count);
            }
        }

        adxl345_data_t acceleration = {0};

        esp_err_t acc_ret = adxl345_sensor_read(&acceleration);

        if (acc_ret != ESP_OK) {
            ESP_LOGW(TAG, "Could not read ADXL345 acceleration values");
        }

        ESP_LOGI(TAG,
                 "GSR avg: %d | Baseline: %d | Diff: %d | Change: %.2f%% | "
                 "NTC raw: %d | Temp: %.2f °C | RED avg: %lu | IR avg: %lu | "
                 "ACC X: %.3fg | ACC Y: %.3fg | ACC Z: %.3fg",
                 gsr_avg,
                 gsr_sensor_get_baseline(),
                 change_from_baseline,
                 percentage_change,
                 ntc_raw,
                 temperature,
                 (unsigned long)averaged_red_value,
                 (unsigned long)averaged_ir_value,
                 acceleration.acc_x_g,
                 acceleration.acc_y_g,
                 acceleration.acc_z_g);

        char ble_data[160];

        snprintf(
            ble_data,
            sizeof(ble_data),
            "GSR:%d,GSRChange:%.2f,Temp:%.2f,RED:%lu,IR:%lu,"
            "ACCX:%.3f,ACCY:%.3f,ACCZ:%.3f",
            gsr_avg,
            percentage_change,
            temperature,
            (unsigned long)averaged_red_value,
            (unsigned long)averaged_ir_value,
            acceleration.acc_x_g,
            acceleration.acc_y_g,
            acceleration.acc_z_g
        );

        ble_server_update_sensor_data(ble_data);

        vTaskDelay(pdMS_TO_TICKS(SENSOR_SAMPLE_INTERVAL_MS));
    }
}
