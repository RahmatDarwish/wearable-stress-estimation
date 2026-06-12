#include "pulse_bpm.h"

#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#include "max30102.h"

#define SAMPLE_INTERVAL_MS 20
#define SAMPLE_COUNT 250

#define MIN_IR_FINGER_VALUE 50000
#define MIN_BPM 40.0f
#define MAX_BPM 130.0f

static const char *TAG = "PULSE_BPM";

esp_err_t pulse_bpm_calculate(float *bpm)
{
    if (bpm == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    uint32_t ir_values[SAMPLE_COUNT];

    uint64_t ir_sum = 0;

    ESP_LOGI(TAG, "Collecting IR samples for BPM...");

    for (int i = 0; i < SAMPLE_COUNT; i++) {
        uint32_t red = 0;
        uint32_t ir = 0;

        esp_err_t ret = max30102_read_fifo(&red, &ir);

        if (ret != ESP_OK) {
            ESP_LOGE(TAG, "Failed to read MAX30102 FIFO");
            return ret;
        }

        ir_values[i] = ir;
        ir_sum += ir;

        vTaskDelay(pdMS_TO_TICKS(SAMPLE_INTERVAL_MS));
    }

    float ir_average = (float)ir_sum / SAMPLE_COUNT;

    if (ir_average < MIN_IR_FINGER_VALUE) {
        ESP_LOGW(TAG, "No finger detected. Average IR: %.2f", ir_average);
        return ESP_ERR_INVALID_STATE;
    }

    uint32_t ir_min = ir_values[0];
    uint32_t ir_max = ir_values[0];

    for (int i = 1; i < SAMPLE_COUNT; i++) {
        if (ir_values[i] < ir_min) {
            ir_min = ir_values[i];
        }

        if (ir_values[i] > ir_max) {
            ir_max = ir_values[i];
        }
    }

    uint32_t amplitude = ir_max - ir_min;

    if (amplitude < 1000) {
        ESP_LOGW(TAG, "Pulse signal too weak. Amplitude: %lu", amplitude);
        return ESP_ERR_INVALID_STATE;
    }

    uint32_t threshold = ir_min + (amplitude * 75) / 100;

    int peak_count = 0;
    int first_peak_index = -1;
    int last_peak_index = -1;

    int last_detected_peak = -1000;
    int min_distance_between_peaks = 25; 

    for (int i = 1; i < SAMPLE_COUNT - 1; i++) {
        bool is_peak =
            ir_values[i] > ir_values[i - 1] &&
            ir_values[i] > ir_values[i + 1] &&
            ir_values[i] > threshold &&
            (i - last_detected_peak) > min_distance_between_peaks;

        if (is_peak) {
            if (first_peak_index == -1) {
                first_peak_index = i;
            }

            last_peak_index = i;
            last_detected_peak = i;
            peak_count++;
        }
    }

    if (peak_count < 2) {
        ESP_LOGW(TAG, "Not enough peaks detected. Peaks: %d", peak_count);
        return ESP_ERR_INVALID_STATE;
    }

    float time_between_first_and_last_peak_sec =
        ((float)(last_peak_index - first_peak_index) * SAMPLE_INTERVAL_MS) / 1000.0f;

    float calculated_bpm =
        ((float)(peak_count - 1) / time_between_first_and_last_peak_sec) * 60.0f;

    if (calculated_bpm < MIN_BPM || calculated_bpm > MAX_BPM) {
        ESP_LOGW(TAG, "Unrealistic BPM: %.2f", calculated_bpm);
        return ESP_ERR_INVALID_STATE;
    }

    *bpm = calculated_bpm;

    ESP_LOGI(TAG,
             "BPM calculated: %.2f | Peaks: %d | IR avg: %.2f | Amp: %lu",
             *bpm,
             peak_count,
             ir_average,
             amplitude);

    return ESP_OK;
}
