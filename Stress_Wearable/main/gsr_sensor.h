#ifndef GSR_SENSOR_H
#define GSR_SENSOR_H

#include "esp_err.h"
#include "esp_adc/adc_oneshot.h"

esp_err_t gsr_sensor_init(adc_oneshot_unit_handle_t adc_handle);
int gsr_sensor_read_average(void);
int gsr_sensor_calibrate_baseline(void);
int gsr_sensor_get_baseline(void);
float gsr_sensor_get_percentage_change(int current_value);

#endif