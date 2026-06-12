#ifndef NTC_THERMISTOR_H
#define NTC_THERMISTOR_H

#include "esp_err.h"
#include "esp_adc/adc_oneshot.h"

esp_err_t ntc_thermistor_init(adc_oneshot_unit_handle_t adc_handle);
int ntc_thermistor_read_raw(void);
float ntc_thermistor_raw_to_celsius(int raw_adc);
float ntc_thermistor_read_temperature_c(void);

#endif