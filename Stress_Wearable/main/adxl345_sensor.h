#ifndef ADXL345_SENSOR_H
#define ADXL345_SENSOR_H

#include "esp_err.h"

typedef struct {
    float acc_x_g;
    float acc_y_g;
    float acc_z_g;
} adxl345_data_t;

esp_err_t adxl345_sensor_init(void);
esp_err_t adxl345_sensor_read(adxl345_data_t *data);

#endif
