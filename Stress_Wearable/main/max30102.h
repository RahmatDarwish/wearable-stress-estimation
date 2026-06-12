#ifndef MAX30102_H
#define MAX30102_H

#include <stdint.h>
#include "esp_err.h"

esp_err_t max30102_init(void);
esp_err_t max30102_read_fifo(uint32_t *red_value, uint32_t *ir_value);

#endif