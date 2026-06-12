idf_component_register(
    SRCS
        "main.c"
        "adc_manager.c"
        "i2c_manager.c"
        "gsr_sensor.c"
        "ntc_thermistor.c"
        "max30102.c"
        "ble_server.c"
        "adxl345_sensor.c"
    INCLUDE_DIRS "."
    REQUIRES esp_adc driver bt nvs_flash
)

target_link_libraries(${COMPONENT_LIB} m)
