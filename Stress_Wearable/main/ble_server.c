#include "ble_server.h"

#include <stdio.h>
#include <string.h>
#include <stdbool.h>

#include "esp_log.h"
#include "nvs_flash.h"

#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"

#include "host/ble_hs.h"
#include "host/ble_uuid.h"
#include "host/ble_gatt.h"

#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"

static const char *TAG = "BLE_SERVER";

static uint16_t conn_handle = 0;
static uint16_t sensor_char_handle = 0;
static bool is_connected = false;

static char sensor_data[160] = "No data yet";

static const ble_uuid128_t sensor_service_uuid =
    BLE_UUID128_INIT(
        0x15, 0x9e, 0x2c, 0x43,
        0x6c, 0xe0,
        0x74, 0x8e,
        0x0e, 0x48,
        0x4c, 0xf8,
        0x9f, 0xa4, 0x0d, 0x88
    );

static const ble_uuid128_t sensor_char_uuid =
    BLE_UUID128_INIT(
        0xba, 0x63, 0xa2, 0xaa,
        0x55, 0x01,
        0x23, 0x80,
        0x7b, 0x4e,
        0x1d, 0x30,
        0xaa, 0x8f, 0xb6, 0x41
    );

static int sensor_char_access_cb(
    uint16_t conn_handle,
    uint16_t attr_handle,
    struct ble_gatt_access_ctxt *ctxt,
    void *arg
)
{
    switch (ctxt->op) {
        case BLE_GATT_ACCESS_OP_READ_CHR:
            os_mbuf_append(ctxt->om, sensor_data, strlen(sensor_data));
            return 0;

        default:
            return BLE_ATT_ERR_UNLIKELY;
    }
}

static const struct ble_gatt_svc_def gatt_services[] = {
    {
        .type = BLE_GATT_SVC_TYPE_PRIMARY,
        .uuid = &sensor_service_uuid.u,
        .characteristics = (struct ble_gatt_chr_def[]) {
            {
                .uuid = &sensor_char_uuid.u,
                .access_cb = sensor_char_access_cb,
                .val_handle = &sensor_char_handle,
                .flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY,
            },
            {
                0,
            }
        },
    },
    {
        0,
    },
};

static void ble_advertise(void);

static int ble_gap_event_cb(struct ble_gap_event *event, void *arg)
{
    switch (event->type) {
        case BLE_GAP_EVENT_CONNECT:
            if (event->connect.status == 0) {
                conn_handle = event->connect.conn_handle;
                is_connected = true;
                ESP_LOGI(TAG, "BLE connected");
            } else {
                ESP_LOGW(TAG, "BLE connection failed");
                ble_advertise();
            }
            return 0;

        case BLE_GAP_EVENT_DISCONNECT:
            ESP_LOGI(TAG, "BLE disconnected");
            is_connected = false;
            ble_advertise();
            return 0;

        case BLE_GAP_EVENT_SUBSCRIBE:
            ESP_LOGI(TAG, "BLE notify subscribe event");
            return 0;

        default:
            return 0;
    }
}

static void ble_advertise(void)
{
    struct ble_hs_adv_fields fields;
    memset(&fields, 0, sizeof(fields));

    const char *device_name = ble_svc_gap_device_name();

    fields.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    fields.name = (uint8_t *)device_name;
    fields.name_len = strlen(device_name);
    fields.name_is_complete = 1;

    int rc = ble_gap_adv_set_fields(&fields);

    if (rc != 0) {
        ESP_LOGE(TAG, "Failed to set BLE advertising fields, rc=%d", rc);
        return;
    }

    struct ble_gap_adv_params adv_params;
    memset(&adv_params, 0, sizeof(adv_params));

    adv_params.conn_mode = BLE_GAP_CONN_MODE_UND;
    adv_params.disc_mode = BLE_GAP_DISC_MODE_GEN;

    rc = ble_gap_adv_start(
        BLE_OWN_ADDR_PUBLIC,
        NULL,
        BLE_HS_FOREVER,
        &adv_params,
        ble_gap_event_cb,
        NULL
    );

    if (rc != 0) {
        ESP_LOGE(TAG, "Failed to start BLE advertising, rc=%d", rc);
    } else {
        ESP_LOGI(TAG, "BLE advertising as StressWearable");
    }
}

static void ble_on_sync(void)
{
    ble_advertise();
}

static void ble_host_task(void *param)
{
    nimble_port_run();
    nimble_port_freertos_deinit();
}

esp_err_t ble_server_init(void)
{
    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize NVS");
        return ret;
    }

    ret = nimble_port_init();

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize NimBLE");
        return ret;
    }

    ble_svc_gap_device_name_set("StressWearable");

    ble_svc_gap_init();
    ble_svc_gatt_init();

    ble_hs_cfg.sync_cb = ble_on_sync;

    int rc = ble_gatts_count_cfg(gatt_services);

    if (rc != 0) {
        ESP_LOGE(TAG, "Failed to count GATT services, rc=%d", rc);
        return ESP_FAIL;
    }

    rc = ble_gatts_add_svcs(gatt_services);

    if (rc != 0) {
        ESP_LOGE(TAG, "Failed to add GATT services, rc=%d", rc);
        return ESP_FAIL;
    }

    nimble_port_freertos_init(ble_host_task);

    ESP_LOGI(TAG, "BLE server initialized");

    return ESP_OK;
}

void ble_server_update_sensor_data(const char *data)
{
    if (data == NULL) {
        return;
    }

    strncpy(sensor_data, data, sizeof(sensor_data) - 1);
    sensor_data[sizeof(sensor_data) - 1] = '\0';

    if (is_connected) {
        struct os_mbuf *om =
            ble_hs_mbuf_from_flat(sensor_data, strlen(sensor_data));

        if (om != NULL) {
            int rc = ble_gattc_notify_custom(
                conn_handle,
                sensor_char_handle,
                om
            );

            if (rc != 0) {
                ESP_LOGW(TAG, "BLE notify failed, rc=%d", rc);
            }
        }
    }
}
