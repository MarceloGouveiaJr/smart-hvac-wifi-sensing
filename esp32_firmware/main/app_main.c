/*
 * Arquitetura Edge-IoT - Extração de CSI e MQTT
 * Adaptado do projeto oficial "csi_recv" do ESP-IDF.
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "nvs_flash.h"
#include "esp_mac.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "mqtt_client.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

// --- 1. CONFIGURAÇÕES DA REDE E MQTT ---
#define WIFI_SSID           "SEU_SSID_AQUI"
#define WIFI_PASS           "SUA_SENHA_AQUI"
#define MQTT_BROKER_URI     "mqtt://10.42.0.1"       // Gateway da Raspberry Pi (wlan0)
#define MQTT_TOPIC          "cnpem/aro/csi/node_x"   // Identificador deste nó

static const char *TAG = "csi_mqtt";

esp_mqtt_client_handle_t mqtt_client = NULL;
static bool csi_initialized = false;

static void wifi_csi_init(void);
static void mqtt_app_start(void);

// --- 2. EVENT HANDLER DO WI-FI ---
static void wifi_event_handler(void* arg, esp_event_base_t event_base,
                                int32_t event_id, void* event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGI(TAG, "Wi-Fi desconectado. Tentando reconectar...");
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
        ESP_LOGI(TAG, "Conectado com sucesso! IP obtido: " IPSTR, IP2STR(&event->ip_info.ip));
        
        mqtt_app_start();
        if (!csi_initialized) {
            wifi_csi_init();
            csi_initialized = true;
        }
    }
}

// --- 3. INICIALIZAÇÃO DO WI-FI (MODO STA) ---
static void wifi_init_sta(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    cfg.csi_enable = 1; // Garante que o driver aloque memória para o CSI
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASS,
        },
    };

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_LOGI(TAG, "Wi-Fi iniciado. Conectando a %s...", WIFI_SSID);
    esp_wifi_connect();
}

// --- 4. INICIALIZAÇÃO DO MQTT ---
static void mqtt_app_start(void)
{
    if (mqtt_client != NULL) {
        return;
    }

    esp_mqtt_client_config_t mqtt_cfg = {
        .broker.address.uri = MQTT_BROKER_URI,
    };
    mqtt_client = esp_mqtt_client_init(&mqtt_cfg);
    esp_mqtt_client_start(mqtt_client);
    ESP_LOGI(TAG, "Cliente MQTT iniciado em %s", MQTT_BROKER_URI);
}

// --- 5. CALLBACK DE RECEPÇÃO DO CSI ---
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->len == 0) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl;
    static uint32_t s_count = 0;
    
    int8_t rssi = rx_ctrl->rssi;
    uint8_t *mac = info->mac;

    // Publica a cada 10 pacotes para evitar sobrecarga na fila MQTT
    if (mqtt_client && (s_count % 10 == 0)) {
        char payload_json[1024];
        int offset = snprintf(payload_json, sizeof(payload_json), 
                 "{\"id\":%lu, \"mac\":\"%02x:%02x:%02x:%02x:%02x:%02x\", \"rssi\":%d, \"len\":%d, \"csi\":[",
                 (unsigned long)s_count, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], rssi, info->len);

        for (int i = 0; i < info->len; i++) {
            if (i > 0) {
                offset += snprintf(payload_json + offset, sizeof(payload_json) - offset, ",");
            }
            offset += snprintf(payload_json + offset, sizeof(payload_json) - offset, "%d", (int8_t)info->buf[i]);
            
            if (offset >= (int)sizeof(payload_json) - 10) {
                break;
            }
        }
        snprintf(payload_json + offset, sizeof(payload_json) - offset, "]}");

        esp_mqtt_client_publish(mqtt_client, MQTT_TOPIC, payload_json, 0, 0, 0);
    }
    
    s_count++;
}

// --- 6. CONFIGURAÇÃO E ATIVAÇÃO DO CSI ---
static void wifi_csi_init(void)
{
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = true,
        .manu_scale        = false,
        .shift             = false,
    };
    
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    
    ESP_LOGI(TAG, "Configuração CSI finalizada. Aguardando pacotes...");
}

// --- MAIN ---
void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    wifi_init_sta();

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}