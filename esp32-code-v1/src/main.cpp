/*
  esp32_firmware.ino
  ------------------
  Minimal wireless testbed for DRL MIMO channel optimization.

  What this does every 500 ms:
    1. Reads RSSI of connected WiFi AP (the laptop hotspot)
    2. Reads current TX power
    3. Sends JSON to laptop over Serial:
         {"rssi": -65, "tx_dbm": 12.0, "channel": 6, "ts": 12345}
    4. Listens for a JSON command from laptop:
         {"set_power": 18.0}   (dBm, range 2..20)
    5. Applies the new TX power immediately

  Wiring: just USB cable to laptop — no extra wiring needed.

  Install in Arduino IDE:
    Board:   "ESP32 Dev Module"  (ESP32 by Espressif, install via Board Manager)
    Port:    whatever /dev/tty.usbserial-XXXX shows up
    Baud:    115200

  Change WIFI_SSID and WIFI_PASS below to your laptop hotspot name/password.
*/

#include <WiFi.h>
#include <ArduinoJson.h>      // install via Library Manager: "ArduinoJson" by Benoit Blanchon
#include "esp_wifi.h"         // low-level ESP-IDF API for TX power control

// ------- CHANGE THESE TO YOUR WIFI -------
const char* WIFI_SSID = "prashant008_fpkhr_5";   // ← your hotspot/router name
const char* WIFI_PASS = "Prakash321";         // ← your WiFi password
// ------------------------------------------

const int   REPORT_INTERVAL_MS = 500;
float       current_tx_dbm     = 12.0;   // starting TX power

// Convert dBm to ESP32 internal unit (0.25 dBm steps, 8..84)
int8_t dbm_to_esp_unit(float dbm) {
  int v = (int)(dbm * 4.0);
  if (v < 8)  v = 8;    // minimum ~2 dBm
  if (v > 80) v = 80;   // maximum 20 dBm (safe limit)
  return (int8_t)v;
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("{\"status\": \"booting\"}");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 20) {
    delay(500);
    tries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    // Set initial TX power
    esp_wifi_set_max_tx_power(dbm_to_esp_unit(current_tx_dbm));
    Serial.print("{\"status\": \"connected\", \"ip\": \"");
    Serial.print(WiFi.localIP());
    Serial.println("\"}");
  } else {
    Serial.println("{\"status\": \"wifi_failed\", \"note\": \"check SSID/PASS\"}");
  }
}

void loop() {
  // ---- 1. Send telemetry to laptop ----
  if (WiFi.status() == WL_CONNECTED) {
    int rssi = WiFi.RSSI();

    StaticJsonDocument<128> doc;
    doc["rssi"]    = rssi;
    doc["tx_dbm"]  = current_tx_dbm;
    doc["channel"] = WiFi.channel();
    doc["ts"]      = millis();

    serializeJson(doc, Serial);
    Serial.println();
  } else {
    Serial.println("{\"rssi\": -120, \"tx_dbm\": 0, \"status\": \"disconnected\"}");
    WiFi.reconnect();
  }

  // ---- 2. Read power command from laptop (non-blocking) ----
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();

    StaticJsonDocument<64> cmd;
    DeserializationError err = deserializeJson(cmd, line);
    if (!err && cmd.containsKey("set_power")) {
      float new_power = cmd["set_power"].as<float>();
      // clamp to safe range
      if (new_power < 2.0)  new_power = 2.0;
      if (new_power > 20.0) new_power = 20.0;

      current_tx_dbm = new_power;
      esp_wifi_set_max_tx_power(dbm_to_esp_unit(current_tx_dbm));

      // echo back confirmation
      StaticJsonDocument<64> ack;
      ack["ack_power"] = current_tx_dbm;
      serializeJson(ack, Serial);
      Serial.println();
    }
  }

  delay(REPORT_INTERVAL_MS);
}
