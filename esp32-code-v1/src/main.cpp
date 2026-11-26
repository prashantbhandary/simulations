/*
  main.cpp  —  ESP32 WiFi HTTP server for DRL MIMO channel testbed
  -----------------------------------------------------------------
  Runs a tiny HTTP server on the local WiFi network so the DRL laptop
  can talk to the ESP32 over the network (no USB cable needed between them).

  Endpoints:
    GET  http://<esp32-ip>/        → {"rssi":-65,"tx_dbm":12.0,"channel":6,"ts":12345}
    GET  http://<esp32-ip>/power?p=18.0  → sets TX power to 18 dBm, returns {"ok":1,"tx_dbm":18.0}

  On boot: prints IP address on Serial (115200).
  Open Serial Monitor on the laptop that has USB — note the IP, use it in esp32_deploy.py.
*/

#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#include "esp_wifi.h"

// ------- YOUR WIFI -------
// Fill in your own WiFi network name and password before flashing.
// Never commit real credentials.
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
// -------------------------

WebServer server(80);
float current_tx_dbm = 12.0;

int8_t dbm_to_esp_unit(float dbm) {
  int v = (int)(dbm * 4.0);
  if (v < 8)  v = 8;
  if (v > 80) v = 80;
  return (int8_t)v;
}

// GET /  →  current RSSI + TX power as JSON
void handleData() {
  StaticJsonDocument<128> doc;
  doc["rssi"]    = WiFi.RSSI();
  doc["tx_dbm"]  = current_tx_dbm;
  doc["channel"] = WiFi.channel();
  doc["ts"]      = millis();

  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

// GET /power?p=18.0  →  set TX power
void handleSetPower() {
  if (server.hasArg("p")) {
    float p = server.arg("p").toFloat();
    if (p < 2.0)  p = 2.0;
    if (p > 20.0) p = 20.0;
    current_tx_dbm = p;
    esp_wifi_set_max_tx_power(dbm_to_esp_unit(p));

    StaticJsonDocument<64> ack;
    ack["ok"]     = 1;
    ack["tx_dbm"] = current_tx_dbm;
    String out;
    serializeJson(ack, out);
    server.send(200, "application/json", out);

    Serial.printf("[power] set to %.1f dBm\n", current_tx_dbm);
  } else {
    server.send(400, "text/plain", "missing ?p=");
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n[boot] connecting to WiFi...");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 30) {
    delay(500);
    Serial.print(".");
    tries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    esp_wifi_set_max_tx_power(dbm_to_esp_unit(current_tx_dbm));
    Serial.printf("\n[wifi] connected!  IP: %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("[wifi] channel: %d   RSSI: %d dBm\n", WiFi.channel(), WiFi.RSSI());
    Serial.println("[http] server running on port 80");
    Serial.printf("[http] test in browser: http://%s/\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\n[error] WiFi failed — check SSID/PASS");
  }

  server.on("/",      handleData);
  server.on("/power", handleSetPower);
  server.begin();
}

void loop() {
  server.handleClient();

  // Print RSSI to Serial every 2 s for monitoring
  static unsigned long last = 0;
  if (millis() - last > 2000) {
    Serial.printf("[live] RSSI=%d dBm  TX=%.1f dBm\n", WiFi.RSSI(), current_tx_dbm);
    last = millis();
  }
}
