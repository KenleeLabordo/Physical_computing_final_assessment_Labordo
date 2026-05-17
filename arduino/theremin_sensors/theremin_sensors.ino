/*
 * Dual HC-SR04 @ 200000 baud — sends RAW cm only (filtering on PC).
 * A (tremolo): TRIG 5, ECHO 4
 * B (pitch):   TRIG 8, ECHO 9
 *
 * Line: rawA,rawB\n   (-1.000 = no echo)
 * Crosstalk: wait BETWEEN_SENSORS_MS between pings; PING_PERIOD_MS between cycles.
 */

#include <math.h>

const uint8_t TRIG_A = 5;
const uint8_t ECHO_A = 4;
const uint8_t TRIG_B = 8;
const uint8_t ECHO_B = 9;

const uint32_t BAUD = 200000;
const uint32_t ECHO_TIMEOUT_US = 25000;

// Discard obvious garbage before UART (still filtered again in Python)
const float RAW_MIN_CM = 2.0f;
const float RAW_MAX_CM = 120.0f;

const uint32_t BETWEEN_SENSORS_MS = 50;
const uint32_t PING_PERIOD_MS = 80;

static float measureRawCm(uint8_t trigPin, uint8_t echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  unsigned long us = pulseIn(echoPin, HIGH, ECHO_TIMEOUT_US);
  if (us == 0) {
    return -1.0f;
  }

  float cm = (us * 0.0343f) / 2.0f;
  if (cm < RAW_MIN_CM || cm > RAW_MAX_CM) {
    return -1.0f;
  }
  return cm;
}

void setup() {
  pinMode(TRIG_A, OUTPUT);
  pinMode(ECHO_A, INPUT);
  pinMode(TRIG_B, OUTPUT);
  pinMode(ECHO_B, INPUT);
  Serial.begin(BAUD);
  while (!Serial) {
    ;
  }
}

void loop() {
  uint32_t t0 = millis();

  float a = measureRawCm(TRIG_A, ECHO_A);
  delay(BETWEEN_SENSORS_MS);
  float b = measureRawCm(TRIG_B, ECHO_B);

  Serial.print(a, 3);
  Serial.print(',');
  Serial.println(b, 3);

  uint32_t elapsed = millis() - t0;
  if (elapsed < PING_PERIOD_MS) {
    delay(PING_PERIOD_MS - elapsed);
  }
}
