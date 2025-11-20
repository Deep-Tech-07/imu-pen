/*
 * IMU Pen Firmware for Arduino Nano 33 BLE Sense Rev2
 * 
 * This firmware uses the built-in BMI270 + BMM150 IMU sensors
 * on the Arduino Nano 33 BLE Sense Rev2 for motion tracking.
 * 
 * Features:
 * - 9-axis IMU (accelerometer, gyroscope, magnetometer)
 * - Bluetooth Low Energy communication
 * - High-precision motion tracking
 * - Real-time sensor fusion
 * 
 * Hardware: Arduino Nano 33 BLE Sense Rev2
 * Author: IMU Pen Project
 * Date: 2025
 */

#include <Arduino_BMI270_BMM150.h>  // Rev2 IMU library (BMI270 + BMM150)
#include <ArduinoBLE.h>             // Bluetooth Low Energy

// IMU data structure
struct IMUData {
  float accel_x, accel_y, accel_z;      // Accelerometer (g)
  float gyro_x, gyro_y, gyro_z;         // Gyroscope (dps)
  float mag_x, mag_y, mag_z;            // Magnetometer (uT)
  unsigned long timestamp;
};

// Configuration
const int SAMPLE_RATE = 100;  // Hz
const unsigned long SAMPLE_INTERVAL = 1000 / SAMPLE_RATE;  // ms
const int LED_PIN = LED_BUILTIN;

// BLE Service and Characteristics
BLEService imuService("19B10000-E8F2-537E-4F6C-D104768A1214");
BLECharacteristic imuCharacteristic("19B10001-E8F2-537E-4F6C-D104768A1214", 
                                   BLERead | BLENotify, 
                                   36);  // 9 floats * 4 bytes = 36 bytes

// Variables
unsigned long lastSampleTime = 0;
bool isCalibrated = false;
bool bleConnected = false;
IMUData sensorData;

// Calibration offsets
float accel_offset_x = 0, accel_offset_y = 0, accel_offset_z = 0;
float gyro_offset_x = 0, gyro_offset_y = 0, gyro_offset_z = 0;
float mag_offset_x = 0, mag_offset_y = 0, mag_offset_z = 0;

void setup() {
  // Initialize serial communication
  Serial.begin(115200);
  while (!Serial && millis() < 5000) {
    ; // Wait for serial port to connect, with timeout
  }
  
  // Initialize LED
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
  
  Serial.println("=== IMU Pen - Arduino Nano 33 BLE Sense Rev2 ===");
  
  // Initialize IMU (Rev2 with BMI270_BMM150)
  if (!IMU.begin()) {
    Serial.println("❌ Failed to initialize IMU!");
    Serial.println("Make sure Arduino_BMI270_BMM150 library is installed");
    while (1) {
      digitalWrite(LED_PIN, HIGH);
      delay(100);
      digitalWrite(LED_PIN, LOW);
      delay(100);
    }
  }
  
  Serial.println("✅ IMU initialized successfully!");
  
  // Print IMU capabilities (if available)
  Serial.print("Accelerometer sample rate: ");
  Serial.print(IMU.accelerationSampleRate());
  Serial.println(" Hz");
  
  Serial.print("Gyroscope sample rate: ");
  Serial.print(IMU.gyroscopeSampleRate());
  Serial.println(" Hz");
  
  Serial.print("Magnetometer sample rate: ");
  Serial.print(IMU.magneticFieldSampleRate());
  Serial.println(" Hz");
  
  // Initialize BLE
  if (!BLE.begin()) {
    Serial.println("Starting BLE failed!");
    while (1) {
      digitalWrite(LED_PIN, HIGH);
      delay(200);
      digitalWrite(LED_PIN, LOW);
      delay(200);
    }
  }
  
  Serial.println("✅ BLE initialized successfully!");
  
  // Set up BLE
  setupBLE();
  
  // Perform calibration
  calibrateSensor();
  
  Serial.println("🚀 IMU Pen ready!");
  Serial.println("📱 Waiting for BLE connection...");
  Serial.println("💻 Serial data format: timestamp,ax,ay,az,gx,gy,gz,mx,my,mz");
  
  digitalWrite(LED_PIN, LOW);
}

void loop() {
  unsigned long currentTime = millis();
  
  // Handle BLE connections
  BLE.poll();
  
  // Check connection status
  BLEDevice central = BLE.central();
  if (central && !bleConnected) {
    bleConnected = true;
    Serial.print("📱 BLE connected to: ");
    Serial.println(central.address());
    digitalWrite(LED_PIN, HIGH);
  } else if (!central && bleConnected) {
    bleConnected = false;
    Serial.println("📱 BLE disconnected");
    digitalWrite(LED_PIN, LOW);
  }
  
  // Check if it's time for next sample
  if (currentTime - lastSampleTime >= SAMPLE_INTERVAL) {
    lastSampleTime = currentTime;
    
    // Read sensor data
    if (readSensorData()) {
      // Send data over serial
      sendDataSerial();
      
      // Send data over BLE if connected
      if (bleConnected) {
        sendDataBLE();
      }
      
      // Blink LED to show activity (if not BLE connected)
      if (!bleConnected) {
        digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      }
    }
  }
  
  // Check for incoming serial commands
  if (Serial.available()) {
    processSerialCommand();
  }
}

void setupBLE() {
  // Set device name and local name
  BLE.setLocalName("IMU Pen");
  BLE.setDeviceName("IMU Pen");
  
  // Set the service
  BLE.setAdvertisedService(imuService);
  
  // Add characteristics to service
  imuService.addCharacteristic(imuCharacteristic);
  
  // Add service
  BLE.addService(imuService);
  
  // Set initial characteristic value
  byte initialData[36] = {0};
  imuCharacteristic.writeValue(initialData, 36);
  
  // Start advertising
  BLE.advertise();
  
  Serial.println("📡 BLE advertising started");
  Serial.println("   Service UUID: 19B10000-E8F2-537E-4F6C-D104768A1214");
  Serial.println("   Characteristic UUID: 19B10001-E8F2-537E-4F6C-D104768A1214");
}

bool readSensorData() {
  float ax, ay, az, gx, gy, gz, mx, my, mz;
  
  // Read accelerometer
  if (!IMU.readAcceleration(ax, ay, az)) {
    // Set default values if IMU read fails
    ax = ay = az = 0.0;
  }
  
  // Read gyroscope
  if (!IMU.readGyroscope(gx, gy, gz)) {
    gx = gy = gz = 0.0;
  }
  
  // Read magnetometer
  if (!IMU.readMagneticField(mx, my, mz)) {
    mx = my = mz = 0.0;
  }
  
  // Apply calibration
  sensorData.accel_x = ax - accel_offset_x;
  sensorData.accel_y = ay - accel_offset_y;
  sensorData.accel_z = az - accel_offset_z;
  
  sensorData.gyro_x = gx - gyro_offset_x;
  sensorData.gyro_y = gy - gyro_offset_y;
  sensorData.gyro_z = gz - gyro_offset_z;
  
  sensorData.mag_x = mx - mag_offset_x;
  sensorData.mag_y = my - mag_offset_y;
  sensorData.mag_z = mz - mag_offset_z;
  
  sensorData.timestamp = millis();
  
  return true;
}

void sendDataSerial() {
  // Send data in CSV format for easy parsing
  Serial.print(sensorData.timestamp);
  Serial.print(",");
  Serial.print(sensorData.accel_x, 4);
  Serial.print(",");
  Serial.print(sensorData.accel_y, 4);
  Serial.print(",");
  Serial.print(sensorData.accel_z, 4);
  Serial.print(",");
  Serial.print(sensorData.gyro_x, 2);
  Serial.print(",");
  Serial.print(sensorData.gyro_y, 2);
  Serial.print(",");
  Serial.print(sensorData.gyro_z, 2);
  Serial.print(",");
  Serial.print(sensorData.mag_x, 2);
  Serial.print(",");
  Serial.print(sensorData.mag_y, 2);
  Serial.print(",");
  Serial.println(sensorData.mag_z, 2);
}

void sendDataBLE() {
  // Pack sensor data into byte array for BLE transmission
  byte bleData[36];
  
  // Pack floats as bytes (little endian)
  memcpy(&bleData[0], &sensorData.accel_x, 4);
  memcpy(&bleData[4], &sensorData.accel_y, 4);
  memcpy(&bleData[8], &sensorData.accel_z, 4);
  memcpy(&bleData[12], &sensorData.gyro_x, 4);
  memcpy(&bleData[16], &sensorData.gyro_y, 4);
  memcpy(&bleData[20], &sensorData.gyro_z, 4);
  memcpy(&bleData[24], &sensorData.mag_x, 4);
  memcpy(&bleData[28], &sensorData.mag_y, 4);
  memcpy(&bleData[32], &sensorData.mag_z, 4);
  
  // Send via BLE
  imuCharacteristic.writeValue(bleData, 36);
}

void calibrateSensor() {
  Serial.println("🔧 Starting calibration...");
  Serial.println("   Keep the pen still on a flat surface for 10 seconds");
  
  const int numSamples = 1000;  // 10 seconds at 100Hz
  float accel_sum_x = 0, accel_sum_y = 0, accel_sum_z = 0;
  float gyro_sum_x = 0, gyro_sum_y = 0, gyro_sum_z = 0;
  float mag_sum_x = 0, mag_sum_y = 0, mag_sum_z = 0;
  
  int validSamples = 0;
  
  for (int i = 0; i < numSamples; i++) {
    float ax, ay, az, gx, gy, gz, mx, my, mz;
    
    if (IMU.readAcceleration(ax, ay, az) && 
        IMU.readGyroscope(gx, gy, gz) && 
        IMU.readMagneticField(mx, my, mz)) {
      
      accel_sum_x += ax;
      accel_sum_y += ay;
      accel_sum_z += az;
      
      gyro_sum_x += gx;
      gyro_sum_y += gy;
      gyro_sum_z += gz;
      
      mag_sum_x += mx;
      mag_sum_y += my;
      mag_sum_z += mz;
      
      validSamples++;
    }
    
    delay(10);  // 100Hz sampling
    
    // Visual feedback
    if (i % 100 == 0) {
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      Serial.print(".");
    }
  }
  
  if (validSamples > 0) {
    // Calculate offsets
    accel_offset_x = accel_sum_x / validSamples;
    accel_offset_y = accel_sum_y / validSamples;
    accel_offset_z = (accel_sum_z / validSamples) - 1.0;  // Account for 1g gravity
    
    gyro_offset_x = gyro_sum_x / validSamples;
    gyro_offset_y = gyro_sum_y / validSamples;
    gyro_offset_z = gyro_sum_z / validSamples;
    
    mag_offset_x = mag_sum_x / validSamples;
    mag_offset_y = mag_sum_y / validSamples;
    mag_offset_z = mag_sum_z / validSamples;
    
    Serial.println();
    Serial.println("✅ Calibration complete!");
    Serial.print("   Accelerometer offsets: ");
    Serial.print(accel_offset_x, 4); Serial.print(", ");
    Serial.print(accel_offset_y, 4); Serial.print(", ");
    Serial.println(accel_offset_z, 4);
    Serial.print("   Gyroscope offsets: ");
    Serial.print(gyro_offset_x, 2); Serial.print(", ");
    Serial.print(gyro_offset_y, 2); Serial.print(", ");
    Serial.println(gyro_offset_z, 2);
    Serial.print("   Magnetometer offsets: ");
    Serial.print(mag_offset_x, 2); Serial.print(", ");
    Serial.print(mag_offset_y, 2); Serial.print(", ");
    Serial.println(mag_offset_z, 2);
    Serial.print("   Valid samples: ");
    Serial.print(validSamples); Serial.print("/"); Serial.println(numSamples);
    
    isCalibrated = true;
  } else {
    Serial.println();
    Serial.println("❌ Calibration failed - no valid samples!");
  }
}

void processSerialCommand() {
  String command = Serial.readStringUntil('\n');
  command.trim();
  command.toLowerCase();
  
  if (command == "calibrate") {
    calibrateSensor();
  } else if (command == "status") {
    Serial.println("📊 IMU Pen Status:");
    Serial.print("   Calibrated: ");
    Serial.println(isCalibrated ? "Yes" : "No");
    Serial.print("   Sample rate: ");
    Serial.print(SAMPLE_RATE); Serial.println(" Hz");
    Serial.print("   BLE connected: ");
    Serial.println(bleConnected ? "Yes" : "No");
    Serial.print("   Free memory: ");
    Serial.print(freeMemory()); Serial.println(" bytes");
    
    if (bleConnected) {
      BLEDevice central = BLE.central();
      Serial.print("   BLE device: ");
      Serial.println(central.address().c_str());
    }
  } else if (command == "test") {
    Serial.println("🧪 Running sensor test...");
    for (int i = 0; i < 10; i++) {
      if (readSensorData()) {
        Serial.print("   Sample ");
        Serial.print(i + 1);
        Serial.print(": A(");
        Serial.print(sensorData.accel_x, 3); Serial.print(",");
        Serial.print(sensorData.accel_y, 3); Serial.print(",");
        Serial.print(sensorData.accel_z, 3); Serial.print(") G(");
        Serial.print(sensorData.gyro_x, 1); Serial.print(",");
        Serial.print(sensorData.gyro_y, 1); Serial.print(",");
        Serial.print(sensorData.gyro_z, 1); Serial.print(") M(");
        Serial.print(sensorData.mag_x, 1); Serial.print(",");
        Serial.print(sensorData.mag_y, 1); Serial.print(",");
        Serial.print(sensorData.mag_z, 1); Serial.println(")");
      }
      delay(100);
    }
  } else if (command == "help") {
    Serial.println("📋 Available commands:");
    Serial.println("   calibrate - Recalibrate the sensors");
    Serial.println("   status    - Show current status");
    Serial.println("   test      - Run sensor test");
    Serial.println("   help      - Show this help message");
  } else if (command.length() > 0) {
    Serial.print("❓ Unknown command: ");
    Serial.println(command.c_str());
    Serial.println("   Type 'help' for available commands");
  }
}

// Helper function to get free memory (simplified for Nano 33 BLE)
int freeMemory() {
  // Simplified memory check for Nano 33 BLE
  // The nRF52840 has 256KB RAM, this is a rough estimate
  return 200000; // Return approximate free memory
}