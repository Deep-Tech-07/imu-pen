# Arduino Libraries Required

To compile the IMU pen firmware, you need to install the following libraries in the Arduino IDE:

## Required Libraries

1. **Adafruit MPU6050 Library**
   - Library Manager: Search for "Adafruit MPU6050"
   - Version: Latest stable version
   - Author: Adafruit

2. **Adafruit Sensor Library**
   - Library Manager: Search for "Adafruit Unified Sensor"
   - Version: Latest stable version  
   - Author: Adafruit
   - Note: This is a dependency for the MPU6050 library

3. **Wire Library**
   - Built-in Arduino library for I2C communication
   - No installation required

## Installation Instructions

### Method 1: Arduino IDE Library Manager
1. Open Arduino IDE
2. Go to Sketch → Include Library → Manage Libraries
3. Search for "Adafruit MPU6050"
4. Click Install (this will also install dependencies)
5. Search for "Adafruit Unified Sensor" if not automatically installed
6. Click Install

### Method 2: Manual Installation
1. Download libraries from GitHub:
   - https://github.com/adafruit/Adafruit_MPU6050
   - https://github.com/adafruit/Adafruit_Sensor
2. Extract to your Arduino libraries folder
3. Restart Arduino IDE

## Board Configuration

- **Board**: Arduino Nano (or Arduino Uno)
- **Processor**: ATmega328P (Old Bootloader for clone boards)
- **Port**: Select the appropriate COM port
- **Baud Rate**: 115200 (for serial monitor)

## Compilation Notes

- The firmware uses approximately 8KB of flash memory
- RAM usage is minimal (~500 bytes)
- Compatible with Arduino Nano, Uno, and similar boards
- Tested with Arduino IDE 1.8.x and 2.x

## Troubleshooting

If you encounter compilation errors:

1. **MPU6050.h not found**: Install Adafruit MPU6050 library
2. **Adafruit_Sensor.h not found**: Install Adafruit Unified Sensor library
3. **Board not recognized**: Check board selection and COM port
4. **Upload fails**: Try selecting "ATmega328P (Old Bootloader)" for clone boards