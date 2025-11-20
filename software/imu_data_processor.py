import serial
import time
import json
import threading
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
import numpy as np

@dataclass
class IMUData:
    timestamp: float
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    mag_x: float
    mag_y: float
    mag_z: float

class IMUDataProcessor:
    def __init__(self, port: str = 'COM3', baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate
        self.serial_conn = None
        self.is_recording = False
        self.current_stroke = []
        self.stroke_callback = None
        self.data_callback = None
        self.motion_threshold = 1.5
        self.stillness_timeout = 0.5
        self.last_motion_time = 0
        self.recording_thread = None
        self.stop_event = threading.Event()

    def connect(self) -> bool:
        try:
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=1)
            time.sleep(2)
            return True
        except Exception as e:
            print(f"Connection failed: {e}")
            return False

    def disconnect(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()

    def set_stroke_callback(self, callback: Callable[[List[Dict]], None]):
        self.stroke_callback = callback

    def set_data_callback(self, callback: Callable[[IMUData], None]):
        self.data_callback = callback

    def start_continuous_reading(self):
        if not self.serial_conn or not self.serial_conn.is_open:
            return False
        self.stop_event.clear()
        self.recording_thread = threading.Thread(target=self._read_loop)
        self.recording_thread.start()
        return True

    def stop_continuous_reading(self):
        if self.recording_thread and self.recording_thread.is_alive():
            self.stop_event.set()
            self.recording_thread.join()

    def _read_loop(self):
        while not self.stop_event.is_set():
            try:
                if self.serial_conn.in_waiting > 0:
                    line = self.serial_conn.readline().decode('utf-8').strip()
                    if line:
                        data = self._parse_line(line)
                        if data:
                            self._process_data(data)
                time.sleep(0.01)
            except Exception as e:
                print(f"Reading error: {e}")
                break

    def _parse_line(self, line: str) -> Optional[IMUData]:
        try:
            parts = line.split(',')
            if len(parts) >= 10:
                return IMUData(
                    timestamp=time.time(),
                    accel_x=float(parts[1]),
                    accel_y=float(parts[2]),
                    accel_z=float(parts[3]),
                    gyro_x=float(parts[4]),
                    gyro_y=float(parts[5]),
                    gyro_z=float(parts[6]),
                    mag_x=float(parts[7]),
                    mag_y=float(parts[8]),
                    mag_z=float(parts[9])
                )
        except:
            pass
        return None

    def _process_data(self, data: IMUData):
        if self.data_callback:
            self.data_callback(data)
        
        # Calculate motion magnitude
        motion = np.sqrt(data.accel_x**2 + data.accel_y**2 + data.accel_z**2)
        
        # Convert to dict for stroke recording
        data_dict = {
            'timestamp': data.timestamp,
            'accel_x': data.accel_x,
            'accel_y': data.accel_y,
            'accel_z': data.accel_z,
            'gyro_x': data.gyro_x,
            'gyro_y': data.gyro_y,
            'gyro_z': data.gyro_z,
            'mag_x': data.mag_x,
            'mag_y': data.mag_y,
            'mag_z': data.mag_z
        }
        
        if motion > self.motion_threshold:
            if not self.is_recording:
                self.is_recording = True
                self.current_stroke = []
            self.current_stroke.append(data_dict)
            self.last_motion_time = time.time()
        elif self.is_recording and (time.time() - self.last_motion_time) > self.stillness_timeout:
            self.is_recording = False
            if len(self.current_stroke) > 10 and self.stroke_callback:
                self.stroke_callback(self.current_stroke.copy())
            self.current_stroke = []

    def record_stroke(self, duration: float = 5.0) -> List[Dict]:
        if not self.serial_conn or not self.serial_conn.is_open:
            return []
        
        stroke_data = []
        start_time = time.time()
        
        while time.time() - start_time < duration:
            try:
                if self.serial_conn.in_waiting > 0:
                    line = self.serial_conn.readline().decode('utf-8').strip()
                    if line:
                        data = self._parse_line(line)
                        if data:
                            stroke_data.append({
                                'timestamp': data.timestamp,
                                'accel_x': data.accel_x,
                                'accel_y': data.accel_y,
                                'accel_z': data.accel_z,
                                'gyro_x': data.gyro_x,
                                'gyro_y': data.gyro_y,
                                'gyro_z': data.gyro_z,
                                'mag_x': data.mag_x,
                                'mag_y': data.mag_y,
                                'mag_z': data.mag_z
                            })
                time.sleep(0.01)
            except Exception as e:
                print(f"Recording error: {e}")
                break
        
        return stroke_data
