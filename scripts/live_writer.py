#!/usr/bin/env python3
"""
Live Writer - Real-time Text Writing with IMU Pen
Captures air-writing and saves recognized text to a file
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent / "software"))

try:
    from imu_data_processor import IMUDataProcessor
    from lstm_character_recognizer import LSTMCharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class LiveWriter:
    def __init__(self, port='COM6', baud=115200, output_file='output.txt'):
        self.port = port
        self.baud = baud
        self.processor = None
        self.recognizer = None
        self.running = False
        
        # Setup paths
        self.project_root = Path(__file__).parent.parent
        self.models_dir = self.project_root / "models"
        self.output_file = self.project_root / output_file
        
        # Text buffer
        self.recognized_text = []
        
        print("✍️  IMU Pen Live Writer")
        print(f"Output file: {self.output_file}")
    
    def load_model(self):
        """Load LSTM model"""
        print("\n🔄 Loading LSTM model...")
        
        lstm_path = self.models_dir / "lstm" / "lstm_model_latest"
        if not lstm_path.exists():
            print(f"❌ LSTM model not found: {lstm_path}")
            print("💡 Train the LSTM model first")
            return False
        
        try:
            self.recognizer = LSTMCharacterRecognizer()
            self.recognizer.load_model(str(lstm_path))
            print(f"✅ LSTM model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return False
    
    def recognize_character(self, stroke_data):
        """Recognize character from stroke data"""
        try:
            result = self.recognizer.predict(stroke_data)
            if result and 'prediction' in result:
                return result['prediction'], result['confidence']
            return None, 0.0
        except Exception as e:
            print(f"Recognition error: {e}")
            return None, 0.0
    
    def save_text(self):
        """Save recognized text to file"""
        try:
            with open(self.output_file, 'w', encoding='utf-8') as f:
                text = ''.join(self.recognized_text)
                f.write(text)
            return True
        except Exception as e:
            print(f"Error saving file: {e}")
            return False
    
    def display_status(self):
        """Display current recognized text"""
        text = ''.join(self.recognized_text)
        print(f"\n{'='*60}")
        print(f"📝 Current Text ({len(self.recognized_text)} characters):")
        print(f"{'='*60}")
        print(f"{text}")
        print(f"{'='*60}")
        print(f"💾 Saved to: {self.output_file.name}")
        print(f"{'='*60}\n")
    
    def start_writing(self, confidence_threshold=0.3, min_interval=0.5):
        """Start the live writing session"""
        print("\n" + "="*60)
        print("🚀 LIVE WRITER - START WRITING IN THE AIR!")
        print("="*60)
        print(f"Confidence threshold: {confidence_threshold}")
        print(f"Minimum interval: {min_interval}s")
        print("\nCommands:")
        print("  • Draw characters in the air to write")
        print("  • Text saves automatically to output.txt")
        print("  • Press Ctrl+C to stop and finalize")
        print("-" * 60)
        
        if not self.recognizer:
            print("❌ Model not loaded!")
            return
        
        try:
            # Setup IMU processor
            self.processor = IMUDataProcessor(self.port, self.baud)
            if not self.processor.connect():
                print("❌ Failed to connect to IMU device")
                return
            
            # Track timing
            last_recognition_time = {'time': 0}
            
            def on_stroke_detected(stroke_data):
                """Called when a complete stroke is detected"""
                current_time = time.time()
                
                # Rate limiting
                if current_time - last_recognition_time['time'] < min_interval:
                    return
                
                last_recognition_time['time'] = current_time
                
                # Recognize character
                char, confidence = self.recognize_character(stroke_data)
                
                if char and confidence >= confidence_threshold:
                    # Add to text buffer
                    self.recognized_text.append(char)
                    
                    # Save to file
                    self.save_text()
                    
                    # Display update
                    print(f"\n✅ Recognized: '{char}' (confidence: {confidence:.3f})")
                    self.display_status()
                else:
                    if char:
                        print(f"⚪ Low confidence: '{char}' ({confidence:.3f}) - ignored")
                    else:
                        print(f"⚪ No prediction")
            
            # Set callback
            self.processor.set_stroke_callback(on_stroke_detected)
            
            # Start continuous reading
            self.processor.start_continuous_reading()
            
            print("\n🚀 Writer ready! Start drawing characters...")
            print("✍️  Writing to: " + str(self.output_file))
            
            self.running = True
            
            # Keep running until interrupted
            try:
                while self.running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n\n👋 Writing session ended by user")
                self.display_status()
                print("\n✅ Final text saved!")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.processor:
                self.processor.stop_continuous_reading()
                self.processor.disconnect()
            print("\nSession ended.")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='IMU Pen Live Writer')
    parser.add_argument('--port', default='COM6', help='Serial port for IMU device')
    parser.add_argument('--output', default='output.txt', help='Output text file')
    parser.add_argument('--confidence', type=float, default=0.4, 
                       help='Minimum confidence threshold (default: 0.4)')
    parser.add_argument('--interval', type=float, default=0.5, 
                       help='Minimum interval between recognitions in seconds (default: 0.5)')
    
    args = parser.parse_args()
    
    writer = LiveWriter(args.port, output_file=args.output)
    
    if writer.load_model():
        writer.start_writing(
            confidence_threshold=args.confidence,
            min_interval=args.interval
        )
    else:
        print("❌ Failed to initialize writer")

if __name__ == "__main__":
    main()
