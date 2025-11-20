#!/usr/bin/env python3
"""
IMU Pen Dual-Model Live Recognition Demo
Real-time character recognition with both DTW and LSTM models
"""

import os
import sys
import time
import json
from pathlib import Path
import threading

sys.path.append(str(Path(__file__).parent.parent / "software"))

try:
    from imu_data_processor import IMUDataProcessor
    from dtw_character_recognizer import CharacterRecognizer
    from lstm_character_recognizer import LSTMCharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class DualModelLiveDemo:
    def __init__(self, port='COM6', baud=115200, model_mode='both'):
        self.port = port
        self.baud = baud
        self.processor = None
        self.model_mode = model_mode.lower()
        self.running = False
        
        # Setup paths
        self.project_root = Path(__file__).parent.parent
        self.models_dir = self.project_root / "models"
        
        # Initialize models based on mode
        self.dtw_recognizer = None
        self.lstm_recognizer = None
        
        if self.model_mode in ['dtw', 'both']:
            self.dtw_recognizer = CharacterRecognizer()
            
        if self.model_mode in ['lstm', 'both']:
            try:
                self.lstm_recognizer = LSTMCharacterRecognizer()
            except Exception as e:
                print(f"⚠️  LSTM model unavailable: {e}")
                if self.model_mode == 'lstm':
                    print("Falling back to DTW model")
                    self.dtw_recognizer = CharacterRecognizer()
                    self.model_mode = 'dtw'
                else:
                    self.model_mode = 'dtw'
        
        # Load models
        self.load_models()
    
    def load_models(self):
        """Load trained models"""
        print("🔄 Loading models...")
        
        # Load DTW model
        if self.dtw_recognizer:
            dtw_path = self.models_dir / "dtw" / "dtw_templates_latest.pkl"
            if dtw_path.exists():
                try:
                    self.dtw_recognizer.load_library(str(dtw_path))
                    dtw_labels = self.dtw_recognizer.list_labels()
                    print(f"✅ DTW model loaded: {sum(dtw_labels.values())} templates, {len(dtw_labels)} characters")
                except Exception as e:
                    print(f"❌ Failed to load DTW model: {e}")
                    self.dtw_recognizer = None
            else:
                print(f"❌ DTW model not found: {dtw_path}")
                self.dtw_recognizer = None
        
        # Load LSTM model
        if self.lstm_recognizer:
            lstm_path = self.models_dir / "lstm" / "lstm_model_latest"
            if lstm_path.exists():
                try:
                    self.lstm_recognizer.load_model(str(lstm_path))
                    print(f"✅ LSTM model loaded from: {lstm_path}")
                except Exception as e:
                    print(f"❌ Failed to load LSTM model: {e}")
                    self.lstm_recognizer = None
            else:
                print(f"❌ LSTM model not found: {lstm_path}")
                self.lstm_recognizer = None
        
        # Check if any models loaded
        if not self.dtw_recognizer and not self.lstm_recognizer:
            print("❌ No models available! Please train models first.")
            return False
        
        return True
    
    def recognize_with_models(self, data):
        """Get predictions from available models"""
        results = {}
        
        # DTW Recognition
        if self.dtw_recognizer:
            try:
                dtw_result = self.dtw_recognizer.recognize(data)
                if dtw_result and 'label' in dtw_result:
                    # Build top_3 from distances if available
                    top_3 = [(dtw_result['label'], dtw_result['confidence'])]
                    if 'distances' in dtw_result:
                        for label, dist in dtw_result['distances'][:3]:
                            similarity = 1.0 / (1.0 + dist)
                            if label not in [t[0] for t in top_3]:
                                top_3.append((label, similarity))
                    
                    results['dtw'] = {
                        'label': dtw_result['label'],
                        'confidence': dtw_result['confidence'],
                        'top_3': top_3[:3]
                    }
                else:
                    results['dtw'] = None
            except Exception as e:
                print(f"DTW error: {e}")
                results['dtw'] = None
        
        # LSTM Recognition
        if self.lstm_recognizer:
            try:
                lstm_result = self.lstm_recognizer.predict(data)
                if lstm_result and 'all_predictions' in lstm_result:
                    top_3 = [(p['label'], p['confidence']) for p in lstm_result['all_predictions'][:3]]
                    results['lstm'] = {
                        'label': lstm_result['prediction'],
                        'confidence': lstm_result['confidence'],
                        'top_3': top_3
                    }
                else:
                    results['lstm'] = None
            except Exception as e:
                print(f"LSTM error: {e}")
                results['lstm'] = None
        
        return results
    
    def print_recognition_results(self, results, timestamp):
        """Print formatted recognition results"""
        print(f"\n{'='*60}")
        print(f"🕒 Recognition at {time.strftime('%H:%M:%S', time.localtime(timestamp))}")
        print(f"{'='*60}")
        
        # DTW Results
        if 'dtw' in results and results['dtw']:
            dtw = results['dtw']
            print(f"📐 DTW:  '{dtw['label']}' (conf: {dtw['confidence']:.3f})")
            if len(dtw['top_3']) > 1:
                top_3_str = " | ".join([f"{label}:{conf:.3f}" for label, conf in dtw['top_3']])
                print(f"      Top-3: {top_3_str}")
        else:
            print(f"📐 DTW:  No prediction")
        
        # LSTM Results
        if 'lstm' in results and results['lstm']:
            lstm = results['lstm']
            print(f"🧠 LSTM: '{lstm['label']}' (conf: {lstm['confidence']:.3f})")
            if len(lstm['top_3']) > 1:
                top_3_str = " | ".join([f"{label}:{conf:.3f}" for label, conf in lstm['top_3']])
                print(f"      Top-3: {top_3_str}")
        else:
            print(f"🧠 LSTM: No prediction")
        
        # Agreement Analysis
        if ('dtw' in results and results['dtw'] and 
            'lstm' in results and results['lstm']):
            dtw_pred = results['dtw']['label']
            lstm_pred = results['lstm']['label']
            
            if dtw_pred == lstm_pred:
                print(f"✅ AGREEMENT: Both models predict '{dtw_pred}'")
            else:
                print(f"❌ DISAGREEMENT: DTW='{dtw_pred}' vs LSTM='{lstm_pred}'")
        
        print(f"{'='*60}")
    
    def start_demo(self, confidence_threshold=0.3, recognition_interval=2.0):
        """Start the dual-model live recognition demo"""
        print("="*60)
        print("IMU PEN DUAL-MODEL LIVE RECOGNITION DEMO")
        print("="*60)
        print(f"Model mode: {self.model_mode.upper()}")
        print(f"Confidence threshold: {confidence_threshold}")
        print(f"Recognition interval: {recognition_interval}s")
        
        if not self.dtw_recognizer and not self.lstm_recognizer:
            print("❌ No models loaded! Please train models first.")
            return
        
        try:
            # Setup processor
            self.processor = IMUDataProcessor(self.port, self.baud)
            if not self.processor.connect():
                print("❌ Failed to connect to IMU device")
                return
            
            # Setup stroke callback for automatic recognition
            last_recognition_time = {'time': 0}
            
            def on_stroke_detected(stroke_data):
                """Called when a complete stroke is detected"""
                current_time = time.time()
                
                # Rate limiting
                if current_time - last_recognition_time['time'] < recognition_interval:
                    return
                
                last_recognition_time['time'] = current_time
                
                try:
                    results = self.recognize_with_models(stroke_data)
                    
                    # Filter by confidence threshold
                    valid_results = {}
                    for model_name, result in results.items():
                        if result and result['confidence'] >= confidence_threshold:
                            valid_results[model_name] = result
                    
                    if valid_results:
                        self.print_recognition_results(results, current_time)
                    else:
                        print(f"⚪ Low confidence predictions (threshold: {confidence_threshold:.2f})")
                        
                except Exception as e:
                    print(f">>> Recognition error: {e}")
            
            # Set callback
            self.processor.set_stroke_callback(on_stroke_detected)
            
            # Start continuous reading
            self.processor.start_continuous_reading()
            
            print("\n🚀 System ready! Start drawing characters in the air...")
            print("Press Ctrl+C to stop")
            print("-" * 60)
            
            self.running = True
            
            # Keep running until interrupted
            try:
                while self.running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n👋 Demo stopped by user")
            
        except Exception as e:
            print(f"Demo failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.processor:
                self.processor.stop_continuous_reading()
                self.processor.disconnect()
            print("Demo ended")
    


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='IMU Pen Dual-Model Live Recognition Demo')
    parser.add_argument('--port', default='COM6', help='Serial port for IMU device')
    parser.add_argument('--model', choices=['dtw', 'lstm', 'both'], default='both', 
                       help='Model(s) to use: dtw, lstm, or both')
    parser.add_argument('--confidence', type=float, default=0.3, help='Minimum confidence threshold')
    parser.add_argument('--interval', type=float, default=2.0, help='Recognition interval in seconds')
    
    args = parser.parse_args()
    
    demo = DualModelLiveDemo(args.port, model_mode=args.model)
    demo.start_demo(confidence_threshold=args.confidence, recognition_interval=args.interval)

if __name__ == "__main__":
    main()