#!/usr/bin/env python3
"""
LSTM Model Validation Script
Validates trained LSTM models against test data
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

# Add software directory to path
script_dir = Path(__file__).parent
software_dir = script_dir.parent / "software"
sys.path.insert(0, str(software_dir))

try:
    from lstm_character_recognizer import LSTMCharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class LSTMValidator:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.val_data_dir = self.project_root / "Dataset" / "val_data"
        self.models_dir = self.project_root / "models" / "lstm"
        
        print("🔍 LSTM Model Validation")
        print(f"Validation data: {self.val_data_dir}")
        print(f"LSTM models: {self.models_dir}")
    
    def load_validation_data(self):
        """Load validation data from organized structure"""
        print("\n📊 Loading validation data...")
        
        if not self.val_data_dir.exists():
            print(f"❌ Validation data directory not found: {self.val_data_dir}")
            print("💡 Run dataset split first to create val_data folder")
            return None, 0
        
        # Load validation files
        val_files = []
        val_files.extend(list((self.val_data_dir / "capital").glob("*.json")))
        val_files.extend(list((self.val_data_dir / "lowercase").glob("*.json")))
        val_files.extend(list((self.val_data_dir / "numbers").glob("*.json")))
        
        if not val_files:
            print("❌ No validation data found")
            return None, 0
        
        print(f"Found {len(val_files)} validation files")
        
        # Load and organize data
        dataset = {}
        loaded_count = 0
        
        for file_path in val_files:
            try:
                # Extract label based on folder structure
                base_char = file_path.stem.split('_')[0]
                
                if file_path.parent.name == "capital":
                    label = base_char.upper()
                elif file_path.parent.name == "lowercase":
                    label = base_char.lower()
                elif file_path.parent.name == "numbers":
                    label = base_char
                else:
                    label = base_char.upper()  # fallback
                
                # Load data
                with open(file_path, 'r') as f:
                    sample_data = json.load(f)
                
                if sample_data and len(sample_data) > 10:  # Minimum length check
                    if label not in dataset:
                        dataset[label] = []
                    dataset[label].append({
                        'data': sample_data,
                        'filename': file_path.name
                    })
                    loaded_count += 1
                else:
                    print(f"⚠️  Skipped {file_path.name}: too short ({len(sample_data) if sample_data else 0} points)")
                    
            except Exception as e:
                print(f"⚠️  Error loading {file_path.name}: {e}")
        
        print(f"✅ Loaded {loaded_count} validation samples")
        print(f"📋 Characters: {sorted(dataset.keys())}")
        
        # Show dataset statistics
        for label, samples in sorted(dataset.items()):
            print(f"   {label}: {len(samples)} samples")
        
        return dataset, loaded_count
    
    def load_lstm_model(self, model_path=None):
        """Load LSTM model"""
        if model_path is None:
            model_path = self.models_dir / "lstm_model_latest"
        
        if not model_path.exists():
            print(f"❌ LSTM model not found: {model_path}")
            return None
        
        print(f"\n🔄 Loading LSTM model: {model_path.name}")
        
        try:
            recognizer = LSTMCharacterRecognizer()
            recognizer.load_model(str(model_path))
            
            print(f"✅ LSTM model loaded successfully")
            print(f"📊 Model ready for validation")
            
            return recognizer
            
        except Exception as e:
            print(f"❌ Error loading LSTM model: {e}")
            return None
    
    def validate_model(self, recognizer, validation_dataset, top_k=3):
        """Validate LSTM model against validation data"""
        print(f"\n🎯 Running LSTM validation...")
        print(f"Testing with top-{top_k} predictions")
        
        # Track results
        results = {
            'total_samples': 0,
            'correct_predictions': 0,
            'top_k_correct': 0,
            'per_character': defaultdict(lambda: {'total': 0, 'correct': 0, 'top_k_correct': 0}),
            'confusion_matrix': defaultdict(Counter),
            'prediction_details': [],
            'error_cases': [],
            'confidence_scores': []
        }
        
        start_time = time.time()
        
        # Test each validation sample
        for true_label, samples in validation_dataset.items():
            for sample in samples:
                sample_data = sample['data']
                filename = sample['filename']
                
                try:
                    # Get predictions
                    predictions = recognizer.predict_stroke(sample_data, return_top_k=top_k)
                    
                    if predictions:
                        predicted_label = predictions[0][0]  # Top prediction
                        confidence = predictions[0][1]
                        
                        # Check if correct
                        is_correct = (predicted_label == true_label)
                        is_top_k_correct = any(pred[0] == true_label for pred in predictions)
                        
                        # Update results
                        results['total_samples'] += 1
                        if is_correct:
                            results['correct_predictions'] += 1
                        if is_top_k_correct:
                            results['top_k_correct'] += 1
                        
                        # Store confidence scores
                        results['confidence_scores'].append(confidence)
                        
                        # Per-character stats
                        char_stats = results['per_character'][true_label]
                        char_stats['total'] += 1
                        if is_correct:
                            char_stats['correct'] += 1
                        if is_top_k_correct:
                            char_stats['top_k_correct'] += 1
                        
                        # Confusion matrix
                        results['confusion_matrix'][true_label][predicted_label] += 1
                        
                        # Store prediction details
                        pred_detail = {
                            'filename': filename,
                            'true_label': true_label,
                            'predicted_label': predicted_label,
                            'confidence': confidence,
                            'is_correct': is_correct,
                            'top_predictions': predictions
                        }
                        results['prediction_details'].append(pred_detail)
                        
                        # Track error cases
                        if not is_correct:
                            results['error_cases'].append(pred_detail)
                    
                    else:
                        print(f"⚠️  No prediction for {filename}")
                        results['total_samples'] += 1
                        results['per_character'][true_label]['total'] += 1
                        
                except Exception as e:
                    print(f"⚠️  Error processing {filename}: {e}")
                    results['total_samples'] += 1
                    results['per_character'][true_label]['total'] += 1
        
        validation_time = time.time() - start_time
        
        # Calculate metrics
        if results['total_samples'] > 0:
            accuracy = results['correct_predictions'] / results['total_samples']
            top_k_accuracy = results['top_k_correct'] / results['total_samples']
        else:
            accuracy = 0.0
            top_k_accuracy = 0.0
        
        # Calculate confidence statistics
        if results['confidence_scores']:
            mean_confidence = np.mean(results['confidence_scores'])
            std_confidence = np.std(results['confidence_scores'])
        else:
            mean_confidence = 0.0
            std_confidence = 0.0
        
        results['accuracy'] = accuracy
        results['top_k_accuracy'] = top_k_accuracy
        results['validation_time'] = validation_time
        results['mean_confidence'] = mean_confidence
        results['std_confidence'] = std_confidence
        
        return results
    
    def print_validation_results(self, results, top_k=3):
        """Print detailed validation results"""
        print(f"\n📊 LSTM Validation Results")
        print(f"═" * 50)
        
        # Overall metrics
        total = results['total_samples']
        correct = results['correct_predictions']
        top_k_correct = results['top_k_correct']
        accuracy = results['accuracy']
        top_k_accuracy = results['top_k_accuracy']
        val_time = results['validation_time']
        mean_conf = results['mean_confidence']
        std_conf = results['std_confidence']
        
        print(f"🎯 Overall Performance:")
        print(f"   Total samples: {total}")
        print(f"   Correct predictions: {correct}/{total} ({accuracy:.3f})")
        print(f"   Top-{top_k} accuracy: {top_k_correct}/{total} ({top_k_accuracy:.3f})")
        print(f"   Mean confidence: {mean_conf:.3f} ± {std_conf:.3f}")
        print(f"   Validation time: {val_time:.2f} seconds")
        print(f"   Average time per sample: {val_time/total*1000:.1f}ms")
        
        # Per-character performance
        print(f"\n📋 Per-Character Performance:")
        char_stats = results['per_character']
        for char in sorted(char_stats.keys()):
            stats = char_stats[char]
            char_acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            char_top_k = stats['top_k_correct'] / stats['total'] if stats['total'] > 0 else 0
            print(f"   {char}: {stats['correct']}/{stats['total']} ({char_acc:.3f}) | Top-{top_k}: {char_top_k:.3f}")
        
        # Confusion matrix (top errors)
        print(f"\n🔀 Top Confusion Cases:")
        confusion = results['confusion_matrix']
        error_counts = []
        
        for true_label, predictions in confusion.items():
            for pred_label, count in predictions.items():
                if true_label != pred_label and count > 0:
                    error_counts.append((count, true_label, pred_label))
        
        error_counts.sort(reverse=True)
        for count, true_label, pred_label in error_counts[:10]:
            print(f"   {true_label} → {pred_label}: {count} times")
        
        # Confidence analysis
        if results['confidence_scores']:
            # Separate confidence scores by correctness
            correct_confidences = []
            incorrect_confidences = []
            
            for detail in results['prediction_details']:
                if detail['is_correct']:
                    correct_confidences.append(detail['confidence'])
                else:
                    incorrect_confidences.append(detail['confidence'])
            
            print(f"\n📈 Confidence Analysis:")
            if correct_confidences:
                print(f"   Correct predictions: {np.mean(correct_confidences):.3f} ± {np.std(correct_confidences):.3f}")
            if incorrect_confidences:
                print(f"   Incorrect predictions: {np.mean(incorrect_confidences):.3f} ± {np.std(incorrect_confidences):.3f}")
        
        # Sample error cases
        if results['error_cases']:
            print(f"\n❌ Sample Error Cases:")
            for i, error in enumerate(results['error_cases'][:5]):
                print(f"   {i+1}. {error['filename']}: {error['true_label']} → {error['predicted_label']} (conf: {error['confidence']:.3f})")
        
        return results
    
    def save_validation_report(self, results, model_name="lstm_latest"):
        """Save detailed validation report"""
        # Create reports directory structure
        reports_dir = self.project_root / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        # Create LSTM-specific reports subdirectory
        lstm_reports_dir = reports_dir / "lstm"
        lstm_reports_dir.mkdir(exist_ok=True)
        
        # Create report filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"lstm_validation_{model_name}_{timestamp}.json"
        report_path = lstm_reports_dir / report_filename
        
        # Prepare report data
        report_data = {
            'validation_info': {
                'timestamp': timestamp,
                'model_name': model_name,
                'validation_date': datetime.now().isoformat()
            },
            'overall_metrics': {
                'total_samples': results['total_samples'],
                'accuracy': results['accuracy'],
                'top_k_accuracy': results['top_k_accuracy'],
                'mean_confidence': results['mean_confidence'],
                'std_confidence': results['std_confidence'],
                'validation_time': results['validation_time']
            },
            'per_character_performance': {},
            'confusion_matrix': {},
            'error_cases': results['error_cases'][:20]  # Top 20 errors
        }
        
        # Convert per-character stats
        for char, stats in results['per_character'].items():
            report_data['per_character_performance'][char] = {
                'total': stats['total'],
                'correct': stats['correct'],
                'accuracy': stats['correct'] / stats['total'] if stats['total'] > 0 else 0,
                'top_k_correct': stats['top_k_correct'],
                'top_k_accuracy': stats['top_k_correct'] / stats['total'] if stats['total'] > 0 else 0
            }
        
        # Convert confusion matrix
        for true_label, predictions in results['confusion_matrix'].items():
            report_data['confusion_matrix'][true_label] = dict(predictions)
        
        # Save report
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n💾 Validation report saved: {report_path}")
        return report_path
    
    def list_available_models(self):
        """List available LSTM models"""
        print(f"\n📁 Available LSTM Models:")
        
        model_dirs = [d for d in self.models_dir.iterdir() if d.is_dir() and d.name.startswith("lstm_model_")]
        if model_dirs:
            for model_dir in sorted(model_dirs):
                if model_dir.name == "lstm_model_latest":
                    print(f"   {model_dir.name}/ (latest)")
                else:
                    # Extract timestamp
                    try:
                        timestamp_str = model_dir.name.replace("lstm_model_", "")
                        dt = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                        
                        # Try to load metadata
                        metadata_path = model_dir / "training_metadata.json"
                        metadata_info = ""
                        if metadata_path.exists():
                            try:
                                with open(metadata_path, 'r') as f:
                                    metadata = json.load(f)
                                if 'final_validation_accuracy' in metadata:
                                    acc = metadata['final_validation_accuracy']
                                    metadata_info = f" (val_acc: {acc:.3f})"
                                elif 'final_training_accuracy' in metadata:
                                    acc = metadata['final_training_accuracy']
                                    metadata_info = f" (train_acc: {acc:.3f})"
                            except:
                                pass
                        
                        print(f"   {model_dir.name}/ (created: {formatted_time}){metadata_info}")
                    except:
                        print(f"   {model_dir.name}/")
        else:
            print("   No LSTM models found")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='LSTM Model Validation')
    parser.add_argument('--model', type=str, help='Specific LSTM model directory to validate')
    parser.add_argument('--top-k', type=int, default=3, help='Top-K accuracy evaluation (default: 3)')
    parser.add_argument('--save-report', action='store_true', help='Save detailed validation report')
    parser.add_argument('--list-models', action='store_true', help='List available LSTM models')
    
    args = parser.parse_args()
    
    validator = LSTMValidator()
    
    if args.list_models:
        validator.list_available_models()
        return
    
    # Load validation data
    validation_dataset, sample_count = validator.load_validation_data()
    if not validation_dataset:
        print("❌ No validation data available")
        return
    
    # Load LSTM model
    if args.model:
        model_path = validator.models_dir / args.model
        model_name = args.model
    else:
        model_path = None  # Will use latest
        model_name = "latest"
    
    recognizer = validator.load_lstm_model(model_path)
    if not recognizer:
        print("❌ Could not load LSTM model")
        return
    
    # Run validation
    print(f"\n🚀 Starting LSTM validation with {sample_count} samples...")
    results = validator.validate_model(recognizer, validation_dataset, args.top_k)
    
    # Print results
    validator.print_validation_results(results, args.top_k)
    
    # Save report if requested
    if args.save_report:
        validator.save_validation_report(results, model_name)
    
    print(f"\n✅ LSTM validation completed!")

if __name__ == "__main__":
    main()