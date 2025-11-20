#!/usr/bin/env python3
"""
Model Comparison Script
Runs both DTW and LSTM validation and generates comparative reports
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
    from dtw_character_recognizer import CharacterRecognizer
    from lstm_character_recognizer import LSTMCharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class ModelComparator:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.val_data_dir = self.project_root / "Dataset" / "val_data"
        self.models_dir = self.project_root / "models"
        self.reports_dir = self.project_root / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        
        print("🔬 Model Performance Comparison")
        print(f"Validation data: {self.val_data_dir}")
        print(f"Models directory: {self.models_dir}")
        print(f"Reports directory: {self.reports_dir}")
    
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
    
    def load_models(self):
        """Load both DTW and LSTM models"""
        models = {}
        
        # Load DTW model
        dtw_path = self.models_dir / "dtw" / "dtw_templates_latest.pkl"
        if dtw_path.exists():
            try:
                dtw_recognizer = CharacterRecognizer()
                dtw_recognizer.load_library(str(dtw_path))
                dtw_labels = dtw_recognizer.list_labels()
                models['dtw'] = {
                    'recognizer': dtw_recognizer,
                    'info': f"{sum(dtw_labels.values())} templates, {len(dtw_labels)} characters"
                }
                print(f"✅ DTW model loaded: {models['dtw']['info']}")
            except Exception as e:
                print(f"❌ Failed to load DTW model: {e}")
                models['dtw'] = None
        else:
            print(f"❌ DTW model not found: {dtw_path}")
            models['dtw'] = None
        
        # Load LSTM model
        lstm_path = self.models_dir / "lstm" / "lstm_model_latest"
        if lstm_path.exists():
            try:
                lstm_recognizer = LSTMCharacterRecognizer()
                lstm_recognizer.load_model(str(lstm_path))
                models['lstm'] = {
                    'recognizer': lstm_recognizer,
                    'info': f"Neural network model"
                }
                print(f"✅ LSTM model loaded: {models['lstm']['info']}")
            except Exception as e:
                print(f"❌ Failed to load LSTM model: {e}")
                models['lstm'] = None
        else:
            print(f"❌ LSTM model not found: {lstm_path}")
            models['lstm'] = None
        
        return models
    
    def validate_model(self, model_name, recognizer, validation_dataset, top_k=3):
        """Validate a single model against validation data"""
        print(f"\n🎯 Running {model_name.upper()} validation...")
        
        # Track results
        results = {
            'model_name': model_name,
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
                    # Get predictions based on model type
                    if model_name == 'dtw':
                        # DTW uses recognize() method
                        result = recognizer.recognize(sample_data)
                        if result and 'label' in result:
                            # Build predictions list from result
                            predictions = [(result['label'], result['confidence'])]
                            # Add distances as additional predictions if available
                            if 'distances' in result:
                                for label, dist in result['distances'][:top_k]:
                                    # Convert distance to similarity score
                                    similarity = 1.0 / (1.0 + dist)
                                    predictions.append((label, similarity))
                                # Remove duplicates, keep first occurrence
                                seen = set()
                                unique_predictions = []
                                for pred in predictions:
                                    if pred[0] not in seen:
                                        seen.add(pred[0])
                                        unique_predictions.append(pred)
                                predictions = unique_predictions[:top_k]
                        else:
                            predictions = None
                    else:  # lstm
                        # LSTM uses predict() method
                        result = recognizer.predict(sample_data)
                        if result and 'all_predictions' in result:
                            # Format: [(label, confidence), ...]
                            predictions = [(p['label'], p['confidence']) for p in result['all_predictions'][:top_k]]
                        else:
                            predictions = None
                    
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
        
        print(f"✅ {model_name.upper()} validation completed in {validation_time:.2f}s")
        print(f"   Accuracy: {accuracy:.3f} | Top-{top_k}: {top_k_accuracy:.3f}")
        
        return results
    
    def print_comparison_table(self, dtw_results, lstm_results, top_k=3):
        """Print detailed comparison table"""
        print(f"\n{'='*80}")
        print(f"📊 MODEL PERFORMANCE COMPARISON")
        print(f"{'='*80}")
        
        # Overall performance comparison
        print(f"\n🎯 OVERALL PERFORMANCE:")
        print(f"{'Metric':<25} {'DTW':<15} {'LSTM':<15} {'Winner':<15}")
        print(f"{'-'*70}")
        
        # Accuracy comparison
        dtw_acc = dtw_results['accuracy']
        lstm_acc = lstm_results['accuracy']
        acc_winner = "DTW" if dtw_acc > lstm_acc else "LSTM" if lstm_acc > dtw_acc else "TIE"
        print(f"{'Accuracy':<25} {dtw_acc:<15.3f} {lstm_acc:<15.3f} {acc_winner:<15}")
        
        # Top-K accuracy
        dtw_topk = dtw_results['top_k_accuracy']
        lstm_topk = lstm_results['top_k_accuracy']
        topk_winner = "DTW" if dtw_topk > lstm_topk else "LSTM" if lstm_topk > dtw_topk else "TIE"
        print(f"{'Top-' + str(top_k) + ' Accuracy':<25} {dtw_topk:<15.3f} {lstm_topk:<15.3f} {topk_winner:<15}")
        
        # Confidence comparison
        dtw_conf = dtw_results['mean_confidence']
        lstm_conf = lstm_results['mean_confidence']
        conf_winner = "DTW" if dtw_conf > lstm_conf else "LSTM" if lstm_conf > dtw_conf else "TIE"
        print(f"{'Mean Confidence':<25} {dtw_conf:<15.3f} {lstm_conf:<15.3f} {conf_winner:<15}")
        
        # Speed comparison
        dtw_speed = dtw_results['validation_time'] / dtw_results['total_samples'] * 1000
        lstm_speed = lstm_results['validation_time'] / lstm_results['total_samples'] * 1000
        speed_winner = "DTW" if dtw_speed < lstm_speed else "LSTM" if lstm_speed < dtw_speed else "TIE"
        print(f"{'Avg Time (ms/sample)':<25} {dtw_speed:<15.1f} {lstm_speed:<15.1f} {speed_winner:<15}")
        
        # Error count
        dtw_errors = len(dtw_results['error_cases'])
        lstm_errors = len(lstm_results['error_cases'])
        error_winner = "DTW" if dtw_errors < lstm_errors else "LSTM" if lstm_errors < dtw_errors else "TIE"
        print(f"{'Total Errors':<25} {dtw_errors:<15} {lstm_errors:<15} {error_winner:<15}")
        
        # Per-character comparison
        print(f"\n📋 PER-CHARACTER ACCURACY COMPARISON:")
        print(f"{'Character':<12} {'DTW Acc':<10} {'LSTM Acc':<10} {'DTW Top-{top_k}':<12} {'LSTM Top-{top_k}':<12} {'Winner':<10}")
        print(f"{'-'*70}")
        
        all_chars = set(dtw_results['per_character'].keys()) | set(lstm_results['per_character'].keys())
        dtw_wins = 0
        lstm_wins = 0
        ties = 0
        
        for char in sorted(all_chars):
            dtw_char = dtw_results['per_character'].get(char, {'total': 0, 'correct': 0, 'top_k_correct': 0})
            lstm_char = lstm_results['per_character'].get(char, {'total': 0, 'correct': 0, 'top_k_correct': 0})
            
            dtw_char_acc = dtw_char['correct'] / dtw_char['total'] if dtw_char['total'] > 0 else 0
            lstm_char_acc = lstm_char['correct'] / lstm_char['total'] if lstm_char['total'] > 0 else 0
            
            dtw_char_topk = dtw_char['top_k_correct'] / dtw_char['total'] if dtw_char['total'] > 0 else 0
            lstm_char_topk = lstm_char['top_k_correct'] / lstm_char['total'] if lstm_char['total'] > 0 else 0
            
            if dtw_char_acc > lstm_char_acc:
                char_winner = "DTW"
                dtw_wins += 1
            elif lstm_char_acc > dtw_char_acc:
                char_winner = "LSTM"
                lstm_wins += 1
            else:
                char_winner = "TIE"
                ties += 1
            
            print(f"{char:<12} {dtw_char_acc:<10.3f} {lstm_char_acc:<10.3f} {dtw_char_topk:<12.3f} {lstm_char_topk:<12.3f} {char_winner:<10}")
        
        print(f"{'-'*70}")
        print(f"Character-wise wins: DTW={dtw_wins}, LSTM={lstm_wins}, Ties={ties}")
        
        # Summary
        print(f"\n🏆 SUMMARY:")
        overall_winner = "DTW" if dtw_acc > lstm_acc else "LSTM" if lstm_acc > dtw_acc else "TIE"
        print(f"Overall Winner (by accuracy): {overall_winner}")
        print(f"DTW: {dtw_acc:.3f} accuracy, {dtw_conf:.3f} confidence, {dtw_speed:.1f}ms/sample")
        print(f"LSTM: {lstm_acc:.3f} accuracy, {lstm_conf:.3f} confidence, {lstm_speed:.1f}ms/sample")
        
        return {
            'overall_winner': overall_winner,
            'dtw_wins': dtw_wins,
            'lstm_wins': lstm_wins,
            'ties': ties
        }
    
    def save_comparison_report(self, dtw_results, lstm_results, comparison_summary):
        """Save comprehensive comparison report"""
        # Create comparison reports subdirectory
        comparison_reports_dir = self.reports_dir / "comparison"
        comparison_reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"dtw_vs_lstm_{timestamp}.json"
        report_path = comparison_reports_dir / report_filename
        
        # Prepare comparison report
        report_data = {
            'comparison_info': {
                'timestamp': timestamp,
                'comparison_date': datetime.now().isoformat(),
                'models_compared': ['DTW', 'LSTM']
            },
            'overall_metrics': {
                'dtw': {
                    'accuracy': dtw_results['accuracy'],
                    'top_k_accuracy': dtw_results['top_k_accuracy'],
                    'mean_confidence': dtw_results['mean_confidence'],
                    'std_confidence': dtw_results['std_confidence'],
                    'validation_time': dtw_results['validation_time'],
                    'total_samples': dtw_results['total_samples'],
                    'correct_predictions': dtw_results['correct_predictions'],
                    'error_count': len(dtw_results['error_cases'])
                },
                'lstm': {
                    'accuracy': lstm_results['accuracy'],
                    'top_k_accuracy': lstm_results['top_k_accuracy'],
                    'mean_confidence': lstm_results['mean_confidence'],
                    'std_confidence': lstm_results['std_confidence'],
                    'validation_time': lstm_results['validation_time'],
                    'total_samples': lstm_results['total_samples'],
                    'correct_predictions': lstm_results['correct_predictions'],
                    'error_count': len(lstm_results['error_cases'])
                }
            },
            'per_character_comparison': {},
            'comparison_summary': comparison_summary,
            'confusion_matrices': {
                'dtw': {true_label: dict(predictions) for true_label, predictions in dtw_results['confusion_matrix'].items()},
                'lstm': {true_label: dict(predictions) for true_label, predictions in lstm_results['confusion_matrix'].items()}
            },
            'top_error_cases': {
                'dtw': dtw_results['error_cases'][:10],
                'lstm': lstm_results['error_cases'][:10]
            }
        }
        
        # Per-character comparison
        all_chars = set(dtw_results['per_character'].keys()) | set(lstm_results['per_character'].keys())
        for char in all_chars:
            dtw_char = dtw_results['per_character'].get(char, {'total': 0, 'correct': 0, 'top_k_correct': 0})
            lstm_char = lstm_results['per_character'].get(char, {'total': 0, 'correct': 0, 'top_k_correct': 0})
            
            report_data['per_character_comparison'][char] = {
                'dtw': {
                    'total': dtw_char['total'],
                    'correct': dtw_char['correct'],
                    'accuracy': dtw_char['correct'] / dtw_char['total'] if dtw_char['total'] > 0 else 0,
                    'top_k_correct': dtw_char['top_k_correct'],
                    'top_k_accuracy': dtw_char['top_k_correct'] / dtw_char['total'] if dtw_char['total'] > 0 else 0
                },
                'lstm': {
                    'total': lstm_char['total'],
                    'correct': lstm_char['correct'],
                    'accuracy': lstm_char['correct'] / lstm_char['total'] if lstm_char['total'] > 0 else 0,
                    'top_k_correct': lstm_char['top_k_correct'],
                    'top_k_accuracy': lstm_char['top_k_correct'] / lstm_char['total'] if lstm_char['total'] > 0 else 0
                }
            }
        
        # Save report
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n💾 Comparison report saved: {report_path}")
        return report_path
    
    def run_comparison(self, top_k=3, save_report=True):
        """Run complete model comparison"""
        print("\n🚀 Starting model comparison...")
        
        # Load validation data
        validation_dataset, sample_count = self.load_validation_data()
        if not validation_dataset:
            print("❌ No validation data available")
            return
        
        # Load models
        models = self.load_models()
        if not models['dtw'] and not models['lstm']:
            print("❌ No models available for comparison")
            return
        
        results = {}
        
        # Run DTW validation
        if models['dtw']:
            results['dtw'] = self.validate_model('dtw', models['dtw']['recognizer'], validation_dataset, top_k)
        else:
            print("⚠️  Skipping DTW validation - model not available")
        
        # Run LSTM validation
        if models['lstm']:
            results['lstm'] = self.validate_model('lstm', models['lstm']['recognizer'], validation_dataset, top_k)
        else:
            print("⚠️  Skipping LSTM validation - model not available")
        
        # Print comparison if both models validated
        if 'dtw' in results and 'lstm' in results:
            comparison_summary = self.print_comparison_table(results['dtw'], results['lstm'], top_k)
            
            # Save report if requested
            if save_report:
                self.save_comparison_report(results['dtw'], results['lstm'], comparison_summary)
        else:
            print("❌ Cannot compare - need both DTW and LSTM results")
        
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Model Performance Comparison')
    parser.add_argument('--top-k', type=int, default=3, help='Top-K accuracy evaluation (default: 3)')
    parser.add_argument('--no-save', action='store_true', help='Do not save comparison report')
    
    args = parser.parse_args()
    
    comparator = ModelComparator()
    results = comparator.run_comparison(top_k=args.top_k, save_report=not args.no_save)
    
    print(f"\n✅ Model comparison completed!")

if __name__ == "__main__":
    main()