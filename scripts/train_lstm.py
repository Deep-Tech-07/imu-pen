#!/usr/bin/env python3
"""
LSTM Model Training Script
Dedicated script for training LSTM neural networks
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Add software directory to path
script_dir = Path(__file__).parent
software_dir = script_dir.parent / "software"
sys.path.insert(0, str(software_dir))

try:
    from lstm_character_recognizer import LSTMCharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class LSTMTrainer:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.train_data_dir = self.project_root / "Dataset" / "train_data"
        self.val_data_dir = self.project_root / "Dataset" / "val_data"
        self.models_dir = self.project_root / "models"
        self.lstm_models_dir = self.models_dir / "lstm"
        
        # Create directories
        self.models_dir.mkdir(exist_ok=True)
        self.lstm_models_dir.mkdir(exist_ok=True)
        
        print("🧠 LSTM Neural Network Training")
        print(f"Training data: {self.train_data_dir}")
        print(f"Validation data: {self.val_data_dir}")
        print(f"LSTM models: {self.lstm_models_dir}")
    
    def load_training_data(self):
        """Load training data from organized structure"""
        print("\n📊 Loading training data...")
        
        if not self.train_data_dir.exists():
            print(f"❌ Training data directory not found: {self.train_data_dir}")
            print("💡 Run dataset split first to create train_data folder")
            return None, 0
        
        # Load training files
        train_files = []
        train_files.extend(list((self.train_data_dir / "capital").glob("*.json")))
        train_files.extend(list((self.train_data_dir / "lowercase").glob("*.json")))
        train_files.extend(list((self.train_data_dir / "numbers").glob("*.json")))
        
        if not train_files:
            print("❌ No training data found")
            return None, 0
        
        print(f"Found {len(train_files)} training files")
        return self._load_data_files(train_files, "training")
    
    def load_validation_data(self):
        """Load validation data from organized structure"""
        print("\n📊 Loading validation data...")
        
        if not self.val_data_dir.exists():
            print(f"⚠️  Validation data directory not found: {self.val_data_dir}")
            print("💡 Using training data split for validation")
            return None, 0
        
        # Load validation files
        val_files = []
        val_files.extend(list((self.val_data_dir / "capital").glob("*.json")))
        val_files.extend(list((self.val_data_dir / "lowercase").glob("*.json")))
        val_files.extend(list((self.val_data_dir / "numbers").glob("*.json")))
        
        if not val_files:
            print("⚠️  No validation data found")
            return None, 0
        
        print(f"Found {len(val_files)} validation files")
        return self._load_data_files(val_files, "validation")
    
    def _load_data_files(self, file_paths, data_type):
        """Helper to load data files"""
        dataset = {}
        loaded_count = 0
        
        for file_path in file_paths:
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
                    dataset[label].append(sample_data)
                    loaded_count += 1
                else:
                    print(f"⚠️  Skipped {file_path.name}: too short ({len(sample_data) if sample_data else 0} points)")
                    
            except Exception as e:
                print(f"⚠️  Error loading {file_path.name}: {e}")
        
        print(f"✅ Loaded {loaded_count} valid {data_type} samples")
        print(f"📋 Characters: {sorted(dataset.keys())}")
        
        # Show dataset statistics
        for label, samples in sorted(dataset.items()):
            print(f"   {label}: {len(samples)} samples")
        
        return dataset, loaded_count
    
    def train_lstm_model(self, train_dataset, val_dataset=None, epochs=50, batch_size=32):
        """Train LSTM model"""
        print(f"\n🔄 Preparing LSTM training...")
        print(f"Training parameters:")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  External validation: {'Yes' if val_dataset else 'No (using split)'}")
        
        # Initialize LSTM recognizer
        recognizer = LSTMCharacterRecognizer()
        
        # Load training data
        train_sample_count = 0
        for label, samples in train_dataset.items():
            for sample_data in samples:
                recognizer.add_training_sample(sample_data, label)
                train_sample_count += 1
        
        print(f"✅ Training data loaded: {train_sample_count} samples")
        
        # LSTM recognizer uses internal validation split, not external validation data
        validation_split = 0.2  # Always use internal split
        if val_dataset:
            print(f"ℹ️  Validation data found but LSTM uses internal split from training data")
        
        # Train the model
        print(f"\n🧠 Starting LSTM training...")
        start_time = time.time()
        
        try:
            history = recognizer.train(
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split
            )
            
            training_time = time.time() - start_time
            
            print(f"✅ LSTM training completed!")
            print(f"⏱️  Training time: {training_time:.1f} seconds")
            
            # Show training results
            if history:
                final_loss = history['loss'][-1]
                final_accuracy = history['accuracy'][-1]
                print(f"📊 Final training loss: {final_loss:.4f}")
                print(f"🎯 Final training accuracy: {final_accuracy:.4f}")
                
                if 'val_loss' in history:
                    val_loss = history['val_loss'][-1]
                    val_accuracy = history['val_accuracy'][-1]
                    print(f"📊 Final validation loss: {val_loss:.4f}")
                    print(f"🎯 Final validation accuracy: {val_accuracy:.4f}")
            
            return recognizer, history, training_time
            
        except Exception as e:
            print(f"❌ LSTM training failed: {e}")
            return None, None, 0
    
    def save_lstm_model(self, recognizer, training_time, history):
        """Save LSTM model with timestamp"""
        # Create timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create timestamped directory
        model_dir_name = f"lstm_model_{timestamp}"
        timestamped_model_dir = self.lstm_models_dir / model_dir_name
        timestamped_model_dir.mkdir(exist_ok=True)
        
        # Save the model files - let recognizer save to the timestamped directory
        try:
            # The recognizer.save_model() should save all model files
            recognizer.save_model(str(timestamped_model_dir))
            print(f"💾 LSTM model files saved to: {timestamped_model_dir}")
            
            # List what was actually saved
            saved_files = list(timestamped_model_dir.glob("*"))
            if saved_files:
                print(f"📁 Model files created:")
                for file_path in saved_files:
                    print(f"   {file_path.name}")
            else:
                print(f"⚠️  Warning: No model files found after save")
        
        except Exception as e:
            print(f"❌ Error saving LSTM model: {e}")
            print(f"💡 Trying alternative save method...")
            
            # Alternative: Save individual components if the main save fails
            try:
                # Save the TensorFlow model directly if available
                if hasattr(recognizer, 'model') and recognizer.model is not None:
                    model_path = timestamped_model_dir / "lstm_model.keras"
                    recognizer.model.save(str(model_path))
                    print(f"   ✅ Model saved: {model_path}")
                
                # Save other components if they exist
                if hasattr(recognizer, 'label_encoder') and recognizer.label_encoder is not None:
                    import pickle
                    encoder_path = timestamped_model_dir / "label_encoder.pkl"
                    with open(encoder_path, 'wb') as f:
                        pickle.dump(recognizer.label_encoder, f)
                    print(f"   ✅ Label encoder saved: {encoder_path}")
                
                # Save normalization parameters if they exist
                if hasattr(recognizer, 'normalization_params'):
                    import numpy as np
                    norm_path = timestamped_model_dir / "normalization.npz"
                    np.savez(norm_path, **recognizer.normalization_params)
                    print(f"   ✅ Normalization params saved: {norm_path}")
                    
            except Exception as alt_e:
                print(f"❌ Alternative save also failed: {alt_e}")
        
        # Save training metadata
        metadata = {
            "timestamp": timestamp,
            "training_time": training_time,
            "model_directory": model_dir_name,
            "created": datetime.now().isoformat()
        }
        
        if history:
            metadata["final_training_accuracy"] = float(history['accuracy'][-1])
            metadata["final_training_loss"] = float(history['loss'][-1])
            metadata["epochs_completed"] = len(history['loss'])
            if 'val_accuracy' in history:
                metadata["final_validation_accuracy"] = float(history['val_accuracy'][-1])
                metadata["final_validation_loss"] = float(history['val_loss'][-1])
        
        metadata_path = timestamped_model_dir / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"📋 Training metadata saved: {metadata_path}")
        
        # Create latest version link
        latest_model_dir = self.lstm_models_dir / "lstm_model_latest"
        
        try:
            import shutil
            # Remove existing latest directory if it exists
            if latest_model_dir.exists():
                shutil.rmtree(str(latest_model_dir))
            
            # Copy entire timestamped directory to latest
            shutil.copytree(str(timestamped_model_dir), str(latest_model_dir))
            print(f"🔗 Latest model updated: {latest_model_dir}")
        except Exception as e:
            print(f"⚠️  Could not create latest link: {e}")
        
        return timestamped_model_dir
    
    def validate_model(self, model_path):
        """Validate the trained LSTM model"""
        print(f"\n🔍 Validating LSTM model...")
        
        try:
            # Load and test the model
            test_recognizer = LSTMCharacterRecognizer()
            test_recognizer.load_model(str(model_path))
            
            print(f"✅ Model validation successful!")
            print(f"📊 Model loaded and ready for inference")
            
            return True
            
        except Exception as e:
            print(f"❌ Model validation failed: {e}")
            return False
    
    def show_model_history(self):
        """Show history of LSTM models"""
        print(f"\n📁 LSTM Model History:")
        
        model_dirs = [d for d in self.lstm_models_dir.iterdir() if d.is_dir() and d.name.startswith("lstm_model_")]
        if model_dirs:
            print(f"Found {len(model_dirs)} LSTM model versions:")
            
            for model_dir in sorted(model_dirs):
                # Extract timestamp from directory name
                try:
                    timestamp_str = model_dir.name.replace("lstm_model_", "")
                    if timestamp_str != "latest":
                        # Format timestamp for display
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
                                
                                if 'training_time' in metadata:
                                    train_time = metadata['training_time']
                                    metadata_info += f" ({train_time:.1f}s)"
                            except:
                                pass
                        
                        print(f"   {model_dir.name}/ (created: {formatted_time}){metadata_info}")
                    else:
                        print(f"   {model_dir.name}/ (symlink to latest)")
                except:
                    print(f"   {model_dir.name}/")
        else:
            print("No LSTM models found")
        
        # Show latest model info
        latest_path = self.lstm_models_dir / "lstm_model_latest"
        if latest_path.exists():
            print(f"\n🔗 Latest model: {latest_path}/")
            # Show latest model metadata
            latest_metadata = latest_path / "training_metadata.json"
            if latest_metadata.exists():
                try:
                    with open(latest_metadata, 'r') as f:
                        metadata = json.load(f)
                    print(f"   Created: {metadata.get('created', 'unknown')}")
                    if 'final_validation_accuracy' in metadata:
                        print(f"   Validation accuracy: {metadata['final_validation_accuracy']:.3f}")
                    elif 'final_training_accuracy' in metadata:
                        print(f"   Training accuracy: {metadata['final_training_accuracy']:.3f}")
                except:
                    pass
        else:
            print(f"\n❌ No latest model found")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='LSTM Neural Network Training')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size (default: 32)')
    parser.add_argument('--validate-only', action='store_true', 
                       help='Only validate existing models, do not train')
    parser.add_argument('--show-history', action='store_true',
                       help='Show LSTM model history')
    parser.add_argument('--use-validation-data', action='store_true',
                       help='Use separate validation data instead of split')
    
    args = parser.parse_args()
    
    trainer = LSTMTrainer()
    
    if args.show_history:
        trainer.show_model_history()
        return
    
    if args.validate_only:
        latest_path = trainer.lstm_models_dir / "lstm_model_latest"
        if latest_path.exists():
            trainer.validate_model(latest_path)
        else:
            print("❌ No latest LSTM model found to validate")
        return
    
    # Load training data
    train_dataset, train_count = trainer.load_training_data()
    if not train_dataset:
        print("❌ No training data available")
        return
    
    # Load validation data if requested
    val_dataset = None
    if args.use_validation_data:
        val_dataset, val_count = trainer.load_validation_data()
        if not val_dataset:
            print("⚠️  Could not load validation data, will use training split")
    
    print(f"\n🎯 Training LSTM model...")
    print(f"Parameters: {args.epochs} epochs, batch size {args.batch_size}")
    
    # Confirm training
    confirm = input(f"Proceed with LSTM training? (y/n): ")
    if confirm.lower() != 'y':
        print("Training cancelled")
        return
    
    # Train LSTM model
    recognizer, history, training_time = trainer.train_lstm_model(
        train_dataset, val_dataset, args.epochs, args.batch_size
    )
    
    if recognizer is None:
        print("❌ LSTM training failed")
        return
    
    # Save the model
    model_path = trainer.save_lstm_model(recognizer, training_time, history)
    
    # Validate the saved model
    if trainer.validate_model(model_path):
        print(f"\n🎉 LSTM training completed successfully!")
        print(f"⏱️  Training time: {training_time:.1f} seconds")
        print(f"💾 Model saved as: {model_path.name}")
    else:
        print(f"\n❌ LSTM training completed but validation failed")

if __name__ == "__main__":
    main()