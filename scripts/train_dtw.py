#!/usr/bin/env python3
"""
DTW Model Training Script
Dedicated script for training DTW templates
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

# Add software directory to path
script_dir = Path(__file__).parent
software_dir = script_dir.parent / "software"
sys.path.insert(0, str(software_dir))

try:
    from dtw_character_recognizer import CharacterRecognizer
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class DTWTrainer:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.train_data_dir = self.project_root / "Dataset" / "train_data"
        self.models_dir = self.project_root / "models"
        self.dtw_models_dir = self.models_dir / "dtw"
        
        # Create directories
        self.models_dir.mkdir(exist_ok=True)
        self.dtw_models_dir.mkdir(exist_ok=True)
        
        print("🧠 DTW Template Training")
        print(f"Training data: {self.train_data_dir}")
        print(f"DTW models: {self.dtw_models_dir}")
    
    def load_training_data(self):
        """Load training data from organized train_data structure"""
        print("\n📊 Loading training data...")
        
        if not self.train_data_dir.exists():
            print(f"❌ Training data directory not found: {self.train_data_dir}")
            print("💡 Run dataset split first to create train_data folder")
            return None, 0
        
        # Load from organized subfolders
        data_files = []
        data_files.extend(list((self.train_data_dir / "capital").glob("*.json")))
        data_files.extend(list((self.train_data_dir / "lowercase").glob("*.json")))
        data_files.extend(list((self.train_data_dir / "numbers").glob("*.json")))
        
        if not data_files:
            print("❌ No training data found in train_data subfolders")
            print("💡 Make sure you have run dataset split to organize your data")
            return None, 0
        
        print(f"Found {len(data_files)} training files")
        
        # Group by character and load data
        dataset = {}
        loaded_count = 0
        
        for file_path in data_files:
            try:
                # Extract label from filename and determine case based on folder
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
        
        print(f"✅ Loaded {loaded_count} valid training samples")
        print(f"📋 Characters found: {sorted(dataset.keys())}")
        
        # Show dataset statistics
        for label, samples in sorted(dataset.items()):
            print(f"   {label}: {len(samples)} samples")
        
        return dataset, loaded_count
    
    def train_dtw_templates(self, dataset):
        """Create DTW templates from training data"""
        print(f"\n🔄 Creating DTW templates...")
        
        # Initialize DTW recognizer
        recognizer = CharacterRecognizer()
        
        template_count = 0
        
        # Add all training samples as templates
        for label, samples in dataset.items():
            print(f"Processing {label}: {len(samples)} samples")
            for sample_data in samples:
                recognizer.add_raw_stroke(sample_data, label)
                template_count += 1
        
        print(f"📝 Total templates created: {template_count}")
        
        return recognizer, template_count
    
    def save_dtw_model(self, recognizer):
        """Save DTW model with timestamp"""
        # Create timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        template_filename = f"dtw_templates_{timestamp}.pkl"
        template_path = self.dtw_models_dir / template_filename
        
        # Save the model
        recognizer.save_library(str(template_path))
        print(f"💾 DTW model saved: {template_path}")
        
        # Create latest version link
        latest_path = self.dtw_models_dir / "dtw_templates_latest.pkl"
        try:
            shutil.copy2(str(template_path), str(latest_path))
            print(f"🔗 Latest model updated: {latest_path}")
        except Exception as e:
            print(f"⚠️  Could not create latest link: {e}")
        
        return template_path
    
    def validate_model(self, model_path):
        """Validate the trained DTW model"""
        print(f"\n🔍 Validating DTW model...")
        
        try:
            # Load and test the model
            test_recognizer = CharacterRecognizer()
            test_recognizer.load_library(str(model_path))
            
            # Get template statistics
            labels = test_recognizer.list_labels()
            total_templates = sum(labels.values())
            
            print(f"✅ Model validation successful!")
            print(f"📊 Model statistics:")
            print(f"   Total templates: {total_templates}")
            print(f"   Character types: {len(labels)}")
            print(f"   Templates per character:")
            
            for label, count in sorted(labels.items()):
                print(f"     {label}: {count} templates")
            
            return True
            
        except Exception as e:
            print(f"❌ Model validation failed: {e}")
            return False
    
    def show_model_history(self):
        """Show history of DTW models"""
        print(f"\n📁 DTW Model History:")
        
        dtw_files = list(self.dtw_models_dir.glob("dtw_templates_*.pkl"))
        if dtw_files:
            print(f"Found {len(dtw_files)} DTW model versions:")
            for dtw_file in sorted(dtw_files):
                # Extract timestamp from filename
                try:
                    timestamp_str = dtw_file.stem.replace("dtw_templates_", "")
                    if timestamp_str != "latest":
                        # Format timestamp for display
                        dt = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                        print(f"   {dtw_file.name} (created: {formatted_time})")
                    else:
                        print(f"   {dtw_file.name} (symlink to latest)")
                except:
                    print(f"   {dtw_file.name}")
        else:
            print("No DTW models found")
        
        # Show latest model info
        latest_path = self.dtw_models_dir / "dtw_templates_latest.pkl"
        if latest_path.exists():
            print(f"\n🔗 Latest model: {latest_path}")
        else:
            print(f"\n❌ No latest model found")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='DTW Template Training')
    parser.add_argument('--validate-only', action='store_true', 
                       help='Only validate existing models, do not train')
    parser.add_argument('--show-history', action='store_true',
                       help='Show DTW model history')
    
    args = parser.parse_args()
    
    trainer = DTWTrainer()
    
    if args.show_history:
        trainer.show_model_history()
        return
    
    if args.validate_only:
        latest_path = trainer.dtw_models_dir / "dtw_templates_latest.pkl"
        if latest_path.exists():
            trainer.validate_model(latest_path)
        else:
            print("❌ No latest DTW model found to validate")
        return
    
    # Load training data
    dataset, sample_count = trainer.load_training_data()
    if not dataset:
        print("❌ No training data available")
        return
    
    print(f"\n🎯 Training DTW model with {sample_count} samples...")
    
    # Confirm training
    confirm = input(f"Proceed with DTW training? (y/n): ")
    if confirm.lower() != 'y':
        print("Training cancelled")
        return
    
    # Train DTW templates
    recognizer, template_count = trainer.train_dtw_templates(dataset)
    
    # Save the model
    model_path = trainer.save_dtw_model(recognizer)
    
    # Validate the saved model
    if trainer.validate_model(model_path):
        print(f"\n🎉 DTW training completed successfully!")
        print(f"✅ {template_count} templates created")
        print(f"💾 Model saved as: {model_path.name}")
    else:
        print(f"\n❌ DTW training completed but validation failed")

if __name__ == "__main__":
    main()