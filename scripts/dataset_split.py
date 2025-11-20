#!/usr/bin/env python3
"""
Dataset Split Script
Split the Dataset folder into training (80%) and validation (20%) sets
"""

import os
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

class DatasetSplitter:
    def __init__(self, dataset_dir="Dataset"):
        self.project_root = Path(__file__).parent.parent
        self.base_dataset_dir = self.project_root / dataset_dir
        self.dataset_dir = self.base_dataset_dir / "unassigned"
        self.train_dir = self.base_dataset_dir / "train_data"
        self.val_dir = self.base_dataset_dir / "val_data"
        
        # Define subdirectories
        self.capital_dir = self.dataset_dir / "capital"
        self.lowercase_dir = self.dataset_dir / "lowercase"
        self.numbers_dir = self.dataset_dir / "numbers"
        
        print("📂 Dataset Split Tool")
        print(f"Source: {self.dataset_dir}")
        print(f"Training: {self.train_dir}")
        print(f"Validation: {self.val_dir}")
    
    def analyze_dataset(self):
        """Analyze the current dataset structure"""
        if not self.dataset_dir.exists():
            print(f"❌ Dataset directory not found: {self.dataset_dir}")
            return None
        
        # Group files by character type from organized subfolders
        character_files = defaultdict(list)
        total_files = 0
        
        # Process capital letters
        if self.capital_dir.exists():
            for file_path in self.capital_dir.glob("*.json"):
                total_files += 1
                char = file_path.stem.split('_')[0].upper()
                char_key = f"capital_{char}"
                character_files[char_key].append(file_path)
        
        # Process lowercase letters
        if self.lowercase_dir.exists():
            for file_path in self.lowercase_dir.glob("*.json"):
                total_files += 1
                char = file_path.stem.split('_')[0].lower()
                char_key = f"lowercase_{char}"
                character_files[char_key].append(file_path)
        
        # Process numbers
        if self.numbers_dir.exists():
            for file_path in self.numbers_dir.glob("*.json"):
                total_files += 1
                char = file_path.stem.split('_')[0]
                char_key = f"number_{char}"
                character_files[char_key].append(file_path)
        
        print(f"\n📊 Dataset Analysis:")
        print(f"Total files: {total_files}")
        print(f"Character types: {len(character_files)}")
        
        # Show breakdown
        for char_key in sorted(character_files.keys()):
            files = character_files[char_key]
            char_type = self._get_char_display_name(char_key)
            print(f"  {char_type}: {len(files)} samples")
        
        return character_files
    
    def _get_char_display_name(self, char_key):
        """Get display name for character key"""
        parts = char_key.split('_')
        if len(parts) >= 2:
            prefix, char = parts[0], parts[1]
            if prefix == 'capital':
                return f"Capital {char.upper()}"
            elif prefix == 'lowercase':
                return f"Lowercase {char}"
            elif prefix == 'number':
                return f"Digit {char}"
        return char_key
    
    def split_dataset(self, train_ratio=0.8, seed=42):
        """Split dataset into training and validation sets"""
        character_files = self.analyze_dataset()
        if not character_files:
            return False
        
        # Set random seed for reproducible splits
        random.seed(seed)
        
        # Create output directories with organized structure
        self.train_dir.mkdir(exist_ok=True)
        self.val_dir.mkdir(exist_ok=True)
        
        # Create subdirectories directly in train and val folders (no unassigned subfolder)
        train_capital = self.train_dir / "capital"
        train_lowercase = self.train_dir / "lowercase"
        train_numbers = self.train_dir / "numbers"
        val_capital = self.val_dir / "capital"
        val_lowercase = self.val_dir / "lowercase"  
        val_numbers = self.val_dir / "numbers"
        
        # Create all subdirectories
        for subdir in [train_capital, train_lowercase, train_numbers, val_capital, val_lowercase, val_numbers]:
            subdir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n🔄 Splitting dataset (train: {train_ratio:.0%}, val: {1-train_ratio:.0%})...")
        
        total_train = 0
        total_val = 0
        
        for char_key, files in character_files.items():
            # Shuffle files for this character
            shuffled_files = files.copy()
            random.shuffle(shuffled_files)
            
            # Calculate split point
            num_files = len(files)
            train_count = max(1, int(num_files * train_ratio))  # At least 1 for training
            
            train_files = shuffled_files[:train_count]
            val_files = shuffled_files[train_count:]
            
            # Determine target directories based on character type
            char_type = char_key.split('_')[0]
            if char_type == 'capital':
                train_target = train_capital
                val_target = val_capital
            elif char_type == 'lowercase':
                train_target = train_lowercase
                val_target = val_lowercase
            elif char_type == 'number':
                train_target = train_numbers
                val_target = val_numbers
            else:
                # Fallback to main directories
                train_target = self.train_dir
                val_target = self.val_dir
            
            # Move files to respective directories (not copy)
            for file_path in train_files:
                shutil.move(str(file_path), str(train_target / file_path.name))
                total_train += 1
            
            for file_path in val_files:
                shutil.move(str(file_path), str(val_target / file_path.name))
                total_val += 1
            
            char_display = self._get_char_display_name(char_key)
            print(f"  {char_display}: {len(train_files)} train, {len(val_files)} val")
        
        print(f"\n✅ Dataset split complete!")
        print(f"Training samples: {total_train}")
        print(f"Validation samples: {total_val}")
        print(f"Total: {total_train + total_val}")
        print(f"📁 Files moved from unassigned to train_data and val_data")
        
        return True
    
    def validate_split(self):
        """Validate the split by checking file counts"""
        if not (self.train_dir.exists() and self.val_dir.exists()):
            print("❌ Split directories not found. Run split first.")
            return False
        
        # Count files in organized structure
        train_files = []
        val_files = []
        remaining_files = []
        
        # Count training files
        train_files.extend(list((self.train_dir / "capital").glob("*.json")))
        train_files.extend(list((self.train_dir / "lowercase").glob("*.json")))
        train_files.extend(list((self.train_dir / "numbers").glob("*.json")))
        
        # Count validation files
        val_files.extend(list((self.val_dir / "capital").glob("*.json")))
        val_files.extend(list((self.val_dir / "lowercase").glob("*.json")))
        val_files.extend(list((self.val_dir / "numbers").glob("*.json")))
        
        # Count any remaining files in unassigned (should be 0 after split)
        if self.capital_dir.exists():
            remaining_files.extend(list(self.capital_dir.glob("*.json")))
        if self.lowercase_dir.exists():
            remaining_files.extend(list(self.lowercase_dir.glob("*.json")))
        if self.numbers_dir.exists():
            remaining_files.extend(list(self.numbers_dir.glob("*.json")))
        
        print(f"\n🔍 Split Validation:")
        print(f"Training set: {len(train_files)} files")
        print(f"Validation set: {len(val_files)} files")
        print(f"Total split files: {len(train_files) + len(val_files)}")
        print(f"Remaining in unassigned: {len(remaining_files)} files")
        
        if len(remaining_files) == 0:
            print("✅ All files successfully moved from unassigned")
            
            # Check train/val ratio
            total = len(train_files) + len(val_files)
            if total > 0:
                train_ratio = len(train_files) / total
                print(f"📊 Split ratio - Train: {train_ratio:.1%}, Val: {1-train_ratio:.1%}")
            return True
        else:
            print(f"❌ {len(remaining_files)} files still in unassigned folder!")
            return False
    
    def show_split_summary(self):
        """Show detailed summary of the split"""
        if not (self.train_dir.exists() and self.val_dir.exists()):
            print("❌ Split directories not found.")
            return
        
        # Analyze both directories
        train_chars = defaultdict(int)
        val_chars = defaultdict(int)
        
        # Count training files from organized structure
        train_subdirs = [
            (self.train_dir / "capital", "capital"),
            (self.train_dir / "lowercase", "lowercase"), 
            (self.train_dir / "numbers", "number")
        ]
        
        for subdir, char_type in train_subdirs:
            if subdir.exists():
                for file_path in subdir.glob("*.json"):
                    char = file_path.stem.split('_')[0]
                    char_key = f"{char_type}_{char}"
                    train_chars[char_key] += 1
        
        # Count validation files from organized structure
        val_subdirs = [
            (self.val_dir / "capital", "capital"),
            (self.val_dir / "lowercase", "lowercase"),
            (self.val_dir / "numbers", "number")
        ]
        
        for subdir, char_type in val_subdirs:
            if subdir.exists():
                for file_path in subdir.glob("*.json"):
                    char = file_path.stem.split('_')[0]
                    char_key = f"{char_type}_{char}"
                    val_chars[char_key] += 1
        
        # Combine all character types
        all_chars = set(train_chars.keys()) | set(val_chars.keys())
        
        print(f"\n📊 Split Summary:")
        print(f"{'Character':<15} {'Train':<8} {'Val':<8} {'Total':<8} {'Train %':<10}")
        print("-" * 55)
        
        total_train = sum(train_chars.values())
        total_val = sum(val_chars.values())
        
        for char_key in sorted(all_chars):
            train_count = train_chars[char_key]
            val_count = val_chars[char_key]
            total_count = train_count + val_count
            train_pct = train_count / total_count * 100 if total_count > 0 else 0
            
            char_display = self._get_char_display_name(char_key)[:14]
            print(f"{char_display:<15} {train_count:<8} {val_count:<8} {total_count:<8} {train_pct:<9.1f}%")
        
        print("-" * 55)
        overall_train_pct = total_train / (total_train + total_val) * 100
        print(f"{'TOTAL':<15} {total_train:<8} {total_val:<8} {total_train + total_val:<8} {overall_train_pct:<9.1f}%")
    
    def _extract_char_key(self, filename):
        """Extract character key from filename"""
        parts = filename.split('_')
        if len(parts) >= 1:
            char = parts[0]
            # Determine type based on character
            if char.isupper():
                return f"capital_{char}"
            elif char.islower():
                return f"lowercase_{char}"
            elif char.isdigit():
                return f"number_{char}"
        return f"unknown_{parts[0]}"
    
    def clean_split(self):
        """Remove existing train/val directories"""
        if self.train_dir.exists():
            shutil.rmtree(self.train_dir)
            print(f"🗑️  Removed: {self.train_dir}")
        
        if self.val_dir.exists():
            shutil.rmtree(self.val_dir)
            print(f"🗑️  Removed: {self.val_dir}")
        
        print("✅ Split directories cleaned")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset Split Tool')
    parser.add_argument('--mode', choices=['split', 'validate', 'summary', 'clean'], 
                       default='split', help='Operation mode')
    parser.add_argument('--ratio', type=float, default=0.8, 
                       help='Training ratio (default: 0.8 for 80/20 split)')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed for reproducible splits')
    parser.add_argument('--dataset', default='Dataset', 
                       help='Dataset directory name')
    
    args = parser.parse_args()
    
    splitter = DatasetSplitter(args.dataset)
    
    if args.mode == 'split':
        print(f"🎯 Splitting dataset with {args.ratio:.0%}/{1-args.ratio:.0%} train/val ratio")
        
        # Show current dataset first
        splitter.analyze_dataset()
        
        # Confirm before proceeding
        confirm = input(f"\nProceed with {args.ratio:.0%}/{1-args.ratio:.0%} split? (y/n): ")
        if confirm.lower() == 'y':
            if splitter.split_dataset(args.ratio, args.seed):
                splitter.validate_split()
                splitter.show_split_summary()
        else:
            print("Split cancelled")
    
    elif args.mode == 'validate':
        splitter.validate_split()
    
    elif args.mode == 'summary':
        splitter.show_split_summary()
    
    elif args.mode == 'clean':
        confirm = input("Remove existing train/val directories? (y/n): ")
        if confirm.lower() == 'y':
            splitter.clean_split()
        else:
            print("Clean cancelled")

if __name__ == "__main__":
    main()