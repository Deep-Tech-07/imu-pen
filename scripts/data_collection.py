#!/usr/bin/env python3
"""
IMU Pen Data Collection
Interactive data collection for capitals, lowercase, and digits

Interactive Mode:
  python data_collection.py
  
Batch Mode:
  python data_collection.py --batch "ABC" --samples 10
"""

import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent / "software"))

try:
    from imu_data_processor import IMUDataProcessor
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

class DataCollector:
    def __init__(self, port='COM6', baud=115200):
        self.port = port
        self.baud = baud
        self.processor = None
        
        # Setup paths
        self.project_root = Path(__file__).parent.parent
        self.data_dir = self.project_root / "Dataset" / "unassigned"
        
        # Create subdirectories for different character types
        self.capital_dir = self.data_dir / "capital"
        self.lowercase_dir = self.data_dir / "lowercase" 
        self.numbers_dir = self.data_dir / "numbers"
        
        # Create all directories
        self.capital_dir.mkdir(parents=True, exist_ok=True)
        self.lowercase_dir.mkdir(parents=True, exist_ok=True)
        self.numbers_dir.mkdir(parents=True, exist_ok=True)
        
        print("📊 IMU Pen Data Collection")
        print(f"Data directory: {self.data_dir}")
        print(f"  Capital letters: {self.capital_dir}")
        print(f"  Lowercase letters: {self.lowercase_dir}")
        print(f"  Numbers: {self.numbers_dir}")
    
    def collect_sample(self, character, duration=3):
        """Collect a single sample for a character"""
        # Display character appropriately
        display_char = self._get_display_name(character)
        print(f"\n📝 Collecting sample for '{display_char}'")
        
        try:
            # Setup processor
            self.processor = IMUDataProcessor(self.port, self.baud)
            if not self.processor.connect():
                print("❌ Failed to connect to IMU device")
                return False
            
            # Interactive prompt
            input(f"Press Enter when ready to draw '{display_char}' for {duration} seconds...")
            print(f"✏️  Draw '{display_char}' now! ({duration} seconds)")
            
            # Collect data using record_stroke
            collected_data = self.processor.record_stroke(duration)
            
            print(f"✅ Collection complete! Gathered {len(collected_data)} data points")
            
            if len(collected_data) < 20:
                print(f"⚠️  Sample too short ({len(collected_data)} points)")
                return False
            
            # Save the data with appropriate filename and directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target_dir = self._get_target_directory(character)
            char_name = character.lower() if character.isalpha() else character
            
            # Find next sequence number for this character in the target directory
            existing_files = list(target_dir.glob(f"{char_name}_*"))
            sequence_num = len(existing_files) + 1
            
            filename = target_dir / f"{char_name}_{timestamp}_{sequence_num:02d}.json"
            
            with open(filename, 'w') as f:
                json.dump(collected_data, f, indent=2)
            
            print(f"💾 Sample saved: {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Collection failed: {e}")
            return False
        finally:
            if self.processor:
                self.processor.disconnect()
    
    def _get_display_name(self, character):
        """Get display name for character"""
        if character.isupper():
            return f"capital {character}"
        elif character.islower():
            return f"lowercase {character}"
        elif character.isdigit():
            return f"digit {character}"
        else:
            return character
    
    def _get_target_directory(self, character):
        """Get target directory for character"""
        if character.isupper():
            return self.capital_dir
        elif character.islower():
            return self.lowercase_dir
        elif character.isdigit():
            return self.numbers_dir
        else:
            return self.data_dir  # fallback to main unassigned directory
    
    def collect_multiple_samples(self, character, num_samples=5, duration=3):
        """Collect multiple samples for a character"""
        display_char = self._get_display_name(character)
        print(f"\n🔄 Collecting {num_samples} samples for '{display_char}'")
        
        successful = 0
        for i in range(num_samples):
            print(f"\nSample {i+1}/{num_samples}:")
            if self.collect_sample(character, duration):
                successful += 1
            
            if i < num_samples - 1:
                input("Press Enter for next sample...")
        
        print(f"\n✅ Completed: {successful}/{num_samples} samples collected for '{display_char}'")
        return successful
    
    def collect_alphabet(self, samples_per_char=5, duration=3):
        """Collect samples for the entire alphabet"""
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        total_collected = 0
        
        print(f"\n🔤 Collecting full alphabet dataset")
        print(f"Samples per character: {samples_per_char}")
        print(f"Duration per sample: {duration} seconds")
        print(f"Total samples to collect: {len(alphabet) * samples_per_char}")
        
        for char in alphabet:
            print(f"\n{'=' * 50}")
            print(f"CHARACTER: {char}")
            print(f"{'=' * 50}")
            
            collected = self.collect_multiple_samples(char, samples_per_char, duration)
            total_collected += collected
            
            if collected < samples_per_char:
                retry = input(f"Only collected {collected}/{samples_per_char} for '{char}'. Continue anyway? (y/n): ")
                if retry.lower() != 'y':
                    break
        
        print(f"\n🎉 Alphabet collection complete!")
        print(f"Total samples collected: {total_collected}")
        return total_collected
    
    def collect_custom_set(self, characters, samples_per_char=5, duration=3):
        """Collect samples for custom character set"""
        total_collected = 0
        
        print(f"\n🎯 Collecting custom character set: {characters.upper()}")
        
        for char in characters.upper():
            if char.isalpha():
                collected = self.collect_multiple_samples(char, samples_per_char, duration)
                total_collected += collected
        
        print(f"\n✅ Custom set collection complete!")
        print(f"Total samples collected: {total_collected}")
        return total_collected
    
    def show_dataset_status(self):
        """Show current dataset statistics"""
        print(f"\n📊 Dataset Status:")
        print(f"Base directory: {self.data_dir}")
        
        # Count files in each subdirectory
        character_counts = {
            'capitals': {},
            'lowercase': {},
            'digits': {}
        }
        total_files = 0
        
        # Count capital letters
        for file_path in self.capital_dir.glob("*.json"):
            char = file_path.stem.split('_')[0].upper()
            character_counts['capitals'][char] = character_counts['capitals'].get(char, 0) + 1
            total_files += 1
        
        # Count lowercase letters
        for file_path in self.lowercase_dir.glob("*.json"):
            char = file_path.stem.split('_')[0].lower()
            character_counts['lowercase'][char] = character_counts['lowercase'].get(char, 0) + 1
            total_files += 1
        
        # Count digits
        for file_path in self.numbers_dir.glob("*.json"):
            char = file_path.stem.split('_')[0]
            character_counts['digits'][char] = character_counts['digits'].get(char, 0) + 1
            total_files += 1
        
        # Count any files in main directory (fallback)
        main_files = list(self.data_dir.glob("*.json"))
        total_files += len(main_files)
        
        if total_files > 0:
            print(f"Total samples: {total_files}")
            
            # Show capitals
            if character_counts['capitals']:
                print(f"\n🔤 Capital letters ({len(character_counts['capitals'])} types):")
                for char in sorted(character_counts['capitals'].keys()):
                    print(f"  {char}: {character_counts['capitals'][char]} samples")
            
            # Show lowercase
            if character_counts['lowercase']:
                print(f"\n🔡 Lowercase letters ({len(character_counts['lowercase'])} types):")
                for char in sorted(character_counts['lowercase'].keys()):
                    print(f"  {char}: {character_counts['lowercase'][char]} samples")
            
            # Show digits
            if character_counts['digits']:
                print(f"\n🔢 Digits ({len(character_counts['digits'])} types):")
                for char in sorted(character_counts['digits'].keys()):
                    print(f"  {char}: {character_counts['digits'][char]} samples")
            
            # Show any files in main directory
            if main_files:
                print(f"\n❓ Other files in main directory: {len(main_files)}")
        else:
            print("No samples found in dataset")

def interactive_menu():
    """Show interactive menu for data collection"""
    print("📊 IMU Pen Data Collection")
    print("="*50)
    print("What would you like to collect?")
    print()
    print("1. Capital letters (A-Z)")
    print("2. Lowercase letters (a-z)")
    print("3. Digits (0-9)")
    print("4. Full alphabet (A-Z + a-z)")
    print("5. Everything (A-Z + a-z + 0-9)")
    print("6. Custom characters")
    print("7. Show dataset status")
    print("8. Exit")
    print()
    
    while True:
        try:
            choice = input("Enter your choice (1-8): ").strip()
            
            if choice == '1':
                return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            elif choice == '2':
                return "abcdefghijklmnopqrstuvwxyz"
            elif choice == '3':
                return "0123456789"
            elif choice == '4':
                return "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            elif choice == '5':
                return "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            elif choice == '6':
                custom = input("Enter custom characters (e.g., 'Hello123'): ").strip()
                if custom:
                    return custom
                else:
                    print("❌ No characters entered")
                    continue
            elif choice == '7':
                return "STATUS"
            elif choice == '8':
                return "EXIT"
            else:
                print("❌ Invalid choice. Please enter 1-8.")
                continue
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            return "EXIT"

def get_sample_count():
    """Get number of samples from user"""
    while True:
        try:
            samples = input("How many samples per character? (default: 10): ").strip()
            if not samples:
                return 10
            
            sample_count = int(samples)
            if sample_count > 0:
                return sample_count
            else:
                print("❌ Please enter a positive number")
                continue
                
        except ValueError:
            print("❌ Please enter a valid number")
            continue
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            return None

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='IMU Pen Data Collection')
    parser.add_argument('--port', default='COM6', help='Serial port for IMU device')
    parser.add_argument('--duration', type=int, default=3, help='Recording duration in seconds')
    parser.add_argument('--batch', help='Batch mode: characters to collect')
    parser.add_argument('--samples', type=int, help='Batch mode: samples per character')
    
    args = parser.parse_args()
    
    collector = DataCollector(args.port)
    
    # Batch mode (non-interactive)
    if args.batch:
        if not args.samples:
            print("❌ --samples required in batch mode")
            return
        
        characters = args.batch
        samples = args.samples
        
        print(f"🔄 Batch mode: Collecting {samples} samples for '{characters}'")
        
    else:
        # Interactive mode
        characters = interactive_menu()
        
        if characters == "EXIT":
            return
        elif characters == "STATUS":
            collector.show_dataset_status()
            return
        
        samples = get_sample_count()
        if samples is None:
            return
    
    # Show collection plan
    valid_chars = [c for c in characters if c.isalnum()]
    
    print(f"\n🎯 Collection Plan:")
    print(f"Characters: {len(valid_chars)} ({', '.join(valid_chars[:10])}{'...' if len(valid_chars) > 10 else ''})")
    print(f"Samples per character: {samples}")
    print(f"Duration per sample: {args.duration} seconds")
    print(f"Total samples: {len(valid_chars) * samples}")
    print(f"Estimated time: {len(valid_chars) * samples * (args.duration + 2)} seconds")
    
    confirm = input("\nProceed with data collection? (y/n): ")
    if confirm.lower() != 'y':
        print("Collection cancelled")
        return
    
    # Collect for each character
    total_collected = 0
    for char in characters:
        if char.isalnum():  # Allow letters and digits
            display_char = collector._get_display_name(char)
            print(f"\n{'='*50}")
            print(f"CHARACTER: {display_char}")
            print(f"{'='*50}")
            collected = collector.collect_multiple_samples(char, samples, args.duration)
            total_collected += collected
        else:
            print(f"⚠️  Skipping non-alphanumeric character: '{char}'")
    
    print(f"\n🎉 Collection complete!")
    print(f"✅ Total samples collected: {total_collected}")
    collector.show_dataset_status()

if __name__ == "__main__":
    main()