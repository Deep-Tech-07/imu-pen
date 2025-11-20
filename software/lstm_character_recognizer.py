"""
LSTM-based Character Recognizer for IMU Pen
Advanced neural network approach using TensorFlow/Keras for gesture recognition
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMCharacterRecognizer:
    """
    LSTM-based character recognition for IMU pen gestures
    """
    
    def __init__(self, 
                 sequence_length: int = 64,
                 feature_dim: int = 9,  # ax, ay, az, gx, gy, gz, mx, my, mz
                 lstm_units: int = 128,
                 dropout_rate: float = 0.2):
        """
        Initialize LSTM recognizer
        
        Args:
            sequence_length: Fixed length for input sequences
            feature_dim: Number of sensor features per timestep
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
        """
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        
        # Model components
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
        # Training data storage
        self.X_data = []
        self.y_labels = []
        
        # Feature statistics for normalization
        self.feature_means = None
        self.feature_stds = None
        
        logger.info(f"Initialized LSTM recognizer: seq_len={sequence_length}, features={feature_dim}")
    
    def _build_model(self, num_classes: int) -> keras.Model:
        """Build the LSTM model architecture"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.sequence_length, self.feature_dim)),
            
            # LSTM layers with dropout
            layers.LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate),
            layers.LSTM(self.lstm_units // 2, return_sequences=False, dropout=self.dropout_rate),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.dropout_rate),
            
            # Output layer
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _extract_features(self, sample_data: List[Dict]) -> np.ndarray:
        """
        Extract feature vector from IMU sample data
        
        Args:
            sample_data: List of data points from IMU processor
            
        Returns:
            Feature matrix of shape (timesteps, features)
        """
        features = []
        
        for point in sample_data:
            if isinstance(point, dict):
                # Extract IMU features
                feature_vector = [
                    point.get('accel_x', 0.0),
                    point.get('accel_y', 0.0),
                    point.get('accel_z', 0.0),
                    point.get('gyro_x', 0.0),
                    point.get('gyro_y', 0.0),
                    point.get('gyro_z', 0.0),
                    point.get('mag_x', 0.0),
                    point.get('mag_y', 0.0),
                    point.get('mag_z', 0.0)
                ]
                features.append(feature_vector)
        
        if not features:
            return np.zeros((self.sequence_length, self.feature_dim))
        
        # Convert to numpy array
        feature_matrix = np.array(features)
        
        # Resample to fixed length using interpolation
        if len(feature_matrix) != self.sequence_length:
            feature_matrix = self._resample_sequence(feature_matrix, self.sequence_length)
        
        return feature_matrix
    
    def _resample_sequence(self, sequence: np.ndarray, target_length: int) -> np.ndarray:
        """Resample sequence to target length using linear interpolation"""
        if len(sequence) == 0:
            return np.zeros((target_length, self.feature_dim))
        
        if len(sequence) == 1:
            return np.tile(sequence[0], (target_length, 1))
        
        # Create interpolation indices
        original_indices = np.linspace(0, len(sequence) - 1, len(sequence))
        target_indices = np.linspace(0, len(sequence) - 1, target_length)
        
        # Interpolate each feature dimension
        resampled = np.zeros((target_length, sequence.shape[1]))
        for dim in range(sequence.shape[1]):
            resampled[:, dim] = np.interp(target_indices, original_indices, sequence[:, dim])
        
        return resampled
    
    def _normalize_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Normalize features using z-score normalization"""
        if fit:
            # Compute statistics across all samples and timesteps
            X_flat = X.reshape(-1, X.shape[-1])
            self.feature_means = np.mean(X_flat, axis=0)
            self.feature_stds = np.std(X_flat, axis=0) + 1e-8  # Add small epsilon
        
        if self.feature_means is not None and self.feature_stds is not None:
            X_normalized = (X - self.feature_means) / self.feature_stds
            return X_normalized
        
        return X
    
    def add_training_sample(self, sample_data: List[Dict], label: str):
        """Add a training sample"""
        if not sample_data or len(sample_data) < 10:
            logger.warning(f"Sample too short ({len(sample_data)} points), skipping")
            return
        
        # Extract features
        features = self._extract_features(sample_data)
        
        # Store training data
        self.X_data.append(features)
        self.y_labels.append(label)
        
        logger.info(f"Added training sample: {label} ({features.shape[0]} timesteps)")
    
    def load_training_data_from_files(self, data_dir: Union[str, Path]):
        """Load training data from JSON files"""
        data_dir = Path(data_dir)
        
        if not data_dir.exists():
            logger.error(f"Data directory not found: {data_dir}")
            return
        
        json_files = list(data_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} training files")
        
        for file_path in json_files:
            try:
                # Extract label from filename
                label = file_path.stem.split('_')[0].upper()
                
                # Load data
                with open(file_path, 'r') as f:
                    sample_data = json.load(f)
                
                self.add_training_sample(sample_data, label)
                
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        
        logger.info(f"Loaded {len(self.X_data)} training samples")
    
    def train(self, 
              validation_split: float = 0.2,
              epochs: int = 50,
              batch_size: int = 32,
              verbose: int = 1) -> Dict:
        """Train the LSTM model"""
        
        if len(self.X_data) < 2:
            raise ValueError("Need at least 2 training samples")
        
        logger.info("Preparing training data...")
        
        # Convert to numpy arrays
        X = np.array(self.X_data)
        y = np.array(self.y_labels)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        num_classes = len(self.label_encoder.classes_)
        
        logger.info(f"Training on {len(X)} samples, {num_classes} classes: {list(self.label_encoder.classes_)}")
        
        # Normalize features
        X_normalized = self._normalize_features(X, fit=True)
        
        # Split data
        if len(X) > 4:  # Only split if we have enough data
            X_train, X_val, y_train, y_val = train_test_split(
                X_normalized, y_encoded, 
                test_size=validation_split, 
                stratify=y_encoded, 
                random_state=42
            )
        else:
            X_train, X_val = X_normalized, X_normalized
            y_train, y_val = y_encoded, y_encoded
        
        # Build model
        self.model = self._build_model(num_classes)
        
        logger.info("Model architecture:")
        self.model.summary()
        
        # Setup callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train model
        logger.info("Starting training...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.is_trained = True
        logger.info("Training completed!")
        
        return history.history
    
    def predict(self, sample_data: List[Dict]) -> Optional[Dict]:
        """Predict character from sample data"""
        if not self.is_trained or self.model is None:
            logger.error("Model not trained yet!")
            return None
        
        if not sample_data or len(sample_data) < 10:
            return None
        
        # Extract and normalize features
        features = self._extract_features(sample_data)
        features_norm = self._normalize_features(features.reshape(1, -1, self.feature_dim))
        
        # Make prediction
        predictions = self.model.predict(features_norm, verbose=0)
        probabilities = predictions[0]
        
        # Get top predictions
        top_indices = np.argsort(probabilities)[::-1]
        
        results = []
        for i in range(min(3, len(top_indices))):  # Top 3 predictions
            idx = top_indices[i]
            label = self.label_encoder.classes_[idx]
            confidence = float(probabilities[idx])
            results.append({
                'label': label,
                'confidence': confidence
            })
        
        return {
            'prediction': results[0]['label'],
            'confidence': results[0]['confidence'],
            'all_predictions': results
        }
    
    def recognize(self, sample_data: List[Dict]) -> Optional[Dict]:
        """Alias for predict to match DTW interface"""
        result = self.predict(sample_data)
        if result:
            return {
                'label': result['prediction'],
                'confidence': result['confidence'],
                'predictions': result['all_predictions']
            }
        return None
    
    def save_model(self, model_path: Union[str, Path]):
        """Save trained model and components"""
        model_path = Path(model_path)
        model_path.mkdir(parents=True, exist_ok=True)
        
        if self.model is not None:
            # Save Keras model
            self.model.save(model_path / "lstm_model.keras")
            
            # Save preprocessing components
            with open(model_path / "label_encoder.pkl", 'wb') as f:
                pickle.dump(self.label_encoder, f)
            
            # Save normalization statistics
            np.savez(
                model_path / "normalization.npz",
                means=self.feature_means,
                stds=self.feature_stds
            )
            
            # Save metadata
            metadata = {
                'sequence_length': self.sequence_length,
                'feature_dim': self.feature_dim,
                'lstm_units': self.lstm_units,
                'dropout_rate': self.dropout_rate,
                'classes': list(self.label_encoder.classes_),
                'timestamp': datetime.now().isoformat()
            }
            
            with open(model_path / "metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: Union[str, Path]):
        """Load trained model and components"""
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")
        
        # Load Keras model
        self.model = keras.models.load_model(model_path / "lstm_model.keras")
        
        # Load preprocessing components
        with open(model_path / "label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        # Load normalization statistics
        norm_data = np.load(model_path / "normalization.npz")
        self.feature_means = norm_data['means']
        self.feature_stds = norm_data['stds']
        
        # Load metadata
        with open(model_path / "metadata.json", 'r') as f:
            metadata = json.load(f)
        
        self.sequence_length = metadata['sequence_length']
        self.feature_dim = metadata['feature_dim']
        self.lstm_units = metadata['lstm_units']
        self.dropout_rate = metadata['dropout_rate']
        
        self.is_trained = True
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Classes: {metadata['classes']}")
    
    def get_model_info(self) -> Dict:
        """Get information about the trained model"""
        if not self.is_trained:
            return {'status': 'not_trained'}
        
        return {
            'status': 'trained',
            'classes': list(self.label_encoder.classes_),
            'num_classes': len(self.label_encoder.classes_),
            'sequence_length': self.sequence_length,
            'feature_dim': self.feature_dim,
            'model_params': self.model.count_params() if self.model else 0
        }

# Test script
if __name__ == "__main__":
    # Simple test
    recognizer = LSTMCharacterRecognizer()
    
    # Create dummy data
    dummy_sample = [
        {'accel_x': 0.1, 'accel_y': 0.2, 'accel_z': 9.8, 
         'gyro_x': 0.0, 'gyro_y': 0.0, 'gyro_z': 0.0,
         'mag_x': 25.0, 'mag_y': 0.0, 'mag_z': 45.0}
        for _ in range(50)
    ]
    
    recognizer.add_training_sample(dummy_sample, 'A')
    recognizer.add_training_sample(dummy_sample, 'B')
    
    try:
        history = recognizer.train(epochs=5, verbose=1)
        print("Training successful!")
        
        result = recognizer.predict(dummy_sample)
        print(f"Prediction result: {result}")
        
    except Exception as e:
        print(f"Test failed: {e}")