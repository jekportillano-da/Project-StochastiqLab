"""
Deep Learning Model for Lotto Prediction

This module implements neural network approaches for lotto prediction using
LSTM/RNN networks to learn sequential patterns in lotto draws.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import pandas as pd
import pickle
import os
import logging
from typing import List, Dict, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Deep learning imports (will be conditionally imported)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("TensorFlow not available. Deep learning features will be limited.")

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DeepModel:
    """
    Deep learning model for lotto prediction using LSTM/RNN networks.
    Learns sequential patterns in historical lotto draws.
    """
    
    def __init__(self, game_type: str, model_type: str = 'lstm', 
                 sequence_length: int = 10, random_seed: int = 42):
        """
        Initialize deep learning model.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
            model_type: Type of neural network ('lstm', 'gru', 'simple_rnn')
            sequence_length: Length of input sequences for training
            random_seed: Random seed for reproducibility
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for deep models. Please install it first.")
        
        self.game_type = game_type
        self.model_type = model_type
        self.sequence_length = sequence_length
        self.random_seed = random_seed
        
        # Game configurations
        self.game_configs = {
            '6/42': {'min_ball': 1, 'max_ball': 42},
            '6/45': {'min_ball': 1, 'max_ball': 45},
            '6/49': {'min_ball': 1, 'max_ball': 49},
            '6/55': {'min_ball': 1, 'max_ball': 55},
            '6/58': {'min_ball': 1, 'max_ball': 58}
        }
        
        if game_type not in self.game_configs:
            raise ValueError(f"Unsupported game type: {game_type}")
        
        self.min_ball = self.game_configs[game_type]['min_ball']
        self.max_ball = self.game_configs[game_type]['max_ball']
        self.vocab_size = self.max_ball - self.min_ball + 1
        
        # Set random seeds
        tf.random.set_seed(random_seed)
        np.random.seed(random_seed)
        
        # Model state
        self.is_trained = False
        self.model = None
        self.training_history = None
        self.scaler = None
        
        logger.info(f"Initialized DeepModel ({model_type}) for {game_type}")

    def _prepare_sequences(self, historical_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequential data for LSTM training.
        
        Args:
            historical_data: DataFrame with historical draws
            
        Returns:
            Tuple of (X, y) arrays for training
        """
        # Filter for specific game type
        game_data = historical_data[historical_data['GameType'] == self.game_type].copy()
        
        if len(game_data) == 0:
            raise ValueError(f"No historical data found for game type: {self.game_type}")
        
        # Sort by date
        game_data = game_data.sort_values('DrawDate').reset_index(drop=True)
        
        # Extract ball sequences
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        sequences = []
        
        for _, row in game_data.iterrows():
            balls = [int(row[col]) for col in ball_columns]
            sequences.append(balls)
        
        # Create sequences for training
        X, y = [], []
        
        for i in range(len(sequences) - self.sequence_length):
            # Input: sequence_length previous draws
            X.append(sequences[i:i + self.sequence_length])
            # Target: next draw
            y.append(sequences[i + self.sequence_length])
        
        return np.array(X), np.array(y)

    def _create_binary_targets(self, y: np.ndarray) -> np.ndarray:
        """
        Convert draw sequences to binary targets for each ball.
        
        Args:
            y: Array of target sequences
            
        Returns:
            Binary target array (samples, vocab_size)
        """
        binary_targets = np.zeros((len(y), self.vocab_size))
        
        for i, draw in enumerate(y):
            for ball in draw:
                # Convert ball number to index (0-based)
                ball_idx = ball - self.min_ball
                binary_targets[i, ball_idx] = 1
        
        return binary_targets

    def _build_model(self) -> keras.Model:
        """Build the neural network architecture."""
        
        model = Sequential()
        
        # Input shape: (batch_size, sequence_length, 6)
        input_shape = (self.sequence_length, 6)
        
        if self.model_type == 'lstm':
            # LSTM layers
            model.add(LSTM(128, return_sequences=True, input_shape=input_shape))
            model.add(Dropout(0.3))
            model.add(LSTM(64, return_sequences=False))
            model.add(Dropout(0.3))
            
        elif self.model_type == 'gru':
            # GRU layers
            model.add(layers.GRU(128, return_sequences=True, input_shape=input_shape))
            model.add(Dropout(0.3))
            model.add(layers.GRU(64, return_sequences=False))
            model.add(Dropout(0.3))
            
        elif self.model_type == 'simple_rnn':
            # Simple RNN layers
            model.add(layers.SimpleRNN(128, return_sequences=True, input_shape=input_shape))
            model.add(Dropout(0.3))
            model.add(layers.SimpleRNN(64, return_sequences=False))
            model.add(Dropout(0.3))
            
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Dense layers
        model.add(Dense(256, activation='relu'))
        model.add(Dropout(0.4))
        model.add(Dense(128, activation='relu'))
        model.add(Dropout(0.3))
        
        # Output layer: probability for each ball
        model.add(Dense(self.vocab_size, activation='sigmoid'))
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model

    def fit(self, historical_data: pd.DataFrame, 
           epochs: int = 50, batch_size: int = 32,
           validation_split: float = 0.2) -> None:
        """
        Train the deep learning model.
        
        Args:
            historical_data: DataFrame with historical draws
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Fraction of data for validation
        """
        logger.info(f"Training deep model on {len(historical_data)} historical draws")
        
        # Prepare sequential data
        X, y = self._prepare_sequences(historical_data)
        
        if len(X) < self.sequence_length * 2:
            raise ValueError(f"Insufficient data for sequence learning. Need at least {self.sequence_length * 2} draws.")
        
        # Convert to binary targets
        y_binary = self._create_binary_targets(y)
        
        logger.info(f"Created {len(X)} training sequences")
        
        # Build model
        self.model = self._build_model()
        
        # Print model summary
        logger.info("Model architecture:")
        self.model.summary(print_fn=logger.info)
        
        # Set up callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                verbose=1,
                min_lr=1e-6
            )
        ]
        
        # Train model
        self.training_history = self.model.fit(
            X, y_binary,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # Log training results
        final_loss = self.training_history.history['loss'][-1]
        final_val_loss = self.training_history.history['val_loss'][-1]
        logger.info(f"Training completed. Final loss: {final_loss:.4f}, Val loss: {final_val_loss:.4f}")

    def predict(self, recent_sequences: Optional[np.ndarray] = None,
               top_k: int = 6) -> List[int]:
        """
        Generate a prediction using the trained model.
        
        Args:
            recent_sequences: Recent draw sequences for prediction context
            top_k: Number of top balls to select
            
        Returns:
            List of predicted balls
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if recent_sequences is None:
            # Create dummy sequence (this should be replaced with actual recent data)
            recent_sequences = np.random.randint(
                self.min_ball, self.max_ball + 1, 
                size=(1, self.sequence_length, 6)
            )
        
        if recent_sequences.ndim == 2:
            recent_sequences = recent_sequences.reshape(1, self.sequence_length, 6)
        
        # Get probability predictions
        probabilities = self.model.predict(recent_sequences, verbose=0)[0]
        
        # Convert probabilities to ball numbers and select top k
        ball_probs = [(i + self.min_ball, prob) for i, prob in enumerate(probabilities)]
        ball_probs.sort(key=lambda x: x[1], reverse=True)
        
        prediction = [ball for ball, _ in ball_probs[:top_k]]
        prediction.sort()
        
        return prediction

    def predict_probabilities(self, recent_sequences: Optional[np.ndarray] = None) -> Dict[int, float]:
        """
        Get probability predictions for all balls.
        
        Args:
            recent_sequences: Recent draw sequences for prediction context
            
        Returns:
            Dictionary mapping ball numbers to probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting probabilities")
        
        if recent_sequences is None:
            # Create dummy sequence
            recent_sequences = np.random.randint(
                self.min_ball, self.max_ball + 1, 
                size=(1, self.sequence_length, 6)
            )
        
        if recent_sequences.ndim == 2:
            recent_sequences = recent_sequences.reshape(1, self.sequence_length, 6)
        
        # Get probability predictions
        probabilities = self.model.predict(recent_sequences, verbose=0)[0]
        
        # Convert to dictionary
        ball_probabilities = {}
        for i, prob in enumerate(probabilities):
            ball_num = i + self.min_ball
            ball_probabilities[ball_num] = float(prob)
        
        return ball_probabilities

    def predict_multiple(self, num_predictions: int,
                        recent_sequences: Optional[np.ndarray] = None) -> List[List[int]]:
        """Generate multiple predictions."""
        predictions = []
        
        for _ in range(num_predictions):
            # Add some randomness to predictions
            if recent_sequences is not None:
                # Add small random noise to input
                noisy_sequences = recent_sequences + np.random.normal(0, 0.1, recent_sequences.shape)
            else:
                noisy_sequences = None
            
            prediction = self.predict(noisy_sequences)
            predictions.append(prediction)
        
        return predictions

    def get_training_history(self) -> Dict:
        """Get training history and metrics."""
        if not self.is_trained or self.training_history is None:
            return {}
        
        history = self.training_history.history
        
        return {
            'epochs_trained': len(history['loss']),
            'final_loss': history['loss'][-1],
            'final_val_loss': history['val_loss'][-1],
            'best_val_loss': min(history['val_loss']),
            'final_accuracy': history['accuracy'][-1],
            'final_val_accuracy': history['val_accuracy'][-1],
            'history': history
        }

    def save_model(self, filepath: str) -> None:
        """Save trained model to file."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        # Save the Keras model
        model_path = filepath.replace('.pkl', '.h5')
        self.model.save(model_path)
        
        # Save additional metadata
        metadata = {
            'game_type': self.game_type,
            'model_type': self.model_type,
            'sequence_length': self.sequence_length,
            'min_ball': self.min_ball,
            'max_ball': self.max_ball,
            'vocab_size': self.vocab_size,
            'random_seed': self.random_seed,
            'training_history': self.get_training_history()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Model saved to {model_path} and {filepath}")

    def load_model(self, filepath: str) -> None:
        """Load trained model from file."""
        # Load metadata
        with open(filepath, 'rb') as f:
            metadata = pickle.load(f)
        
        self.game_type = metadata['game_type']
        self.model_type = metadata['model_type']
        self.sequence_length = metadata['sequence_length']
        self.min_ball = metadata['min_ball']
        self.max_ball = metadata['max_ball']
        self.vocab_size = metadata['vocab_size']
        self.random_seed = metadata['random_seed']
        
        # Load the Keras model
        model_path = filepath.replace('.pkl', '.h5')
        self.model = keras.models.load_model(model_path)
        
        self.is_trained = True
        logger.info(f"Model loaded from {model_path} and {filepath}")

    def get_model_info(self) -> Dict:
        """Get information about the model."""
        info = {
            'model_name': f'Deep_{self.model_type}',
            'model_type': 'deep_learning',
            'game_type': self.game_type,
            'description': f'Deep learning model using {self.model_type.upper()}',
            'is_trained': self.is_trained,
            'parameters': {
                'model_type': self.model_type,
                'sequence_length': self.sequence_length,
                'vocab_size': self.vocab_size,
                'random_seed': self.random_seed,
                'min_ball': self.min_ball,
                'max_ball': self.max_ball
            }
        }
        
        if self.is_trained:
            info['training_stats'] = self.get_training_history()
            if self.model:
                info['model_parameters'] = self.model.count_params()
        
        return info


def main():
    """Main function for testing deep model."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Deep Learning Lotto Model')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--data', type=str, default='../data/processed/pcso_lotto_cleaned.csv',
                       help='Path to cleaned historical data')
    parser.add_argument('--model_type', type=str, default='lstm',
                       choices=['lstm', 'gru', 'simple_rnn'],
                       help='Type of neural network')
    parser.add_argument('--sequence_length', type=int, default=10,
                       help='Length of input sequences')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--predictions', type=int, default=10, 
                       help='Number of predictions to generate')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    parser.add_argument('--save', type=str, help='Path to save trained model')
    
    args = parser.parse_args()
    
    if not TENSORFLOW_AVAILABLE:
        print("Error: TensorFlow is not available. Please install it first:")
        print("pip install tensorflow")
        return
    
    # Initialize model
    model = DeepModel(
        args.game, 
        model_type=args.model_type, 
        sequence_length=args.sequence_length,
        random_seed=args.seed
    )
    
    print(f"Deep Model ({args.model_type.upper()}) - {args.game}")
    print("=" * 50)
    
    # Load data if available
    if os.path.exists(args.data):
        try:
            historical_data = pd.read_csv(args.data)
            historical_data['DrawDate'] = pd.to_datetime(historical_data['DrawDate'])
            
            # Check if we have enough data
            game_data = historical_data[historical_data['GameType'] == args.game]
            if len(game_data) < args.sequence_length + 10:
                print(f"Error: Insufficient data for {args.game}. Need at least {args.sequence_length + 10} draws.")
                return
            
            # Train model
            print(f"Training on {len(game_data)} draws...")
            model.fit(historical_data, epochs=args.epochs)
            
            # Generate predictions
            predictions = model.predict_multiple(args.predictions)
            
            print(f"\nGenerated {len(predictions)} deep learning predictions:")
            
            for i, pred in enumerate(predictions, 1):
                print(f"Prediction {i:2d}: {pred}")
            
            # Show training results
            history = model.get_training_history()
            if history:
                print(f"\nTraining Results:")
                print(f"Epochs trained: {history['epochs_trained']}")
                print(f"Final accuracy: {history['final_accuracy']:.4f}")
                print(f"Final validation accuracy: {history['final_val_accuracy']:.4f}")
                print(f"Best validation loss: {history['best_val_loss']:.4f}")
            
            # Show sample probabilities
            probabilities = model.predict_probabilities()
            sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            print(f"\nTop 10 most likely balls:")
            for ball, prob in sorted_probs[:10]:
                print(f"  Ball {ball:2d}: {prob:.4f}")
            
            # Save model if requested
            if args.save:
                model.save_model(args.save)
                print(f"\nModel saved to: {args.save}")
        
        except Exception as e:
            print(f"Error loading data or training model: {str(e)}")
            print("Please run data collection and cleaning first.")
    
    else:
        print(f"Historical data file not found: {args.data}")
        print("Please run data collection and cleaning first.")


if __name__ == "__main__":
    main()