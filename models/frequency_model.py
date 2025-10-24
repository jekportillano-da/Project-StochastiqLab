"""
Frequency-Based Model for Lotto Prediction

This model predicts balls based on historical frequency analysis.
It weights predictions toward more frequently drawn numbers.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import pandas as pd
import random
from typing import List, Dict, Tuple, Optional
from collections import Counter
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FrequencyModel:
    """
    Predicts lotto numbers based on historical frequency analysis.
    Uses weighted random selection favoring frequently drawn numbers.
    """
    
    def __init__(self, game_type: str, random_seed: int = 42):
        """
        Initialize frequency-based model.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
            random_seed: Random seed for reproducibility
        """
        self.game_type = game_type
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
        
        # Model state
        self.is_trained = False
        self.ball_frequencies = {}
        self.ball_probabilities = {}
        self.historical_data = None
        
        # Set random seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        logger.info(f"Initialized FrequencyModel for {game_type}")

    def fit(self, historical_data: pd.DataFrame, 
           recency_weight: float = 1.0,
           smoothing_factor: float = 1.0) -> None:
        """
        Train the frequency model on historical data.
        
        Args:
            historical_data: DataFrame with historical draws
            recency_weight: Weight factor for recent draws (higher = more recent bias)
            smoothing_factor: Smoothing factor to avoid zero probabilities
        """
        logger.info(f"Training frequency model on {len(historical_data)} historical draws")
        
        self.historical_data = historical_data.copy()
        
        # Filter for specific game type
        game_data = historical_data[historical_data['GameType'] == self.game_type].copy()
        
        if len(game_data) == 0:
            raise ValueError(f"No historical data found for game type: {self.game_type}")
        
        # Sort by date for recency weighting
        game_data = game_data.sort_values('DrawDate').reset_index(drop=True)
        
        # Calculate frequency with recency weighting
        self.ball_frequencies = self._calculate_weighted_frequencies(
            game_data, recency_weight, smoothing_factor
        )
        
        # Convert frequencies to probabilities
        self.ball_probabilities = self._frequencies_to_probabilities(self.ball_frequencies)
        
        self.is_trained = True
        
        # Log top and bottom frequent numbers
        sorted_freq = sorted(self.ball_frequencies.items(), key=lambda x: x[1], reverse=True)
        logger.info(f"Most frequent balls: {sorted_freq[:5]}")
        logger.info(f"Least frequent balls: {sorted_freq[-5:]}")

    def _calculate_weighted_frequencies(self, game_data: pd.DataFrame, 
                                       recency_weight: float,
                                       smoothing_factor: float) -> Dict[int, float]:
        """Calculate ball frequencies with recency weighting."""
        
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        frequencies = {}
        
        # Initialize with smoothing factor
        for ball in range(self.min_ball, self.max_ball + 1):
            frequencies[ball] = smoothing_factor
        
        # Calculate weighted frequencies
        total_draws = len(game_data)
        
        for idx, row in game_data.iterrows():
            # Calculate recency weight (more recent draws get higher weight)
            if recency_weight != 1.0:
                weight = recency_weight ** (total_draws - idx - 1)
            else:
                weight = 1.0
            
            # Add frequency for each ball in the draw
            for col in ball_columns:
                ball = int(row[col])
                frequencies[ball] += weight
        
        return frequencies

    def _frequencies_to_probabilities(self, frequencies: Dict[int, float]) -> Dict[int, float]:
        """Convert frequencies to probabilities."""
        total_frequency = sum(frequencies.values())
        probabilities = {}
        
        for ball, freq in frequencies.items():
            probabilities[ball] = freq / total_frequency
        
        return probabilities

    def predict(self, strategy: str = 'weighted_random') -> List[int]:
        """
        Generate a prediction based on frequency analysis.
        
        Args:
            strategy: Prediction strategy ('weighted_random', 'top_frequent', 'mixed')
            
        Returns:
            List of 6 unique predicted balls
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if strategy == 'weighted_random':
            return self._predict_weighted_random()
        elif strategy == 'top_frequent':
            return self._predict_top_frequent()
        elif strategy == 'mixed':
            return self._predict_mixed()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _predict_weighted_random(self) -> List[int]:
        """Predict using weighted random selection based on frequencies."""
        balls = list(range(self.min_ball, self.max_ball + 1))
        weights = [self.ball_probabilities[ball] for ball in balls]
        
        # Use numpy's weighted choice without replacement
        prediction = list(np.random.choice(
            balls, size=6, replace=False, p=weights
        ))
        
        prediction.sort()
        return prediction

    def _predict_top_frequent(self) -> List[int]:
        """Predict by selecting the 6 most frequent balls."""
        sorted_balls = sorted(
            self.ball_frequencies.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        prediction = [ball for ball, _ in sorted_balls[:6]]
        prediction.sort()
        return prediction

    def _predict_mixed(self) -> List[int]:
        """Mixed strategy: 4 frequent balls + 2 weighted random."""
        # Get top 4 most frequent balls
        sorted_balls = sorted(
            self.ball_frequencies.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        frequent_balls = [ball for ball, _ in sorted_balls[:4]]
        
        # Get remaining balls for weighted random selection
        remaining_balls = [ball for ball in range(self.min_ball, self.max_ball + 1) 
                          if ball not in frequent_balls]
        remaining_weights = [self.ball_probabilities[ball] for ball in remaining_balls]
        
        # Normalize weights
        total_weight = sum(remaining_weights)
        remaining_weights = [w / total_weight for w in remaining_weights]
        
        # Select 2 more balls using weighted random
        additional_balls = list(np.random.choice(
            remaining_balls, size=2, replace=False, p=remaining_weights
        ))
        
        prediction = frequent_balls + additional_balls
        prediction.sort()
        return prediction

    def predict_multiple(self, num_predictions: int, 
                        strategy: str = 'weighted_random') -> List[List[int]]:
        """Generate multiple predictions."""
        predictions = []
        for _ in range(num_predictions):
            predictions.append(self.predict(strategy))
        return predictions

    def predict_probabilities(self) -> Dict[int, float]:
        """
        Return probability distribution for all balls.
        
        Returns:
            Dictionary mapping ball numbers to probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting probabilities")
        
        return self.ball_probabilities.copy()

    def get_frequency_stats(self) -> Dict:
        """Get frequency statistics."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting stats")
        
        frequencies = list(self.ball_frequencies.values())
        
        return {
            'mean_frequency': np.mean(frequencies),
            'std_frequency': np.std(frequencies),
            'min_frequency': min(frequencies),
            'max_frequency': max(frequencies),
            'frequency_range': max(frequencies) - min(frequencies)
        }

    def get_hot_cold_balls(self, threshold_percentile: float = 75) -> Dict[str, List[int]]:
        """
        Identify hot and cold balls based on frequency.
        
        Args:
            threshold_percentile: Percentile threshold for hot/cold classification
            
        Returns:
            Dictionary with 'hot' and 'cold' ball lists
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting hot/cold balls")
        
        frequencies = list(self.ball_frequencies.values())
        hot_threshold = np.percentile(frequencies, threshold_percentile)
        cold_threshold = np.percentile(frequencies, 100 - threshold_percentile)
        
        hot_balls = [ball for ball, freq in self.ball_frequencies.items() 
                    if freq >= hot_threshold]
        cold_balls = [ball for ball, freq in self.ball_frequencies.items() 
                     if freq <= cold_threshold]
        
        return {
            'hot': sorted(hot_balls),
            'cold': sorted(cold_balls),
            'hot_threshold': hot_threshold,
            'cold_threshold': cold_threshold
        }

    def get_model_info(self) -> Dict:
        """Get information about the model."""
        info = {
            'model_name': 'FrequencyBased',
            'model_type': 'statistical',
            'game_type': self.game_type,
            'description': 'Weighted predictions based on historical frequency',
            'is_trained': self.is_trained,
            'parameters': {
                'random_seed': self.random_seed,
                'min_ball': self.min_ball,
                'max_ball': self.max_ball
            }
        }
        
        if self.is_trained:
            info['training_stats'] = self.get_frequency_stats()
            info['hot_cold_balls'] = self.get_hot_cold_balls()
            info['training_data_size'] = len(self.historical_data) if self.historical_data is not None else 0
        
        return info

    def evaluate_against_baseline(self, actual_draws: List[List[int]], 
                                 baseline_model, num_simulations: int = 1000) -> Dict:
        """
        Evaluate frequency model against baseline random model.
        
        Args:
            actual_draws: List of actual draw results
            baseline_model: Baseline random model for comparison
            num_simulations: Number of predictions to test
            
        Returns:
            Dictionary containing comparative evaluation metrics
        """
        logger.info(f"Evaluating frequency model against baseline")
        
        # Evaluate frequency model
        freq_matches = 0
        freq_distribution = {i: 0 for i in range(7)}
        
        for actual_draw in actual_draws:
            actual_set = set(actual_draw)
            
            # Test frequency model predictions
            for _ in range(num_simulations // len(actual_draws)):
                prediction = self.predict('weighted_random')
                prediction_set = set(prediction)
                
                matches = len(actual_set.intersection(prediction_set))
                freq_matches += matches
                freq_distribution[matches] += 1
        
        # Evaluate baseline model
        baseline_eval = baseline_model.evaluate_against_actual(actual_draws, num_simulations)
        
        # Compare results
        freq_avg = freq_matches / num_simulations
        baseline_avg = baseline_eval['average_matches']
        
        improvement = ((freq_avg - baseline_avg) / baseline_avg) * 100 if baseline_avg > 0 else 0
        
        evaluation = {
            'frequency_model': {
                'average_matches': freq_avg,
                'match_distribution': freq_distribution
            },
            'baseline_model': {
                'average_matches': baseline_avg,
                'match_distribution': baseline_eval['match_distribution']
            },
            'comparison': {
                'improvement_percentage': improvement,
                'is_better': freq_avg > baseline_avg,
                'difference': freq_avg - baseline_avg
            }
        }
        
        logger.info(f"Frequency model avg matches: {freq_avg:.3f}")
        logger.info(f"Baseline model avg matches: {baseline_avg:.3f}")
        logger.info(f"Improvement: {improvement:.2f}%")
        
        return evaluation


def main():
    """Main function for testing frequency model."""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description='Frequency-Based Lotto Model')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--data', type=str, default='../data/processed/pcso_lotto_cleaned.csv',
                       help='Path to cleaned historical data')
    parser.add_argument('--predictions', type=int, default=10, 
                       help='Number of predictions to generate')
    parser.add_argument('--strategy', type=str, default='weighted_random',
                       choices=['weighted_random', 'top_frequent', 'mixed'],
                       help='Prediction strategy')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Initialize model
    model = FrequencyModel(args.game, random_seed=args.seed)
    
    print(f"Frequency Model - {args.game}")
    print("=" * 40)
    
    # Load data if available
    if os.path.exists(args.data):
        try:
            historical_data = pd.read_csv(args.data)
            historical_data['DrawDate'] = pd.to_datetime(historical_data['DrawDate'])
            
            # Train model
            model.fit(historical_data)
            
            # Generate predictions
            predictions = model.predict_multiple(args.predictions, args.strategy)
            
            print(f"\nGenerated {len(predictions)} frequency-based predictions:")
            print(f"Strategy: {args.strategy}")
            
            for i, pred in enumerate(predictions, 1):
                print(f"Prediction {i:2d}: {pred}")
            
            # Show hot and cold balls
            hot_cold = model.get_hot_cold_balls()
            print(f"\nHot balls (frequent): {hot_cold['hot']}")
            print(f"Cold balls (rare): {hot_cold['cold']}")
            
            # Show model stats
            stats = model.get_frequency_stats()
            print(f"\nFrequency Statistics:")
            print(f"Mean frequency: {stats['mean_frequency']:.2f}")
            print(f"Frequency range: {stats['frequency_range']:.2f}")
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            print("Using random predictions as fallback...")
            
            # Fallback to random predictions
            from models.baseline_random import BaselineRandomModel
            fallback_model = BaselineRandomModel(args.game, random_seed=args.seed)
            predictions = fallback_model.predict_multiple(args.predictions)
            
            for i, pred in enumerate(predictions, 1):
                print(f"Random Prediction {i:2d}: {pred}")
    
    else:
        print(f"Historical data file not found: {args.data}")
        print("Please run data collection and cleaning first.")


if __name__ == "__main__":
    main()