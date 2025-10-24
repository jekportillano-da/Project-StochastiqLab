"""
Baseline Random Model for Lotto Prediction

This model generates purely random predictions as a baseline for comparison.
All machine learning models should outperform this baseline if they have any predictive value.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import random
from typing import List, Dict, Set
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaselineRandomModel:
    """
    Generates purely random lotto predictions.
    Serves as baseline for model comparison.
    """
    
    def __init__(self, game_type: str, random_seed: int = 42):
        """
        Initialize baseline random model.
        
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
        
        # Set random seeds for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        logger.info(f"Initialized BaselineRandomModel for {game_type}")

    def predict(self) -> List[int]:
        """
        Generate a random prediction for 6 unique balls.
        
        Returns:
            List of 6 unique integers representing predicted balls
        """
        # Generate 6 unique random numbers within the valid range
        prediction = random.sample(range(self.min_ball, self.max_ball + 1), 6)
        prediction.sort()  # Sort for consistency
        
        return prediction

    def predict_multiple(self, num_predictions: int) -> List[List[int]]:
        """
        Generate multiple random predictions.
        
        Args:
            num_predictions: Number of predictions to generate
            
        Returns:
            List of predictions, each containing 6 unique balls
        """
        predictions = []
        for _ in range(num_predictions):
            predictions.append(self.predict())
        
        return predictions

    def predict_probabilities(self) -> Dict[int, float]:
        """
        Return uniform probability distribution for all balls.
        
        Returns:
            Dictionary mapping ball numbers to probabilities
        """
        # For a truly random model, all balls have equal probability
        total_balls = self.max_ball - self.min_ball + 1
        probability_per_ball = 6.0 / total_balls  # 6 balls selected out of total
        
        probabilities = {}
        for ball in range(self.min_ball, self.max_ball + 1):
            probabilities[ball] = probability_per_ball
        
        return probabilities

    def get_model_info(self) -> Dict:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model metadata
        """
        return {
            'model_name': 'BaselineRandom',
            'model_type': 'baseline',
            'game_type': self.game_type,
            'description': 'Purely random predictions with uniform probability',
            'parameters': {
                'random_seed': self.random_seed,
                'min_ball': self.min_ball,
                'max_ball': self.max_ball
            },
            'expected_accuracy': 6.0 / (self.max_ball - self.min_ball + 1),
            'theoretical_probability': {
                'exact_match': 1.0 / self._calculate_combinations(),
                'any_match': 6.0 / (self.max_ball - self.min_ball + 1)
            }
        }

    def _calculate_combinations(self) -> int:
        """Calculate total possible combinations for the game."""
        from math import factorial
        
        n = self.max_ball - self.min_ball + 1
        r = 6
        
        # Calculate C(n,r) = n! / (r! * (n-r)!)
        combinations = factorial(n) // (factorial(r) * factorial(n - r))
        return combinations

    def evaluate_against_actual(self, actual_draws: List[List[int]], 
                               num_simulations: int = 1000) -> Dict:
        """
        Evaluate random model performance against actual draws.
        
        Args:
            actual_draws: List of actual draw results
            num_simulations: Number of random predictions to test
            
        Returns:
            Dictionary containing evaluation metrics
        """
        logger.info(f"Evaluating baseline model against {len(actual_draws)} actual draws")
        
        total_matches = 0
        match_distribution = {i: 0 for i in range(7)}  # 0-6 matches
        
        for actual_draw in actual_draws:
            actual_set = set(actual_draw)
            
            # Test multiple random predictions against this draw
            draw_matches = []
            for _ in range(num_simulations // len(actual_draws)):
                prediction = self.predict()
                prediction_set = set(prediction)
                
                matches = len(actual_set.intersection(prediction_set))
                draw_matches.append(matches)
                match_distribution[matches] += 1
                total_matches += matches
        
        total_predictions = num_simulations
        
        evaluation = {
            'total_predictions': total_predictions,
            'total_actual_draws': len(actual_draws),
            'average_matches': total_matches / total_predictions,
            'match_distribution': match_distribution,
            'match_percentages': {
                matches: (count / total_predictions) * 100 
                for matches, count in match_distribution.items()
            }
        }
        
        logger.info(f"Average matches: {evaluation['average_matches']:.3f}")
        return evaluation


def demonstrate_baseline_model():
    """Demonstrate the baseline random model."""
    print("=== Baseline Random Model Demonstration ===\n")
    
    # Test all game types
    game_types = ['6/42', '6/45', '6/49', '6/55', '6/58']
    
    for game_type in game_types:
        print(f"Game Type: {game_type}")
        print("-" * 30)
        
        # Initialize model
        model = BaselineRandomModel(game_type)
        
        # Generate sample predictions
        predictions = model.predict_multiple(5)
        print("Sample Predictions:")
        for i, pred in enumerate(predictions, 1):
            print(f"  {i}: {pred}")
        
        # Show model info
        info = model.get_model_info()
        print(f"\nExpected Accuracy: {info['expected_accuracy']:.4f}")
        print(f"Total Combinations: {model._calculate_combinations():,}")
        print(f"Exact Match Probability: {info['theoretical_probability']['exact_match']:.2e}")
        print("\n")


def main():
    """Main function for testing baseline model."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Baseline Random Lotto Model')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--predictions', type=int, default=10, 
                       help='Number of predictions to generate')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    parser.add_argument('--demo', action='store_true', 
                       help='Run demonstration for all game types')
    
    args = parser.parse_args()
    
    if args.demo:
        demonstrate_baseline_model()
    else:
        # Generate predictions for specific game
        model = BaselineRandomModel(args.game, random_seed=args.seed)
        
        print(f"Baseline Random Model - {args.game}")
        print("=" * 40)
        
        predictions = model.predict_multiple(args.predictions)
        
        print(f"\nGenerated {len(predictions)} random predictions:")
        for i, pred in enumerate(predictions, 1):
            print(f"Prediction {i:2d}: {pred}")
        
        # Show probabilities
        probabilities = model.predict_probabilities()
        print(f"\nProbability per ball: {probabilities[1]:.4f}")
        
        # Show model info
        info = model.get_model_info()
        print(f"\nModel Information:")
        print(f"Expected Accuracy: {info['expected_accuracy']:.4f}")
        print(f"Total Combinations: {model._calculate_combinations():,}")


if __name__ == "__main__":
    main()