"""
Markov Model for Lotto Prediction

This model uses Markov chains to predict the next lotto numbers based on
transition probabilities from previous draws.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import pandas as pd
import random
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MarkovModel:
    """
    Markov chain model for lotto prediction.
    Models transitions between ball appearances to predict future draws.
    """
    
    def __init__(self, game_type: str, order: int = 1, random_seed: int = 42):
        """
        Initialize Markov model.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
            order: Order of Markov chain (1 = first-order, 2 = second-order)
            random_seed: Random seed for reproducibility
        """
        self.game_type = game_type
        self.order = order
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
        self.transition_matrix = defaultdict(lambda: defaultdict(float))
        self.state_counts = defaultdict(int)
        self.historical_sequences = []
        
        # Set random seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        logger.info(f"Initialized MarkovModel (order={order}) for {game_type}")

    def fit(self, historical_data: pd.DataFrame, 
           smoothing_factor: float = 1.0) -> None:
        """
        Train the Markov model on historical data.
        
        Args:
            historical_data: DataFrame with historical draws
            smoothing_factor: Laplace smoothing factor to avoid zero probabilities
        """
        logger.info(f"Training Markov model on {len(historical_data)} historical draws")
        
        # Filter for specific game type
        game_data = historical_data[historical_data['GameType'] == self.game_type].copy()
        
        if len(game_data) == 0:
            raise ValueError(f"No historical data found for game type: {self.game_type}")
        
        # Sort by date
        game_data = game_data.sort_values('DrawDate').reset_index(drop=True)
        
        # Extract ball sequences
        self.historical_sequences = self._extract_sequences(game_data)
        
        # Build transition matrix
        self._build_transition_matrix(self.historical_sequences, smoothing_factor)
        
        self.is_trained = True
        
        logger.info(f"Trained on {len(self.historical_sequences)} draw sequences")
        logger.info(f"States in model: {len(self.state_counts)}")

    def _extract_sequences(self, game_data: pd.DataFrame) -> List[Tuple]:
        """Extract ball sequences from historical data."""
        sequences = []
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        
        for _, row in game_data.iterrows():
            # Get sorted balls for this draw
            balls = sorted([int(row[col]) for col in ball_columns])
            sequences.append(tuple(balls))
        
        return sequences

    def _build_transition_matrix(self, sequences: List[Tuple], 
                                smoothing_factor: float) -> None:
        """Build transition probability matrix."""
        
        if self.order == 1:
            self._build_first_order_transitions(sequences, smoothing_factor)
        elif self.order == 2:
            self._build_second_order_transitions(sequences, smoothing_factor)
        else:
            raise ValueError(f"Unsupported Markov order: {self.order}")

    def _build_first_order_transitions(self, sequences: List[Tuple], 
                                     smoothing_factor: float) -> None:
        """Build first-order transition matrix."""
        
        # Count state transitions
        for i in range(len(sequences) - 1):
            current_state = sequences[i]
            next_state = sequences[i + 1]
            
            # For lotto, we model transitions between sets of balls
            # We'll use a simpler approach: transition from each ball to balls in next draw
            for current_ball in current_state:
                for next_ball in next_state:
                    self.transition_matrix[current_ball][next_ball] += 1
            
            # Also track state occurrences
            for ball in current_state:
                self.state_counts[ball] += 1
        
        # Apply smoothing and convert to probabilities
        all_balls = set(range(self.min_ball, self.max_ball + 1))
        
        for from_ball in all_balls:
            total_transitions = sum(self.transition_matrix[from_ball].values()) + \
                              smoothing_factor * len(all_balls)
            
            for to_ball in all_balls:
                count = self.transition_matrix[from_ball][to_ball] + smoothing_factor
                self.transition_matrix[from_ball][to_ball] = count / total_transitions

    def _build_second_order_transitions(self, sequences: List[Tuple], 
                                      smoothing_factor: float) -> None:
        """Build second-order transition matrix."""
        
        # For second-order, state is the previous two draws
        for i in range(len(sequences) - 2):
            state = (sequences[i], sequences[i + 1])
            next_balls = sequences[i + 2]
            
            # Convert state to a hashable format
            state_key = tuple(sorted(set(state[0] + state[1])))
            
            # Track transitions from combined state to next balls
            for next_ball in next_balls:
                self.transition_matrix[state_key][next_ball] += 1
            
            self.state_counts[state_key] += 1
        
        # Apply smoothing and convert to probabilities
        all_balls = set(range(self.min_ball, self.max_ball + 1))
        
        for state_key in self.transition_matrix:
            total_transitions = sum(self.transition_matrix[state_key].values()) + \
                              smoothing_factor * len(all_balls)
            
            for ball in all_balls:
                count = self.transition_matrix[state_key][ball] + smoothing_factor
                self.transition_matrix[state_key][ball] = count / total_transitions

    def predict(self, recent_draws: Optional[List[Tuple]] = None) -> List[int]:
        """
        Generate a prediction based on Markov transitions.
        
        Args:
            recent_draws: Recent draw sequences for context (if None, uses last from training)
            
        Returns:
            List of 6 unique predicted balls
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if recent_draws is None:
            recent_draws = self.historical_sequences[-self.order:]
        
        if len(recent_draws) < self.order:
            logger.warning("Insufficient recent draws, using frequency-based fallback")
            return self._fallback_prediction()
        
        if self.order == 1:
            return self._predict_first_order(recent_draws[-1])
        elif self.order == 2:
            return self._predict_second_order(recent_draws[-2:])
        else:
            raise ValueError(f"Unsupported order: {self.order}")

    def _predict_first_order(self, last_draw: Tuple) -> List[int]:
        """Make prediction using first-order Markov chain."""
        
        # Calculate probabilities for each possible ball
        ball_probabilities = defaultdict(float)
        
        # For each ball in the last draw, get transition probabilities
        for ball in last_draw:
            for next_ball, prob in self.transition_matrix[ball].items():
                ball_probabilities[next_ball] += prob
        
        # Normalize probabilities
        total_prob = sum(ball_probabilities.values())
        if total_prob > 0:
            for ball in ball_probabilities:
                ball_probabilities[ball] /= total_prob
        else:
            # Fallback to uniform distribution
            return self._fallback_prediction()
        
        # Sample 6 unique balls based on probabilities
        return self._sample_balls(ball_probabilities)

    def _predict_second_order(self, recent_draws: List[Tuple]) -> List[int]:
        """Make prediction using second-order Markov chain."""
        
        # Create state from recent draws
        state_balls = set(recent_draws[0] + recent_draws[1])
        state_key = tuple(sorted(state_balls))
        
        # Get transition probabilities for this state
        if state_key in self.transition_matrix:
            ball_probabilities = dict(self.transition_matrix[state_key])
        else:
            # Fallback if state not seen before
            logger.warning("State not found in training data, using fallback")
            return self._fallback_prediction()
        
        # Sample 6 unique balls based on probabilities
        return self._sample_balls(ball_probabilities)

    def _sample_balls(self, ball_probabilities: Dict[int, float]) -> List[int]:
        """Sample 6 unique balls based on probability distribution."""
        
        balls = list(ball_probabilities.keys())
        probs = list(ball_probabilities.values())
        
        # Ensure probabilities sum to 1
        total_prob = sum(probs)
        if total_prob > 0:
            probs = [p / total_prob for p in probs]
        else:
            # Uniform distribution fallback
            probs = [1.0 / len(balls)] * len(balls)
        
        try:
            # Sample without replacement
            prediction = list(np.random.choice(
                balls, size=6, replace=False, p=probs
            ))
            prediction.sort()
            return prediction
        except ValueError:
            # Fallback if sampling fails
            return self._fallback_prediction()

    def _fallback_prediction(self) -> List[int]:
        """Fallback prediction using uniform random selection."""
        balls = list(range(self.min_ball, self.max_ball + 1))
        prediction = random.sample(balls, 6)
        prediction.sort()
        return prediction

    def predict_multiple(self, num_predictions: int, 
                        recent_draws: Optional[List[Tuple]] = None) -> List[List[int]]:
        """Generate multiple predictions."""
        predictions = []
        
        # Use the same recent draws for all predictions
        for _ in range(num_predictions):
            predictions.append(self.predict(recent_draws))
        
        return predictions

    def predict_probabilities(self, recent_draws: Optional[List[Tuple]] = None) -> Dict[int, float]:
        """
        Get probability distribution for all balls given recent context.
        
        Args:
            recent_draws: Recent draw sequences for context
            
        Returns:
            Dictionary mapping ball numbers to probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting probabilities")
        
        if recent_draws is None:
            recent_draws = self.historical_sequences[-self.order:]
        
        if len(recent_draws) < self.order:
            # Uniform distribution fallback
            prob = 1.0 / (self.max_ball - self.min_ball + 1)
            return {ball: prob for ball in range(self.min_ball, self.max_ball + 1)}
        
        # Calculate probabilities based on Markov model
        ball_probabilities = defaultdict(float)
        
        if self.order == 1:
            last_draw = recent_draws[-1]
            for ball in last_draw:
                for next_ball, prob in self.transition_matrix[ball].items():
                    ball_probabilities[next_ball] += prob
        
        elif self.order == 2:
            state_balls = set(recent_draws[-2] + recent_draws[-1])
            state_key = tuple(sorted(state_balls))
            
            if state_key in self.transition_matrix:
                ball_probabilities = dict(self.transition_matrix[state_key])
        
        # Normalize probabilities
        total_prob = sum(ball_probabilities.values())
        if total_prob > 0:
            for ball in ball_probabilities:
                ball_probabilities[ball] /= total_prob
        
        # Ensure all balls have a probability
        for ball in range(self.min_ball, self.max_ball + 1):
            if ball not in ball_probabilities:
                ball_probabilities[ball] = 0.0
        
        return dict(ball_probabilities)

    def get_transition_stats(self) -> Dict:
        """Get statistics about the transition matrix."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting stats")
        
        # Count non-zero transitions
        total_transitions = 0
        non_zero_transitions = 0
        
        for from_state in self.transition_matrix:
            for to_state, prob in self.transition_matrix[from_state].items():
                total_transitions += 1
                if prob > 0:
                    non_zero_transitions += 1
        
        return {
            'order': self.order,
            'total_states': len(self.state_counts),
            'total_transitions': total_transitions,
            'non_zero_transitions': non_zero_transitions,
            'sparsity': 1.0 - (non_zero_transitions / total_transitions) if total_transitions > 0 else 0,
            'training_sequences': len(self.historical_sequences)
        }

    def get_model_info(self) -> Dict:
        """Get information about the model."""
        info = {
            'model_name': f'Markov_Order_{self.order}',
            'model_type': 'statistical',
            'game_type': self.game_type,
            'description': f'Markov chain (order {self.order}) for transition-based prediction',
            'is_trained': self.is_trained,
            'parameters': {
                'order': self.order,
                'random_seed': self.random_seed,
                'min_ball': self.min_ball,
                'max_ball': self.max_ball
            }
        }
        
        if self.is_trained:
            info['training_stats'] = self.get_transition_stats()
        
        return info


def main():
    """Main function for testing Markov model."""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description='Markov Chain Lotto Model')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--data', type=str, default='../data/processed/pcso_lotto_cleaned.csv',
                       help='Path to cleaned historical data')
    parser.add_argument('--order', type=int, default=1, choices=[1, 2],
                       help='Order of Markov chain')
    parser.add_argument('--predictions', type=int, default=10, 
                       help='Number of predictions to generate')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Initialize model
    model = MarkovModel(args.game, order=args.order, random_seed=args.seed)
    
    print(f"Markov Model (Order {args.order}) - {args.game}")
    print("=" * 50)
    
    # Load data if available
    if os.path.exists(args.data):
        try:
            historical_data = pd.read_csv(args.data)
            historical_data['DrawDate'] = pd.to_datetime(historical_data['DrawDate'])
            
            # Train model
            model.fit(historical_data)
            
            # Generate predictions
            predictions = model.predict_multiple(args.predictions)
            
            print(f"\nGenerated {len(predictions)} Markov-based predictions:")
            
            for i, pred in enumerate(predictions, 1):
                print(f"Prediction {i:2d}: {pred}")
            
            # Show transition stats
            stats = model.get_transition_stats()
            print(f"\nModel Statistics:")
            print(f"Training sequences: {stats['training_sequences']}")
            print(f"Total states: {stats['total_states']}")
            print(f"Transition sparsity: {stats['sparsity']:.3f}")
            
            # Show probabilities for recent context
            probabilities = model.predict_probabilities()
            sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            print(f"\nTop 10 most likely balls:")
            for ball, prob in sorted_probs[:10]:
                print(f"  Ball {ball:2d}: {prob:.4f}")
            
        except Exception as e:
            print(f"Error loading data or training model: {str(e)}")
            print("Please run data collection and cleaning first.")
    
    else:
        print(f"Historical data file not found: {args.data}")
        print("Please run data collection and cleaning first.")


if __name__ == "__main__":
    main()