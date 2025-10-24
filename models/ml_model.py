"""
Machine Learning Model for Lotto Prediction

This module implements machine learning approaches for lotto prediction using
RandomForestClassifier and other ML algorithms to predict ball occurrences.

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
from collections import defaultdict

# ML imports (will be conditionally imported to handle missing dependencies)
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("scikit-learn not available. ML features will be limited.")

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MLModel:
    """
    Machine Learning model for lotto prediction.
    Uses ensemble methods to predict individual ball occurrences.
    """
    
    def __init__(self, game_type: str, model_type: str = 'random_forest', 
                 random_seed: int = 42):
        """
        Initialize ML model.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
            model_type: Type of ML model ('random_forest', 'logistic_regression')
            random_seed: Random seed for reproducibility
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for ML models. Please install it first.")
        
        self.game_type = game_type
        self.model_type = model_type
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
        self.models = {}  # Dictionary of models for each ball
        self.feature_columns = []
        self.scaler = None
        self.training_data = None
        self.validation_scores = {}
        
        # Initialize models for each ball
        self._initialize_models()
        
        logger.info(f"Initialized MLModel ({model_type}) for {game_type}")

    def _initialize_models(self) -> None:
        """Initialize ML models for each ball number."""
        
        for ball_num in range(self.min_ball, self.max_ball + 1):
            if self.model_type == 'random_forest':
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=self.random_seed,
                    n_jobs=-1
                )
            elif self.model_type == 'logistic_regression':
                model = LogisticRegression(
                    random_state=self.random_seed,
                    max_iter=1000,
                    solver='lbfgs'
                )
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
            
            self.models[ball_num] = model

    def fit(self, feature_data: Dict[str, Any], 
           validation_split: float = 0.2) -> None:
        """
        Train ML models on engineered features.
        
        Args:
            feature_data: Dictionary containing ML-ready features and targets
            validation_split: Fraction of data to use for validation
        """
        logger.info("Training ML models on engineered features")
        
        if 'X' not in feature_data or 'y' not in feature_data:
            raise ValueError("Feature data must contain 'X' and 'y' keys")
        
        X = feature_data['X']
        y = feature_data['y']
        
        self.feature_columns = list(X.columns)
        self.training_data = feature_data
        
        # Split data for training and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=self.random_seed
        )
        
        logger.info(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples")
        
        # Train model for each ball
        for ball_num in range(self.min_ball, self.max_ball + 1):
            target_col = f'Next_Target_Ball_{ball_num}'
            
            if target_col not in y_train.columns:
                logger.warning(f"Target column {target_col} not found, skipping ball {ball_num}")
                continue
            
            logger.info(f"Training model for ball {ball_num}")
            
            # Train the model
            y_train_ball = y_train[target_col]
            y_val_ball = y_val[target_col]
            
            self.models[ball_num].fit(X_train, y_train_ball)
            
            # Validate the model
            val_predictions = self.models[ball_num].predict(X_val)
            val_score = accuracy_score(y_val_ball, val_predictions)
            
            self.validation_scores[ball_num] = {
                'accuracy': val_score,
                'positive_rate': y_train_ball.mean(),
                'validation_positive_rate': y_val_ball.mean()
            }
            
            # Cross-validation score
            cv_scores = cross_val_score(
                self.models[ball_num], X_train, y_train_ball, 
                cv=5, scoring='accuracy'
            )
            self.validation_scores[ball_num]['cv_mean'] = cv_scores.mean()
            self.validation_scores[ball_num]['cv_std'] = cv_scores.std()
        
        self.is_trained = True
        
        # Log training summary
        avg_accuracy = np.mean([scores['accuracy'] for scores in self.validation_scores.values()])
        logger.info(f"Training completed. Average validation accuracy: {avg_accuracy:.4f}")

    def predict(self, features: Optional[pd.DataFrame] = None) -> List[int]:
        """
        Generate a prediction using trained ML models.
        
        Args:
            features: Feature vector for prediction (if None, uses last training features)
            
        Returns:
            List of 6 predicted balls
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before making predictions")
        
        if features is None:
            if self.training_data is None:
                raise ValueError("No features provided and no training data available")
            features = self.training_data['X'].iloc[-1:].copy()
        
        # Ensure features match training format
        if isinstance(features, pd.Series):
            features = features.to_frame().T
        
        # Get probabilities for each ball
        ball_probabilities = self.predict_probabilities(features)
        
        # Select top 6 balls based on probabilities
        sorted_balls = sorted(ball_probabilities.items(), key=lambda x: x[1], reverse=True)
        prediction = [ball for ball, _ in sorted_balls[:6]]
        prediction.sort()
        
        return prediction

    def predict_probabilities(self, features: pd.DataFrame) -> Dict[int, float]:
        """
        Get probability predictions for all balls.
        
        Args:
            features: Feature DataFrame for prediction
            
        Returns:
            Dictionary mapping ball numbers to probabilities
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before getting probabilities")
        
        probabilities = {}
        
        for ball_num in range(self.min_ball, self.max_ball + 1):
            if ball_num in self.models:
                # Get probability of this ball being drawn
                prob = self.models[ball_num].predict_proba(features)[0][1]  # Probability of class 1
                probabilities[ball_num] = prob
            else:
                probabilities[ball_num] = 0.0
        
        return probabilities

    def predict_multiple(self, num_predictions: int, 
                        features: Optional[pd.DataFrame] = None) -> List[List[int]]:
        """Generate multiple predictions."""
        
        if features is None and self.training_data is not None:
            # Use recent features from training data
            n_recent = min(num_predictions, len(self.training_data['X']))
            recent_features = self.training_data['X'].iloc[-n_recent:]
        else:
            recent_features = features
        
        predictions = []
        
        for i in range(num_predictions):
            if recent_features is not None and len(recent_features) > 1:
                # Use different recent features for each prediction
                feature_idx = i % len(recent_features)
                pred_features = recent_features.iloc[feature_idx:feature_idx+1]
            else:
                pred_features = features
            
            prediction = self.predict(pred_features)
            predictions.append(prediction)
        
        return predictions

    def get_feature_importance(self, top_n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get feature importance for trained models.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary mapping ball numbers to list of (feature, importance) tuples
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before getting feature importance")
        
        if self.model_type != 'random_forest':
            logger.warning("Feature importance only available for random forest models")
            return {}
        
        importance_dict = {}
        
        for ball_num, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importances = list(zip(self.feature_columns, model.feature_importances_))
                importances.sort(key=lambda x: x[1], reverse=True)
                importance_dict[ball_num] = importances[:top_n]
        
        return importance_dict

    def get_validation_report(self) -> Dict:
        """Get detailed validation report."""
        if not self.is_trained:
            raise ValueError("Models must be trained before getting validation report")
        
        report = {
            'overall_stats': {
                'num_models': len(self.validation_scores),
                'avg_accuracy': np.mean([s['accuracy'] for s in self.validation_scores.values()]),
                'avg_cv_score': np.mean([s['cv_mean'] for s in self.validation_scores.values()]),
                'std_cv_score': np.mean([s['cv_std'] for s in self.validation_scores.values()])
            },
            'per_ball_stats': self.validation_scores
        }
        
        # Identify best and worst performing models
        sorted_by_accuracy = sorted(
            self.validation_scores.items(), 
            key=lambda x: x[1]['accuracy'], 
            reverse=True
        )
        
        report['best_models'] = sorted_by_accuracy[:5]
        report['worst_models'] = sorted_by_accuracy[-5:]
        
        return report

    def save_model(self, filepath: str) -> None:
        """Save trained model to file."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_data = {
            'game_type': self.game_type,
            'model_type': self.model_type,
            'models': self.models,
            'feature_columns': self.feature_columns,
            'validation_scores': self.validation_scores,
            'min_ball': self.min_ball,
            'max_ball': self.max_ball,
            'random_seed': self.random_seed
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """Load trained model from file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.game_type = model_data['game_type']
        self.model_type = model_data['model_type']
        self.models = model_data['models']
        self.feature_columns = model_data['feature_columns']
        self.validation_scores = model_data['validation_scores']
        self.min_ball = model_data['min_ball']
        self.max_ball = model_data['max_ball']
        self.random_seed = model_data['random_seed']
        
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")

    def get_model_info(self) -> Dict:
        """Get information about the model."""
        info = {
            'model_name': f'ML_{self.model_type}',
            'model_type': 'machine_learning',
            'game_type': self.game_type,
            'description': f'Machine learning model using {self.model_type}',
            'is_trained': self.is_trained,
            'parameters': {
                'model_type': self.model_type,
                'random_seed': self.random_seed,
                'min_ball': self.min_ball,
                'max_ball': self.max_ball
            }
        }
        
        if self.is_trained:
            info['training_stats'] = self.get_validation_report()['overall_stats']
            info['num_features'] = len(self.feature_columns)
        
        return info


def main():
    """Main function for testing ML model."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Machine Learning Lotto Model')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--features', type=str, default='../data/processed/ml_datasets.pkl',
                       help='Path to engineered features')
    parser.add_argument('--model_type', type=str, default='random_forest',
                       choices=['random_forest', 'logistic_regression'],
                       help='Type of ML model')
    parser.add_argument('--predictions', type=int, default=10, 
                       help='Number of predictions to generate')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    parser.add_argument('--save', type=str, help='Path to save trained model')
    
    args = parser.parse_args()
    
    if not SKLEARN_AVAILABLE:
        print("Error: scikit-learn is not available. Please install it first:")
        print("pip install scikit-learn")
        return
    
    # Initialize model
    model = MLModel(args.game, model_type=args.model_type, random_seed=args.seed)
    
    print(f"ML Model ({args.model_type}) - {args.game}")
    print("=" * 50)
    
    # Load features if available
    if os.path.exists(args.features):
        try:
            with open(args.features, 'rb') as f:
                ml_datasets = pickle.load(f)
            
            if args.game in ml_datasets:
                # Train model
                model.fit(ml_datasets[args.game])
                
                # Generate predictions
                predictions = model.predict_multiple(args.predictions)
                
                print(f"\nGenerated {len(predictions)} ML-based predictions:")
                
                for i, pred in enumerate(predictions, 1):
                    print(f"Prediction {i:2d}: {pred}")
                
                # Show validation report
                report = model.get_validation_report()
                print(f"\nModel Performance:")
                print(f"Average accuracy: {report['overall_stats']['avg_accuracy']:.4f}")
                print(f"Average CV score: {report['overall_stats']['avg_cv_score']:.4f}")
                
                # Show feature importance (for random forest)
                if args.model_type == 'random_forest':
                    importance = model.get_feature_importance(top_n=10)
                    if importance:
                        print(f"\nTop 10 Features (sample from one model):")
                        sample_ball = list(importance.keys())[0]
                        for feature, imp in importance[sample_ball][:10]:
                            print(f"  {feature}: {imp:.4f}")
                
                # Save model if requested
                if args.save:
                    model.save_model(args.save)
                    print(f"\nModel saved to: {args.save}")
            
            else:
                print(f"No feature data found for game type: {args.game}")
                print(f"Available game types: {list(ml_datasets.keys())}")
        
        except Exception as e:
            print(f"Error loading features or training model: {str(e)}")
            print("Please run feature engineering first.")
    
    else:
        print(f"Feature file not found: {args.features}")
        print("Please run feature engineering first.")


if __name__ == "__main__":
    main()