"""
Metrics Module for Lotto Prediction Evaluation

This module provides comprehensive evaluation metrics for comparing
model performance against baseline random predictions.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter, defaultdict
import logging
import json
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LottoMetrics:
    """
    Comprehensive evaluation metrics for lotto prediction models.
    """
    
    def __init__(self, game_type: str):
        """
        Initialize metrics calculator.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
        """
        self.game_type = game_type
        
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
        self.total_balls = self.max_ball - self.min_ball + 1

    def calculate_accuracy(self, predictions: List[List[int]], 
                          actual_draws: List[List[int]]) -> Dict[str, float]:
        """
        Calculate accuracy metrics for predictions vs actual draws.
        
        Args:
            predictions: List of predicted draws
            actual_draws: List of actual draws
            
        Returns:
            Dictionary containing accuracy metrics
        """
        if len(predictions) != len(actual_draws):
            raise ValueError("Number of predictions must match number of actual draws")
        
        total_predictions = len(predictions)
        match_counts = {i: 0 for i in range(7)}  # 0-6 matches
        total_matches = 0
        
        for pred, actual in zip(predictions, actual_draws):
            pred_set = set(pred)
            actual_set = set(actual)
            
            matches = len(pred_set.intersection(actual_set))
            match_counts[matches] += 1
            total_matches += matches
        
        # Calculate percentages
        match_percentages = {
            matches: (count / total_predictions) * 100 
            for matches, count in match_counts.items()
        }
        
        return {
            'total_predictions': total_predictions,
            'average_matches': total_matches / total_predictions,
            'match_distribution': match_counts,
            'match_percentages': match_percentages,
            'perfect_matches': match_counts[6],
            'perfect_match_rate': (match_counts[6] / total_predictions) * 100,
            'partial_success_rate': ((total_predictions - match_counts[0]) / total_predictions) * 100
        }

    def calculate_theoretical_baseline(self) -> Dict[str, float]:
        """
        Calculate theoretical baseline metrics for random predictions.
        
        Returns:
            Dictionary containing theoretical baseline metrics
        """
        from math import factorial, comb
        
        # Total possible combinations
        total_combinations = comb(self.total_balls, 6)
        
        # Probability of exact match (all 6 balls correct)
        exact_match_prob = 1.0 / total_combinations
        
        # Expected number of matches for random prediction
        # For each ball in actual draw, probability it's in random prediction is 6/total_balls
        expected_matches = 6.0 * (6.0 / self.total_balls)
        
        # Probability distribution for number of matches
        match_probabilities = {}
        for k in range(7):  # 0 to 6 matches
            # Hypergeometric distribution: C(6,k) * C(total_balls-6, 6-k) / C(total_balls, 6)
            if k <= 6 and (6-k) <= (self.total_balls - 6):
                prob = (comb(6, k) * comb(self.total_balls - 6, 6 - k)) / total_combinations
                match_probabilities[k] = prob
            else:
                match_probabilities[k] = 0.0
        
        return {
            'total_combinations': total_combinations,
            'exact_match_probability': exact_match_prob,
            'expected_matches': expected_matches,
            'match_probabilities': match_probabilities,
            'theoretical_accuracy': expected_matches / 6.0
        }

    def compare_to_baseline(self, model_metrics: Dict, 
                           baseline_metrics: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Compare model performance to baseline random performance.
        
        Args:
            model_metrics: Metrics from model predictions
            baseline_metrics: Metrics from baseline predictions (if None, uses theoretical)
            
        Returns:
            Dictionary containing comparison metrics
        """
        if baseline_metrics is None:
            baseline_metrics = self.calculate_theoretical_baseline()
            baseline_avg_matches = baseline_metrics['expected_matches']
            is_theoretical = True
        else:
            baseline_avg_matches = baseline_metrics['average_matches']
            is_theoretical = False
        
        model_avg_matches = model_metrics['average_matches']
        
        # Calculate improvement
        improvement = model_avg_matches - baseline_avg_matches
        improvement_percentage = (improvement / baseline_avg_matches) * 100 if baseline_avg_matches > 0 else 0
        
        # Statistical significance test (if both are empirical)
        significance_test = None
        if not is_theoretical and 'match_distribution' in baseline_metrics:
            significance_test = self._chi_square_test(
                model_metrics['match_distribution'],
                baseline_metrics['match_distribution']
            )
        
        return {
            'model_performance': {
                'average_matches': model_avg_matches,
                'perfect_match_rate': model_metrics.get('perfect_match_rate', 0)
            },
            'baseline_performance': {
                'average_matches': baseline_avg_matches,
                'is_theoretical': is_theoretical
            },
            'comparison': {
                'absolute_improvement': improvement,
                'percentage_improvement': improvement_percentage,
                'is_better': improvement > 0,
                'effect_size': improvement / np.sqrt(baseline_avg_matches) if baseline_avg_matches > 0 else 0
            },
            'significance_test': significance_test
        }

    def _chi_square_test(self, observed: Dict[int, int], 
                        expected: Dict[int, int]) -> Dict[str, float]:
        """
        Perform chi-square test to compare distributions.
        
        Args:
            observed: Observed match distribution
            expected: Expected match distribution
            
        Returns:
            Chi-square test results
        """
        try:
            from scipy.stats import chisquare
            
            # Align the distributions
            categories = sorted(set(observed.keys()) | set(expected.keys()))
            obs_values = [observed.get(cat, 0) for cat in categories]
            exp_values = [expected.get(cat, 0) for cat in categories]
            
            # Perform chi-square test
            chi2_stat, p_value = chisquare(obs_values, exp_values)
            
            return {
                'chi2_statistic': float(chi2_stat),
                'p_value': float(p_value),
                'is_significant': p_value < 0.05,
                'degrees_of_freedom': len(categories) - 1
            }
        
        except ImportError:
            logger.warning("scipy not available for chi-square test")
            return {'error': 'scipy not available'}

    def calculate_entropy(self, predictions: List[List[int]]) -> Dict[str, float]:
        """
        Calculate entropy metrics for prediction diversity.
        
        Args:
            predictions: List of predicted draws
            
        Returns:
            Dictionary containing entropy metrics
        """
        # Ball frequency entropy
        all_balls = []
        for pred in predictions:
            all_balls.extend(pred)
        
        ball_counts = Counter(all_balls)
        total_balls = len(all_balls)
        
        # Calculate Shannon entropy for ball distribution
        ball_entropy = 0.0
        for count in ball_counts.values():
            prob = count / total_balls
            if prob > 0:
                ball_entropy -= prob * np.log2(prob)
        
        # Maximum possible entropy (uniform distribution)
        max_entropy = np.log2(self.total_balls)
        
        # Normalized entropy
        normalized_entropy = ball_entropy / max_entropy if max_entropy > 0 else 0
        
        # Prediction uniqueness
        unique_predictions = len(set(tuple(sorted(pred)) for pred in predictions))
        uniqueness_rate = unique_predictions / len(predictions)
        
        return {
            'ball_entropy': ball_entropy,
            'max_entropy': max_entropy,
            'normalized_entropy': normalized_entropy,
            'unique_predictions': unique_predictions,
            'total_predictions': len(predictions),
            'uniqueness_rate': uniqueness_rate,
            'diversity_score': normalized_entropy * uniqueness_rate
        }

    def analyze_temporal_performance(self, predictions: List[List[int]], 
                                   actual_draws: List[List[int]],
                                   dates: List[datetime],
                                   window_size: int = 30) -> Dict[str, Any]:
        """
        Analyze model performance over time.
        
        Args:
            predictions: List of predicted draws
            actual_draws: List of actual draws
            dates: List of prediction dates
            window_size: Size of rolling window for analysis
            
        Returns:
            Dictionary containing temporal analysis
        """
        if len(predictions) != len(actual_draws) or len(predictions) != len(dates):
            raise ValueError("All input lists must have the same length")
        
        # Create DataFrame for easier analysis
        df = pd.DataFrame({
            'date': dates,
            'predictions': predictions,
            'actual': actual_draws
        })
        df = df.sort_values('date').reset_index(drop=True)
        
        # Calculate matches for each prediction
        df['matches'] = df.apply(
            lambda row: len(set(row['predictions']).intersection(set(row['actual']))),
            axis=1
        )
        
        # Rolling performance
        df['rolling_avg_matches'] = df['matches'].rolling(window=window_size, min_periods=1).mean()
        
        # Monthly aggregation
        df['year_month'] = df['date'].dt.to_period('M')
        monthly_stats = df.groupby('year_month')['matches'].agg([
            'count', 'mean', 'std', 'min', 'max'
        ]).reset_index()
        
        # Trend analysis
        correlation_with_time = df['matches'].corr(df.index)
        
        return {
            'daily_performance': df[['date', 'matches', 'rolling_avg_matches']].to_dict('records'),
            'monthly_stats': monthly_stats.to_dict('records'),
            'overall_stats': {
                'total_days': len(df),
                'avg_matches': df['matches'].mean(),
                'std_matches': df['matches'].std(),
                'best_day_matches': df['matches'].max(),
                'worst_day_matches': df['matches'].min(),
                'trend_correlation': correlation_with_time
            },
            'window_size': window_size
        }

    def generate_comprehensive_report(self, model_name: str,
                                    predictions: List[List[int]], 
                                    actual_draws: List[List[int]],
                                    dates: Optional[List[datetime]] = None,
                                    baseline_metrics: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            model_name: Name of the model being evaluated
            predictions: List of predicted draws
            actual_draws: List of actual draws
            dates: List of dates (optional)
            baseline_metrics: Baseline comparison metrics (optional)
            
        Returns:
            Comprehensive evaluation report
        """
        logger.info(f"Generating comprehensive report for {model_name}")
        
        report = {
            'model_name': model_name,
            'game_type': self.game_type,
            'evaluation_date': datetime.now().isoformat(),
            'dataset_info': {
                'total_predictions': len(predictions),
                'total_actual_draws': len(actual_draws),
                'date_range': {
                    'start': min(dates).isoformat() if dates else None,
                    'end': max(dates).isoformat() if dates else None
                }
            }
        }
        
        # Basic accuracy metrics
        report['accuracy_metrics'] = self.calculate_accuracy(predictions, actual_draws)
        
        # Theoretical baseline comparison
        report['theoretical_baseline'] = self.calculate_theoretical_baseline()
        
        # Model vs baseline comparison
        report['baseline_comparison'] = self.compare_to_baseline(
            report['accuracy_metrics'], baseline_metrics
        )
        
        # Entropy and diversity analysis
        report['diversity_metrics'] = self.calculate_entropy(predictions)
        
        # Temporal analysis (if dates provided)
        if dates:
            report['temporal_analysis'] = self.analyze_temporal_performance(
                predictions, actual_draws, dates
            )
        
        # Summary insights
        report['summary'] = self._generate_summary_insights(report)
        
        logger.info(f"Report generated for {model_name}")
        return report

    def _generate_summary_insights(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary insights from the evaluation report."""
        
        accuracy = report['accuracy_metrics']
        baseline_comp = report['baseline_comparison']
        diversity = report['diversity_metrics']
        
        insights = {
            'performance_grade': 'F',  # Default
            'key_findings': [],
            'strengths': [],
            'weaknesses': [],
            'recommendations': []
        }
        
        # Performance grading
        avg_matches = accuracy['average_matches']
        improvement = baseline_comp['comparison']['percentage_improvement']
        
        if improvement > 10:
            insights['performance_grade'] = 'A'
        elif improvement > 5:
            insights['performance_grade'] = 'B'
        elif improvement > 0:
            insights['performance_grade'] = 'C'
        elif improvement > -5:
            insights['performance_grade'] = 'D'
        else:
            insights['performance_grade'] = 'F'
        
        # Key findings
        insights['key_findings'].append(
            f"Average matches: {avg_matches:.3f} per prediction"
        )
        insights['key_findings'].append(
            f"Improvement over baseline: {improvement:.2f}%"
        )
        insights['key_findings'].append(
            f"Prediction diversity: {diversity['diversity_score']:.3f}"
        )
        
        # Strengths and weaknesses
        if improvement > 0:
            insights['strengths'].append("Outperforms random baseline")
        else:
            insights['weaknesses'].append("Does not outperform random baseline")
        
        if diversity['uniqueness_rate'] > 0.8:
            insights['strengths'].append("High prediction diversity")
        else:
            insights['weaknesses'].append("Low prediction diversity")
        
        if accuracy['partial_success_rate'] > 50:
            insights['strengths'].append("Good partial match rate")
        else:
            insights['weaknesses'].append("Poor partial match rate")
        
        # Recommendations
        if improvement < 0:
            insights['recommendations'].append("Model needs significant improvement")
        if diversity['uniqueness_rate'] < 0.5:
            insights['recommendations'].append("Increase prediction diversity")
        if accuracy['perfect_match_rate'] == 0:
            insights['recommendations'].append("Focus on strategies for exact matches")
        
        return insights

    def save_report(self, report: Dict[str, Any], filepath: str) -> None:
        """Save evaluation report to JSON file."""
        
        # Convert any non-serializable objects
        serializable_report = self._make_serializable(report)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_report, f, indent=2)
        
        logger.info(f"Report saved to {filepath}")

    def _make_serializable(self, obj: Any) -> Any:
        """Convert numpy objects and other non-serializable items to serializable format."""
        
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        else:
            return obj


def main():
    """Main function for testing metrics module."""
    import argparse
    import random
    
    parser = argparse.ArgumentParser(description='Lotto Metrics Evaluation')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--test_predictions', type=int, default=100,
                       help='Number of test predictions to generate')
    
    args = parser.parse_args()
    
    # Initialize metrics
    metrics = LottoMetrics(args.game)
    
    print(f"Lotto Metrics Evaluation - {args.game}")
    print("=" * 50)
    
    # Generate sample data for testing
    game_config = metrics.game_configs[args.game]
    min_ball, max_ball = game_config['min_ball'], game_config['max_ball']
    
    # Generate random predictions and "actual" draws
    predictions = []
    actual_draws = []
    
    for _ in range(args.test_predictions):
        pred = sorted(random.sample(range(min_ball, max_ball + 1), 6))
        actual = sorted(random.sample(range(min_ball, max_ball + 1), 6))
        predictions.append(pred)
        actual_draws.append(actual)
    
    # Generate dates
    dates = [datetime.now() for _ in range(args.test_predictions)]
    
    # Calculate metrics
    print("\n1. Basic Accuracy Metrics:")
    accuracy = metrics.calculate_accuracy(predictions, actual_draws)
    print(f"   Average matches: {accuracy['average_matches']:.3f}")
    print(f"   Perfect matches: {accuracy['perfect_matches']}")
    print(f"   Partial success rate: {accuracy['partial_success_rate']:.1f}%")
    
    print("\n2. Theoretical Baseline:")
    baseline = metrics.calculate_theoretical_baseline()
    print(f"   Expected matches: {baseline['expected_matches']:.3f}")
    print(f"   Total combinations: {baseline['total_combinations']:,}")
    print(f"   Exact match probability: {baseline['exact_match_probability']:.2e}")
    
    print("\n3. Baseline Comparison:")
    comparison = metrics.compare_to_baseline(accuracy)
    print(f"   Improvement: {comparison['comparison']['percentage_improvement']:.2f}%")
    print(f"   Effect size: {comparison['comparison']['effect_size']:.3f}")
    
    print("\n4. Diversity Metrics:")
    diversity = metrics.calculate_entropy(predictions)
    print(f"   Prediction uniqueness: {diversity['uniqueness_rate']:.3f}")
    print(f"   Normalized entropy: {diversity['normalized_entropy']:.3f}")
    print(f"   Diversity score: {diversity['diversity_score']:.3f}")
    
    print("\n5. Comprehensive Report:")
    report = metrics.generate_comprehensive_report(
        "TestModel", predictions, actual_draws, dates
    )
    
    summary = report['summary']
    print(f"   Performance grade: {summary['performance_grade']}")
    print(f"   Key findings: {len(summary['key_findings'])} items")
    print(f"   Strengths: {len(summary['strengths'])} items")
    print(f"   Weaknesses: {len(summary['weaknesses'])} items")
    
    # Save report
    report_path = f"test_metrics_report_{args.game.replace('/', '_')}.json"
    metrics.save_report(report, report_path)
    print(f"\n   Report saved to: {report_path}")


if __name__ == "__main__":
    main()