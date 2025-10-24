"""
Logger Module for Lotto Prediction Experiments

This module provides comprehensive logging functionality for tracking
prediction experiments, model performance, and system events.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import logging
import os
import json
import csv
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import pandas as pd
from pathlib import Path


class LottoExperimentLogger:
    """
    Comprehensive logging system for lotto prediction experiments.
    Tracks predictions, actual results, model performance, and system events.
    """
    
    def __init__(self, log_dir: str = "../data/logs", game_type: str = "6/42"):
        """
        Initialize experiment logger.
        
        Args:
            log_dir: Directory to store log files
            game_type: Type of lotto game being tracked
        """
        self.log_dir = Path(log_dir)
        self.game_type = game_type
        
        # Create log directory if it doesn't exist
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Define log file paths
        self.experiment_log_path = self.log_dir / "experiment_log.csv"
        self.prediction_log_path = self.log_dir / "predictions.csv"
        self.performance_log_path = self.log_dir / "performance.csv"
        self.system_log_path = self.log_dir / "system.log"
        
        # Set up system logger
        self.system_logger = self._setup_system_logger()
        
        # Initialize log files
        self._initialize_log_files()
        
        self.system_logger.info(f"LottoExperimentLogger initialized for {game_type}")

    def _setup_system_logger(self) -> logging.Logger:
        """Set up system event logger."""
        
        logger = logging.getLogger('LottoExperimentLogger')
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # File handler
        file_handler = logging.FileHandler(self.system_log_path)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger

    def _initialize_log_files(self) -> None:
        """Initialize CSV log files with headers if they don't exist."""
        
        # Experiment log headers
        if not self.experiment_log_path.exists():
            with open(self.experiment_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'experiment_id', 'game_type', 'model_name',
                    'prediction', 'actual_draw', 'matches', 'perfect_match',
                    'prediction_date', 'draw_date', 'accuracy', 'notes'
                ])
        
        # Prediction log headers
        if not self.prediction_log_path.exists():
            with open(self.prediction_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'model_name', 'game_type', 'prediction_id',
                    'ball_1', 'ball_2', 'ball_3', 'ball_4', 'ball_5', 'ball_6',
                    'confidence_score', 'model_version', 'parameters'
                ])
        
        # Performance log headers
        if not self.performance_log_path.exists():
            with open(self.performance_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'model_name', 'game_type', 'evaluation_period',
                    'total_predictions', 'average_matches', 'perfect_matches',
                    'improvement_over_baseline', 'accuracy_score', 'entropy_score',
                    'evaluation_metrics'
                ])

    def log_prediction(self, model_name: str, prediction: List[int], 
                      confidence_score: Optional[float] = None,
                      model_version: str = "1.0", 
                      parameters: Optional[Dict] = None) -> str:
        """
        Log a model prediction.
        
        Args:
            model_name: Name of the model making the prediction
            prediction: List of 6 predicted ball numbers
            confidence_score: Model confidence in the prediction (0-1)
            model_version: Version of the model
            parameters: Model parameters used for this prediction
            
        Returns:
            Unique prediction ID
        """
        if len(prediction) != 6:
            raise ValueError("Prediction must contain exactly 6 balls")
        
        # Generate unique prediction ID
        prediction_id = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Prepare data
        row_data = [
            datetime.now().isoformat(),
            model_name,
            self.game_type,
            prediction_id,
            *prediction,
            confidence_score,
            model_version,
            json.dumps(parameters) if parameters else None
        ]
        
        # Write to prediction log
        with open(self.prediction_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row_data)
        
        self.system_logger.info(
            f"Prediction logged: {model_name} - {prediction} (ID: {prediction_id})"
        )
        
        return prediction_id

    def log_experiment_result(self, experiment_id: str, model_name: str,
                            prediction: List[int], actual_draw: List[int],
                            prediction_date: datetime, draw_date: datetime,
                            notes: Optional[str] = None) -> None:
        """
        Log the result of a prediction experiment.
        
        Args:
            experiment_id: Unique experiment identifier
            model_name: Name of the model
            prediction: Predicted balls
            actual_draw: Actual draw results
            prediction_date: When the prediction was made
            draw_date: When the actual draw occurred
            notes: Additional notes about the experiment
        """
        # Calculate matches
        pred_set = set(prediction)
        actual_set = set(actual_draw)
        matches = len(pred_set.intersection(actual_set))
        perfect_match = matches == 6
        accuracy = matches / 6.0
        
        # Prepare data
        row_data = [
            datetime.now().isoformat(),
            experiment_id,
            self.game_type,
            model_name,
            json.dumps(sorted(prediction)),
            json.dumps(sorted(actual_draw)),
            matches,
            perfect_match,
            prediction_date.isoformat(),
            draw_date.isoformat(),
            accuracy,
            notes
        ]
        
        # Write to experiment log
        with open(self.experiment_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row_data)
        
        self.system_logger.info(
            f"Experiment result logged: {experiment_id} - {matches}/6 matches"
        )

    def log_performance_evaluation(self, model_name: str, 
                                 evaluation_metrics: Dict[str, Any],
                                 evaluation_period: str = "daily") -> None:
        """
        Log model performance evaluation results.
        
        Args:
            model_name: Name of the evaluated model
            evaluation_metrics: Dictionary containing evaluation metrics
            evaluation_period: Period of evaluation (daily, weekly, monthly)
        """
        # Extract key metrics
        accuracy_metrics = evaluation_metrics.get('accuracy_metrics', {})
        baseline_comparison = evaluation_metrics.get('baseline_comparison', {})
        diversity_metrics = evaluation_metrics.get('diversity_metrics', {})
        
        total_predictions = accuracy_metrics.get('total_predictions', 0)
        average_matches = accuracy_metrics.get('average_matches', 0)
        perfect_matches = accuracy_metrics.get('perfect_matches', 0)
        
        improvement = baseline_comparison.get('comparison', {}).get('percentage_improvement', 0)
        accuracy_score = accuracy_metrics.get('partial_success_rate', 0) / 100
        entropy_score = diversity_metrics.get('diversity_score', 0)
        
        # Prepare data
        row_data = [
            datetime.now().isoformat(),
            model_name,
            self.game_type,
            evaluation_period,
            total_predictions,
            average_matches,
            perfect_matches,
            improvement,
            accuracy_score,
            entropy_score,
            json.dumps(evaluation_metrics)
        ]
        
        # Write to performance log
        with open(self.performance_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row_data)
        
        self.system_logger.info(
            f"Performance evaluation logged: {model_name} - "
            f"Avg matches: {average_matches:.3f}, Improvement: {improvement:.2f}%"
        )

    def get_experiment_history(self, model_name: Optional[str] = None,
                             days_back: int = 30) -> pd.DataFrame:
        """
        Retrieve experiment history.
        
        Args:
            model_name: Filter by specific model (optional)
            days_back: Number of days to look back
            
        Returns:
            DataFrame containing experiment history
        """
        if not self.experiment_log_path.exists():
            return pd.DataFrame()
        
        # Load experiment log
        df = pd.read_csv(self.experiment_log_path)
        
        if df.empty:
            return df
        
        # Convert timestamps
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['prediction_date'] = pd.to_datetime(df['prediction_date'])
        df['draw_date'] = pd.to_datetime(df['draw_date'])
        
        # Filter by date
        cutoff_date = datetime.now() - timedelta(days=days_back)
        df = df[df['timestamp'] >= cutoff_date]
        
        # Filter by model if specified
        if model_name:
            df = df[df['model_name'] == model_name]
        
        return df

    def get_performance_summary(self, model_name: Optional[str] = None,
                              period: str = "last_30_days") -> Dict[str, Any]:
        """
        Get performance summary for a model or all models.
        
        Args:
            model_name: Specific model to analyze (optional)
            period: Time period for analysis
            
        Returns:
            Dictionary containing performance summary
        """
        # Define time periods
        period_map = {
            "last_7_days": 7,
            "last_30_days": 30,
            "last_90_days": 90,
            "last_year": 365
        }
        
        days_back = period_map.get(period, 30)
        
        # Get experiment history
        df = self.get_experiment_history(model_name, days_back)
        
        if df.empty:
            return {
                'summary': 'No data available',
                'period': period,
                'model_name': model_name
            }
        
        # Calculate summary statistics
        summary = {
            'period': period,
            'model_name': model_name or 'All Models',
            'total_experiments': len(df),
            'total_matches': df['matches'].sum(),
            'average_matches': df['matches'].mean(),
            'perfect_matches': df['perfect_match'].sum(),
            'perfect_match_rate': (df['perfect_match'].sum() / len(df)) * 100,
            'match_distribution': df['matches'].value_counts().sort_index().to_dict(),
            'best_prediction': {
                'matches': df['matches'].max(),
                'date': df.loc[df['matches'].idxmax(), 'draw_date'] if not df.empty else None
            },
            'recent_performance': {
                'last_7_days_avg': df[df['timestamp'] >= datetime.now() - timedelta(days=7)]['matches'].mean() if len(df) > 0 else 0,
                'trend': 'improving' if df['matches'].corr(df.index) > 0 else 'declining'
            }
        }
        
        # Add model-specific analysis if single model
        if model_name and len(df) > 0:
            summary['model_analysis'] = {
                'consistency': df['matches'].std(),
                'prediction_frequency': len(df) / days_back,
                'accuracy_trend': df['accuracy'].corr(df.index)
            }
        
        return summary

    def export_logs(self, export_dir: str, include_system_logs: bool = True) -> List[str]:
        """
        Export all logs to a specified directory.
        
        Args:
            export_dir: Directory to export logs to
            include_system_logs: Whether to include system logs
            
        Returns:
            List of exported file paths
        """
        export_path = Path(export_dir)
        export_path.mkdir(parents=True, exist_ok=True)
        
        exported_files = []
        
        # Copy CSV logs
        csv_logs = [
            self.experiment_log_path,
            self.prediction_log_path,
            self.performance_log_path
        ]
        
        for log_file in csv_logs:
            if log_file.exists():
                dest_path = export_path / log_file.name
                import shutil
                shutil.copy2(log_file, dest_path)
                exported_files.append(str(dest_path))
        
        # Copy system logs if requested
        if include_system_logs and self.system_log_path.exists():
            dest_path = export_path / self.system_log_path.name
            shutil.copy2(self.system_log_path, dest_path)
            exported_files.append(str(dest_path))
        
        # Create summary report
        summary_path = export_path / "experiment_summary.json"
        summary = self.get_performance_summary()
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        exported_files.append(str(summary_path))
        
        self.system_logger.info(f"Logs exported to {export_dir}: {len(exported_files)} files")
        
        return exported_files

    def cleanup_old_logs(self, days_to_keep: int = 90) -> None:
        """
        Clean up old log entries to manage disk space.
        
        Args:
            days_to_keep: Number of days of logs to retain
        """
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        # Clean experiment log
        if self.experiment_log_path.exists():
            df = pd.read_csv(self.experiment_log_path)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df_recent = df[df['timestamp'] >= cutoff_date]
                df_recent.to_csv(self.experiment_log_path, index=False)
                
                removed_count = len(df) - len(df_recent)
                if removed_count > 0:
                    self.system_logger.info(f"Cleaned up {removed_count} old experiment records")
        
        # Clean prediction log
        if self.prediction_log_path.exists():
            df = pd.read_csv(self.prediction_log_path)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df_recent = df[df['timestamp'] >= cutoff_date]
                df_recent.to_csv(self.prediction_log_path, index=False)
        
        # Clean performance log
        if self.performance_log_path.exists():
            df = pd.read_csv(self.performance_log_path)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df_recent = df[df['timestamp'] >= cutoff_date]
                df_recent.to_csv(self.performance_log_path, index=False)

    def get_log_statistics(self) -> Dict[str, Any]:
        """Get statistics about the logging system."""
        
        stats = {
            'log_directory': str(self.log_dir),
            'game_type': self.game_type,
            'log_files': {}
        }
        
        # Check each log file
        log_files = [
            ('experiment_log', self.experiment_log_path),
            ('prediction_log', self.prediction_log_path),
            ('performance_log', self.performance_log_path),
            ('system_log', self.system_log_path)
        ]
        
        for log_name, log_path in log_files:
            if log_path.exists():
                file_stats = log_path.stat()
                
                # Count records for CSV files
                record_count = 0
                if log_path.suffix == '.csv':
                    try:
                        df = pd.read_csv(log_path)
                        record_count = len(df)
                    except:
                        record_count = 0
                
                stats['log_files'][log_name] = {
                    'exists': True,
                    'size_bytes': file_stats.st_size,
                    'size_mb': round(file_stats.st_size / (1024 * 1024), 2),
                    'modified': datetime.fromtimestamp(file_stats.st_mtime).isoformat(),
                    'record_count': record_count
                }
            else:
                stats['log_files'][log_name] = {'exists': False}
        
        return stats


def main():
    """Main function for testing logger module."""
    import argparse
    import random
    
    parser = argparse.ArgumentParser(description='Lotto Experiment Logger Test')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--test_predictions', type=int, default=10,
                       help='Number of test predictions to log')
    
    args = parser.parse_args()
    
    # Initialize logger
    logger = LottoExperimentLogger(game_type=args.game)
    
    print(f"Lotto Experiment Logger Test - {args.game}")
    print("=" * 50)
    
    # Test logging predictions
    print("1. Testing prediction logging...")
    
    game_config = {
        '6/42': {'min_ball': 1, 'max_ball': 42},
        '6/45': {'min_ball': 1, 'max_ball': 45},
        '6/49': {'min_ball': 1, 'max_ball': 49},
        '6/55': {'min_ball': 1, 'max_ball': 55},
        '6/58': {'min_ball': 1, 'max_ball': 58}
    }[args.game]
    
    prediction_ids = []
    for i in range(args.test_predictions):
        # Generate random prediction
        prediction = sorted(random.sample(
            range(game_config['min_ball'], game_config['max_ball'] + 1), 6
        ))
        
        # Log prediction
        pred_id = logger.log_prediction(
            model_name=f"TestModel_{i % 3}",
            prediction=prediction,
            confidence_score=random.uniform(0.1, 0.9),
            parameters={'test_param': i}
        )
        prediction_ids.append(pred_id)
    
    print(f"   Logged {len(prediction_ids)} predictions")
    
    # Test logging experiment results
    print("2. Testing experiment result logging...")
    
    for i, pred_id in enumerate(prediction_ids[:5]):
        # Generate random actual draw
        actual_draw = sorted(random.sample(
            range(game_config['min_ball'], game_config['max_ball'] + 1), 6
        ))
        
        # Get prediction for comparison
        prediction = sorted(random.sample(
            range(game_config['min_ball'], game_config['max_ball'] + 1), 6
        ))
        
        logger.log_experiment_result(
            experiment_id=f"EXP_{i}",
            model_name=f"TestModel_{i % 3}",
            prediction=prediction,
            actual_draw=actual_draw,
            prediction_date=datetime.now() - timedelta(days=1),
            draw_date=datetime.now(),
            notes=f"Test experiment {i}"
        )
    
    print("   Logged 5 experiment results")
    
    # Test performance summary
    print("3. Testing performance summary...")
    
    summary = logger.get_performance_summary()
    print(f"   Total experiments: {summary['total_experiments']}")
    print(f"   Average matches: {summary['average_matches']:.3f}")
    print(f"   Perfect matches: {summary['perfect_matches']}")
    
    # Test log statistics
    print("4. Testing log statistics...")
    
    stats = logger.get_log_statistics()
    print(f"   Log directory: {stats['log_directory']}")
    for log_name, log_info in stats['log_files'].items():
        if log_info['exists']:
            print(f"   {log_name}: {log_info['record_count']} records, "
                  f"{log_info['size_mb']} MB")
    
    print("\nLogger test completed successfully!")


if __name__ == "__main__":
    main()