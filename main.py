"""
Main Orchestrator for Lotto Prediction Engine

This module coordinates the complete pipeline for lotto prediction experiments:
data collection, cleaning, feature engineering, model training, prediction, and evaluation.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import argparse
import os
import sys
import json
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging

# Add project modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))

# Import project modules
from scripts.scrape_pcso import PCSOScraper
from scripts.clean_data import LottoDataCleaner
from scripts.feature_engineering import LottoFeatureEngineer
from models.baseline_random import BaselineRandomModel
from models.frequency_model import FrequencyModel
from models.markov_model import MarkovModel
from utils.metrics import LottoMetrics
from utils.visualization import LottoVisualizer
from utils.logger import LottoExperimentLogger

# Conditional imports for ML models
try:
    from models.ml_model import MLModel
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

try:
    from models.deep_model import DeepModel
    DEEP_AVAILABLE = True
except ImportError:
    DEEP_AVAILABLE = False

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LottoPredictionPipeline:
    """
    Main pipeline orchestrator for lotto prediction experiments.
    """
    
    def __init__(self, game_type: str = "6/42", 
                 data_dir: str = "./data", 
                 output_dir: str = "./results",
                 random_seed: int = 42):
        """
        Initialize the prediction pipeline.
        
        Args:
            game_type: Type of lotto game to analyze
            data_dir: Base directory for data storage
            output_dir: Directory for results and outputs
            random_seed: Random seed for reproducibility
        """
        self.game_type = game_type
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.random_seed = random_seed
        
        # Create directories
        self.raw_data_dir = os.path.join(data_dir, "raw")
        self.processed_data_dir = os.path.join(data_dir, "processed")
        self.logs_dir = os.path.join(data_dir, "logs")
        self.viz_dir = os.path.join(output_dir, "visualizations")
        
        for directory in [self.raw_data_dir, self.processed_data_dir, 
                         self.logs_dir, self.viz_dir, self.output_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # Initialize components
        self.scraper = PCSOScraper(output_dir=self.raw_data_dir)
        self.cleaner = LottoDataCleaner(
            input_dir=self.raw_data_dir, 
            output_dir=self.processed_data_dir
        )
        self.feature_engineer = LottoFeatureEngineer(
            input_dir=self.processed_data_dir,
            output_dir=self.processed_data_dir
        )
        self.metrics = LottoMetrics(game_type)
        self.visualizer = LottoVisualizer(game_type, output_dir=self.viz_dir)
        self.experiment_logger = LottoExperimentLogger(
            log_dir=self.logs_dir, 
            game_type=game_type
        )
        
        # Model instances
        self.models = {}
        self.model_results = {}
        
        logger.info(f"LottoPredictionPipeline initialized for {game_type}")

    def collect_data(self, years_back: int = 3, update_existing: bool = True) -> str:
        """
        Collect historical lotto data.
        
        Args:
            years_back: Number of years of historical data to collect
            update_existing: Whether to update existing data with recent draws
            
        Returns:
            Path to raw data file
        """
        logger.info(f"Starting data collection for {years_back} years")
        
        try:
            if update_existing:
                # Try to get recent data first
                recent_path = self.scraper.scrape_recent_results(days_back=30)
                
            # Get historical data
            historical_path = self.scraper.scrape_historical_data(years_back=years_back)
            
            logger.info(f"Data collection completed: {historical_path}")
            return historical_path
            
        except Exception as e:
            logger.error(f"Data collection failed: {str(e)}")
            raise

    def clean_data(self, raw_filename: str = "pcso_lotto_results.csv") -> str:
        """
        Clean and standardize the collected data.
        
        Args:
            raw_filename: Name of the raw data file
            
        Returns:
            Path to cleaned data file
        """
        logger.info("Starting data cleaning")
        
        try:
            # Load raw data
            raw_df = self.cleaner.load_raw_data(filename=raw_filename)
            
            # Clean data
            cleaned_df = self.cleaner.clean_data(raw_df)
            
            # Save cleaned data
            cleaned_path = self.cleaner.save_cleaned_data(cleaned_df)
            
            # Generate data quality report
            report = self.cleaner.generate_data_report(cleaned_df)
            report_path = os.path.join(self.processed_data_dir, 'data_quality_report.json')
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            
            logger.info(f"Data cleaning completed: {cleaned_path}")
            return cleaned_path
            
        except Exception as e:
            logger.error(f"Data cleaning failed: {str(e)}")
            raise

    def engineer_features(self, cleaned_filename: str = "pcso_lotto_cleaned.csv") -> Dict[str, Any]:
        """
        Engineer features for machine learning models.
        
        Args:
            cleaned_filename: Name of the cleaned data file
            
        Returns:
            Dictionary of ML-ready datasets
        """
        logger.info("Starting feature engineering")
        
        try:
            # Load cleaned data
            df = self.feature_engineer.load_cleaned_data(filename=cleaned_filename)
            
            # Engineer features
            feature_datasets = self.feature_engineer.engineer_features(df)
            
            # Create ML datasets
            ml_datasets = self.feature_engineer.create_ml_datasets(feature_datasets)
            
            # Save features
            saved_files = self.feature_engineer.save_features(feature_datasets, ml_datasets)
            
            # Save ML datasets for later use
            ml_datasets_path = os.path.join(self.processed_data_dir, 'ml_datasets.pkl')
            with open(ml_datasets_path, 'wb') as f:
                pickle.dump(ml_datasets, f)
            
            logger.info(f"Feature engineering completed: {len(saved_files)} files created")
            return ml_datasets
            
        except Exception as e:
            logger.error(f"Feature engineering failed: {str(e)}")
            raise

    def initialize_models(self, ml_datasets: Optional[Dict] = None) -> None:
        """
        Initialize all prediction models.
        
        Args:
            ml_datasets: Pre-engineered ML datasets (optional)
        """
        logger.info("Initializing prediction models")
        
        # Load historical data for model training
        try:
            import pandas as pd
            cleaned_path = os.path.join(self.processed_data_dir, "pcso_lotto_cleaned.csv")
            historical_data = pd.read_csv(cleaned_path)
            historical_data['DrawDate'] = pd.to_datetime(historical_data['DrawDate'])
        except Exception as e:
            logger.warning(f"Could not load historical data for model training: {str(e)}")
            historical_data = None
        
        # Initialize baseline random model
        self.models['Random'] = BaselineRandomModel(
            game_type=self.game_type, 
            random_seed=self.random_seed
        )
        
        # Initialize frequency model
        frequency_model = FrequencyModel(
            game_type=self.game_type, 
            random_seed=self.random_seed
        )
        
        if historical_data is not None:
            try:
                frequency_model.fit(historical_data)
                self.models['Frequency'] = frequency_model
            except Exception as e:
                logger.warning(f"Could not train frequency model: {str(e)}")
        
        # Initialize Markov model
        markov_model = MarkovModel(
            game_type=self.game_type, 
            order=1, 
            random_seed=self.random_seed
        )
        
        if historical_data is not None:
            try:
                markov_model.fit(historical_data)
                self.models['Markov'] = markov_model
            except Exception as e:
                logger.warning(f"Could not train Markov model: {str(e)}")
        
        # Initialize ML model if available
        if ML_AVAILABLE and ml_datasets and self.game_type in ml_datasets:
            try:
                ml_model = MLModel(
                    game_type=self.game_type,
                    model_type='random_forest',
                    random_seed=self.random_seed
                )
                ml_model.fit(ml_datasets[self.game_type])
                self.models['ML_RandomForest'] = ml_model
            except Exception as e:
                logger.warning(f"Could not train ML model: {str(e)}")
        
        # Initialize deep model if available
        if DEEP_AVAILABLE and historical_data is not None:
            try:
                deep_model = DeepModel(
                    game_type=self.game_type,
                    model_type='lstm',
                    sequence_length=10,
                    random_seed=self.random_seed
                )
                deep_model.fit(historical_data, epochs=20)
                self.models['Deep_LSTM'] = deep_model
            except Exception as e:
                logger.warning(f"Could not train deep model: {str(e)}")
        
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")

    def generate_predictions(self, num_predictions: int = 5) -> Dict[str, List[List[int]]]:
        """
        Generate predictions from all available models.
        
        Args:
            num_predictions: Number of predictions per model
            
        Returns:
            Dictionary of predictions for each model
        """
        logger.info(f"Generating {num_predictions} predictions per model")
        
        all_predictions = {}
        
        for model_name, model in self.models.items():
            try:
                if hasattr(model, 'predict_multiple'):
                    predictions = model.predict_multiple(num_predictions)
                else:
                    predictions = [model.predict() for _ in range(num_predictions)]
                
                all_predictions[model_name] = predictions
                
                # Log predictions
                for i, pred in enumerate(predictions):
                    self.experiment_logger.log_prediction(
                        model_name=model_name,
                        prediction=pred,
                        model_version="1.0"
                    )
                
                logger.info(f"Generated {len(predictions)} predictions for {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to generate predictions for {model_name}: {str(e)}")
        
        return all_predictions

    def evaluate_models(self, predictions: Dict[str, List[List[int]]],
                       actual_draws: Optional[List[List[int]]] = None) -> Dict[str, Dict]:
        """
        Evaluate model performance.
        
        Args:
            predictions: Dictionary of model predictions
            actual_draws: Actual draw results for evaluation (optional)
            
        Returns:
            Dictionary of evaluation results for each model
        """
        logger.info("Evaluating model performance")
        
        # If no actual draws provided, generate random ones for testing
        if actual_draws is None:
            game_config = self.metrics.game_configs[self.game_type]
            min_ball, max_ball = game_config['min_ball'], game_config['max_ball']
            
            import random
            random.seed(self.random_seed)
            
            # Generate same number of "actual" draws as predictions
            max_predictions = max(len(preds) for preds in predictions.values())
            actual_draws = [
                sorted(random.sample(range(min_ball, max_ball + 1), 6))
                for _ in range(max_predictions)
            ]
            
            logger.warning("No actual draws provided, using random draws for testing")
        
        evaluation_results = {}
        
        for model_name, model_predictions in predictions.items():
            try:
                # Align number of predictions with actual draws
                aligned_predictions = model_predictions[:len(actual_draws)]
                aligned_actual = actual_draws[:len(model_predictions)]
                
                # Generate comprehensive report
                report = self.metrics.generate_comprehensive_report(
                    model_name=model_name,
                    predictions=aligned_predictions,
                    actual_draws=aligned_actual
                )
                
                evaluation_results[model_name] = report
                
                # Log performance evaluation
                self.experiment_logger.log_performance_evaluation(
                    model_name=model_name,
                    evaluation_metrics=report
                )
                
                logger.info(f"Evaluated {model_name}: "
                          f"Avg matches: {report['accuracy_metrics']['average_matches']:.3f}")
                
            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {str(e)}")
        
        return evaluation_results

    def create_visualizations(self, evaluation_results: Dict[str, Dict]) -> List[str]:
        """
        Create visualization charts and dashboards.
        
        Args:
            evaluation_results: Model evaluation results
            
        Returns:
            List of saved visualization file paths
        """
        logger.info("Creating visualizations")
        
        saved_files = []
        
        try:
            # Load historical data for visualizations
            import pandas as pd
            cleaned_path = os.path.join(self.processed_data_dir, "pcso_lotto_cleaned.csv")
            historical_data = pd.read_csv(cleaned_path)
            historical_data['DrawDate'] = pd.to_datetime(historical_data['DrawDate'])
            
            # Generate all standard visualizations
            viz_files = self.visualizer.save_all_visualizations(
                evaluation_results=evaluation_results,
                historical_data=historical_data,
                prefix=f"pipeline_{self.game_type.replace('/', '_')}"
            )
            
            saved_files.extend(viz_files)
            
        except Exception as e:
            logger.error(f"Visualization creation failed: {str(e)}")
        
        logger.info(f"Created {len(saved_files)} visualizations")
        return saved_files

    def run_daily_experiment(self) -> Dict[str, Any]:
        """
        Run the daily prediction experiment.
        
        Returns:
            Dictionary containing experiment results
        """
        logger.info("Running daily prediction experiment")
        
        experiment_results = {
            'date': datetime.now().isoformat(),
            'game_type': self.game_type,
            'models_used': list(self.models.keys()),
            'status': 'started'
        }
        
        try:
            # Generate predictions
            predictions = self.generate_predictions(num_predictions=1)
            experiment_results['predictions'] = predictions
            
            # For daily runs, we typically won't have actual results yet
            # So we'll just save the predictions and evaluate later
            
            # Save experiment results
            results_path = os.path.join(
                self.output_dir, 
                f"daily_experiment_{datetime.now().strftime('%Y%m%d')}.json"
            )
            
            with open(results_path, 'w') as f:
                json.dump(experiment_results, f, indent=2)
            
            experiment_results['status'] = 'completed'
            experiment_results['results_file'] = results_path
            
            logger.info(f"Daily experiment completed: {results_path}")
            
        except Exception as e:
            experiment_results['status'] = 'failed'
            experiment_results['error'] = str(e)
            logger.error(f"Daily experiment failed: {str(e)}")
        
        return experiment_results

    def run_full_pipeline(self, skip_data_collection: bool = False) -> Dict[str, Any]:
        """
        Run the complete prediction pipeline.
        
        Args:
            skip_data_collection: Whether to skip data collection step
            
        Returns:
            Dictionary containing pipeline results
        """
        logger.info("Starting full prediction pipeline")
        
        pipeline_results = {
            'start_time': datetime.now().isoformat(),
            'game_type': self.game_type,
            'steps_completed': [],
            'status': 'started'
        }
        
        try:
            # Step 1: Data Collection (optional)
            if not skip_data_collection:
                raw_data_path = self.collect_data()
                pipeline_results['steps_completed'].append('data_collection')
                pipeline_results['raw_data_path'] = raw_data_path
            
            # Step 2: Data Cleaning
            cleaned_data_path = self.clean_data()
            pipeline_results['steps_completed'].append('data_cleaning')
            pipeline_results['cleaned_data_path'] = cleaned_data_path
            
            # Step 3: Feature Engineering
            ml_datasets = self.engineer_features()
            pipeline_results['steps_completed'].append('feature_engineering')
            
            # Step 4: Model Initialization
            self.initialize_models(ml_datasets)
            pipeline_results['steps_completed'].append('model_initialization')
            pipeline_results['models_initialized'] = list(self.models.keys())
            
            # Step 5: Generate Predictions
            predictions = self.generate_predictions()
            pipeline_results['steps_completed'].append('prediction_generation')
            pipeline_results['predictions'] = predictions
            
            # Step 6: Model Evaluation
            evaluation_results = self.evaluate_models(predictions)
            pipeline_results['steps_completed'].append('model_evaluation')
            pipeline_results['evaluation_results'] = evaluation_results
            
            # Step 7: Create Visualizations
            viz_files = self.create_visualizations(evaluation_results)
            pipeline_results['steps_completed'].append('visualization_creation')
            pipeline_results['visualization_files'] = viz_files
            
            # Save complete pipeline results
            results_path = os.path.join(
                self.output_dir,
                f"pipeline_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            
            pipeline_results['end_time'] = datetime.now().isoformat()
            pipeline_results['status'] = 'completed'
            pipeline_results['results_file'] = results_path
            
            with open(results_path, 'w') as f:
                json.dump(pipeline_results, f, indent=2, default=str)
            
            logger.info(f"Full pipeline completed successfully: {results_path}")
            
        except Exception as e:
            pipeline_results['status'] = 'failed'
            pipeline_results['error'] = str(e)
            pipeline_results['end_time'] = datetime.now().isoformat()
            logger.error(f"Pipeline failed: {str(e)}")
        
        return pipeline_results


def main():
    """Main function with command-line interface."""
    
    parser = argparse.ArgumentParser(
        description='Lotto Prediction Engine - Statistical Learning Experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --full-pipeline --game 6/42
  python main.py --daily --game 6/45
  python main.py --collect-data --years 2
  python main.py --evaluate-only --predictions predictions.json
        """
    )
    
    # Game selection
    parser.add_argument('--game', type=str, default='6/42',
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Lotto game type to analyze')
    
    # Pipeline modes
    parser.add_argument('--full-pipeline', action='store_true',
                       help='Run the complete pipeline from data collection to evaluation')
    parser.add_argument('--daily', action='store_true',
                       help='Run daily prediction experiment')
    parser.add_argument('--collect-data', action='store_true',
                       help='Only collect historical data')
    parser.add_argument('--evaluate-only', action='store_true',
                       help='Only run evaluation on existing data')
    
    # Configuration options
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Base directory for data storage')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Directory for results and outputs')
    parser.add_argument('--years', type=int, default=3,
                       help='Years of historical data to collect')
    parser.add_argument('--predictions', type=int, default=5,
                       help='Number of predictions to generate per model')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--skip-data-collection', action='store_true',
                       help='Skip data collection step in full pipeline')
    
    args = parser.parse_args()
    
    # Display header
    print("=" * 60)
    print("🎯 LOTTO PREDICTION ENGINE")
    print("   Statistical Learning Experiment")
    print("   NOT a gambling tool - For research purposes only")
    print("=" * 60)
    print(f"Game Type: {args.game}")
    print(f"Mode: {'Full Pipeline' if args.full_pipeline else 'Daily' if args.daily else 'Custom'}")
    print("-" * 60)
    
    # Initialize pipeline
    pipeline = LottoPredictionPipeline(
        game_type=args.game,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        random_seed=args.seed
    )
    
    # Execute based on mode
    try:
        if args.full_pipeline:
            print("🚀 Running full prediction pipeline...")
            results = pipeline.run_full_pipeline(skip_data_collection=args.skip_data_collection)
            
            print("\n✅ Pipeline Results:")
            print(f"   Status: {results['status']}")
            print(f"   Steps completed: {len(results['steps_completed'])}")
            print(f"   Models initialized: {len(results.get('models_initialized', []))}")
            if 'results_file' in results:
                print(f"   Results saved to: {results['results_file']}")
        
        elif args.daily:
            print("📅 Running daily prediction experiment...")
            results = pipeline.run_daily_experiment()
            
            print("\n✅ Daily Experiment Results:")
            print(f"   Status: {results['status']}")
            print(f"   Models used: {len(results['models_used'])}")
            if 'results_file' in results:
                print(f"   Results saved to: {results['results_file']}")
        
        elif args.collect_data:
            print("📊 Collecting historical data...")
            raw_data_path = pipeline.collect_data(years_back=args.years)
            print(f"✅ Data collected: {raw_data_path}")
        
        elif args.evaluate_only:
            print("📈 Running evaluation on existing data...")
            # Load existing data and run evaluation
            pipeline.initialize_models()
            predictions = pipeline.generate_predictions(num_predictions=args.predictions)
            evaluation_results = pipeline.evaluate_models(predictions)
            viz_files = pipeline.create_visualizations(evaluation_results)
            
            print("✅ Evaluation completed:")
            print(f"   Models evaluated: {len(evaluation_results)}")
            print(f"   Visualizations created: {len(viz_files)}")
        
        else:
            print("❌ Please specify a mode: --full-pipeline, --daily, --collect-data, or --evaluate-only")
            parser.print_help()
            return
        
        print("\n" + "=" * 60)
        print("🎉 Execution completed successfully!")
        print("💡 Remember: This is a statistical learning experiment.")
        print("   Results should NOT be used for actual gambling.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Execution failed: {str(e)}")
        logger.error(f"Main execution failed: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())