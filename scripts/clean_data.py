"""
Data Cleaning Module for PCSO Lotto Results

This module standardizes, validates, and cleans the scraped PCSO lotto data.
It ensures data quality for downstream analysis and modeling.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
import os
from typing import Tuple, List, Dict, Optional
import warnings

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LottoDataCleaner:
    """
    Cleans and standardizes PCSO lotto results data.
    Handles validation, deduplication, and normalization.
    """
    
    def __init__(self, input_dir: str = "../data/raw", output_dir: str = "../data/processed"):
        """
        Initialize data cleaner.
        
        Args:
            input_dir: Directory containing raw data
            output_dir: Directory to save cleaned data
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # Game configurations for validation
        self.game_configs = {
            'Lotto 6/42': {'min_ball': 1, 'max_ball': 42, 'standardized_name': '6/42'},
            'Mega Lotto 6/45': {'min_ball': 1, 'max_ball': 45, 'standardized_name': '6/45'},
            'Grand Lotto 6/55': {'min_ball': 1, 'max_ball': 55, 'standardized_name': '6/55'},
            'Super Lotto 6/49': {'min_ball': 1, 'max_ball': 49, 'standardized_name': '6/49'},
            'Ultra Lotto 6/58': {'min_ball': 1, 'max_ball': 58, 'standardized_name': '6/58'}
        }
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

    def load_raw_data(self, filename: str = "pcso_lotto_results.csv") -> pd.DataFrame:
        """
        Load raw scraped data.
        
        Args:
            filename: Name of the raw data file
            
        Returns:
            Raw data DataFrame
        """
        filepath = os.path.join(self.input_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Raw data file not found: {filepath}")
        
        logger.info(f"Loading raw data from {filepath}")
        df = pd.read_csv(filepath)
        
        logger.info(f"Loaded {len(df)} raw records")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main cleaning pipeline.
        
        Args:
            df: Raw data DataFrame
            
        Returns:
            Cleaned data DataFrame
        """
        logger.info("Starting data cleaning pipeline")
        
        # Make a copy to avoid modifying original
        cleaned_df = df.copy()
        
        # Step 1: Basic data type conversion
        cleaned_df = self._convert_data_types(cleaned_df)
        
        # Step 2: Standardize game names
        cleaned_df = self._standardize_game_names(cleaned_df)
        
        # Step 3: Validate and clean ball numbers
        cleaned_df = self._validate_ball_numbers(cleaned_df)
        
        # Step 4: Remove duplicates
        cleaned_df = self._remove_duplicates(cleaned_df)
        
        # Step 5: Sort by date
        cleaned_df = self._sort_data(cleaned_df)
        
        # Step 6: Add derived columns
        cleaned_df = self._add_derived_columns(cleaned_df)
        
        # Step 7: Final validation
        cleaned_df = self._final_validation(cleaned_df)
        
        logger.info(f"Cleaning completed. {len(cleaned_df)} clean records")
        return cleaned_df

    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert data types to appropriate formats."""
        logger.info("Converting data types")
        
        # Convert DrawDate to datetime
        df['DrawDate'] = pd.to_datetime(df['DrawDate'], errors='coerce')
        
        # Convert ball numbers to integers
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        for col in ball_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df

    def _standardize_game_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize game type names."""
        logger.info("Standardizing game names")
        
        # Create mapping for standardization
        name_mapping = {}
        for original_name, config in self.game_configs.items():
            # Map various possible names to standardized names
            standardized = config['standardized_name']
            name_mapping[original_name] = standardized
            name_mapping[original_name.lower()] = standardized
            name_mapping[original_name.replace(' ', '')] = standardized
        
        # Apply mapping
        df['GameType'] = df['GameType'].map(name_mapping).fillna(df['GameType'])
        
        # Log unique game types after standardization
        unique_games = df['GameType'].unique()
        logger.info(f"Unique game types after standardization: {unique_games}")
        
        return df

    def _validate_ball_numbers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate ball numbers according to game rules."""
        logger.info("Validating ball numbers")
        
        valid_rows = []
        invalid_count = 0
        
        for idx, row in df.iterrows():
            if self._is_valid_draw(row):
                valid_rows.append(row)
            else:
                invalid_count += 1
                logger.debug(f"Invalid draw at index {idx}: {row.to_dict()}")
        
        if invalid_count > 0:
            logger.warning(f"Removed {invalid_count} invalid draws")
        
        return pd.DataFrame(valid_rows).reset_index(drop=True)

    def _is_valid_draw(self, row: pd.Series) -> bool:
        """
        Check if a draw is valid according to game rules.
        
        Args:
            row: DataFrame row containing draw data
            
        Returns:
            True if valid, False otherwise
        """
        # Check if date is valid
        if pd.isna(row['DrawDate']):
            return False
        
        # Check if game type is recognized
        game_type = row['GameType']
        if game_type not in [config['standardized_name'] for config in self.game_configs.values()]:
            return False
        
        # Get game configuration
        game_config = None
        for config in self.game_configs.values():
            if config['standardized_name'] == game_type:
                game_config = config
                break
        
        if not game_config:
            return False
        
        # Extract balls
        balls = []
        for i in range(1, 7):
            ball_value = row.get(f'Ball{i}', None)
            if pd.isna(ball_value):
                return False
            balls.append(int(ball_value))
        
        # Validate ball numbers
        for ball in balls:
            if not (game_config['min_ball'] <= ball <= game_config['max_ball']):
                return False
        
        # Check for unique balls (no duplicates)
        if len(set(balls)) != 6:
            return False
        
        return True

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate draws."""
        logger.info("Removing duplicates")
        
        initial_count = len(df)
        
        # Remove exact duplicates
        df = df.drop_duplicates()
        
        # Remove duplicates based on date and game type
        df = df.drop_duplicates(subset=['DrawDate', 'GameType'], keep='first')
        
        final_count = len(df)
        removed_count = initial_count - final_count
        
        if removed_count > 0:
            logger.info(f"Removed {removed_count} duplicate records")
        
        return df

    def _sort_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort data by date and game type."""
        logger.info("Sorting data")
        
        df = df.sort_values(['DrawDate', 'GameType']).reset_index(drop=True)
        return df

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add useful derived columns."""
        logger.info("Adding derived columns")
        
        # Add day of week
        df['DayOfWeek'] = df['DrawDate'].dt.day_name()
        
        # Add year, month, day
        df['Year'] = df['DrawDate'].dt.year
        df['Month'] = df['DrawDate'].dt.month
        df['Day'] = df['DrawDate'].dt.day
        
        # Add sorted balls for easier analysis
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        df['SortedBalls'] = df[ball_columns].apply(lambda x: sorted(x.tolist()), axis=1)
        
        # Add ball sum
        df['BallSum'] = df[ball_columns].sum(axis=1)
        
        # Add even/odd count
        df['EvenCount'] = df[ball_columns].apply(lambda x: sum(1 for val in x if val % 2 == 0), axis=1)
        df['OddCount'] = 6 - df['EvenCount']
        
        # Add low/high count (divide range in half)
        for idx, row in df.iterrows():
            game_type = row['GameType']
            game_config = None
            for config in self.game_configs.values():
                if config['standardized_name'] == game_type:
                    game_config = config
                    break
            
            if game_config:
                mid_point = (game_config['max_ball'] + 1) // 2
                balls = [row[f'Ball{i}'] for i in range(1, 7)]
                low_count = sum(1 for ball in balls if ball < mid_point)
                df.at[idx, 'LowCount'] = low_count
                df.at[idx, 'HighCount'] = 6 - low_count
        
        return df

    def _final_validation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform final validation checks."""
        logger.info("Performing final validation")
        
        # Check for any remaining NaN values
        nan_count = df.isnull().sum().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values in cleaned data")
        
        # Check date range
        if not df.empty:
            min_date = df['DrawDate'].min()
            max_date = df['DrawDate'].max()
            logger.info(f"Date range: {min_date.date()} to {max_date.date()}")
        
        # Check games distribution
        game_counts = df['GameType'].value_counts()
        logger.info(f"Game distribution:\n{game_counts}")
        
        return df

    def save_cleaned_data(self, df: pd.DataFrame, filename: str = "pcso_lotto_cleaned.csv") -> str:
        """
        Save cleaned data to CSV.
        
        Args:
            df: Cleaned DataFrame
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        filepath = os.path.join(self.output_dir, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved cleaned data to {filepath}")
        return filepath

    def generate_data_report(self, df: pd.DataFrame) -> Dict:
        """
        Generate a data quality report.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            Dictionary containing data quality metrics
        """
        if df.empty:
            return {"error": "No data to analyze"}
        
        report = {
            "total_records": len(df),
            "date_range": {
                "start": df['DrawDate'].min().strftime('%Y-%m-%d'),
                "end": df['DrawDate'].max().strftime('%Y-%m-%d'),
                "span_days": (df['DrawDate'].max() - df['DrawDate'].min()).days
            },
            "games": {
                "unique_games": df['GameType'].nunique(),
                "game_counts": df['GameType'].value_counts().to_dict()
            },
            "data_quality": {
                "missing_values": df.isnull().sum().sum(),
                "duplicate_dates_per_game": df.duplicated(subset=['DrawDate', 'GameType']).sum(),
                "invalid_ball_ranges": 0  # Would need custom validation
            },
            "ball_statistics": {
                "min_sum": df['BallSum'].min(),
                "max_sum": df['BallSum'].max(),
                "avg_sum": df['BallSum'].mean(),
                "even_odd_distribution": {
                    "avg_even": df['EvenCount'].mean(),
                    "avg_odd": df['OddCount'].mean()
                }
            }
        }
        
        return report


def main():
    """
    Main function to run data cleaning.
    """
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description='PCSO Lotto Data Cleaner')
    parser.add_argument('--input', type=str, default='../data/raw', help='Input directory')
    parser.add_argument('--output', type=str, default='../data/processed', help='Output directory')
    parser.add_argument('--filename', type=str, default='pcso_lotto_results.csv', help='Input filename')
    parser.add_argument('--report', action='store_true', help='Generate data quality report')
    
    args = parser.parse_args()
    
    cleaner = LottoDataCleaner(input_dir=args.input, output_dir=args.output)
    
    try:
        # Load raw data
        raw_df = cleaner.load_raw_data(filename=args.filename)
        
        # Clean data
        cleaned_df = cleaner.clean_data(raw_df)
        
        # Save cleaned data
        output_path = cleaner.save_cleaned_data(cleaned_df)
        
        # Generate report if requested
        if args.report:
            report = cleaner.generate_data_report(cleaned_df)
            report_path = os.path.join(args.output, 'data_quality_report.json')
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Data quality report saved to {report_path}")
        
        print(f"Data cleaning completed successfully!")
        print(f"Cleaned data saved to: {output_path}")
        print(f"Records processed: {len(raw_df)} -> {len(cleaned_df)}")
        
    except Exception as e:
        logger.error(f"Error during data cleaning: {str(e)}")
        raise


if __name__ == "__main__":
    main()