"""
Feature Engineering Module for Lotto Prediction

This module creates features from historical lotto data for machine learning models.
Features include frequency analysis, hot/cold streaks, intervals, and sequential patterns.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import os
from collections import Counter, defaultdict
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LottoFeatureEngineer:
    """
    Creates features from historical lotto data for machine learning models.
    """
    
    def __init__(self, input_dir: str = "../data/processed", output_dir: str = "../data/processed"):
        """
        Initialize feature engineer.
        
        Args:
            input_dir: Directory containing cleaned data
            output_dir: Directory to save engineered features
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # Game configurations
        self.game_configs = {
            '6/42': {'min_ball': 1, 'max_ball': 42},
            '6/45': {'min_ball': 1, 'max_ball': 45},
            '6/49': {'min_ball': 1, 'max_ball': 49},
            '6/55': {'min_ball': 1, 'max_ball': 55},
            '6/58': {'min_ball': 1, 'max_ball': 58}
        }
        
        os.makedirs(self.output_dir, exist_ok=True)

    def load_cleaned_data(self, filename: str = "pcso_lotto_cleaned.csv") -> pd.DataFrame:
        """Load cleaned data."""
        filepath = os.path.join(self.input_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Cleaned data file not found: {filepath}")
        
        logger.info(f"Loading cleaned data from {filepath}")
        df = pd.read_csv(filepath)
        df['DrawDate'] = pd.to_datetime(df['DrawDate'])
        
        logger.info(f"Loaded {len(df)} records")
        return df

    def engineer_features(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Main feature engineering pipeline.
        
        Args:
            df: Cleaned data DataFrame
            
        Returns:
            Dictionary of feature DataFrames for each game type
        """
        logger.info("Starting feature engineering pipeline")
        
        # Process each game type separately
        feature_datasets = {}
        
        for game_type in df['GameType'].unique():
            logger.info(f"Engineering features for {game_type}")
            
            game_df = df[df['GameType'] == game_type].copy()
            game_df = game_df.sort_values('DrawDate').reset_index(drop=True)
            
            if len(game_df) < 10:  # Skip if too few records
                logger.warning(f"Insufficient data for {game_type}: {len(game_df)} records")
                continue
            
            features = self._create_game_features(game_df, game_type)
            feature_datasets[game_type] = features
        
        logger.info(f"Feature engineering completed for {len(feature_datasets)} game types")
        return feature_datasets

    def _create_game_features(self, game_df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """
        Create features for a specific game type.
        
        Args:
            game_df: DataFrame for specific game
            game_type: Type of game (e.g., '6/42')
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Creating features for {game_type}")
        
        # Start with basic features
        features_df = game_df.copy()
        
        # 1. Frequency-based features
        features_df = self._add_frequency_features(features_df, game_type)
        
        # 2. Streak and interval features
        features_df = self._add_streak_features(features_df, game_type)
        
        # 3. Sequential pattern features
        features_df = self._add_sequential_features(features_df, game_type)
        
        # 4. Rolling statistical features
        features_df = self._add_rolling_features(features_df, game_type)
        
        # 5. Position-based features
        features_df = self._add_position_features(features_df, game_type)
        
        # 6. Time-based features
        features_df = self._add_time_features(features_df)
        
        # 7. Target features for ML
        features_df = self._add_target_features(features_df, game_type)
        
        return features_df

    def _add_frequency_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add frequency-based features."""
        max_ball = self.game_configs[game_type]['max_ball']
        
        # Calculate historical frequencies for each ball
        all_balls = []
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        
        for _, row in df.iterrows():
            all_balls.extend([row[col] for col in ball_columns])
        
        ball_counter = Counter(all_balls)
        
        # Add frequency features for each ball position
        for i in range(1, 7):
            col_name = f'Ball{i}'
            freq_col = f'Ball{i}_Frequency'
            df[freq_col] = df[col_name].map(ball_counter)
        
        # Add overall frequency statistics
        df['AvgBallFrequency'] = df[[f'Ball{i}_Frequency' for i in range(1, 7)]].mean(axis=1)
        df['MinBallFrequency'] = df[[f'Ball{i}_Frequency' for i in range(1, 7)]].min(axis=1)
        df['MaxBallFrequency'] = df[[f'Ball{i}_Frequency' for i in range(1, 7)]].max(axis=1)
        
        # Hot and cold ball indicators
        frequency_threshold_hot = np.percentile(list(ball_counter.values()), 75)
        frequency_threshold_cold = np.percentile(list(ball_counter.values()), 25)
        
        df['HotBallCount'] = 0
        df['ColdBallCount'] = 0
        
        for i in range(1, 7):
            freq_col = f'Ball{i}_Frequency'
            df[f'Ball{i}_IsHot'] = (df[freq_col] >= frequency_threshold_hot).astype(int)
            df[f'Ball{i}_IsCold'] = (df[freq_col] <= frequency_threshold_cold).astype(int)
            df['HotBallCount'] += df[f'Ball{i}_IsHot']
            df['ColdBallCount'] += df[f'Ball{i}_IsCold']
        
        return df

    def _add_streak_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add streak and interval features."""
        max_ball = self.game_configs[game_type]['max_ball']
        
        # Track last occurrence of each ball
        last_occurrence = {}
        
        # Initialize interval features
        for i in range(1, 7):
            df[f'Ball{i}_DaysSinceLastSeen'] = 0
            df[f'Ball{i}_DrawsSinceLastSeen'] = 0
        
        df['AvgDaysSinceLastSeen'] = 0
        df['MaxDaysSinceLastSeen'] = 0
        
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        
        for idx, row in df.iterrows():
            current_date = row['DrawDate']
            
            # Calculate intervals for current balls
            for i, col in enumerate(ball_columns, 1):
                ball_num = row[col]
                
                if ball_num in last_occurrence:
                    days_since = (current_date - last_occurrence[ball_num]['date']).days
                    draws_since = idx - last_occurrence[ball_num]['draw_index']
                    
                    df.at[idx, f'Ball{i}_DaysSinceLastSeen'] = days_since
                    df.at[idx, f'Ball{i}_DrawsSinceLastSeen'] = draws_since
                
                # Update last occurrence
                last_occurrence[ball_num] = {
                    'date': current_date,
                    'draw_index': idx
                }
            
            # Calculate aggregate interval statistics
            interval_cols = [f'Ball{i}_DaysSinceLastSeen' for i in range(1, 7)]
            df.at[idx, 'AvgDaysSinceLastSeen'] = df.loc[idx, interval_cols].mean()
            df.at[idx, 'MaxDaysSinceLastSeen'] = df.loc[idx, interval_cols].max()
        
        return df

    def _add_sequential_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add sequential pattern features."""
        
        # Look-back windows for pattern analysis
        look_back_windows = [3, 5, 10]
        
        for window in look_back_windows:
            # Number of repeated balls from previous draws
            df[f'RepeatedBalls_Last{window}'] = 0
            
            for idx in range(window, len(df)):
                current_balls = set([df.iloc[idx][f'Ball{i}'] for i in range(1, 7)])
                
                repeated_count = 0
                for prev_idx in range(max(0, idx - window), idx):
                    prev_balls = set([df.iloc[prev_idx][f'Ball{i}'] for i in range(1, 7)])
                    repeated_count += len(current_balls.intersection(prev_balls))
                
                df.at[idx, f'RepeatedBalls_Last{window}'] = repeated_count
        
        # Consecutive number patterns
        df['ConsecutiveNumbers'] = 0
        df['NumberRangeSpan'] = 0
        
        for idx, row in df.iterrows():
            balls = sorted([row[f'Ball{i}'] for i in range(1, 7)])
            
            # Count consecutive numbers
            consecutive_count = 0
            for i in range(len(balls) - 1):
                if balls[i + 1] == balls[i] + 1:
                    consecutive_count += 1
            
            df.at[idx, 'ConsecutiveNumbers'] = consecutive_count
            df.at[idx, 'NumberRangeSpan'] = balls[-1] - balls[0]
        
        return df

    def _add_rolling_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add rolling statistical features."""
        
        # Rolling windows
        windows = [5, 10, 20]
        
        for window in windows:
            # Rolling average of ball sums
            df[f'RollingAvgSum_{window}'] = df['BallSum'].rolling(window=window, min_periods=1).mean()
            
            # Rolling standard deviation of ball sums
            df[f'RollingStdSum_{window}'] = df['BallSum'].rolling(window=window, min_periods=1).std()
            
            # Rolling average of even/odd counts
            df[f'RollingAvgEven_{window}'] = df['EvenCount'].rolling(window=window, min_periods=1).mean()
            df[f'RollingAvgOdd_{window}'] = df['OddCount'].rolling(window=window, min_periods=1).mean()
            
            # Rolling average of low/high counts
            df[f'RollingAvgLow_{window}'] = df['LowCount'].rolling(window=window, min_periods=1).mean()
            df[f'RollingAvgHigh_{window}'] = df['HighCount'].rolling(window=window, min_periods=1).mean()
        
        return df

    def _add_position_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add position-based features."""
        max_ball = self.game_configs[game_type]['max_ball']
        
        # Divide ball range into segments
        segment_size = max_ball // 3
        
        df['Segment1Count'] = 0  # Low numbers
        df['Segment2Count'] = 0  # Mid numbers
        df['Segment3Count'] = 0  # High numbers
        
        for idx, row in df.iterrows():
            seg1_count = 0
            seg2_count = 0
            seg3_count = 0
            
            for i in range(1, 7):
                ball = row[f'Ball{i}']
                if ball <= segment_size:
                    seg1_count += 1
                elif ball <= 2 * segment_size:
                    seg2_count += 1
                else:
                    seg3_count += 1
            
            df.at[idx, 'Segment1Count'] = seg1_count
            df.at[idx, 'Segment2Count'] = seg2_count
            df.at[idx, 'Segment3Count'] = seg3_count
        
        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        
        # Day of week encoding
        df['DayOfWeek_Monday'] = (df['DayOfWeek'] == 'Monday').astype(int)
        df['DayOfWeek_Tuesday'] = (df['DayOfWeek'] == 'Tuesday').astype(int)
        df['DayOfWeek_Wednesday'] = (df['DayOfWeek'] == 'Wednesday').astype(int)
        df['DayOfWeek_Thursday'] = (df['DayOfWeek'] == 'Thursday').astype(int)
        df['DayOfWeek_Friday'] = (df['DayOfWeek'] == 'Friday').astype(int)
        df['DayOfWeek_Saturday'] = (df['DayOfWeek'] == 'Saturday').astype(int)
        df['DayOfWeek_Sunday'] = (df['DayOfWeek'] == 'Sunday').astype(int)
        
        # Month features
        df['IsJanuary'] = (df['Month'] == 1).astype(int)
        df['IsDecember'] = (df['Month'] == 12).astype(int)
        df['IsQuarter1'] = (df['Month'].isin([1, 2, 3])).astype(int)
        df['IsQuarter2'] = (df['Month'].isin([4, 5, 6])).astype(int)
        df['IsQuarter3'] = (df['Month'].isin([7, 8, 9])).astype(int)
        df['IsQuarter4'] = (df['Month'].isin([10, 11, 12])).astype(int)
        
        # Seasonal features
        df['MonthSin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['MonthCos'] = np.cos(2 * np.pi * df['Month'] / 12)
        df['DayOfYearSin'] = np.sin(2 * np.pi * df['DrawDate'].dt.dayofyear / 365)
        df['DayOfYearCos'] = np.cos(2 * np.pi * df['DrawDate'].dt.dayofyear / 365)
        
        return df

    def _add_target_features(self, df: pd.DataFrame, game_type: str) -> pd.DataFrame:
        """Add target features for ML models."""
        max_ball = self.game_configs[game_type]['max_ball']
        
        # Create binary target variables for each possible ball number
        for ball_num in range(1, max_ball + 1):
            df[f'Target_Ball_{ball_num}'] = 0
            
            # Check if ball appears in any position
            for idx, row in df.iterrows():
                balls = [row[f'Ball{i}'] for i in range(1, 7)]
                if ball_num in balls:
                    df.at[idx, f'Target_Ball_{ball_num}'] = 1
        
        # Create next draw targets (shift targets forward)
        target_columns = [f'Target_Ball_{i}' for i in range(1, max_ball + 1)]
        
        for col in target_columns:
            df[f'Next_{col}'] = df[col].shift(-1)
        
        # Remove last row (no future target)
        df = df[:-1].copy()
        
        return df

    def create_ml_datasets(self, feature_datasets: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
        """
        Create ML-ready datasets with features and targets.
        
        Args:
            feature_datasets: Dictionary of feature DataFrames
            
        Returns:
            Dictionary of ML datasets for each game type
        """
        logger.info("Creating ML-ready datasets")
        
        ml_datasets = {}
        
        for game_type, df in feature_datasets.items():
            logger.info(f"Processing ML dataset for {game_type}")
            
            # Identify feature columns (exclude metadata and targets)
            exclude_columns = [
                'DrawDate', 'GameType', 'DayOfWeek', 'SortedBalls',
                'Ball1', 'Ball2', 'Ball3', 'Ball4', 'Ball5', 'Ball6'
            ]
            
            # Identify target columns
            max_ball = self.game_configs[game_type]['max_ball']
            target_columns = [f'Next_Target_Ball_{i}' for i in range(1, max_ball + 1)]
            
            # Feature columns
            feature_columns = [col for col in df.columns 
                             if col not in exclude_columns 
                             and not col.startswith('Target_Ball_')
                             and not col.startswith('Next_Target_Ball_')]
            
            # Remove rows with NaN targets
            df_clean = df.dropna(subset=target_columns)
            
            if len(df_clean) == 0:
                logger.warning(f"No valid data for {game_type}")
                continue
            
            # Extract features and targets
            X = df_clean[feature_columns]
            y = df_clean[target_columns]
            
            # Handle any remaining NaN values in features
            X = X.fillna(X.mean())
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = pd.DataFrame(
                scaler.fit_transform(X),
                columns=X.columns,
                index=X.index
            )
            
            ml_datasets[game_type] = {
                'X': X_scaled,
                'y': y,
                'feature_columns': feature_columns,
                'target_columns': target_columns,
                'scaler': scaler,
                'dates': df_clean['DrawDate'],
                'original_data': df_clean
            }
            
            logger.info(f"{game_type}: {len(X_scaled)} samples, {len(feature_columns)} features")
        
        return ml_datasets

    def save_features(self, feature_datasets: Dict[str, pd.DataFrame], 
                     ml_datasets: Dict[str, Dict]) -> Dict[str, str]:
        """
        Save engineered features to files.
        
        Returns:
            Dictionary of saved file paths
        """
        saved_files = {}
        
        # Save feature datasets
        for game_type, df in feature_datasets.items():
            filename = f"features_{game_type.replace('/', '_')}.csv"
            filepath = os.path.join(self.output_dir, filename)
            df.to_csv(filepath, index=False)
            saved_files[f'features_{game_type}'] = filepath
            logger.info(f"Saved features for {game_type} to {filepath}")
        
        # Save ML datasets
        for game_type, dataset in ml_datasets.items():
            # Save features
            filename = f"ml_features_{game_type.replace('/', '_')}.csv"
            filepath = os.path.join(self.output_dir, filename)
            dataset['X'].to_csv(filepath, index=False)
            saved_files[f'ml_features_{game_type}'] = filepath
            
            # Save targets
            filename = f"ml_targets_{game_type.replace('/', '_')}.csv"
            filepath = os.path.join(self.output_dir, filename)
            dataset['y'].to_csv(filepath, index=False)
            saved_files[f'ml_targets_{game_type}'] = filepath
        
        logger.info(f"Saved {len(saved_files)} feature files")
        return saved_files


def main():
    """Main function to run feature engineering."""
    import argparse
    import pickle
    
    parser = argparse.ArgumentParser(description='Lotto Feature Engineering')
    parser.add_argument('--input', type=str, default='../data/processed', help='Input directory')
    parser.add_argument('--output', type=str, default='../data/processed', help='Output directory')
    parser.add_argument('--filename', type=str, default='pcso_lotto_cleaned.csv', help='Input filename')
    
    args = parser.parse_args()
    
    engineer = LottoFeatureEngineer(input_dir=args.input, output_dir=args.output)
    
    try:
        # Load cleaned data
        df = engineer.load_cleaned_data(filename=args.filename)
        
        # Engineer features
        feature_datasets = engineer.engineer_features(df)
        
        # Create ML datasets
        ml_datasets = engineer.create_ml_datasets(feature_datasets)
        
        # Save features
        saved_files = engineer.save_features(feature_datasets, ml_datasets)
        
        # Save ML datasets for later use
        ml_datasets_path = os.path.join(args.output, 'ml_datasets.pkl')
        with open(ml_datasets_path, 'wb') as f:
            pickle.dump(ml_datasets, f)
        
        print("Feature engineering completed successfully!")
        print(f"Feature datasets created for: {list(feature_datasets.keys())}")
        print(f"ML datasets created for: {list(ml_datasets.keys())}")
        print(f"Files saved: {len(saved_files)}")
        
    except Exception as e:
        logger.error(f"Error during feature engineering: {str(e)}")
        raise


if __name__ == "__main__":
    main()