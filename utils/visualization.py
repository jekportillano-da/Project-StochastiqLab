"""
Visualization Module for Lotto Prediction Analysis

This module provides comprehensive visualization tools for analyzing
lotto prediction performance and patterns.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Any
import logging
from datetime import datetime
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class LottoVisualizer:
    """
    Comprehensive visualization tools for lotto prediction analysis.
    """
    
    def __init__(self, game_type: str, output_dir: str = "../data/visualizations"):
        """
        Initialize visualizer.
        
        Args:
            game_type: Type of lotto game (e.g., '6/42', '6/45')
            output_dir: Directory to save visualization files
        """
        self.game_type = game_type
        self.output_dir = output_dir
        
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
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        logger.info(f"Initialized LottoVisualizer for {game_type}")

    def plot_frequency_heatmap(self, historical_data: pd.DataFrame, 
                              save_path: Optional[str] = None) -> None:
        """
        Create a heatmap showing ball frequency patterns.
        
        Args:
            historical_data: DataFrame with historical draws
            save_path: Path to save the plot (optional)
        """
        logger.info("Creating frequency heatmap")
        
        # Filter for specific game type
        game_data = historical_data[historical_data['GameType'] == self.game_type].copy()
        
        if len(game_data) == 0:
            logger.warning(f"No data found for game type: {self.game_type}")
            return
        
        # Extract all balls
        all_balls = []
        ball_columns = [f'Ball{i}' for i in range(1, 7)]
        
        for _, row in game_data.iterrows():
            all_balls.extend([row[col] for col in ball_columns])
        
        # Count frequencies
        ball_counts = pd.Series(all_balls).value_counts().sort_index()
        
        # Create heatmap data (arrange in grid)
        cols = 7  # 7 columns for nice layout
        rows = (self.max_ball - self.min_ball + 1 + cols - 1) // cols  # Ceiling division
        
        heatmap_data = np.zeros((rows, cols))
        for i, ball in enumerate(range(self.min_ball, self.max_ball + 1)):
            row, col = divmod(i, cols)
            heatmap_data[row, col] = ball_counts.get(ball, 0)
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create heatmap
        im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        
        # Add ball numbers as annotations
        for i in range(rows):
            for j in range(cols):
                ball_num = i * cols + j + self.min_ball
                if ball_num <= self.max_ball:
                    freq = int(heatmap_data[i, j])
                    text_color = 'white' if freq > np.max(heatmap_data) * 0.6 else 'black'
                    ax.text(j, i, f'{ball_num}\n({freq})', 
                           ha='center', va='center', color=text_color, fontsize=10)
        
        # Customize plot
        ax.set_title(f'Ball Frequency Heatmap - {self.game_type}\n'
                    f'Total Draws: {len(game_data)}', fontsize=16, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Frequency', rotation=270, labelpad=20)
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Frequency heatmap saved to {save_path}")
        
        plt.show()

    def plot_model_comparison(self, model_results: Dict[str, Dict], 
                             save_path: Optional[str] = None) -> None:
        """
        Create a comparison chart of different model performances.
        
        Args:
            model_results: Dictionary of model evaluation results
            save_path: Path to save the plot (optional)
        """
        logger.info("Creating model comparison chart")
        
        # Extract metrics for comparison
        models = []
        avg_matches = []
        improvement_pct = []
        perfect_matches = []
        
        for model_name, results in model_results.items():
            models.append(model_name)
            
            # Get accuracy metrics
            accuracy = results.get('accuracy_metrics', {})
            avg_matches.append(accuracy.get('average_matches', 0))
            perfect_matches.append(accuracy.get('perfect_matches', 0))
            
            # Get improvement percentage
            baseline_comp = results.get('baseline_comparison', {})
            improvement = baseline_comp.get('comparison', {}).get('percentage_improvement', 0)
            improvement_pct.append(improvement)
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Average Matches per Prediction
        bars1 = ax1.bar(models, avg_matches, color=sns.color_palette("husl", len(models)))
        ax1.set_title('Average Matches per Prediction', fontweight='bold')
        ax1.set_ylabel('Average Matches')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # 2. Improvement over Baseline
        colors = ['green' if x > 0 else 'red' for x in improvement_pct]
        bars2 = ax2.bar(models, improvement_pct, color=colors, alpha=0.7)
        ax2.set_title('Improvement over Baseline (%)', fontweight='bold')
        ax2.set_ylabel('Improvement (%)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., 
                    height + (0.5 if height > 0 else -1),
                    f'{height:.2f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        # 3. Perfect Matches
        bars3 = ax3.bar(models, perfect_matches, color=sns.color_palette("viridis", len(models)))
        ax3.set_title('Perfect Matches (6/6)', fontweight='bold')
        ax3.set_ylabel('Number of Perfect Matches')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(height)}', ha='center', va='bottom')
        
        # 4. Performance Ranking
        # Create composite score (weighted average of metrics)
        composite_scores = []
        for i, model in enumerate(models):
            # Normalize metrics and create composite score
            norm_avg = avg_matches[i] / max(avg_matches) if max(avg_matches) > 0 else 0
            norm_improvement = (improvement_pct[i] + 100) / 200  # Normalize to 0-1
            norm_perfect = perfect_matches[i] / max(perfect_matches) if max(perfect_matches) > 0 else 0
            
            composite = (norm_avg * 0.4) + (norm_improvement * 0.4) + (norm_perfect * 0.2)
            composite_scores.append(composite)
        
        # Sort by composite score
        sorted_data = sorted(zip(models, composite_scores), key=lambda x: x[1], reverse=True)
        sorted_models, sorted_scores = zip(*sorted_data)
        
        bars4 = ax4.barh(sorted_models, sorted_scores, color=sns.color_palette("plasma", len(models)))
        ax4.set_title('Overall Performance Ranking', fontweight='bold')
        ax4.set_xlabel('Composite Score')
        
        # Add value labels
        for i, bar in enumerate(bars4):
            width = bar.get_width()
            ax4.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison chart saved to {save_path}")
        
        plt.show()

    def plot_temporal_performance(self, temporal_data: Dict[str, Any], 
                                 save_path: Optional[str] = None) -> None:
        """
        Plot model performance over time.
        
        Args:
            temporal_data: Temporal analysis data from metrics module
            save_path: Path to save the plot (optional)
        """
        logger.info("Creating temporal performance chart")
        
        # Extract daily performance data
        daily_perf = temporal_data.get('daily_performance', [])
        
        if not daily_perf:
            logger.warning("No temporal data available")
            return
        
        df = pd.DataFrame(daily_perf)
        df['date'] = pd.to_datetime(df['date'])
        
        # Create the plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # 1. Daily matches over time
        ax1.plot(df['date'], df['matches'], 'o-', alpha=0.6, markersize=4, label='Daily Matches')
        ax1.plot(df['date'], df['rolling_avg_matches'], 'r-', linewidth=2, 
                label=f'Rolling Average ({temporal_data.get("window_size", 30)} days)')
        
        ax1.set_title('Model Performance Over Time', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Number of Matches')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add horizontal line for theoretical expectation
        theoretical_avg = 6 * (6 / (self.max_ball - self.min_ball + 1))
        ax1.axhline(y=theoretical_avg, color='gray', linestyle='--', alpha=0.7,
                   label=f'Theoretical Random ({theoretical_avg:.3f})')
        ax1.legend()
        
        # 2. Monthly aggregated performance
        monthly_stats = temporal_data.get('monthly_stats', [])
        if monthly_stats:
            monthly_df = pd.DataFrame(monthly_stats)
            monthly_df['year_month'] = pd.to_datetime(monthly_df['year_month'].astype(str))
            
            ax2.bar(monthly_df['year_month'], monthly_df['mean'], 
                   yerr=monthly_df['std'], capsize=4, alpha=0.7,
                   color=sns.color_palette("viridis", len(monthly_df)))
            
            ax2.set_title('Monthly Performance Summary', fontweight='bold', fontsize=14)
            ax2.set_ylabel('Average Matches per Month')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)
            
            # Add theoretical baseline
            ax2.axhline(y=theoretical_avg, color='gray', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Temporal performance chart saved to {save_path}")
        
        plt.show()

    def plot_match_distribution(self, match_distributions: Dict[str, Dict[int, int]], 
                               save_path: Optional[str] = None) -> None:
        """
        Plot distribution of matches for different models.
        
        Args:
            match_distributions: Dictionary of model match distributions
            save_path: Path to save the plot (optional)
        """
        logger.info("Creating match distribution chart")
        
        # Prepare data for plotting
        models = list(match_distributions.keys())
        match_categories = list(range(7))  # 0-6 matches
        
        # Create subplot for each model
        n_models = len(models)
        fig, axes = plt.subplots(2, (n_models + 1) // 2, figsize=(15, 8))
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for i, (model_name, distribution) in enumerate(match_distributions.items()):
            ax = axes[i]
            
            # Extract counts for each match category
            counts = [distribution.get(match, 0) for match in match_categories]
            total = sum(counts)
            percentages = [count / total * 100 if total > 0 else 0 for count in counts]
            
            # Create bar chart
            bars = ax.bar(match_categories, percentages, alpha=0.7, 
                         color=sns.color_palette("husl", 7))
            
            ax.set_title(f'{model_name}', fontweight='bold')
            ax.set_xlabel('Number of Matches')
            ax.set_ylabel('Percentage')
            ax.set_xticks(match_categories)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add percentage labels on bars
            for j, bar in enumerate(bars):
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                           f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Hide empty subplots
        for i in range(n_models, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Match Distribution Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Match distribution chart saved to {save_path}")
        
        plt.show()

    def plot_ball_prediction_patterns(self, predictions: List[List[int]], 
                                     actual_draws: List[List[int]],
                                     save_path: Optional[str] = None) -> None:
        """
        Analyze and visualize ball prediction patterns.
        
        Args:
            predictions: List of predicted draws
            actual_draws: List of actual draws
            save_path: Path to save the plot (optional)
        """
        logger.info("Creating ball prediction patterns chart")
        
        # Extract all predicted and actual balls
        pred_balls = []
        actual_balls = []
        
        for pred in predictions:
            pred_balls.extend(pred)
        
        for actual in actual_draws:
            actual_balls.extend(actual)
        
        # Count frequencies
        pred_counts = pd.Series(pred_balls).value_counts().sort_index()
        actual_counts = pd.Series(actual_balls).value_counts().sort_index()
        
        # Align indices
        all_balls = range(self.min_ball, self.max_ball + 1)
        pred_freq = [pred_counts.get(ball, 0) for ball in all_balls]
        actual_freq = [actual_counts.get(ball, 0) for ball in all_balls]
        
        # Create comparison plot
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12))
        
        # 1. Frequency comparison
        x = np.arange(len(all_balls))
        width = 0.35
        
        ax1.bar(x - width/2, pred_freq, width, label='Predicted', alpha=0.7)
        ax1.bar(x + width/2, actual_freq, width, label='Actual', alpha=0.7)
        
        ax1.set_title('Ball Frequency: Predicted vs Actual', fontweight='bold')
        ax1.set_xlabel('Ball Number')
        ax1.set_ylabel('Frequency')
        ax1.set_xticks(x[::2])  # Show every other ball number to avoid crowding
        ax1.set_xticklabels([str(ball) for ball in all_balls[::2]])
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Prediction bias analysis
        bias = np.array(pred_freq) - np.array(actual_freq)
        colors = ['red' if b > 0 else 'blue' for b in bias]
        
        ax2.bar(all_balls, bias, color=colors, alpha=0.6)
        ax2.set_title('Prediction Bias (Predicted - Actual)', fontweight='bold')
        ax2.set_xlabel('Ball Number')
        ax2.set_ylabel('Frequency Difference')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Hot/Cold ball analysis
        # Calculate percentiles for hot/cold classification
        pred_percentiles = np.percentile(pred_freq, [25, 75])
        actual_percentiles = np.percentile(actual_freq, [25, 75])
        
        hot_predicted = sum(1 for freq in pred_freq if freq >= pred_percentiles[1])
        cold_predicted = sum(1 for freq in pred_freq if freq <= pred_percentiles[0])
        hot_actual = sum(1 for freq in actual_freq if freq >= actual_percentiles[1])
        cold_actual = sum(1 for freq in actual_freq if freq <= actual_percentiles[0])
        
        categories = ['Hot Balls\\n(Top 25%)', 'Cold Balls\\n(Bottom 25%)']
        pred_counts_cat = [hot_predicted, cold_predicted]
        actual_counts_cat = [hot_actual, cold_actual]
        
        x_cat = np.arange(len(categories))
        ax3.bar(x_cat - width/2, pred_counts_cat, width, label='Predicted', alpha=0.7)
        ax3.bar(x_cat + width/2, actual_counts_cat, width, label='Actual', alpha=0.7)
        
        ax3.set_title('Hot/Cold Ball Classification', fontweight='bold')
        ax3.set_ylabel('Number of Balls')
        ax3.set_xticks(x_cat)
        ax3.set_xticklabels(categories)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Ball prediction patterns chart saved to {save_path}")
        
        plt.show()

    def create_dashboard(self, evaluation_results: Dict[str, Any], 
                        historical_data: pd.DataFrame,
                        save_path: Optional[str] = None) -> None:
        """
        Create a comprehensive dashboard with multiple visualizations.
        
        Args:
            evaluation_results: Complete evaluation results from metrics module
            historical_data: Historical lotto data
            save_path: Path to save the dashboard (optional)
        """
        logger.info("Creating comprehensive dashboard")
        
        # Create a large figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))
        
        # Define layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # 1. Model performance comparison (top-left)
        ax1 = fig.add_subplot(gs[0, :2])
        # Extract model comparison data and plot
        # (Implementation would extract from evaluation_results)
        
        # 2. Frequency heatmap (top-right)
        ax2 = fig.add_subplot(gs[0, 2:])
        # Create simplified frequency heatmap
        
        # 3. Temporal performance (middle-left)
        ax3 = fig.add_subplot(gs[1, :2])
        # Plot temporal performance if available
        
        # 4. Match distribution (middle-right)
        ax4 = fig.add_subplot(gs[1, 2:])
        # Plot match distribution
        
        # 5. Key metrics summary (bottom)
        ax5 = fig.add_subplot(gs[2:, :])
        # Create metrics summary table/chart
        
        # Add overall title
        fig.suptitle(f'Lotto Prediction Analysis Dashboard - {self.game_type}', 
                    fontsize=20, fontweight='bold')
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Dashboard saved to {save_path}")
        
        plt.show()

    def save_all_visualizations(self, evaluation_results: Dict[str, Any], 
                               historical_data: pd.DataFrame,
                               prefix: str = "lotto_viz") -> List[str]:
        """
        Generate and save all standard visualizations.
        
        Args:
            evaluation_results: Complete evaluation results
            historical_data: Historical lotto data
            prefix: Prefix for saved filenames
            
        Returns:
            List of saved file paths
        """
        logger.info("Generating all visualizations")
        
        saved_files = []
        
        # 1. Frequency heatmap
        freq_path = os.path.join(self.output_dir, f"{prefix}_frequency_heatmap.png")
        self.plot_frequency_heatmap(historical_data, freq_path)
        saved_files.append(freq_path)
        
        # 2. Model comparison (if multiple models)
        if isinstance(evaluation_results, dict) and len(evaluation_results) > 1:
            comp_path = os.path.join(self.output_dir, f"{prefix}_model_comparison.png")
            self.plot_model_comparison(evaluation_results, comp_path)
            saved_files.append(comp_path)
        
        # 3. Match distribution
        if isinstance(evaluation_results, dict):
            match_dist = {}
            for model_name, results in evaluation_results.items():
                accuracy = results.get('accuracy_metrics', {})
                if 'match_distribution' in accuracy:
                    match_dist[model_name] = accuracy['match_distribution']
            
            if match_dist:
                dist_path = os.path.join(self.output_dir, f"{prefix}_match_distribution.png")
                self.plot_match_distribution(match_dist, dist_path)
                saved_files.append(dist_path)
        
        logger.info(f"Generated {len(saved_files)} visualizations")
        return saved_files


def main():
    """Main function for testing visualization module."""
    import argparse
    import random
    from datetime import timedelta
    
    parser = argparse.ArgumentParser(description='Lotto Visualization')
    parser.add_argument('--game', type=str, default='6/42', 
                       choices=['6/42', '6/45', '6/49', '6/55', '6/58'],
                       help='Game type')
    parser.add_argument('--test_data', type=int, default=100,
                       help='Number of test data points to generate')
    
    args = parser.parse_args()
    
    # Initialize visualizer
    viz = LottoVisualizer(args.game)
    
    print(f"Lotto Visualizer Test - {args.game}")
    print("=" * 40)
    
    # Generate sample data for testing
    game_config = viz.game_configs[args.game]
    min_ball, max_ball = game_config['min_ball'], game_config['max_ball']
    
    # Create sample historical data
    historical_data = []
    base_date = datetime.now() - timedelta(days=args.test_data)
    
    for i in range(args.test_data):
        draw_date = base_date + timedelta(days=i)
        balls = sorted(random.sample(range(min_ball, max_ball + 1), 6))
        
        historical_data.append({
            'DrawDate': draw_date,
            'GameType': args.game,
            'Ball1': balls[0], 'Ball2': balls[1], 'Ball3': balls[2],
            'Ball4': balls[3], 'Ball5': balls[4], 'Ball6': balls[5]
        })
    
    hist_df = pd.DataFrame(historical_data)
    
    print("1. Testing frequency heatmap...")
    viz.plot_frequency_heatmap(hist_df)
    
    # Generate sample model results for comparison
    model_results = {
        'Random Model': {
            'accuracy_metrics': {
                'average_matches': 1.0,
                'perfect_matches': 0,
                'match_distribution': {0: 40, 1: 35, 2: 20, 3: 4, 4: 1, 5: 0, 6: 0}
            },
            'baseline_comparison': {
                'comparison': {'percentage_improvement': 0}
            }
        },
        'Frequency Model': {
            'accuracy_metrics': {
                'average_matches': 1.1,
                'perfect_matches': 1,
                'match_distribution': {0: 38, 1: 33, 2: 22, 3: 5, 4: 1, 5: 1, 6: 0}
            },
            'baseline_comparison': {
                'comparison': {'percentage_improvement': 10}
            }
        }
    }
    
    print("2. Testing model comparison...")
    viz.plot_model_comparison(model_results)
    
    print("3. Testing match distribution...")
    match_dist = {name: results['accuracy_metrics']['match_distribution'] 
                 for name, results in model_results.items()}
    viz.plot_match_distribution(match_dist)
    
    print("Visualization tests completed!")


if __name__ == "__main__":
    main()