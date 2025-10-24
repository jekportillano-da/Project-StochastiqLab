"""
PCSO Lotto Results Web Scraper

This module scrapes historical 6-ball lotto results from the Philippine Charity Sweepstakes Office (PCSO)
official website. It fetches data for various lotto games (6/42, 6/45, 6/49, 6/55, 6/58) and saves them
to CSV format for analysis.

Author: Lotto Prediction Engine
Date: October 2025
Purpose: Statistical learning experiment - NOT a gambling tool
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from datetime import datetime, timedelta
import time
import os
import logging
from typing import List, Dict, Optional
import json

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PCSOScraper:
    """
    Scrapes PCSO lotto results from official website.
    Supports 6-ball lotto games: 6/42, 6/45, 6/49, 6/55, 6/58
    """
    
    def __init__(self, output_dir: str = "../data/raw"):
        """
        Initialize PCSO scraper.
        
        Args:
            output_dir: Directory to save scraped data
        """
        self.output_dir = output_dir
        self.base_url = "https://www.pcso.gov.ph"
        self.results_endpoint = "/lotto-results"
        
        # Game types we're interested in (6-ball lotto only)
        self.target_games = {
            'Lotto 6/42': {'min_ball': 1, 'max_ball': 42},
            'Mega Lotto 6/45': {'min_ball': 1, 'max_ball': 45},
            'Grand Lotto 6/55': {'min_ball': 1, 'max_ball': 55},
            'Super Lotto 6/49': {'min_ball': 1, 'max_ball': 49},
            'Ultra Lotto 6/58': {'min_ball': 1, 'max_ball': 58}
        }
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def get_historical_results(self, start_date: datetime, end_date: datetime) -> List[Dict]:
        """
        Scrape historical lotto results between start_date and end_date.
        
        Args:
            start_date: Start date for scraping
            end_date: End date for scraping
            
        Returns:
            List of dictionaries containing draw results
        """
        results = []
        current_date = start_date
        
        logger.info(f"Starting scrape from {start_date.date()} to {end_date.date()}")
        
        while current_date <= end_date:
            try:
                daily_results = self._scrape_date(current_date)
                results.extend(daily_results)
                
                # Rate limiting - be respectful to PCSO servers
                time.sleep(1)
                
                current_date += timedelta(days=1)
                
                # Progress logging every 30 days
                if (current_date - start_date).days % 30 == 0:
                    logger.info(f"Progress: {current_date.date()} - {len(results)} results so far")
                    
            except Exception as e:
                logger.error(f"Error scraping {current_date.date()}: {str(e)}")
                current_date += timedelta(days=1)
                continue
        
        logger.info(f"Scraping completed. Total results: {len(results)}")
        return results

    def _scrape_date(self, target_date: datetime) -> List[Dict]:
        """
        Scrape lotto results for a specific date.
        
        Args:
            target_date: The date to scrape results for
            
        Returns:
            List of draw results for that date
        """
        date_str = target_date.strftime("%Y-%m-%d")
        url = f"{self.base_url}{self.results_endpoint}?date={date_str}"
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            return self._parse_results_page(soup, target_date)
            
        except requests.RequestException as e:
            logger.warning(f"Request failed for {date_str}: {str(e)}")
            return []

    def _parse_results_page(self, soup: BeautifulSoup, draw_date: datetime) -> List[Dict]:
        """
        Parse lotto results from HTML soup.
        
        Args:
            soup: BeautifulSoup object of the results page
            draw_date: Date of the draws
            
        Returns:
            List of parsed draw results
        """
        results = []
        
        # Look for lotto results table/containers
        # Note: This is a template - actual parsing depends on PCSO website structure
        # You may need to inspect the actual website and adjust selectors
        
        result_containers = soup.find_all(['div', 'table'], class_=re.compile(r'result|lotto|draw', re.I))
        
        for container in result_containers:
            try:
                game_result = self._extract_game_result(container, draw_date)
                if game_result and self._is_valid_6_ball_game(game_result):
                    results.append(game_result)
            except Exception as e:
                logger.debug(f"Error parsing container: {str(e)}")
                continue
        
        return results

    def _extract_game_result(self, container, draw_date: datetime) -> Optional[Dict]:
        """
        Extract game result from a container element.
        
        Args:
            container: HTML element containing game result
            draw_date: Date of the draw
            
        Returns:
            Dictionary with game result or None if not valid
        """
        # This is a template implementation
        # Actual implementation depends on PCSO website structure
        
        text_content = container.get_text()
        
        # Look for game name
        game_name = None
        for game in self.target_games.keys():
            if game.lower() in text_content.lower():
                game_name = game
                break
        
        if not game_name:
            return None
        
        # Extract numbers using regex
        numbers = re.findall(r'\b(\d{1,2})\b', text_content)
        numbers = [int(n) for n in numbers if self._is_valid_ball_number(int(n), game_name)]
        
        if len(numbers) != 6:
            return None
        
        return {
            'DrawDate': draw_date.strftime('%Y-%m-%d'),
            'GameType': game_name,
            'Ball1': numbers[0],
            'Ball2': numbers[1],
            'Ball3': numbers[2],
            'Ball4': numbers[3],
            'Ball5': numbers[4],
            'Ball6': numbers[5]
        }

    def _is_valid_ball_number(self, number: int, game_type: str) -> bool:
        """Check if a number is valid for the given game type."""
        if game_type not in self.target_games:
            return False
        
        game_config = self.target_games[game_type]
        return game_config['min_ball'] <= number <= game_config['max_ball']

    def _is_valid_6_ball_game(self, result: Dict) -> bool:
        """Validate that the result is for a 6-ball lotto game."""
        if result['GameType'] not in self.target_games:
            return False
        
        # Check all 6 balls are present and unique
        balls = [result[f'Ball{i}'] for i in range(1, 7)]
        return len(set(balls)) == 6  # All balls must be unique

    def save_results(self, results: List[Dict], filename: str = "pcso_lotto_results.csv") -> str:
        """
        Save scraped results to CSV file.
        
        Args:
            results: List of draw results
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        if not results:
            logger.warning("No results to save")
            return ""
        
        df = pd.DataFrame(results)
        
        # Sort by date and game type
        df['DrawDate'] = pd.to_datetime(df['DrawDate'])
        df = df.sort_values(['DrawDate', 'GameType'])
        
        # Remove duplicates (idempotent execution)
        df = df.drop_duplicates(['DrawDate', 'GameType'])
        
        filepath = os.path.join(self.output_dir, filename)
        
        # If file exists, merge with existing data
        if os.path.exists(filepath):
            existing_df = pd.read_csv(filepath)
            existing_df['DrawDate'] = pd.to_datetime(existing_df['DrawDate'])
            
            # Combine and remove duplicates
            combined_df = pd.concat([existing_df, df]).drop_duplicates(['DrawDate', 'GameType'])
            combined_df = combined_df.sort_values(['DrawDate', 'GameType'])
            df = combined_df
        
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {len(df)} results to {filepath}")
        
        return filepath

    def scrape_recent_results(self, days_back: int = 30) -> str:
        """
        Scrape recent results (last N days).
        
        Args:
            days_back: Number of days back to scrape
            
        Returns:
            Path to saved file
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        results = self.get_historical_results(start_date, end_date)
        return self.save_results(results)

    def scrape_historical_data(self, years_back: int = 3) -> str:
        """
        Scrape historical data for the past N years.
        
        Args:
            years_back: Number of years back to scrape
            
        Returns:
            Path to saved file
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years_back * 365)
        
        results = self.get_historical_results(start_date, end_date)
        return self.save_results(results)


def main():
    """
    Main function to run the scraper.
    Can be called with command line arguments.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='PCSO Lotto Results Scraper')
    parser.add_argument('--years', type=int, default=3, help='Years of historical data to scrape')
    parser.add_argument('--output', type=str, default='../data/raw', help='Output directory')
    parser.add_argument('--recent', type=int, help='Scrape only recent N days')
    
    args = parser.parse_args()
    
    scraper = PCSOScraper(output_dir=args.output)
    
    if args.recent:
        filepath = scraper.scrape_recent_results(days_back=args.recent)
    else:
        filepath = scraper.scrape_historical_data(years_back=args.years)
    
    print(f"Scraping completed. Results saved to: {filepath}")


if __name__ == "__main__":
    main()