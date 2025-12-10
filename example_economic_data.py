"""
Example script for fetching and using FRED economic indicators.

This script demonstrates how to:
1. Fetch all economic indicators from FRED
2. Save them to data/economic/ folder
3. Merge with loan data by origination date
4. Calculate bubble warning indicators
"""

import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
from src.economic.fred_fetcher import FREDFetcher, BubbleIndicatorCalculator
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_fetch_economic_indicators():
    """Example: Fetch all economic indicators from FRED."""
    logger.info("=== Fetching Economic Indicators ===")
    
    try:
        # Initialize FRED fetcher
        # Note: You need to set FRED_API_KEY environment variable
        # or pass api_key argument
        fetcher = FREDFetcher()
        
        # Define date range (e.g., 2005-2025 to cover housing bubble period)
        start_date = '2005-01-01'
        end_date = '2025-12-31'
        
        logger.info(f"Fetching economic indicators from {start_date} to {end_date}...")
        
        # Fetch all indicators
        economic_data = fetcher.fetch_all_indicators(
            start_date=start_date,
            end_date=end_date
        )
        
        # Interpolate missing data
        logger.info("Interpolating missing data...")
        economic_data = fetcher.interpolate_missing_data(economic_data, method='time')
        
        # Save to CSV
        output_dir = Path("data/economic")
        output_file = output_dir / "fred_indicators.csv"
        
        fetcher.save_to_csv(economic_data, output_file)
        
        logger.info(f"Economic indicators saved to {output_file}")
        logger.info(f"Indicators fetched: {list(economic_data.columns)}")
        logger.info(f"Date range: {economic_data.index.min()} to {economic_data.index.max()}")
        
        return economic_data, fetcher
        
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        logger.info(
            "To use FRED API, you need to:\n"
            "1. Get a free API key from https://fred.stlouisfed.org/docs/api/api_key.html\n"
            "2. Set it as environment variable: export FRED_API_KEY='your_key_here'\n"
            "   Or on Windows: set FRED_API_KEY=your_key_here"
        )
        return None, None
    except Exception as e:
        logger.error(f"Error fetching economic indicators: {e}")
        return None, None


def example_load_saved_indicators():
    """Example: Load previously saved economic indicators."""
    logger.info("=== Loading Saved Economic Indicators ===")
    
    try:
        # Load from CSV directly (no API key needed)
        input_file = Path("data/economic/fred_indicators.csv")
        
        if not input_file.exists():
            logger.warning(f"Economic data file not found: {input_file}")
            logger.info("Run example_fetch_economic_indicators() first to fetch data.")
            return None, None
        
        # Load directly with pandas (no FRED client needed)
        economic_data = pd.read_csv(input_file, index_col=0, parse_dates=True)
        
        logger.info(f"Loaded {len(economic_data)} observations")
        logger.info(f"Indicators: {list(economic_data.columns)}")
        
        # Create a fetcher without API key (for merging operations only)
        fetcher = FREDFetcher(require_api_key=False)
        
        return economic_data, fetcher
        
    except Exception as e:
        logger.error(f"Error loading economic indicators: {e}")
        return None, None


def example_merge_with_loan_data(economic_data, fetcher):
    """Example: Merge economic data with loan data."""
    logger.info("=== Merging Economic Data with Loan Data ===")
    
    if economic_data is None:
        logger.warning("No economic data available. Run example_fetch_economic_indicators() first.")
        return None
    
    # Example: Load loan data (update paths to match your files)
    orig_file = Path("data/sample_orig_2020.txt")
    perf_file = Path("data/sample_svcg_2020.txt")
    
    if not orig_file.exists() or not perf_file.exists():
        logger.warning(
            f"Loan data files not found. Update paths in script.\n"
            f"Expected: {orig_file} and {perf_file}"
        )
        return None
    
    try:
        # Load and merge loan data
        loader = FreddieMacLoader(use_dask=False)  # Use pandas for smaller datasets
        merger = FreddieMacMerger(loader=loader, use_dask=False)
        
        logger.info("Loading loan data...")
        merged_loans = merger.merge_from_files(
            origination_file=orig_file,
            performance_file=perf_file,
            how='inner',
            compute=True
        )
        
        # Merge with economic data
        logger.info("Merging economic indicators with loan data...")
        loans_with_economics = fetcher.merge_with_loan_data(
            loan_df=merged_loans,
            economic_df=economic_data,
            loan_date_column='ORIGINATION_DATE',
            merge_method='nearest'  # Use nearest available economic data
        )
        
        logger.info(f"Merged {len(loans_with_economics)} loan records with economic data")
        logger.info(f"New columns added: {[col for col in loans_with_economics.columns if col in economic_data.columns]}")
        
        # Save merged data
        output_file = Path("data/loans_with_economics.csv")
        loans_with_economics.to_csv(output_file, index=False)
        logger.info(f"Saved merged data to {output_file}")
        
        return loans_with_economics
        
    except Exception as e:
        logger.error(f"Error merging economic data with loan data: {e}")
        return None


def example_calculate_bubble_indicators(economic_data):
    """Example: Calculate bubble warning indicators."""
    logger.info("=== Calculating Bubble Warning Indicators ===")
    
    if economic_data is None:
        logger.warning("No economic data available. Run example_fetch_economic_indicators() first.")
        return None
    
    try:
        # Initialize bubble indicator calculator
        calculator = BubbleIndicatorCalculator(economic_data)
        
        # Calculate all bubble indicators
        bubble_indicators = calculator.get_bubble_warning_indicators(
            yoy_threshold=10.0,  # Flag if YoY growth > 10%
            deviation_threshold=20.0  # Flag if deviation from trend > 20%
        )
        
        logger.info("Bubble indicators calculated:")
        logger.info(f"  - YoY HPI Growth: {bubble_indicators['yoy_hpi_growth'].notna().sum()} periods")
        logger.info(f"  - Trend Deviation: {bubble_indicators['hpi_trend_deviation'].notna().sum()} periods")
        logger.info(f"  - Bubble Warnings: {bubble_indicators['bubble_warning'].sum()} periods flagged")
        
        # Show periods with warnings
        warning_periods = bubble_indicators[bubble_indicators['bubble_warning']]
        if len(warning_periods) > 0:
            logger.info(f"\nPeriods with bubble warnings:")
            for date, row in warning_periods.head(10).iterrows():
                logger.info(
                    f"  {date}: YoY Growth={row['yoy_hpi_growth']:.2f}%, "
                    f"Deviation={row['hpi_trend_deviation']:.2f}%"
                )
        
        # Save bubble indicators
        output_file = Path("data/economic/bubble_indicators.csv")
        bubble_indicators.to_csv(output_file)
        logger.info(f"\nBubble indicators saved to {output_file}")
        
        return bubble_indicators
        
    except Exception as e:
        logger.error(f"Error calculating bubble indicators: {e}")
        return None


def example_individual_calculations(economic_data):
    """Example: Individual bubble indicator calculations."""
    logger.info("=== Individual Bubble Indicator Calculations ===")
    
    if economic_data is None:
        logger.warning("No economic data available.")
        return
    
    try:
        calculator = BubbleIndicatorCalculator(economic_data)
        
        # Calculate YoY HPI growth
        yoy_growth = calculator.calculate_yoy_hpi_growth()
        logger.info(f"YoY HPI Growth calculated: {yoy_growth.notna().sum()} periods")
        logger.info(f"  Max growth: {yoy_growth.max():.2f}%")
        logger.info(f"  Min growth: {yoy_growth.min():.2f}%")
        
        # Calculate trend deviation
        trend_deviation = calculator.calculate_hpi_trend_deviation()
        logger.info(f"Trend Deviation calculated: {trend_deviation.notna().sum()} periods")
        logger.info(f"  Max deviation: {trend_deviation.max():.2f}%")
        logger.info(f"  Min deviation: {trend_deviation.min():.2f}%")
        
        # Calculate price-to-income ratio (if GDP available)
        try:
            price_to_income = calculator.calculate_price_to_income_ratio()
            logger.info(f"Price-to-Income Ratio calculated: {price_to_income.notna().sum()} periods")
            logger.info(f"  Current ratio: {price_to_income.iloc[-1]:.2f}")
        except Exception as e:
            logger.warning(f"Could not calculate price-to-income ratio: {e}")
        
    except Exception as e:
        logger.error(f"Error in individual calculations: {e}")


if __name__ == "__main__":
    logger.info("Starting economic data examples...")
    
    # Example 1: Fetch economic indicators from FRED
    economic_data, fetcher = example_fetch_economic_indicators()
    
    # If fetch failed, try loading saved data
    if economic_data is None:
        logger.info("Trying to load previously saved indicators...")
        economic_data, fetcher = example_load_saved_indicators()
    
    # Example 2: Calculate bubble indicators
    if economic_data is not None:
        bubble_indicators = example_calculate_bubble_indicators(economic_data)
        
        # Example 3: Individual calculations
        example_individual_calculations(economic_data)
        
        # Example 4: Merge with loan data (if loan files exist)
        # Create fetcher for merging (no API key needed for merging)
        fetcher = FREDFetcher(require_api_key=False)
        loans_with_economics = example_merge_with_loan_data(economic_data, fetcher)
    
    logger.info("Examples completed!")

