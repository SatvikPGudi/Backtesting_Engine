"""
FRED (Federal Reserve Economic Data) API fetcher for economic indicators.

Fetches key economic indicators relevant to mortgage loan backtesting,
including mortgage rates, home prices, unemployment, GDP, and housing starts.
"""

import logging
import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from datetime import datetime, date
import pandas as pd
import numpy as np
from fredapi import Fred
from tqdm import tqdm

logger = logging.getLogger(__name__)


class FREDFetcher:
    """Fetcher for FRED economic indicators."""
    
    # FRED series IDs for key indicators
    INDICATORS = {
        'MORTGAGE30US': {
            'name': '30-Year Fixed Rate Mortgage Average',
            'units': 'Percent',
            'frequency': 'Weekly'
        },
        'CSUSHPISA': {
            'name': 'S&P/Case-Shiller U.S. National Home Price Index',
            'units': 'Index 2000Q1=100',
            'frequency': 'Monthly'
        },
        'UNRATE': {
            'name': 'Unemployment Rate',
            'units': 'Percent',
            'frequency': 'Monthly'
        },
        'GDP': {
            'name': 'Gross Domestic Product',
            'units': 'Billions of Dollars',
            'frequency': 'Quarterly'
        },
        'HOUST': {
            'name': 'Housing Starts: Total New Privately Owned',
            'units': 'Thousands of Units',
            'frequency': 'Monthly'
        }
    }
    
    def __init__(self, api_key: Optional[str] = None, require_api_key: bool = True):
        """
        Initialize the FRED fetcher.
        
        Args:
            api_key: FRED API key. If None, will try to read from FRED_API_KEY
                    environment variable.
            require_api_key: If True, raise error if API key not found. If False,
                           allow initialization without key (for loading CSV only).
        
        Raises:
            ValueError: If require_api_key=True and API key is not provided.
        """
        if api_key is None:
            api_key = os.getenv('FRED_API_KEY')
        
        if api_key is None and require_api_key:
            raise ValueError(
                "FRED API key required. Provide as argument or set FRED_API_KEY "
                "environment variable. Get your free API key at: "
                "https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        
        self.api_key = api_key
        self.fred = Fred(api_key=api_key) if api_key else None
        if api_key:
            logger.info("FRED fetcher initialized with API key")
        else:
            logger.info("FRED fetcher initialized without API key (CSV operations only)")
    
    def fetch_series(
        self,
        series_id: str,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        frequency: Optional[str] = None,
        aggregation_method: str = 'avg'
    ) -> pd.Series:
        """
        Fetch a single FRED series.
        
        Args:
            series_id: FRED series ID (e.g., 'MORTGAGE30US').
            start_date: Start date for data (YYYY-MM-DD format or date object).
            end_date: End date for data (YYYY-MM-DD format or date object).
            frequency: Optional frequency conversion ('d', 'w', 'm', 'q', 'a').
            aggregation_method: Method for aggregation if frequency conversion
                               ('avg', 'sum', 'eop').
        
        Returns:
            Pandas Series with dates as index and values as data.
        
        Raises:
            ValueError: If API key not available.
        """
        if self.fred is None:
            raise ValueError(
                "FRED API key required for fetching data. Initialize FREDFetcher "
                "with api_key or set FRED_API_KEY environment variable."
            )
        
        try:
            logger.info(f"Fetching FRED series: {series_id}")
            
            if series_id not in self.INDICATORS:
                logger.warning(f"Series {series_id} not in known indicators list")
            
            # Convert dates to strings if needed
            if isinstance(start_date, (date, datetime)):
                start_date = start_date.strftime('%Y-%m-%d')
            if isinstance(end_date, (date, datetime)):
                end_date = end_date.strftime('%Y-%m-%d')
            
            # Fetch data (use native series frequency; do not override)
            data = self.fred.get_series(
                series_id,
                observation_start=start_date,
                observation_end=end_date
            )
            
            if data.empty:
                logger.warning(f"No data returned for series {series_id}")
            else:
                logger.info(f"Fetched {len(data)} observations for {series_id}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching series {series_id}: {e}")
            raise
    
    def fetch_all_indicators(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        frequency: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Fetch all key economic indicators.
        
        Args:
            start_date: Start date for data (YYYY-MM-DD format or date object).
            end_date: End date for data (YYYY-MM-DD format or date object).
            frequency: Optional frequency conversion ('d', 'w', 'm', 'q', 'a').
        
        Returns:
            DataFrame with dates as index and one column per indicator.
        """
        try:
            logger.info("Fetching all economic indicators...")
            
            data_dict = {}
            
            for series_id in tqdm(self.INDICATORS.keys(), desc="Fetching indicators"):
                try:
                    series_data = self.fetch_series(
                        series_id,
                        start_date=start_date,
                        end_date=end_date,
                        frequency=None  # use native frequency
                    )
                    data_dict[series_id] = series_data
                except Exception as e:
                    logger.error(f"Failed to fetch {series_id}: {e}")
                    # Continue with other indicators
                    continue
            
            if not data_dict:
                logger.warning("No data fetched for any indicators")
                return pd.DataFrame()
            
            # Combine into DataFrame
            df = pd.DataFrame(data_dict)
            df.index.name = 'date'
            
            logger.info(f"Successfully fetched {len(df)} observations for {len(df.columns)} indicators")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching all indicators: {e}")
            raise
    
    def save_to_csv(
        self,
        data: pd.DataFrame,
        file_path: Union[str, Path],
        index: bool = True
    ) -> None:
        """
        Save economic data to CSV file.
        
        Args:
            data: DataFrame to save.
            file_path: Path to save CSV file.
            index: Whether to include index (dates) in CSV.
        """
        try:
            file_path = Path(file_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            data.to_csv(file_path, index=index)
            logger.info(f"Saved economic data to {file_path}")
            
        except Exception as e:
            logger.error(f"Error saving data to {file_path}: {e}")
            raise
    
    def load_from_csv(
        self,
        file_path: Union[str, Path],
        parse_dates: bool = True
    ) -> pd.DataFrame:
        """
        Load economic data from CSV file.
        
        Args:
            file_path: Path to CSV file.
            parse_dates: Whether to parse date index.
        
        Returns:
            DataFrame with economic indicators.
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                raise FileNotFoundError(f"Economic data file not found: {file_path}")
            
            if parse_dates:
                df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            else:
                df = pd.read_csv(file_path, index_col=0)
            
            logger.info(f"Loaded economic data from {file_path}: {len(df)} observations")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {e}")
            raise
    
    def interpolate_missing_data(
        self,
        data: pd.DataFrame,
        method: str = 'linear',
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Interpolate missing data in economic indicators.
        
        Args:
            data: DataFrame with economic indicators.
            method: Interpolation method ('linear', 'time', 'polynomial', etc.).
            limit: Maximum number of consecutive NaNs to fill.
        
        Returns:
            DataFrame with interpolated values.
        """
        try:
            logger.info(f"Interpolating missing data using {method} method...")
            
            original_missing = data.isna().sum().sum()
            
            if method == 'time':
                # Time-based interpolation
                interpolated = data.interpolate(method='time', limit=limit)
            else:
                interpolated = data.interpolate(method=method, limit=limit)
            
            # Forward fill and backward fill for remaining NaNs at edges
            interpolated = interpolated.ffill().bfill()
            
            new_missing = interpolated.isna().sum().sum()
            filled = original_missing - new_missing
            
            logger.info(f"Filled {filled} missing values ({original_missing} -> {new_missing} remaining)")
            
            return interpolated
            
        except Exception as e:
            logger.error(f"Error interpolating data: {e}")
            raise
    
    def merge_with_loan_data(
        self,
        loan_df: pd.DataFrame,
        economic_df: pd.DataFrame,
        loan_date_column: str = 'ORIGINATION_DATE',
        merge_method: str = 'nearest'
    ) -> pd.DataFrame:
        """
        Merge economic data with loan data by date.
        
        Args:
            loan_df: DataFrame with loan data (must have date column).
            economic_df: DataFrame with economic indicators (date index).
            loan_date_column: Name of date column in loan_df.
            merge_method: Merge method ('nearest', 'forward', 'backward').
        
        Returns:
            Merged DataFrame with economic indicators added to loan data.
        """
        try:
            logger.info(f"Merging economic data with loan data using {merge_method} method...")
            
            # Ensure loan date column is datetime
            if not pd.api.types.is_datetime64_any_dtype(loan_df[loan_date_column]):
                loan_df = loan_df.copy()
                loan_df[loan_date_column] = pd.to_datetime(loan_df[loan_date_column])
            
            # Ensure economic data index is datetime
            if not isinstance(economic_df.index, pd.DatetimeIndex):
                economic_df = economic_df.copy()
                economic_df.index = pd.to_datetime(economic_df.index)
            
            # Set date as index temporarily for merge
            loan_df_indexed = loan_df.set_index(loan_date_column)
            
            if merge_method == 'nearest':
                # Merge using nearest date
                merged = loan_df_indexed.join(
                    economic_df,
                    how='left',
                    sort=False
                )
            elif merge_method == 'forward':
                # Forward fill (use most recent available data)
                merged = loan_df_indexed.join(
                    economic_df,
                    how='left',
                    sort=False
                ).ffill()
            elif merge_method == 'backward':
                # Backward fill (use next available data)
                merged = loan_df_indexed.join(
                    economic_df,
                    how='left',
                    sort=False
                ).bfill()
            else:
                raise ValueError(f"Unknown merge method: {merge_method}")
            
            # Reset index to restore date column
            merged = merged.reset_index()
            
            logger.info(f"Merged {len(merged)} loan records with economic data")
            return merged
            
        except Exception as e:
            logger.error(f"Error merging economic data with loan data: {e}")
            raise


class BubbleIndicatorCalculator:
    """Calculator for housing bubble warning indicators."""
    
    def __init__(
        self,
        economic_df: pd.DataFrame,
        start_date: str = "2005-01-01",
        end_date: Optional[str] = None
    ):
        """
        Initialize calculator with economic data.
        
        Args:
            economic_df: DataFrame with economic indicators (must include CSUSHPISA).
            start_date: Earliest date to keep (default 2005-01-01).
            end_date: Optional latest date to keep.
        """
        if 'CSUSHPISA' not in economic_df.columns:
            raise ValueError("CSUSHPISA (Home Price Index) required for bubble indicators")
        
        df = economic_df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        if start_date:
            df = df[df.index >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df.index <= pd.to_datetime(end_date)]
        
        # Normalize to monthly frequency using end-of-month values
        monthly = df.resample('M').last()
        monthly = monthly.ffill()
        
        self.economic_df = monthly
        logger.info(
            "Bubble indicator calculator initialized (monthly, trimmed): "
            f"{len(self.economic_df)} observations from {self.economic_df.index.min().date()} "
            f"to {self.economic_df.index.max().date()}"
        )
    
    def calculate_yoy_hpi_growth(self, periods: int = 12) -> pd.Series:
        """
        Calculate year-over-year Home Price Index growth rate.
        
        Args:
            periods: Number of periods to look back (12 for monthly = 1 year).
        
        Returns:
            Series with YoY HPI growth rates.
        """
        try:
            logger.info(f"Calculating YoY HPI growth (looking back {periods} months)...")
            
            hpi = self.economic_df['CSUSHPISA']
            yoy_growth = hpi.pct_change(periods=periods) * 100
            
            logger.info(
                f"Calculated YoY HPI growth for {yoy_growth.notna().sum()} periods "
                f"(monthly observations: {len(hpi)})"
            )
            return yoy_growth
            
        except Exception as e:
            logger.error(f"Error calculating YoY HPI growth: {e}")
            raise
    
    def calculate_hpi_trend_deviation(
        self,
        window: int = 60,
        method: str = 'linear'
    ) -> pd.Series:
        """
        Calculate deviation of HPI from long-term trend.
        
        Args:
            window: Window size for trend calculation (months).
            method: Trend calculation method ('linear', 'exponential').
        
        Returns:
            Series with percentage deviation from trend.
        """
        try:
            logger.info(f"Calculating HPI trend deviation (window={window}, method={method})...")
            
            hpi = self.economic_df['CSUSHPISA']
            
            if method == 'linear':
                # Rolling simple moving average as trend proxy
                trend = hpi.rolling(window=window, min_periods=window//2).mean()
            elif method == 'exponential':
                trend = hpi.ewm(span=window, adjust=False).mean()
            else:
                raise ValueError(f"Unknown trend method: {method}")
            
            deviation = ((hpi - trend) / trend) * 100
            
            logger.info(
                f"Calculated trend deviation for {deviation.notna().sum()} periods "
                f"(window {window} months, monthly observations: {len(hpi)})"
            )
            return deviation
            
        except Exception as e:
            logger.error(f"Error calculating HPI trend deviation: {e}")
            raise
    
    def calculate_price_to_income_ratio(
        self,
        income_series: Optional[pd.Series] = None,
        use_gdp_per_capita: bool = True
    ) -> pd.Series:
        """
        Calculate price-to-income ratio changes.
        
        Note: This is a simplified calculation. In practice, you'd need
        actual median income data. This uses GDP as a proxy.
        
        Args:
            income_series: Optional custom income series.
            use_gdp_per_capita: If True, use GDP as proxy for income.
        
        Returns:
            Series with price-to-income ratio.
        """
        try:
            logger.info("Calculating price-to-income ratio...")
            
            hpi = self.economic_df['CSUSHPISA']
            
            if income_series is not None:
                income = income_series.copy()
            elif use_gdp_per_capita and 'GDP' in self.economic_df.columns:
                # Use GDP as proxy (would need population data for true per capita)
                # This is a simplified approximation
                income = self.economic_df['GDP']
                logger.warning("Using GDP as proxy for income (simplified calculation)")
            else:
                raise ValueError(
                    "Cannot calculate price-to-income ratio: "
                    "No income data provided and GDP not available"
                )
            
            # Align income frequency to monthly
            if not isinstance(income.index, pd.DatetimeIndex):
                income.index = pd.to_datetime(income.index)
            income = income.sort_index().resample('M').ffill()
            hpi = hpi.reindex(income.index).ffill()
            
            # Normalize both series to same base (100 = starting point)
            hpi_normalized = (hpi / hpi.iloc[0]) * 100
            income_normalized = (income / income.iloc[0]) * 100
            
            # Calculate ratio
            price_to_income = hpi_normalized / income_normalized
            
            logger.info(f"Calculated price-to-income ratio for {price_to_income.notna().sum()} periods")
            return price_to_income
            
        except Exception as e:
            logger.error(f"Error calculating price-to-income ratio: {e}")
            raise
    
    def get_bubble_warning_indicators(
        self,
        yoy_threshold: float = 7.0,
        deviation_threshold: float = 20.0
    ) -> pd.DataFrame:
        """
        Calculate all bubble warning indicators and flag potential bubbles.
        
        Args:
            yoy_threshold: YoY HPI growth threshold for warning (%).
            deviation_threshold: Trend deviation threshold for warning (%).
        
        Returns:
            DataFrame with all bubble indicators and warning flags.
        """
        try:
            logger.info("Calculating all bubble warning indicators...")
            
            indicators = pd.DataFrame(index=self.economic_df.index)
            
            # YoY HPI growth
            indicators['yoy_hpi_growth'] = self.calculate_yoy_hpi_growth()
            indicators['yoy_growth_warning'] = indicators['yoy_hpi_growth'] > yoy_threshold
            
            # Trend deviation
            indicators['hpi_trend_deviation'] = self.calculate_hpi_trend_deviation()
            indicators['deviation_warning'] = abs(indicators['hpi_trend_deviation']) > deviation_threshold
            
            # Price-to-income ratio (if possible)
            try:
                indicators['price_to_income_ratio'] = self.calculate_price_to_income_ratio()
                indicators['price_to_income_change'] = indicators['price_to_income_ratio'].pct_change() * 100
            except Exception as e:
                logger.warning(f"Could not calculate price-to-income ratio: {e}")
            
            # Combined warning flag
            indicators['bubble_warning'] = (
                indicators['yoy_growth_warning'] | indicators['deviation_warning']
            )
            
            # Add original HPI for reference
            indicators['hpi'] = self.economic_df['CSUSHPISA']
            
            logger.info(
                f"Bubble warnings detected in {indicators['bubble_warning'].sum()} "
                f"out of {indicators['bubble_warning'].notna().sum()} periods"
            )
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error calculating bubble warning indicators: {e}")
            raise

