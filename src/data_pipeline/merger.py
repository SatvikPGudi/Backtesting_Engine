"""
Merger module for joining Freddie Mac origination and performance data.

Efficiently merges loan origination characteristics with monthly performance
updates using LOAN_ID as the key.
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import pandas as pd
import dask.dataframe as dd
from tqdm import tqdm

from .loader import FreddieMacLoader

logger = logging.getLogger(__name__)


class FreddieMacMerger:
    """Merger for combining origination and performance data."""
    
    def __init__(
        self,
        loader: Optional[FreddieMacLoader] = None,
        use_dask: bool = True,
        chunk_size: int = 100000
    ):
        """
        Initialize the merger.
        
        Args:
            loader: Optional FreddieMacLoader instance. If None, creates a new one.
            use_dask: If True, use Dask for lazy operations. If False, use pandas.
            chunk_size: Chunk size for pandas operations (ignored if use_dask=True).
        """
        self.loader = loader or FreddieMacLoader(use_dask=use_dask, chunk_size=chunk_size)
        self.use_dask = use_dask
        self.chunk_size = chunk_size
    
    def merge_loan_data(
        self,
        origination_df: Union[pd.DataFrame, dd.DataFrame],
        performance_df: Union[pd.DataFrame, dd.DataFrame],
        how: str = 'inner',
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Merge origination and performance data on LOAN_ID.
        
        Args:
            origination_df: DataFrame with origination data.
            performance_df: DataFrame with performance data.
            how: Type of merge ('inner', 'left', 'right', 'outer'). Default 'inner'.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            Merged DataFrame.
        """
        try:
            logger.info("Starting merge operation...")
            
            # Validate LOAN_ID columns exist
            if 'LOAN_ID' not in origination_df.columns:
                raise ValueError("LOAN_ID column not found in origination data")
            if 'LOAN_ID' not in performance_df.columns:
                raise ValueError("LOAN_ID column not found in performance data")
            
            # Ensure LOAN_ID has consistent dtype (convert to string/object)
            # Also strip whitespace and handle any formatting differences
            if self.use_dask:
                # Convert LOAN_ID to string type for consistent merging
                origination_df = origination_df.copy()
                performance_df = performance_df.copy()
                origination_df['LOAN_ID'] = origination_df['LOAN_ID'].astype(str).str.strip()
                performance_df['LOAN_ID'] = performance_df['LOAN_ID'].astype(str).str.strip()
            else:
                # Convert LOAN_ID to string type for consistent merging
                origination_df = origination_df.copy()
                performance_df = performance_df.copy()
                origination_df['LOAN_ID'] = origination_df['LOAN_ID'].astype(str).str.strip()
                performance_df['LOAN_ID'] = performance_df['LOAN_ID'].astype(str).str.strip()
            
            # Log merge statistics and sample LOAN_IDs for debugging
            if self.use_dask:
                orig_count = len(origination_df)
                perf_count = len(performance_df)
                logger.info(f"Origination records: {orig_count}, Performance records: {perf_count}")
                
                # Sample LOAN_IDs for debugging
                try:
                    orig_sample = origination_df['LOAN_ID'].head(5).compute()
                    perf_sample = performance_df['LOAN_ID'].head(5).compute()
                    logger.debug(f"Sample origination LOAN_IDs: {orig_sample.tolist()}")
                    logger.debug(f"Sample performance LOAN_IDs: {perf_sample.tolist()}")
                    
                    # Check for overlap
                    orig_unique = set(origination_df['LOAN_ID'].unique().compute())
                    perf_unique = set(performance_df['LOAN_ID'].unique().compute())
                    overlap = orig_unique.intersection(perf_unique)
                    logger.info(f"Unique LOAN_IDs in origination: {len(orig_unique)}")
                    logger.info(f"Unique LOAN_IDs in performance: {len(perf_unique)}")
                    logger.info(f"Overlapping LOAN_IDs: {len(overlap)}")
                except Exception as e:
                    logger.debug(f"Could not sample LOAN_IDs: {e}")
            else:
                orig_count = len(origination_df)
                perf_count = len(performance_df)
                logger.info(f"Origination records: {orig_count}, Performance records: {perf_count}")
                
                # Sample LOAN_IDs for debugging
                try:
                    orig_sample = origination_df['LOAN_ID'].head(5).tolist()
                    perf_sample = performance_df['LOAN_ID'].head(5).tolist()
                    logger.debug(f"Sample origination LOAN_IDs: {orig_sample}")
                    logger.debug(f"Sample performance LOAN_IDs: {perf_sample}")
                    
                    # Check for overlap
                    orig_unique = set(origination_df['LOAN_ID'].unique())
                    perf_unique = set(performance_df['LOAN_ID'].unique())
                    overlap = orig_unique.intersection(perf_unique)
                    logger.info(f"Unique LOAN_IDs in origination: {len(orig_unique)}")
                    logger.info(f"Unique LOAN_IDs in performance: {len(perf_unique)}")
                    logger.info(f"Overlapping LOAN_IDs: {len(overlap)}")
                except Exception as e:
                    logger.debug(f"Could not sample LOAN_IDs: {e}")
            
            # Perform merge
            logger.info(f"Performing {how} merge on LOAN_ID...")
            
            if self.use_dask:
                merged_df = dd.merge(
                    origination_df,
                    performance_df,
                    on='LOAN_ID',
                    how=how,
                    suffixes=('_orig', '_perf')
                )
                
                if compute:
                    logger.info("Computing merged Dask DataFrame...")
                    with tqdm(total=1, desc="Computing merge") as pbar:
                        merged_df = merged_df.compute()
                        pbar.update(1)
                    logger.info(f"Merge complete: {len(merged_df)} rows")
                else:
                    logger.info("Merge operation created (lazy Dask DataFrame)")
            else:
                # For pandas, we can use standard merge
                merged_df = pd.merge(
                    origination_df,
                    performance_df,
                    on='LOAN_ID',
                    how=how,
                    suffixes=('_orig', '_perf')
                )
                logger.info(f"Merge complete: {len(merged_df)} rows")
            
            return merged_df
            
        except Exception as e:
            logger.error(f"Error during merge operation: {e}")
            raise
    
    def merge_from_files(
        self,
        origination_file: Union[str, Path],
        performance_file: Union[str, Path],
        how: str = 'inner',
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load and merge data from file paths.
        
        Args:
            origination_file: Path to origination file.
            performance_file: Path to performance file.
            how: Type of merge ('inner', 'left', 'right', 'outer'). Default 'inner'.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            Merged DataFrame.
        """
        try:
            logger.info(f"Loading and merging files: {origination_file} + {performance_file}")
            
            # Load data
            origination_df = self.loader.load_origination_file(
                origination_file,
                compute=False if self.use_dask else True
            )
            
            performance_df = self.loader.load_performance_file(
                performance_file,
                compute=False if self.use_dask else True
            )
            
            # Merge
            merged_df = self.merge_loan_data(
                origination_df,
                performance_df,
                how=how,
                compute=compute
            )
            
            return merged_df
            
        except Exception as e:
            logger.error(f"Error loading and merging files: {e}")
            raise
    
    def merge_multiple_years(
        self,
        origination_files: List[Union[str, Path]],
        performance_files: List[Union[str, Path]],
        how: str = 'inner',
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load and merge multiple years of data.
        
        Args:
            origination_files: List of paths to origination files.
            performance_files: List of paths to performance files.
            how: Type of merge ('inner', 'left', 'right', 'outer'). Default 'inner'.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            Merged DataFrame with all years combined.
        """
        try:
            if len(origination_files) != len(performance_files):
                raise ValueError(
                    f"Number of origination files ({len(origination_files)}) "
                    f"must match number of performance files ({len(performance_files)})"
                )
            
            logger.info(f"Loading and merging {len(origination_files)} year(s) of data...")
            
            # Load all origination files
            origination_df = self.loader.load_multiple_origination_files(
                origination_files,
                compute=False if self.use_dask else True
            )
            
            # Load all performance files
            performance_df = self.loader.load_multiple_performance_files(
                performance_files,
                compute=False if self.use_dask else True
            )
            
            # Merge
            merged_df = self.merge_loan_data(
                origination_df,
                performance_df,
                how=how,
                compute=compute
            )
            
            return merged_df
            
        except Exception as e:
            logger.error(f"Error merging multiple years: {e}")
            raise
    
    def get_loan_timeline(
        self,
        merged_df: Union[pd.DataFrame, dd.DataFrame],
        loan_id: str,
        compute: bool = True
    ) -> pd.DataFrame:
        """
        Get the complete timeline for a specific loan.
        
        Args:
            merged_df: Merged DataFrame from merge_loan_data.
            loan_id: The LOAN_ID to filter for.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            DataFrame with all performance records for the specified loan.
        """
        try:
            if self.use_dask:
                filtered_df = merged_df[merged_df['LOAN_ID'] == loan_id]
                if compute:
                    filtered_df = filtered_df.compute()
                else:
                    return filtered_df
            else:
                filtered_df = merged_df[merged_df['LOAN_ID'] == loan_id].copy()
            
            # Sort by reporting period if available
            if 'MONTHLY_REPORTING_PERIOD' in filtered_df.columns:
                filtered_df = filtered_df.sort_values('MONTHLY_REPORTING_PERIOD')
            
            return filtered_df
            
        except Exception as e:
            logger.error(f"Error getting loan timeline for {loan_id}: {e}")
            raise
    
    def aggregate_performance_metrics(
        self,
        merged_df: Union[pd.DataFrame, dd.DataFrame],
        compute: bool = True
    ) -> pd.DataFrame:
        """
        Aggregate performance metrics by loan.
        
        Args:
            merged_df: Merged DataFrame from merge_loan_data.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            DataFrame with aggregated metrics per loan.
        """
        try:
            logger.info("Aggregating performance metrics...")
            
            if self.use_dask:
                # Group by LOAN_ID and aggregate
                agg_df = merged_df.groupby('LOAN_ID').agg({
                    'MONTHLY_REPORTING_PERIOD': ['min', 'max', 'count'],
                    'CURRENT_ACTUAL_UPB': ['min', 'max', 'last'],
                    'CURRENT_LOAN_DELINQUENCY_STATUS': ['max', 'last'],
                    'ZERO_BALANCE_CODE': 'last',
                    'FORECLOSURE_DATE': 'first',
                    'MODIFICATION_FLAG': 'max'
                })
                
                if compute:
                    with tqdm(total=1, desc="Computing aggregation") as pbar:
                        agg_df = agg_df.compute()
                        pbar.update(1)
                    agg_df.columns = ['_'.join(col).strip() for col in agg_df.columns.values]
                else:
                    # For Dask, column names will be set after compute
                    logger.info("Aggregation created (lazy Dask DataFrame)")
            else:
                agg_df = merged_df.groupby('LOAN_ID').agg({
                    'MONTHLY_REPORTING_PERIOD': ['min', 'max', 'count'],
                    'CURRENT_ACTUAL_UPB': ['min', 'max', 'last'],
                    'CURRENT_LOAN_DELINQUENCY_STATUS': ['max', 'last'],
                    'ZERO_BALANCE_CODE': 'last',
                    'FORECLOSURE_DATE': 'first',
                    'MODIFICATION_FLAG': 'max'
                })
                agg_df.columns = ['_'.join(col).strip() for col in agg_df.columns.values]
            
            logger.info(f"Aggregated metrics for {len(agg_df)} loans")
            return agg_df
            
        except Exception as e:
            logger.error(f"Error aggregating performance metrics: {e}")
            raise

