"""
Example usage of the Freddie Mac data pipeline.

This script demonstrates how to load and merge origination and performance data.
"""

import logging
from pathlib import Path
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging

# Set up logging
setup_logging(level=logging.DEBUG)  # Use DEBUG to see more details
logger = logging.getLogger(__name__)
# Set specific loggers to INFO to reduce noise
logging.getLogger('src.data_pipeline.loader').setLevel(logging.INFO)
logging.getLogger('src.data_pipeline.merger').setLevel(logging.INFO)


def example_basic_usage():
    """Basic example: Load and merge single year of data."""
    logger.info("=== Basic Usage Example ===")
    
    # Initialize loader (using Dask for large files)
    loader = FreddieMacLoader(use_dask=True)
    
    # File paths - using 2023 data
    orig_file = Path("data/raw/sample_orig_2023.txt")
    perf_file = Path("data/raw/sample_svcg_2023.txt")
    
    try:
        # Load origination file
        logger.info("Loading origination file...")
        orig_df = loader.load_origination_file(orig_file, compute=False)
        
        # Load performance file
        logger.info("Loading performance file...")
        perf_df = loader.load_performance_file(perf_file, compute=False)
        
        # Merge data
        logger.info("Merging data...")
        merger = FreddieMacMerger(loader=loader)
        merged_df = merger.merge_loan_data(orig_df, perf_df, how='inner', compute=True)
        
        logger.info(f"Merged dataset contains {len(merged_df)} rows")
        logger.info(f"Columns: {merged_df.columns.tolist()}")
        
        return merged_df
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        logger.info("Please update the file paths in the script to match your data location")
        return None


def example_multiple_years():
    """Example: Load and merge multiple years of data."""
    logger.info("=== Multiple Years Example ===")
    
    # Example file paths - update these to match your actual file locations
    orig_files = [
        Path("data/sample_orig_2019.txt"),
        Path("data/sample_orig_2020.txt"),
        Path("data/sample_orig_2021.txt")
    ]
    perf_files = [
        Path("data/sample_svcg_2019.txt"),
        Path("data/sample_svcg_2020.txt"),
        Path("data/sample_svcg_2021.txt")
    ]
    
    try:
        merger = FreddieMacMerger(use_dask=True)
        merged_df = merger.merge_multiple_years(
            origination_files=orig_files,
            performance_files=perf_files,
            how='inner',
            compute=True
        )
        
        logger.info(f"Combined dataset contains {len(merged_df)} rows")
        return merged_df
        
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Error: {e}")
        return None


def example_loan_timeline(merged_df, loan_id: str = None):
    """Example: Get timeline for a specific loan."""
    logger.info("=== Loan Timeline Example ===")
    
    if merged_df is None or len(merged_df) == 0:
        logger.warning("No merged data available. Run example_basic_usage() first.")
        return None
    
    # Get a sample loan ID if not provided
    if loan_id is None:
        if hasattr(merged_df, 'compute'):
            sample_df = merged_df.head(1).compute() if hasattr(merged_df, 'compute') else merged_df.head(1)
        else:
            sample_df = merged_df.head(1)
        
        if len(sample_df) > 0:
            loan_id = sample_df['LOAN_ID'].iloc[0]
            logger.info(f"Using sample loan ID: {loan_id}")
        else:
            logger.warning("No loans available in dataset")
            return None
    
    try:
        merger = FreddieMacMerger()
        timeline = merger.get_loan_timeline(merged_df, loan_id, compute=True)
        
        logger.info(f"Timeline for loan {loan_id}: {len(timeline)} records")
        return timeline
        
    except Exception as e:
        logger.error(f"Error getting loan timeline: {e}")
        return None


def example_aggregate_metrics(merged_df):
    """Example: Aggregate performance metrics."""
    logger.info("=== Aggregate Metrics Example ===")
    
    if merged_df is None or len(merged_df) == 0:
        logger.warning("No merged data available. Run example_basic_usage() first.")
        return None
    
    try:
        merger = FreddieMacMerger()
        metrics = merger.aggregate_performance_metrics(merged_df, compute=True)
        
        logger.info(f"Aggregated metrics for {len(metrics)} loans")
        logger.info(f"Metrics columns: {metrics.columns.tolist()}")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error aggregating metrics: {e}")
        return None


def example_chunked_pandas():
    """Example: Using chunked pandas instead of Dask."""
    logger.info("=== Chunked Pandas Example ===")
    
    # Initialize loader with chunked pandas
    loader = FreddieMacLoader(use_dask=False, chunk_size=100000)
    
    orig_file = Path("data/raw/sample_orig_2023.txt")
    perf_file = Path("data/raw/sample_svcg_2023.txt")
    
    try:
        # Load files (chunked pandas computes immediately)
        logger.info("Loading origination file with chunked pandas...")
        orig_df = loader.load_origination_file(orig_file)
        
        logger.info("Loading performance file with chunked pandas...")
        perf_df = loader.load_performance_file(perf_file)
        
        # Merge
        merger = FreddieMacMerger(loader=loader, use_dask=False)
        merged_df = merger.merge_loan_data(orig_df, perf_df, how='inner', compute=True)
        
        logger.info(f"Merged dataset contains {len(merged_df)} rows")
        return merged_df
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return None


if __name__ == "__main__":
    # Run examples
    logger.info("Starting examples...")
    
    # Example 1: Basic usage
    merged_data = example_basic_usage()
    
    # Example 2: Get loan timeline (if we have data)
    if merged_data is not None:
        example_loan_timeline(merged_data)
        example_aggregate_metrics(merged_data)
    
    # Example 3: Multiple years (commented out - uncomment when you have multiple files)
    # example_multiple_years()
    
    # Example 4: Chunked pandas (commented out - uncomment to try)
    # example_chunked_pandas()
    
    logger.info("Examples completed!")

