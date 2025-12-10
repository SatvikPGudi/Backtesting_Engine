"""
Efficient loader for Freddie Mac Single-Family Loan-Level Dataset files.

Handles large pipe-delimited files (5-15GB) using Dask or chunked pandas
for memory-efficient processing.
"""

import logging
import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import pandas as pd
import dask.dataframe as dd
from tqdm import tqdm

logger = logging.getLogger(__name__)


class FreddieMacLoader:
    """Loader for Freddie Mac loan data files."""
    
    # Column definitions for origination files
    ORIGINATION_COLUMNS = [
        'LOAN_ID', 'CREDIT_SCORE', 'ORIGINAL_LOAN_TO_VALUE',
        'ORIGINAL_DEBT_TO_INCOME_RATIO', 'ORIGINAL_INTEREST_RATE',
        'ORIGINAL_UPB', 'PROPERTY_TYPE', 'OCCUPANCY_STATUS',
        'LOAN_PURPOSE', 'ORIGINATION_DATE'
    ]
    
    # Column definitions for performance files
    PERFORMANCE_COLUMNS = [
        'LOAN_ID', 'MONTHLY_REPORTING_PERIOD', 'CURRENT_ACTUAL_UPB',
        'CURRENT_LOAN_DELINQUENCY_STATUS', 'ZERO_BALANCE_CODE',
        'FORECLOSURE_DATE', 'MODIFICATION_FLAG'
    ]
    
    def __init__(
        self,
        use_dask: bool = True,
        chunk_size: int = 100000,
        dtype: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the loader.
        
        Args:
            use_dask: If True, use Dask for lazy loading. If False, use chunked pandas.
            chunk_size: Number of rows per chunk when using pandas (ignored if use_dask=True).
            dtype: Optional dictionary of column dtypes to optimize memory usage.
        """
        self.use_dask = use_dask
        self.chunk_size = chunk_size
        self.dtype = dtype or {}
        
    def _get_file_size(self, file_path: Path) -> int:
        """Get file size in bytes."""
        try:
            return os.path.getsize(file_path)
        except OSError as e:
            logger.error(f"Error getting file size for {file_path}: {e}")
            return 0
    
    def _parse_origination_file_dask(self, file_path: Path) -> dd.DataFrame:
        """
        Load origination file using Dask.
        
        Args:
            file_path: Path to the origination file.
            
        Returns:
            Dask DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading origination file with Dask: {file_path}")
            
            # Read with Dask - lazy evaluation
            df = dd.read_csv(
                file_path,
                sep='|',
                dtype=self.dtype,
                assume_missing=True,
                blocksize=None,  # Auto-determine block size
                low_memory=False
            )
            
            # Select only the columns we need
            available_cols = df.columns.tolist()
            needed_cols = [col for col in self.ORIGINATION_COLUMNS if col in available_cols]
            
            if not needed_cols:
                logger.warning(f"No expected columns found in {file_path}")
                return dd.DataFrame()
            
            df = df[needed_cols]
            
            # Add missing columns as NaN
            for col in self.ORIGINATION_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            
            # Reorder columns
            df = df[self.ORIGINATION_COLUMNS]
            
            logger.info(f"Successfully loaded origination file: {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading origination file {file_path}: {e}")
            raise
    
    def _parse_origination_file_pandas(self, file_path: Path) -> pd.DataFrame:
        """
        Load origination file using chunked pandas.
        
        Args:
            file_path: Path to the origination file.
            
        Returns:
            Pandas DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading origination file with chunked pandas: {file_path}")
            
            file_size = self._get_file_size(file_path)
            chunks = []
            
            # Read file in chunks with progress bar
            with tqdm(total=file_size, unit='B', unit_scale=True, desc="Reading file") as pbar:
                for chunk in pd.read_csv(
                    file_path,
                    sep='|',
                    chunksize=self.chunk_size,
                    dtype=self.dtype,
                    low_memory=False
                ):
                    # Select only needed columns
                    available_cols = chunk.columns.tolist()
                    needed_cols = [col for col in self.ORIGINATION_COLUMNS if col in available_cols]
                    
                    if needed_cols:
                        chunk = chunk[needed_cols]
                        
                        # Add missing columns as NaN
                        for col in self.ORIGINATION_COLUMNS:
                            if col not in chunk.columns:
                                chunk[col] = None
                        
                        # Reorder columns
                        chunk = chunk[self.ORIGINATION_COLUMNS]
                        chunks.append(chunk)
                    
                    # Estimate bytes read (rough approximation)
                    estimated_bytes = len(chunk) * 100  # Rough estimate per row
                    pbar.update(min(estimated_bytes, file_size - pbar.n))
            
            if not chunks:
                logger.warning(f"No data loaded from {file_path}")
                return pd.DataFrame()
            
            # Concatenate all chunks
            df = pd.concat(chunks, ignore_index=True)
            logger.info(f"Successfully loaded {len(df)} rows from origination file: {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading origination file {file_path}: {e}")
            raise
    
    def _parse_performance_file_dask(self, file_path: Path) -> dd.DataFrame:
        """
        Load performance file using Dask.
        
        Args:
            file_path: Path to the performance file.
            
        Returns:
            Dask DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading performance file with Dask: {file_path}")
            
            # Read with Dask - lazy evaluation
            df = dd.read_csv(
                file_path,
                sep='|',
                dtype=self.dtype,
                assume_missing=True,
                blocksize=None,
                low_memory=False
            )
            
            # Select only the columns we need
            available_cols = df.columns.tolist()
            needed_cols = [col for col in self.PERFORMANCE_COLUMNS if col in available_cols]
            
            if not needed_cols:
                logger.warning(f"No expected columns found in {file_path}")
                return dd.DataFrame()
            
            df = df[needed_cols]
            
            # Add missing columns as NaN
            for col in self.PERFORMANCE_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            
            # Reorder columns
            df = df[self.PERFORMANCE_COLUMNS]
            
            logger.info(f"Successfully loaded performance file: {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading performance file {file_path}: {e}")
            raise
    
    def _parse_performance_file_pandas(self, file_path: Path) -> pd.DataFrame:
        """
        Load performance file using chunked pandas.
        
        Args:
            file_path: Path to the performance file.
            
        Returns:
            Pandas DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading performance file with chunked pandas: {file_path}")
            
            file_size = self._get_file_size(file_path)
            chunks = []
            
            # Read file in chunks with progress bar
            with tqdm(total=file_size, unit='B', unit_scale=True, desc="Reading file") as pbar:
                for chunk in pd.read_csv(
                    file_path,
                    sep='|',
                    chunksize=self.chunk_size,
                    dtype=self.dtype,
                    low_memory=False
                ):
                    # Select only needed columns
                    available_cols = chunk.columns.tolist()
                    needed_cols = [col for col in self.PERFORMANCE_COLUMNS if col in available_cols]
                    
                    if needed_cols:
                        chunk = chunk[needed_cols]
                        
                        # Add missing columns as NaN
                        for col in self.PERFORMANCE_COLUMNS:
                            if col not in chunk.columns:
                                chunk[col] = None
                        
                        # Reorder columns
                        chunk = chunk[self.PERFORMANCE_COLUMNS]
                        chunks.append(chunk)
                    
                    # Estimate bytes read (rough approximation)
                    estimated_bytes = len(chunk) * 100  # Rough estimate per row
                    pbar.update(min(estimated_bytes, file_size - pbar.n))
            
            if not chunks:
                logger.warning(f"No data loaded from {file_path}")
                return pd.DataFrame()
            
            # Concatenate all chunks
            df = pd.concat(chunks, ignore_index=True)
            logger.info(f"Successfully loaded {len(df)} rows from performance file: {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading performance file {file_path}: {e}")
            raise
    
    def load_origination_file(
        self,
        file_path: Union[str, Path],
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load an origination file.
        
        Args:
            file_path: Path to the origination file (e.g., sample_orig_2020.txt).
            compute: If True and using Dask, compute the result immediately.
                    If False, return lazy Dask DataFrame.
        
        Returns:
            DataFrame (pandas or Dask depending on use_dask setting).
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Origination file not found: {file_path}")
        
        if self.use_dask:
            df = self._parse_origination_file_dask(file_path)
            if compute:
                logger.info("Computing Dask DataFrame...")
                with tqdm(total=1, desc="Computing") as pbar:
                    df = df.compute()
                    pbar.update(1)
            return df
        else:
            return self._parse_origination_file_pandas(file_path)
    
    def load_performance_file(
        self,
        file_path: Union[str, Path],
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load a performance file.
        
        Args:
            file_path: Path to the performance file (e.g., sample_svcg_2020.txt).
            compute: If True and using Dask, compute the result immediately.
                    If False, return lazy Dask DataFrame.
        
        Returns:
            DataFrame (pandas or Dask depending on use_dask setting).
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Performance file not found: {file_path}")
        
        if self.use_dask:
            df = self._parse_performance_file_dask(file_path)
            if compute:
                logger.info("Computing Dask DataFrame...")
                with tqdm(total=1, desc="Computing") as pbar:
                    df = df.compute()
                    pbar.update(1)
            return df
        else:
            return self._parse_performance_file_pandas(file_path)
    
    def load_multiple_origination_files(
        self,
        file_paths: List[Union[str, Path]],
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load multiple origination files and concatenate them.
        
        Args:
            file_paths: List of paths to origination files.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            Combined DataFrame.
        """
        logger.info(f"Loading {len(file_paths)} origination files...")
        
        if self.use_dask:
            dfs = []
            for file_path in tqdm(file_paths, desc="Loading files"):
                df = self.load_origination_file(file_path, compute=False)
                dfs.append(df)
            
            combined_df = dd.concat(dfs, ignore_index=True)
            
            if compute:
                logger.info("Computing combined Dask DataFrame...")
                with tqdm(total=1, desc="Computing") as pbar:
                    combined_df = combined_df.compute()
                    pbar.update(1)
            
            return combined_df
        else:
            dfs = []
            for file_path in tqdm(file_paths, desc="Loading files"):
                df = self.load_origination_file(file_path, compute=True)
                dfs.append(df)
            
            combined_df = pd.concat(dfs, ignore_index=True)
            logger.info(f"Combined {len(combined_df)} rows from {len(file_paths)} files")
            return combined_df
    
    def load_multiple_performance_files(
        self,
        file_paths: List[Union[str, Path]],
        compute: bool = False
    ) -> Union[pd.DataFrame, dd.DataFrame]:
        """
        Load multiple performance files and concatenate them.
        
        Args:
            file_paths: List of paths to performance files.
            compute: If True and using Dask, compute the result immediately.
        
        Returns:
            Combined DataFrame.
        """
        logger.info(f"Loading {len(file_paths)} performance files...")
        
        if self.use_dask:
            dfs = []
            for file_path in tqdm(file_paths, desc="Loading files"):
                df = self.load_performance_file(file_path, compute=False)
                dfs.append(df)
            
            combined_df = dd.concat(dfs, ignore_index=True)
            
            if compute:
                logger.info("Computing combined Dask DataFrame...")
                with tqdm(total=1, desc="Computing") as pbar:
                    combined_df = combined_df.compute()
                    pbar.update(1)
            
            return combined_df
        else:
            dfs = []
            for file_path in tqdm(file_paths, desc="Loading files"):
                df = self.load_performance_file(file_path, compute=True)
                dfs.append(df)
            
            combined_df = pd.concat(dfs, ignore_index=True)
            logger.info(f"Combined {len(combined_df)} rows from {len(file_paths)} files")
            return combined_df

