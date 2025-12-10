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
    # Note: Files have 32 columns with no headers
    # Column positions are 0-indexed
    ORIGINATION_COLUMNS = [
        'LOAN_ID', 'CREDIT_SCORE', 'ORIGINAL_COMBINED_LOAN_TO_VALUE', 'ORIGINAL_LOAN_TO_VALUE',
        'ORIGINAL_DEBT_TO_INCOME_RATIO', 'ORIGINAL_INTEREST_RATE',
        'ORIGINAL_UPB', 'PROPERTY_TYPE', 'OCCUPANCY_STATUS',
        'LOAN_PURPOSE', 'ORIGINATION_DATE'
    ]
    
    # Column position mappings for origination files (0-indexed)
    # Based on actual file inspection - files have 32 columns with no headers
    ORIGINATION_COLUMN_POSITIONS = {
        'CREDIT_SCORE': 0,
        'ORIGINATION_DATE': 1,  # FIRST_PAYMENT_DATE used as proxy for origination date
        'OCCUPANCY_STATUS': 7,
        'ORIGINAL_COMBINED_LOAN_TO_VALUE': 8,  # CLTV (Combined Loan-to-Value)
        'ORIGINAL_DEBT_TO_INCOME_RATIO': 9,
        'ORIGINAL_UPB': 10,
        'ORIGINAL_LOAN_TO_VALUE': 11,  # LTV (Loan-to-Value)
        'ORIGINAL_INTEREST_RATE': 12,
        'PROPERTY_TYPE': 17,
        'LOAN_ID': 19,
        'LOAN_PURPOSE': 20
    }
    
    # Column definitions for performance files
    # Note: Files have 32 columns with no headers
    # Column positions are 0-indexed
    PERFORMANCE_COLUMNS = [
        'LOAN_ID', 'MONTHLY_REPORTING_PERIOD', 'CURRENT_ACTUAL_UPB',
        'CURRENT_LOAN_DELINQUENCY_STATUS', 'ZERO_BALANCE_CODE',
        'FORECLOSURE_DATE', 'MODIFICATION_FLAG'
    ]
    
    # Column position mappings for performance files (0-indexed)
    PERFORMANCE_COLUMN_POSITIONS = {
        'LOAN_ID': 0,
        'MONTHLY_REPORTING_PERIOD': 1,
        'CURRENT_ACTUAL_UPB': 2,
        'CURRENT_LOAN_DELINQUENCY_STATUS': 3,
        # Columns 4 and 5 are unknown - skip for now
        # 'ZERO_BALANCE_CODE': 4,  # Unknown - skip
        # 'FORECLOSURE_DATE': ?,  # Unknown position - skip
        # 'MODIFICATION_FLAG': ?,  # Unknown position - skip
    }
    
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
    
    def _has_header_row(self, file_path: Path, sep: str = '|') -> bool:
        """
        Check if the first line of a file looks like column headers or data.
        
        Headers typically:
        - Contain letters and underscores (e.g., 'LOAN_ID', 'MONTHLY_REPORTING_PERIOD')
        - Are mostly uppercase or mixed case
        - Don't look like numeric data or dates
        
        Args:
            file_path: Path to the file.
            sep: Column separator.
        
        Returns:
            True if first line looks like headers, False if it looks like data.
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline().strip()
                if not first_line:
                    return False
                
                columns = first_line.split(sep)
                columns = [col.strip() for col in columns if col.strip()]
                
                if not columns:
                    return False
                
                # Check if columns look like headers (contain letters, underscores, not just numbers)
                header_like_count = 0
                for col in columns[:10]:  # Check first 10 columns
                    # Header-like: contains letters and underscores, not just numbers/dates
                    has_letters = any(c.isalpha() for c in col)
                    has_underscore = '_' in col
                    is_numeric_only = col.replace('.', '').replace('-', '').isdigit()
                    is_date_like = len(col) in [6, 8] and col.isdigit()  # YYYYMM or YYYYMMDD
                    
                    if (has_letters or has_underscore) and not is_numeric_only and not is_date_like:
                        header_like_count += 1
                
                # If majority look like headers, assume it has headers
                return header_like_count >= len(columns[:10]) * 0.5
                
        except Exception as e:
            logger.warning(f"Error checking for header row in {file_path}: {e}")
            return False
    
    def _get_file_columns(self, file_path: Path, sep: str = '|') -> List[str]:
        """
        Read column names from the first line of a file.
        
        Args:
            file_path: Path to the file.
            sep: Column separator.
        
        Returns:
            List of column names.
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline().strip()
                if first_line:
                    columns = first_line.split(sep)
                    # Clean column names (remove whitespace, handle empty)
                    columns = [col.strip() for col in columns if col.strip()]
                    return columns
            return []
        except Exception as e:
            logger.warning(f"Error reading column headers from {file_path}: {e}")
            return []
    
    def _parse_origination_file_dask(self, file_path: Path) -> dd.DataFrame:
        """
        Load origination file using Dask.
        
        Files have 32 columns with no headers. Column positions are mapped directly.
        
        Args:
            file_path: Path to the origination file.
            
        Returns:
            Dask DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading origination file with Dask: {file_path}")
            
            # Read file with header=None (no headers)
            # Use generic column names for all 32 columns
            num_columns = 32
            column_names = [f'COL_{i}' for i in range(num_columns)]
            
            logger.info(f"Reading origination file with {num_columns} columns (no headers)")
            
            # Read all columns as object type to avoid type inference issues
            all_columns_dtype = {col: 'object' for col in column_names}
            df = dd.read_csv(
                file_path,
                sep='|',
                dtype=all_columns_dtype,
                names=column_names,
                header=None,  # No header row
                assume_missing=False,
                blocksize=None,
                low_memory=False,
                na_filter=False
            )
            
            # Map columns by position to our standard names
            column_mapping = {}
            for std_name, position in self.ORIGINATION_COLUMN_POSITIONS.items():
                if position < num_columns:
                    source_col = column_names[position]
                    # Map to standard column name
                    if std_name == 'ORIGINATION_DATE':
                        # Use FIRST_PAYMENT_DATE as proxy for ORIGINATION_DATE
                        column_mapping[source_col] = 'ORIGINATION_DATE'
                    else:
                        column_mapping[source_col] = std_name
            
            # Rename columns
            df = df.rename(columns=column_mapping)
            
            # Ensure LOAN_ID is string type for merging
            if 'LOAN_ID' in df.columns:
                df['LOAN_ID'] = df['LOAN_ID'].astype(str)
            
            # Select only the columns we need
            needed_cols = [col for col in self.ORIGINATION_COLUMNS if col in df.columns]
            
            if needed_cols:
                df = df[needed_cols]
            else:
                logger.warning("No expected columns found after mapping")
                empty_df = pd.DataFrame(columns=self.ORIGINATION_COLUMNS)
                return dd.from_pandas(empty_df, npartitions=1)
            
            # Add missing columns as None
            for col in self.ORIGINATION_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            
            # Reorder columns to match expected order
            df = df[self.ORIGINATION_COLUMNS]
            
            logger.info(f"Successfully loaded origination file: {file_path}")
            logger.debug(f"Columns loaded: {df.columns.tolist()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading origination file {file_path}: {e}")
            raise
    
    def _parse_origination_file_pandas(self, file_path: Path) -> pd.DataFrame:
        """
        Load origination file using chunked pandas.
        
        Files have 32 columns with no headers. Column positions are mapped directly.
        
        Args:
            file_path: Path to the origination file.
            
        Returns:
            Pandas DataFrame with selected columns.
        """
        try:
            logger.info(f"Loading origination file with chunked pandas: {file_path}")
            
            file_size = self._get_file_size(file_path)
            chunks = []
            
            # Read file with header=None (no headers)
            # Use generic column names for all 32 columns
            num_columns = 32
            column_names = [f'COL_{i}' for i in range(num_columns)]
            
            logger.info(f"Reading origination file with {num_columns} columns (no headers)")
            
            # Read file in chunks with progress bar
            all_columns_dtype = {col: 'object' for col in column_names}
            with tqdm(total=file_size, unit='B', unit_scale=True, desc="Reading file") as pbar:
                for chunk in pd.read_csv(
                    file_path,
                    sep='|',
                    chunksize=self.chunk_size,
                    dtype=all_columns_dtype,
                    names=column_names,
                    header=None,  # No header row
                    low_memory=False,
                    na_filter=False
                ):
                    # Map columns by position to our standard names
                    column_mapping = {}
                    for std_name, position in self.ORIGINATION_COLUMN_POSITIONS.items():
                        if position < num_columns:
                            source_col = column_names[position]
                            if std_name == 'ORIGINATION_DATE':
                                # Use FIRST_PAYMENT_DATE as proxy for ORIGINATION_DATE
                                column_mapping[source_col] = 'ORIGINATION_DATE'
                            else:
                                column_mapping[source_col] = std_name
                    
                    # Rename columns
                    chunk = chunk.rename(columns=column_mapping)
                    
                    # Ensure LOAN_ID is string type for merging
                    if 'LOAN_ID' in chunk.columns:
                        chunk['LOAN_ID'] = chunk['LOAN_ID'].astype(str)
                    
                    # Select only needed columns
                    needed_cols = [col for col in self.ORIGINATION_COLUMNS if col in chunk.columns]
                    
                    if needed_cols:
                        chunk = chunk[needed_cols]
                        
                        # Add missing columns as None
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
                return pd.DataFrame(columns=self.ORIGINATION_COLUMNS)
            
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
            
            # Check if file has header row
            has_header = self._has_header_row(file_path, sep='|')
            
            if has_header:
                # File has headers - read and map them
                logger.info("Performance file appears to have header row")
                file_columns = self._get_file_columns(file_path, sep='|')
                
                if not file_columns:
                    logger.error(f"Could not read column headers from {file_path}")
                    empty_df = pd.DataFrame(columns=self.PERFORMANCE_COLUMNS)
                    return dd.from_pandas(empty_df, npartitions=1)
                
                logger.info(f"Found {len(file_columns)} columns in file")
                
                # Map file columns to expected columns
                column_mapping = {}
                file_columns_upper = [col.upper() for col in file_columns]
                
                for expected_col in self.PERFORMANCE_COLUMNS:
                    expected_upper = expected_col.upper()
                    if expected_col in file_columns:
                        column_mapping[expected_col] = expected_col
                    elif expected_upper in file_columns_upper:
                        idx = file_columns_upper.index(expected_upper)
                        column_mapping[expected_col] = file_columns[idx]
                    else:
                        # Try partial matches
                        for file_col in file_columns:
                            file_col_upper = file_col.upper()
                            if expected_upper in file_col_upper or file_col_upper in expected_upper:
                                column_mapping[expected_col] = file_col
                                break
                
                # Read with headers
                all_columns_dtype = {col: 'object' for col in file_columns}
                df = dd.read_csv(
                    file_path,
                    sep='|',
                    dtype=all_columns_dtype,
                    header=0,
                    assume_missing=True,
                    blocksize=None,
                    low_memory=False
                )
                
                # Rename columns
                if column_mapping:
                    rename_dict = {v: k for k, v in column_mapping.items()}
                    df = df.rename(columns=rename_dict)
            else:
                # File has no headers - use exact column position mappings
                logger.info("Performance file has no header row - using exact column position mappings")
                
                # Read file with header=None (no headers)
                # Use generic column names for all 32 columns
                num_columns = 32
                column_names = [f'COL_{i}' for i in range(num_columns)]
                
                logger.info(f"Reading performance file with {num_columns} columns (no headers)")
                
                # Read all columns as object type to avoid type inference issues
                all_columns_dtype = {col: 'object' for col in column_names}
                df = dd.read_csv(
                    file_path,
                    sep='|',
                    dtype=all_columns_dtype,
                    names=column_names,
                    header=None,  # No header row
                    assume_missing=False,
                    blocksize=None,
                    low_memory=False,
                    na_filter=False
                )
                
                # Map columns by position to our standard names
                column_mapping = {}
                for std_name, position in self.PERFORMANCE_COLUMN_POSITIONS.items():
                    if position < num_columns:
                        source_col = column_names[position]
                        column_mapping[source_col] = std_name
                
                # Rename columns
                df = df.rename(columns=column_mapping)
                
                # Ensure LOAN_ID is string type for merging
                if 'LOAN_ID' in df.columns:
                    df['LOAN_ID'] = df['LOAN_ID'].astype(str)
                
                # Log sample LOAN_ID values for debugging
                try:
                    if 'LOAN_ID' in df.columns:
                        sample_loan_ids = df['LOAN_ID'].head(5).compute()
                        logger.debug(f"Sample performance LOAN_IDs: {sample_loan_ids.tolist()}")
                except Exception as e:
                    logger.debug(f"Could not sample performance LOAN_IDs: {e}")
            
            # Select only the columns we need
            available_cols = df.columns.tolist()
            needed_cols = [col for col in self.PERFORMANCE_COLUMNS if col in available_cols]
            
            if needed_cols:
                df = df[needed_cols]
            else:
                logger.warning("No expected columns found after reading")
                empty_df = pd.DataFrame(columns=self.PERFORMANCE_COLUMNS)
                return dd.from_pandas(empty_df, npartitions=1)
            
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
            
            # Check if file has header row
            has_header = self._has_header_row(file_path, sep='|')
            
            if has_header:
                # File has headers - read and map them
                logger.info("Performance file appears to have header row")
                file_columns = self._get_file_columns(file_path, sep='|')
                
                if not file_columns:
                    logger.error(f"Could not read column headers from {file_path}")
                    return pd.DataFrame(columns=self.PERFORMANCE_COLUMNS)
                
                # Map file columns to expected columns
                column_mapping = {}
                file_columns_upper = [col.upper() for col in file_columns]
                
                for expected_col in self.PERFORMANCE_COLUMNS:
                    expected_upper = expected_col.upper()
                    if expected_col in file_columns:
                        column_mapping[expected_col] = expected_col
                    elif expected_upper in file_columns_upper:
                        idx = file_columns_upper.index(expected_upper)
                        column_mapping[expected_col] = file_columns[idx]
                    else:
                        # Try partial matches
                        for file_col in file_columns:
                            file_col_upper = file_col.upper()
                            if expected_upper in file_col_upper or file_col_upper in expected_upper:
                                column_mapping[expected_col] = file_col
                                break
                
                if not column_mapping:
                    logger.warning(f"No expected columns found in {file_path}")
                    return pd.DataFrame(columns=self.PERFORMANCE_COLUMNS)
                
                logger.info(f"Matched {len(column_mapping)} out of {len(self.PERFORMANCE_COLUMNS)} expected columns")
                
                file_size = self._get_file_size(file_path)
                chunks = []
                
                # Read file in chunks with progress bar
                all_columns_dtype = {col: 'object' for col in file_columns}
                with tqdm(total=file_size, unit='B', unit_scale=True, desc="Reading file") as pbar:
                    for chunk in pd.read_csv(
                        file_path,
                        sep='|',
                        chunksize=self.chunk_size,
                        dtype=all_columns_dtype,
                        header=0,  # Use first row as header
                        low_memory=False
                    ):
                        # Rename columns to match expected names
                        rename_dict = {v: k for k, v in column_mapping.items()}
                        chunk = chunk.rename(columns=rename_dict)
            else:
                # File has no headers - use exact column position mappings
                logger.info("Performance file has no header row - using exact column position mappings")
                
                # Read file with header=None (no headers)
                # Use generic column names for all 32 columns
                num_columns = 32
                column_names = [f'COL_{i}' for i in range(num_columns)]
                
                logger.info(f"Reading performance file with {num_columns} columns (no headers)")
                
                file_size = self._get_file_size(file_path)
                chunks = []
                
                # Read file in chunks with progress bar
                all_columns_dtype = {col: 'object' for col in column_names}
                with tqdm(total=file_size, unit='B', unit_scale=True, desc="Reading file") as pbar:
                    for chunk in pd.read_csv(
                        file_path,
                        sep='|',
                        chunksize=self.chunk_size,
                        dtype=all_columns_dtype,
                        names=column_names,
                        header=None,  # No header row
                        low_memory=False,
                        na_filter=False
                    ):
                        # Map columns by position to our standard names
                        column_mapping = {}
                        for std_name, position in self.PERFORMANCE_COLUMN_POSITIONS.items():
                            if position < num_columns:
                                source_col = column_names[position]
                                column_mapping[source_col] = std_name
                        
                        # Rename columns
                        chunk = chunk.rename(columns=column_mapping)
                        
                        # Ensure LOAN_ID is string type for merging
                        if 'LOAN_ID' in chunk.columns:
                            chunk['LOAN_ID'] = chunk['LOAN_ID'].astype(str)
                        
                        # Select only needed columns
                        needed_cols = [col for col in self.PERFORMANCE_COLUMNS if col in chunk.columns]
                        
                        if needed_cols:
                            chunk = chunk[needed_cols]
                            
                            # Add missing columns as None (for columns we don't have positions for yet)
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
                return pd.DataFrame(columns=self.PERFORMANCE_COLUMNS)
            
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

