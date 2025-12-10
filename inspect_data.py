"""
Script to inspect the actual structure of Freddie Mac data files.
This helps us understand the column positions and data format before mapping.
"""

import pandas as pd
from pathlib import Path

def inspect_file(file_path: Path, file_name: str, max_rows: int = 3):
    """Inspect a file and print its structure."""
    print(f"\n{'='*80}")
    print(f"Inspecting: {file_name}")
    print(f"File path: {file_path}")
    print(f"{'='*80}")
    
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return
    
    # Read first few rows with header=None to see raw data
    print(f"\nReading first {max_rows} rows with header=None...")
    df = pd.read_csv(
        file_path,
        sep='|',
        header=None,
        nrows=max_rows,
        dtype=str,  # Read everything as string to preserve format
        low_memory=False
    )
    
    # Print file shape
    print(f"\nFile Shape: {df.shape[0]} rows (shown), {df.shape[1]} columns (total)")
    
    # Print column indices
    print(f"\nColumn Indices: {list(range(df.shape[1]))}")
    
    # Print first row (all columns)
    print(f"\nFirst Row (all {df.shape[1]} columns):")
    print("-" * 80)
    for i in range(df.shape[1]):
        value = df.iloc[0, i]
        # Truncate long values for display
        display_value = str(value)[:50] if pd.notna(value) else 'NaN'
        print(f"  Column {i:2d}: {display_value}")
    
    # Print all rows (first few columns for readability)
    print(f"\nFirst {max_rows} Rows (first 10 columns):")
    print("-" * 80)
    cols_to_show = min(10, df.shape[1])
    for row_idx in range(df.shape[0]):
        print(f"\nRow {row_idx}:")
        for col_idx in range(cols_to_show):
            value = df.iloc[row_idx, col_idx]
            display_value = str(value)[:30] if pd.notna(value) else 'NaN'
            print(f"  Col {col_idx:2d}: {display_value}")
    
    if df.shape[1] > cols_to_show:
        print(f"\n  ... ({df.shape[1] - cols_to_show} more columns)")
    
    # Try to identify LOAN_ID column (looks like 'F23Q10000001' format)
    print(f"\nSearching for LOAN_ID pattern (format like 'F23Q10000001'):")
    print("-" * 80)
    for col_idx in range(df.shape[1]):
        col_data = df.iloc[:, col_idx].astype(str)
        # Check if values match LOAN_ID pattern (starts with letter, contains Q, has numbers)
        matches_pattern = col_data.str.match(r'^[A-Z]\d{2}Q\d+$', na=False).any()
        if matches_pattern:
            sample_values = col_data.head(3).tolist()
            print(f"  Column {col_idx} might be LOAN_ID: {sample_values}")
    
    # Try to identify numeric columns that might be FICO, LTV, DTI, etc.
    print(f"\nIdentifying numeric columns:")
    print("-" * 80)
    for col_idx in range(min(15, df.shape[1])):  # Check first 15 columns
        col_data = df.iloc[:, col_idx]
        # Try to convert to numeric
        numeric_data = pd.to_numeric(col_data, errors='coerce')
        non_null_numeric = numeric_data.notna().sum()
        if non_null_numeric > 0:
            avg_value = numeric_data.mean()
            min_value = numeric_data.min()
            max_value = numeric_data.max()
            print(f"  Column {col_idx}: {non_null_numeric}/{len(col_data)} numeric values, "
                  f"range: {min_value:.2f} to {max_value:.2f}, avg: {avg_value:.2f}")
    
    return df


def main():
    """Main function to inspect both files."""
    print("="*80)
    print("Freddie Mac Data File Inspector")
    print("="*80)
    
    # File paths
    orig_file = Path("data/raw/sample_orig_2023.txt")
    perf_file = Path("data/raw/sample_svcg_2023.txt")
    
    # Inspect origination file
    orig_df = inspect_file(orig_file, "Origination File (sample_orig_2023.txt)")
    
    # Inspect performance file
    perf_df = inspect_file(perf_file, "Performance File (sample_svcg_2023.txt)")
    
    # Compare LOAN_ID columns if found
    print(f"\n{'='*80}")
    print("Comparison Summary")
    print(f"{'='*80}")
    
    if orig_df is not None and perf_df is not None:
        print(f"\nOrigination file: {orig_df.shape[1]} columns")
        print(f"Performance file: {perf_df.shape[1]} columns")
        
        # Try to find LOAN_ID in both
        print("\nLooking for matching LOAN_ID values between files...")
        for orig_col in range(orig_df.shape[1]):
            orig_values = set(orig_df.iloc[:, orig_col].astype(str).dropna().unique())
            for perf_col in range(perf_df.shape[1]):
                perf_values = set(perf_df.iloc[:, perf_col].astype(str).dropna().unique())
                overlap = orig_values.intersection(perf_values)
                if len(overlap) > 0 and len(overlap) < len(orig_values) and len(overlap) < len(perf_values):
                    # Some overlap but not all - might be LOAN_ID
                    print(f"  Potential match: Origination column {orig_col} <-> Performance column {perf_col}")
                    print(f"    Overlap: {len(overlap)} values")
                    print(f"    Sample overlapping values: {list(overlap)[:5]}")


if __name__ == "__main__":
    main()

