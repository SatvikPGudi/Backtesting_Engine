"""
Load and analyze the full 2007 crisis dataset (all four quarters).

Steps:
1. Load all 2007 origination files (Q1-Q4) with the FreddieMacLoader (pandas).
2. Load all 2007 performance files (Q1-Q4) with the same loader.
3. Combine into single 2007 origination and performance DataFrames.
4. Merge on LOAN_ID.
5. Display portfolio statistics (similar to show_results.py).
"""

import logging
from pathlib import Path
import pandas as pd

from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging


ORIG_FILES_2007 = [
    Path("data/raw/historical_data_2007Q1.txt"),
    Path("data/raw/historical_data_2007Q2.txt"),
    Path("data/raw/historical_data_2007Q3.txt"),
    Path("data/raw/historical_data_2007Q4.txt"),
]

PERF_FILES_2007 = [
    Path("data/raw/historical_data_time_2007Q1.txt"),
    Path("data/raw/historical_data_time_2007Q2.txt"),
    Path("data/raw/historical_data_time_2007Q3.txt"),
    Path("data/raw/historical_data_time_2007Q4.txt"),
]


def load_and_concat(loader: FreddieMacLoader, files: list, kind: str) -> pd.DataFrame:
    """Load multiple quarterly files and concatenate."""
    frames = []
    for fp in files:
        if not fp.exists():
            logging.warning(f"{kind} file not found: {fp}")
            continue
        logging.info(f"Loading {kind} file: {fp}")
        df = loader.load_origination_file(fp, compute=True) if kind == "origination" else loader.load_performance_file(fp, compute=True)
        frames.append(df)
    if not frames:
        logging.error(f"No {kind} files loaded. Aborting.")
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    logging.info(f"Combined {kind} shape: {combined.shape}")
    return combined


def coerce_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Coerce selected columns to numeric."""
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def print_stats(merged: pd.DataFrame) -> None:
    """Print summary statistics similar to show_results.py."""
    if merged.empty:
        logging.warning("Merged DataFrame is empty; no stats to display.")
        return

    total_loans = merged["LOAN_ID"].nunique() if "LOAN_ID" in merged.columns else len(merged)
    avg_fico = merged["CREDIT_SCORE"].mean() if "CREDIT_SCORE" in merged.columns else float("nan")
    avg_ltv = merged["ORIGINAL_LOAN_TO_VALUE"].mean() if "ORIGINAL_LOAN_TO_VALUE" in merged.columns else float("nan")
    avg_cltv = merged["ORIGINAL_COMBINED_LOAN_TO_VALUE"].mean() if "ORIGINAL_COMBINED_LOAN_TO_VALUE" in merged.columns else float("nan")

    print("\n=== 2007 Crisis Portfolio (All Quarters) ===")
    print(f"Total loans: {total_loans:,}")
    print(f"Average FICO: {avg_fico:.2f}" if pd.notnull(avg_fico) else "Average FICO: N/A")
    print(f"Average LTV: {avg_ltv:.2f}" if pd.notnull(avg_ltv) else "Average LTV: N/A")
    print(f"Average CLTV: {avg_cltv:.2f}" if pd.notnull(avg_cltv) else "Average CLTV: N/A")

    if "PROPERTY_TYPE" in merged.columns:
        print("\nProperty type distribution:")
        print(merged["PROPERTY_TYPE"].value_counts(dropna=False).head(10))

    if "CURRENT_LOAN_DELINQUENCY_STATUS" in merged.columns:
        print("\nDelinquency status distribution:")
        print(merged["CURRENT_LOAN_DELINQUENCY_STATUS"].value_counts(dropna=False).head(10))
        try:
            merged["DELINQ_NUM"] = pd.to_numeric(merged["CURRENT_LOAN_DELINQUENCY_STATUS"], errors="coerce")
            delinquency_rate_90p = (merged["DELINQ_NUM"] >= 3).mean() * 100
            print(f"90+ DPD rate: {delinquency_rate_90p:.2f}%")
        except Exception:
            pass


def main():
    setup_logging(level=logging.INFO)
    logger = logging.getLogger(__name__)

    loader = FreddieMacLoader(use_dask=False)
    merger = FreddieMacMerger(loader=loader, use_dask=False)

    # Load and combine quarters
    orig_df = load_and_concat(loader, ORIG_FILES_2007, kind="origination")
    perf_df = load_and_concat(loader, PERF_FILES_2007, kind="performance")

    # Coerce numeric for key fields
    orig_df = coerce_numeric(
        orig_df,
        [
            "CREDIT_SCORE",
            "ORIGINAL_LOAN_TO_VALUE",
            "ORIGINAL_COMBINED_LOAN_TO_VALUE",
            "ORIGINAL_DEBT_TO_INCOME_RATIO",
            "ORIGINAL_UPB",
            "ORIGINAL_INTEREST_RATE",
        ],
    )
    perf_df = coerce_numeric(perf_df, ["CURRENT_ACTUAL_UPB", "CURRENT_LOAN_DELINQUENCY_STATUS"])

    if orig_df.empty or perf_df.empty:
        logger.error("Cannot merge because one of the datasets is empty.")
        return

    # Merge
    merged = merger.merge_loan_data(orig_df, perf_df, how="inner", compute=False)
    # If merger returns dask (unlikely with pandas input), compute
    if hasattr(merged, "compute"):
        merged = merged.compute()

    print_stats(merged)


if __name__ == "__main__":
    main()

