"""
Script to load Freddie Mac loan data and display comprehensive statistics.
"""

import pandas as pd
from pathlib import Path
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging
import logging

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def format_number(num):
    """Format number with commas."""
    if pd.isna(num):
        return "N/A"
    if isinstance(num, float):
        return f"{num:,.2f}"
    return f"{num:,}"


def format_percentage(num, total):
    """Format as percentage."""
    if total == 0 or pd.isna(num) or pd.isna(total):
        return "0.00%"
    return f"{(num / total * 100):.2f}%"


def print_section_header(title):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def print_subsection_header(title):
    """Print a formatted subsection header."""
    print(f"\n{title}")
    print("-" * 80)


def calculate_portfolio_overview(merged_df):
    """Calculate and display portfolio overview statistics."""
    print_section_header("PORTFOLIO OVERVIEW")
    
    # Total unique loans
    unique_loans = merged_df['LOAN_ID'].nunique()
    print(f"\nTotal Unique Loans: {format_number(unique_loans)}")
    
    # Total monthly records
    total_records = len(merged_df)
    print(f"Total Monthly Records: {format_number(total_records)}")
    
    # Date range
    if 'MONTHLY_REPORTING_PERIOD' in merged_df.columns:
        # Convert to datetime if possible (format: YYYYMM)
        try:
            merged_df['REPORTING_DATE'] = pd.to_datetime(
                merged_df['MONTHLY_REPORTING_PERIOD'].astype(str),
                format='%Y%m',
                errors='coerce'
            )
            min_date = merged_df['REPORTING_DATE'].min()
            max_date = merged_df['REPORTING_DATE'].max()
            if pd.notna(min_date) and pd.notna(max_date):
                print(f"Date Range: {min_date.strftime('%Y-%m')} to {max_date.strftime('%Y-%m')}")
            else:
                print(f"Date Range: {merged_df['MONTHLY_REPORTING_PERIOD'].min()} to {merged_df['MONTHLY_REPORTING_PERIOD'].max()}")
        except:
            print(f"Date Range: {merged_df['MONTHLY_REPORTING_PERIOD'].min()} to {merged_df['MONTHLY_REPORTING_PERIOD'].max()}")
    
    if 'ORIGINATION_DATE' in merged_df.columns:
        try:
            merged_df['ORIG_DATE'] = pd.to_datetime(
                merged_df['ORIGINATION_DATE'].astype(str),
                format='%Y%m',
                errors='coerce'
            )
            orig_min = merged_df['ORIG_DATE'].min()
            orig_max = merged_df['ORIG_DATE'].max()
            if pd.notna(orig_min) and pd.notna(orig_max):
                print(f"Origination Date Range: {orig_min.strftime('%Y-%m')} to {orig_max.strftime('%Y-%m')}")
        except:
            pass


def calculate_credit_quality(merged_df):
    """Calculate and display credit quality statistics."""
    print_section_header("CREDIT QUALITY")
    
    # Get unique loans for credit score stats (one score per loan)
    orig_df = merged_df.drop_duplicates(subset=['LOAN_ID'], keep='first').copy()
    
    if 'CREDIT_SCORE' in orig_df.columns:
        # Convert to numeric
        orig_df['CREDIT_SCORE'] = pd.to_numeric(orig_df['CREDIT_SCORE'], errors='coerce')
        
        # Average FICO score
        avg_fico = orig_df['CREDIT_SCORE'].mean()
        print(f"\nAverage FICO Score: {format_number(avg_fico)}")
        
        # FICO distribution
        print_subsection_header("FICO Score Distribution:")
        
        total_loans = len(orig_df[orig_df['CREDIT_SCORE'].notna()])
        
        buckets = [
            ("< 620", 0, 619),
            ("620 - 660", 620, 660),
            ("660 - 700", 660, 700),
            ("700 - 740", 700, 740),
            ("740+", 740, 9999)
        ]
        
        for label, min_val, max_val in buckets:
            if max_val == 9999:
                count = len(orig_df[(orig_df['CREDIT_SCORE'] >= min_val) & (orig_df['CREDIT_SCORE'].notna())])
            else:
                count = len(orig_df[(orig_df['CREDIT_SCORE'] >= min_val) & (orig_df['CREDIT_SCORE'] < max_val)])
            pct = format_percentage(count, total_loans)
            print(f"  {label:15s}: {format_number(count):>10s} loans ({pct})")
    else:
        print("\nCREDIT_SCORE column not found in data.")


def calculate_leverage_metrics(merged_df):
    """Calculate and display leverage metrics."""
    print_section_header("LEVERAGE METRICS")
    
    # Get unique loans for LTV/CLTV stats (one value per loan)
    orig_df = merged_df.drop_duplicates(subset=['LOAN_ID'], keep='first').copy()
    
    if 'ORIGINAL_LOAN_TO_VALUE' in orig_df.columns:
        # Convert to numeric
        orig_df['ORIGINAL_LOAN_TO_VALUE'] = pd.to_numeric(orig_df['ORIGINAL_LOAN_TO_VALUE'], errors='coerce')
        
        # Average LTV
        avg_ltv = orig_df['ORIGINAL_LOAN_TO_VALUE'].mean()
        print(f"\nAverage LTV: {format_number(avg_ltv)}%")
        
        # LTV distribution
        print_subsection_header("LTV Distribution:")
        
        total_loans = len(orig_df[orig_df['ORIGINAL_LOAN_TO_VALUE'].notna()])
        
        buckets = [
            ("< 80%", 0, 80),
            ("80% - 90%", 80, 90),
            ("90% - 95%", 90, 95),
            ("95% - 100%", 95, 100),
            ("> 100%", 100, 9999)
        ]
        
        for label, min_val, max_val in buckets:
            if max_val == 9999:
                count = len(orig_df[(orig_df['ORIGINAL_LOAN_TO_VALUE'] > min_val) & (orig_df['ORIGINAL_LOAN_TO_VALUE'].notna())])
            else:
                count = len(orig_df[(orig_df['ORIGINAL_LOAN_TO_VALUE'] >= min_val) & (orig_df['ORIGINAL_LOAN_TO_VALUE'] < max_val)])
            pct = format_percentage(count, total_loans)
            print(f"  {label:15s}: {format_number(count):>10s} loans ({pct})")
    
    if 'ORIGINAL_COMBINED_LOAN_TO_VALUE' in orig_df.columns:
        # Convert to numeric
        orig_df['ORIGINAL_COMBINED_LOAN_TO_VALUE'] = pd.to_numeric(orig_df['ORIGINAL_COMBINED_LOAN_TO_VALUE'], errors='coerce')
        
        # Average CLTV
        avg_cltv = orig_df['ORIGINAL_COMBINED_LOAN_TO_VALUE'].mean()
        print(f"\nAverage CLTV: {format_number(avg_cltv)}%")


def calculate_loan_characteristics(merged_df):
    """Calculate and display loan characteristics."""
    print_section_header("LOAN CHARACTERISTICS")
    
    # Get unique loans for loan-level stats
    orig_df = merged_df.drop_duplicates(subset=['LOAN_ID'], keep='first').copy()
    
    # Average interest rate
    if 'ORIGINAL_INTEREST_RATE' in orig_df.columns:
        orig_df['ORIGINAL_INTEREST_RATE'] = pd.to_numeric(orig_df['ORIGINAL_INTEREST_RATE'], errors='coerce')
        avg_rate = orig_df['ORIGINAL_INTEREST_RATE'].mean()
        print(f"\nAverage Interest Rate: {format_number(avg_rate)}%")
    
    # Average original loan amount (UPB)
    if 'ORIGINAL_UPB' in orig_df.columns:
        orig_df['ORIGINAL_UPB'] = pd.to_numeric(orig_df['ORIGINAL_UPB'], errors='coerce')
        avg_upb = orig_df['ORIGINAL_UPB'].mean()
        print(f"Average Original Loan Amount (UPB): ${format_number(avg_upb)}")
    
    # Average current balance
    if 'CURRENT_ACTUAL_UPB' in merged_df.columns:
        merged_df['CURRENT_ACTUAL_UPB'] = pd.to_numeric(merged_df['CURRENT_ACTUAL_UPB'], errors='coerce')
        # Use most recent balance for each loan
        latest_balances = merged_df.groupby('LOAN_ID')['CURRENT_ACTUAL_UPB'].last()
        avg_current = latest_balances.mean()
        print(f"Average Current Balance: ${format_number(avg_current)}")
    
    # Property type breakdown
    if 'PROPERTY_TYPE' in orig_df.columns:
        print_subsection_header("Property Type Breakdown:")
        prop_counts = orig_df['PROPERTY_TYPE'].value_counts()
        total = len(orig_df[orig_df['PROPERTY_TYPE'].notna()])
        for prop_type, count in prop_counts.items():
            pct = format_percentage(count, total)
            print(f"  {str(prop_type):10s}: {format_number(count):>10s} loans ({pct})")
    
    # Occupancy status breakdown
    if 'OCCUPANCY_STATUS' in orig_df.columns:
        print_subsection_header("Occupancy Status Breakdown:")
        occ_counts = orig_df['OCCUPANCY_STATUS'].value_counts()
        total = len(orig_df[orig_df['OCCUPANCY_STATUS'].notna()])
        for occ_status, count in occ_counts.items():
            pct = format_percentage(count, total)
            status_name = {
                'P': 'Primary Residence',
                'I': 'Investment Property',
                'S': 'Second Home'
            }.get(str(occ_status), str(occ_status))
            print(f"  {str(occ_status):2s} ({status_name:20s}): {format_number(count):>10s} loans ({pct})")
    
    # Loan purpose breakdown
    if 'LOAN_PURPOSE' in orig_df.columns:
        print_subsection_header("Loan Purpose Breakdown:")
        purpose_counts = orig_df['LOAN_PURPOSE'].value_counts()
        total = len(orig_df[orig_df['LOAN_PURPOSE'].notna()])
        for purpose, count in purpose_counts.items():
            pct = format_percentage(count, total)
            purpose_name = {
                'P': 'Purchase',
                'C': 'Cash-out Refinance',
                'N': 'No Cash-out Refinance'
            }.get(str(purpose), str(purpose))
            print(f"  {str(purpose):2s} ({purpose_name:25s}): {format_number(count):>10s} loans ({pct})")


def calculate_performance_metrics(merged_df):
    """Calculate and display performance metrics."""
    print_section_header("PERFORMANCE METRICS")
    
    if 'CURRENT_LOAN_DELINQUENCY_STATUS' in merged_df.columns:
        # Convert to numeric
        merged_df['CURRENT_LOAN_DELINQUENCY_STATUS'] = pd.to_numeric(
            merged_df['CURRENT_LOAN_DELINQUENCY_STATUS'],
            errors='coerce'
        )
        
        # Use most recent status for each loan
        latest_status = merged_df.groupby('LOAN_ID')['CURRENT_LOAN_DELINQUENCY_STATUS'].last()
        
        print_subsection_header("Delinquency Status Breakdown (Most Recent Status):")
        
        total_loans = len(latest_status[latest_status.notna()])
        
        # Current (0)
        current_count = len(latest_status[latest_status == 0])
        print(f"  Current (0):                    {format_number(current_count):>10s} loans ({format_percentage(current_count, total_loans)})")
        
        # 30 days (1)
        days30_count = len(latest_status[latest_status == 1])
        print(f"  30 days delinquent (1):         {format_number(days30_count):>10s} loans ({format_percentage(days30_count, total_loans)})")
        
        # 60 days (2)
        days60_count = len(latest_status[latest_status == 2])
        print(f"  60 days delinquent (2):         {format_number(days60_count):>10s} loans ({format_percentage(days60_count, total_loans)})")
        
        # 90+ days (3+)
        days90plus_count = len(latest_status[latest_status >= 3])
        print(f"  90+ days delinquent (3+):       {format_number(days90plus_count):>10s} loans ({format_percentage(days90plus_count, total_loans)})")
        
        # Delinquency rate (% of loans 90+ days delinquent)
        print(f"\nDelinquency Rate (90+ days):     {format_percentage(days90plus_count, total_loans)}")
    else:
        print("\nCURRENT_LOAN_DELINQUENCY_STATUS column not found in data.")


def show_sample_loans(merged_df):
    """Display sample loans with all details."""
    print_section_header("SAMPLE LOANS")
    
    # Get unique loans
    orig_df = merged_df.drop_duplicates(subset=['LOAN_ID'], keep='first').copy()
    
    # Select 5 sample loans
    sample_loans = orig_df.head(5)
    
    # Display columns of interest
    display_cols = [
        'LOAN_ID', 'CREDIT_SCORE', 'ORIGINAL_LOAN_TO_VALUE', 
        'ORIGINAL_COMBINED_LOAN_TO_VALUE', 'ORIGINAL_DEBT_TO_INCOME_RATIO',
        'ORIGINAL_INTEREST_RATE', 'ORIGINAL_UPB', 'PROPERTY_TYPE',
        'OCCUPANCY_STATUS', 'LOAN_PURPOSE', 'ORIGINATION_DATE'
    ]
    
    # Filter to available columns
    available_cols = [col for col in display_cols if col in sample_loans.columns]
    
    print("\nShowing 5 sample loans with key characteristics:\n")
    print(sample_loans[available_cols].to_string(index=False))


def main():
    """Main function to load data and display statistics."""
    print("="*80)
    print("  FREDDIE MAC LOAN DATA STATISTICS")
    print("="*80)
    
    # File paths (same as example_usage.py)
    orig_file = Path("data/raw/sample_orig_2023.txt")
    perf_file = Path("data/raw/sample_svcg_2023.txt")
    
    # Load data using pandas (not Dask)
    logger.info("Loading origination file...")
    loader = FreddieMacLoader(use_dask=False)
    orig_df = loader.load_origination_file(orig_file, compute=True)
    
    logger.info("Loading performance file...")
    perf_df = loader.load_performance_file(perf_file, compute=True)
    
    # Merge data
    logger.info("Merging data...")
    merger = FreddieMacMerger(loader=loader)
    merged_df = merger.merge_loan_data(orig_df, perf_df, how='inner', compute=True)
    
    logger.info(f"Merged dataset contains {len(merged_df)} rows")
    
    # Display statistics
    calculate_portfolio_overview(merged_df)
    calculate_credit_quality(merged_df)
    calculate_leverage_metrics(merged_df)
    calculate_loan_characteristics(merged_df)
    calculate_performance_metrics(merged_df)
    show_sample_loans(merged_df)
    
    print("\n" + "="*80)
    print("  END OF REPORT")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

