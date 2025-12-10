# Mortgage Loan Backtesting Engine

A Python project for stress testing mortgage loan portfolios against housing bubble scenarios using Freddie Mac Single-Family Loan-Level Dataset files.

## Features

- **Efficient Data Loading**: Handles large pipe-delimited files (5-15GB each) using Dask or chunked pandas
- **Memory Efficient**: Processes data in chunks to minimize memory usage
- **Progress Tracking**: Built-in progress bars for large file processing
- **Error Handling**: Comprehensive error handling and logging
- **Data Merging**: Efficiently joins origination and performance data on LOAN_ID

## Project Structure

```
Backtesting_Engine/
├── src/
│   └── data_pipeline/
│       ├── __init__.py
│       ├── loader.py      # Efficient file loading with Dask/pandas
│       ├── merger.py      # Joining origination and performance data
│       └── config.py      # Logging configuration
├── requirements.txt
└── README.md
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Example

```python
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging

# Set up logging
setup_logging(level=logging.INFO)

# Initialize loader (using Dask for large files)
loader = FreddieMacLoader(use_dask=True)

# Load origination file
orig_df = loader.load_origination_file('sample_orig_2020.txt', compute=False)

# Load performance file
perf_df = loader.load_performance_file('sample_svcg_2020.txt', compute=False)

# Merge data
merger = FreddieMacMerger(loader=loader)
merged_df = merger.merge_loan_data(orig_df, perf_df, how='inner', compute=True)
```

### Using Chunked Pandas

```python
# For smaller files or when Dask is not available
loader = FreddieMacLoader(use_dask=False, chunk_size=100000)
orig_df = loader.load_origination_file('sample_orig_2020.txt')
perf_df = loader.load_performance_file('sample_svcg_2020.txt')
```

### Loading Multiple Years

```python
# Load multiple years of data
orig_files = ['sample_orig_2019.txt', 'sample_orig_2020.txt', 'sample_orig_2021.txt']
perf_files = ['sample_svcg_2019.txt', 'sample_svcg_2020.txt', 'sample_svcg_2021.txt']

merger = FreddieMacMerger()
merged_df = merger.merge_multiple_years(
    origination_files=orig_files,
    performance_files=perf_files,
    how='inner',
    compute=True
)
```

### Get Loan Timeline

```python
# Get complete timeline for a specific loan
loan_timeline = merger.get_loan_timeline(merged_df, loan_id='123456789', compute=True)
```

### Aggregate Performance Metrics

```python
# Aggregate performance metrics by loan
metrics = merger.aggregate_performance_metrics(merged_df, compute=True)
```

## Data Columns

### Origination Files (sample_orig_YEAR.txt)
- `LOAN_ID`: Unique loan identifier
- `CREDIT_SCORE`: Borrower credit score
- `ORIGINAL_LOAN_TO_VALUE`: Original LTV ratio
- `ORIGINAL_DEBT_TO_INCOME_RATIO`: Original DTI ratio
- `ORIGINAL_INTEREST_RATE`: Original interest rate
- `ORIGINAL_UPB`: Original unpaid principal balance
- `PROPERTY_TYPE`: Type of property
- `OCCUPANCY_STATUS`: Occupancy status
- `LOAN_PURPOSE`: Purpose of the loan
- `ORIGINATION_DATE`: Date of loan origination

### Performance Files (sample_svcg_YEAR.txt)
- `LOAN_ID`: Unique loan identifier
- `MONTHLY_REPORTING_PERIOD`: Reporting period date
- `CURRENT_ACTUAL_UPB`: Current unpaid principal balance
- `CURRENT_LOAN_DELINQUENCY_STATUS`: Current delinquency status
- `ZERO_BALANCE_CODE`: Code indicating why balance is zero
- `FORECLOSURE_DATE`: Date of foreclosure (if applicable)
- `MODIFICATION_FLAG`: Flag indicating loan modification

## Performance Considerations

- **Dask**: Recommended for files > 1GB. Uses lazy evaluation and can distribute computation across multiple cores.
- **Chunked Pandas**: Good for smaller files or when Dask is not available. Processes data in configurable chunks.
- **Memory Usage**: Both approaches minimize memory usage by processing data in chunks rather than loading entire files.

## Logging

The pipeline includes comprehensive logging. Set up logging with:

```python
from src.data_pipeline.config import setup_logging
import logging

setup_logging(level=logging.INFO, log_file='pipeline.log')
```

## Error Handling

All functions include error handling and will log errors appropriately. File not found errors, missing columns, and merge failures are all handled gracefully.

## License

This project is for educational and research purposes.

