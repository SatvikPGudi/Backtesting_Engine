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
│   ├── data_pipeline/
│   │   ├── __init__.py
│   │   ├── loader.py      # Efficient file loading with Dask/pandas
│   │   ├── merger.py      # Joining origination and performance data
│   │   └── config.py      # Logging configuration
│   ├── economic/
│   │   ├── __init__.py
│   │   └── fred_fetcher.py  # FRED economic indicators fetcher
│   ├── models/
│   │   ├── __init__.py
│   │   ├── default_model.py  # Default prediction models
│   │   └── lgd_model.py      # Loss Given Default models
│   ├── backtester/
│   │   ├── __init__.py
│   │   └── engine.py         # Main backtesting engine
│   └── analysis/
│       ├── __init__.py
│       └── visualizer.py     # Visualization and PDF reporting
├── example_usage.py        # Example script for loan data
├── example_economic_data.py # Example script for economic data
├── example_default_model.py # Example script for default models
├── example_lgd_model.py    # Example script for LGD models
├── example_backtesting.py  # Example script for backtesting engine
├── example_visualization.py # Example script for visualization and reporting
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

## Economic Indicators (FRED Integration)

The project includes integration with FRED (Federal Reserve Economic Data) API to fetch economic indicators relevant to mortgage loan backtesting.

### Setup FRED API

1. Get a free API key from [FRED API Key](https://fred.stlouisfed.org/docs/api/api_key.html)
2. Set it as an environment variable:
   ```bash
   # Linux/Mac
   export FRED_API_KEY='your_key_here'
   
   # Windows
   set FRED_API_KEY=your_key_here
   ```

### Available Indicators

- **MORTGAGE30US**: 30-Year Fixed Rate Mortgage Average
- **CSUSHPISA**: S&P/Case-Shiller U.S. National Home Price Index
- **UNRATE**: Unemployment Rate
- **GDP**: Gross Domestic Product
- **HOUST**: Housing Starts

### Usage Example

```python
from src.economic.fred_fetcher import FREDFetcher, BubbleIndicatorCalculator
from src.data_pipeline.config import setup_logging
import logging

setup_logging(level=logging.INFO)

# Initialize fetcher
fetcher = FREDFetcher()  # Uses FRED_API_KEY env variable

# Fetch all indicators (2005-2025 to cover housing bubble)
economic_data = fetcher.fetch_all_indicators(
    start_date='2005-01-01',
    end_date='2025-12-31'
)

# Interpolate missing data
economic_data = fetcher.interpolate_missing_data(economic_data, method='time')

# Save to CSV
fetcher.save_to_csv(economic_data, 'data/economic/fred_indicators.csv')

# Calculate bubble indicators
calculator = BubbleIndicatorCalculator(economic_data)
bubble_indicators = calculator.get_bubble_warning_indicators(
    yoy_threshold=10.0,      # Flag if YoY growth > 10%
    deviation_threshold=20.0  # Flag if deviation from trend > 20%
)

# Merge with loan data
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger

loader = FreddieMacLoader(use_dask=False)
merger = FreddieMacMerger(loader=loader, use_dask=False)
merged_loans = merger.merge_from_files('sample_orig_2020.txt', 'sample_svcg_2020.txt')

# Add economic indicators to loans
loans_with_economics = fetcher.merge_with_loan_data(
    loan_df=merged_loans,
    economic_df=economic_data,
    loan_date_column='ORIGINATION_DATE',
    merge_method='nearest'
)
```

### Bubble Warning Indicators

The `BubbleIndicatorCalculator` class provides several bubble warning indicators:

1. **Year-over-Year HPI Growth**: Tracks annual home price appreciation rates
2. **HPI Trend Deviation**: Measures how far current prices deviate from long-term trends
3. **Price-to-Income Ratio**: Tracks affordability metrics (uses GDP as proxy)

Run `python example_economic_data.py` for a complete example.

## Default Prediction Models

The project includes ML-based default prediction models trained on historical 2006-2008 crisis data.

### Features

- **Loan Risk Segmentation**: Categorizes loans by FICO, LTV, DTI, property type, and occupancy
- **Historical Default Rate Calculation**: Computes default rates by segment and vintage
- **ML-Based Prediction**: XGBoost and Logistic Regression models for default probability
- **Model Evaluation**: AUC, precision, recall, F1 score, and cross-validation
- **Feature Importance**: Analyzes which factors drive default risk

### Usage Example

```python
from src.models.default_model import (
    LoanRiskSegmenter,
    DefaultRateCalculator,
    DefaultPredictor
)
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger

# Load and segment loans
loader = FreddieMacLoader(use_dask=False)
merger = FreddieMacMerger(loader=loader, use_dask=False)
merged_loans = merger.merge_from_files('sample_orig_2006.txt', 'sample_svcg_2006.txt')

segmenter = LoanRiskSegmenter()
segmented_loans = segmenter.segment_loans(merged_loans)

# Calculate historical default rates
calculator = DefaultRateCalculator()
default_rates = calculator.calculate_default_rates(
    loan_df=segmented_loans,
    performance_df=performance_data,
    months=[12, 24, 36]
)

# Train prediction model
predictor = DefaultPredictor(model_type='xgboost')
metrics = predictor.train(
    loan_df=segmented_loans,
    default_labels=default_labels,
    test_size=0.2
)

# Make predictions
default_probs = predictor.predict_proba(loan_df=new_loans)

# Save/load model
predictor.save_model('models/default_predictor.pkl')
predictor.load_model('models/default_predictor.pkl')
```

### Model Classes

1. **LoanRiskSegmenter**: Segments loans into risk buckets
   - FICO buckets: <620, 620-660, 660-700, 700-740, 740+
   - LTV buckets: <80%, 80-90%, 90-95%, 95-100%, >100%
   - DTI buckets: <36%, 36-43%, 43-50%, >50%

2. **DefaultRateCalculator**: Calculates historical default rates
   - Identifies defaults (90+ days delinquent or foreclosure)
   - Computes cumulative default rates over 12, 24, 36 months
   - Tracks by origination vintage and risk segment

3. **DefaultPredictor**: ML-based default probability prediction
   - Supports XGBoost and Logistic Regression
   - Includes economic indicators as features (optional)
   - Cross-validation and comprehensive evaluation metrics

Run `python example_default_model.py` for a complete example.

## Loss Given Default (LGD) Models

The project includes LGD models to calculate and predict loss severity when loans default.

### Features

- **Historical LGD Calculation**: Extracts actual losses from foreclosure data
- **LGD Analysis**: Analyzes losses by LTV, property type, location, and time period
- **LGD Prediction**: ML models (XGBoost, Random Forest, Linear Regression) to predict future losses
- **Expected Loss Calculation**: Combines PD × LGD × EAD for portfolio loss projections
- **HPI Integration**: Accounts for property price declines affecting recovery

### Usage Example

```python
from src.models.lgd_model import (
    LGDCalculator,
    LGDPredictor,
    ExpectedLossCalculator
)

# Calculate historical LGD from defaults
lgd_calc = LGDCalculator()
lgd_data = lgd_calc.calculate_lgd(
    default_df=defaulted_loans,
    unpaid_balance_col='CURRENT_ACTUAL_UPB'
)

# Analyze LGD by factors
lgd_analysis = lgd_calc.analyze_lgd_by_factors(
    lgd_df=lgd_data,
    ltv_col='ORIGINAL_LOAN_TO_VALUE',
    property_type_col='PROPERTY_TYPE'
)

# Train LGD prediction model
lgd_predictor = LGDPredictor(model_type='xgboost')
metrics = lgd_predictor.train(
    loan_df=training_data,
    lgd_labels=lgd_data['lgd'],
    hpi_change=-20.0,  # 20% price decline
    test_size=0.2
)

# Predict LGD for new loans
predicted_lgd = lgd_predictor.predict(
    loan_df=new_loans,
    hpi_change=-20.0
)

# Calculate Expected Loss (PD × LGD × EAD)
el_calc = ExpectedLossCalculator()
el_results = el_calc.calculate_expected_loss(
    loan_df=loans,
    pd_values=pd_predictions,
    lgd_values=lgd_predictions,
    ead_col='ORIGINAL_UPB'
)
```

### Model Classes

1. **LGDCalculator**: Calculates actual losses from historical defaults
   - Extracts net sales proceeds, MI recoveries, expenses
   - Calculates LGD = (Unpaid Balance - Recoveries - Proceeds + Expenses) / Unpaid Balance
   - Analyzes LGD by LTV, property type, location, time period
   - Calculates current LTV using HPI changes

2. **LGDPredictor**: ML model to predict LGD
   - Supports XGBoost, Random Forest, and Linear Regression
   - Features: LTV, FICO, DTI, property type, HPI changes
   - Accounts for property price declines in bubble scenarios
   - Model evaluation: RMSE, MAE, R²

3. **ExpectedLossCalculator**: Combines PD × LGD × EAD
   - Calculates Expected Loss per loan: EL = PD × LGD × EAD
   - Portfolio-level EL aggregation
   - EL by risk segments

Run `python example_lgd_model.py` for a complete example.

## Backtesting Engine

The project includes a comprehensive backtesting engine for stress testing mortgage loan portfolios under various economic scenarios.

### Features

- **Stress Scenarios**: Pre-built scenarios (Moderate Correction, Severe Crisis, Regional Bubble) plus custom scenario builder
- **Portfolio Stress Testing**: Applies price shocks, recalculates LTV, predicts defaults and losses
- **Historical Comparison**: Compares current portfolio to 2008 crisis performance
- **Portfolio Analysis**: Generates comprehensive reports with loss projections by scenario
- **Export Capabilities**: Exports results to CSV/JSON

### Pre-built Scenarios

1. **Moderate Correction**:
   - Home prices drop 20% over 18 months
   - Unemployment rises to 6%
   - Interest rates increase 1.5%

2. **Severe Crisis (2008-style)**:
   - Home prices drop 35% over 24 months
   - Unemployment rises to 9%
   - Interest rates increase 2%
   - Credit tightening (no refinancing)

3. **Regional Bubble**:
   - Selected MSAs drop 40-50%
   - National average down 15%
   - Unemployment varies by region

### Usage Example

```python
from src.backtester.engine import (
    BacktestEngine,
    ScenarioBuilder,
    HistoricalComparison,
    PortfolioAnalyzer
)
from src.models.default_model import DefaultPredictor
from src.models.lgd_model import LGDPredictor

# Load portfolio and models
portfolio = load_portfolio('portfolio_2024.txt')
pd_predictor = DefaultPredictor()
pd_predictor.load_model('models/default_predictor_xgb.pkl')
lgd_predictor = LGDPredictor()
lgd_predictor.load_model('models/lgd_predictor_xgb.pkl')

# Initialize backtesting engine
engine = BacktestEngine(
    pd_predictor=pd_predictor,
    lgd_predictor=lgd_predictor
)

# Run stress scenarios
scenarios = [
    ScenarioBuilder.moderate_correction(),
    ScenarioBuilder.severe_crisis()
]
stress_results = engine.run_multiple_scenarios(portfolio, scenarios)

# Compare to 2007 crisis
historical = HistoricalComparison()
crisis_metrics = historical.calculate_peak_loss_rates(
    historical_loans=loans_2007,
    performance_data=perf_2007
)

# Generate reports
analyzer = PortfolioAnalyzer()
summary = analyzer.generate_summary_report(stress_results, portfolio)
analyzer.export_results(stress_results, 'results/', format='csv')
```

### Engine Components

1. **StressScenario**: Defines economic parameters for stress tests
   - HPI decline percentage and duration
   - Unemployment rate
   - Interest rate changes
   - Credit tightening flags
   - Regional variations

2. **BacktestEngine**: Main engine for running stress tests
   - Calculates stressed LTV after price shocks
   - Predicts default probability under stress
   - Estimates LGD accounting for lower recoveries
   - Computes Expected Loss (PD × LGD × EAD)
   - Aggregates metrics by risk segment

3. **HistoricalComparison**: Compares to 2008 crisis
   - Analyzes how similar loans performed in 2008
   - Calculates peak default and loss rates
   - Compares current portfolio to 2007 vintage
   - Tracks time to recovery

4. **PortfolioAnalyzer**: Generates reports and analysis
   - Portfolio loss projections by scenario
   - Underwater loan analysis (LTV > 100%)
   - Loss distribution by risk segment
   - Comparison to historical crisis losses
   - Export to CSV/JSON

Run `python example_backtesting.py` for a complete example.

## Visualization and Reporting

The project includes comprehensive visualization and PDF reporting capabilities for analysis results.

### Features

- **Risk Distribution Charts**: Compare FICO, LTV, and DTI distributions between 2007 and 2024 portfolios
- **Time Series Analysis**: Cumulative default rates, economic indicators timeline
- **Scenario Analysis**: Waterfall charts, heatmaps, loss breakdowns by segment
- **Comparison Charts**: Portfolio metrics, bubble indicators
- **PDF Reports**: Multi-page reports with executive summary, methodology, results, and recommendations

### Usage Example

```python
from src.analysis.visualizer import ChartBuilder, ReportGenerator

# Initialize chart builder
chart_builder = ChartBuilder(output_dir="outputs/visualizations")

# Create risk distribution charts
fig_fico = chart_builder.plot_fico_distribution_comparison(
    portfolio_2007, portfolio_2024
)
chart_builder.save_chart(fig_fico, "fico_distribution_comparison")

# Create scenario analysis charts
fig_waterfall = chart_builder.plot_waterfall_losses(stress_results)
chart_builder.save_chart(fig_waterfall, "waterfall_losses")

# Generate PDF report
report_gen = ReportGenerator(output_dir="outputs/reports")
report_path = report_gen.generate_report(
    chart_builder=chart_builder,
    portfolio_data=portfolio_info,
    stress_results=stress_results,
    filename="portfolio_stress_test_report"
)
```

### Chart Types

1. **Risk Distribution Charts**:
   - FICO score distribution: 2007 vs 2024 (side-by-side histograms)
   - LTV distribution: 2007 vs 2024 (side-by-side histograms)
   - DTI distribution: 2007 vs 2024 (side-by-side histograms)

2. **Time Series Charts**:
   - Cumulative default rates by vintage year
   - Economic indicators timeline with crisis periods marked
   - Default rates over loan age

3. **Scenario Analysis Charts**:
   - Waterfall chart: portfolio losses by scenario
   - Heatmap: loss rates by FICO×LTV segment
   - Bar charts: expected vs stressed default rates
   - Stacked bar: loss breakdown by risk segment

4. **Comparison Charts**:
   - 2007 vs 2024 portfolio comparison
   - Bubble indicators over time with warning zones

### PDF Reports

The `ReportGenerator` class creates comprehensive multi-page PDF reports including:

- **Executive Summary**: Key findings, loss projections, historical comparison
- **Methodology**: Data sources, model descriptions, scenario definitions
- **Results**: Embedded charts and tables with key metrics
- **Recommendations**: High-risk loan identification, mitigation strategies

All charts are saved as high-quality images (300 DPI) in PNG and PDF formats.

Run `python example_visualization.py` for a complete example.

## License

This project is for educational and research purposes.

