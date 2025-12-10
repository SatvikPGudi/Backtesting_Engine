"""
Example script for running portfolio stress tests.

This script demonstrates how to:
1. Load a 2024 portfolio
2. Run multiple stress scenarios
3. Compare to 2007 crisis performance
4. Generate summary reports
"""

import logging
from pathlib import Path
from src.backtester.engine import (
    BacktestEngine,
    ScenarioBuilder,
    HistoricalComparison,
    PortfolioAnalyzer
)
from src.models.default_model import DefaultPredictor, LoanRiskSegmenter
from src.models.lgd_model import LGDPredictor
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging
from src.economic.fred_fetcher import FREDFetcher

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_load_portfolio():
    """Example: Load 2024 portfolio (or most recent available)."""
    logger.info("=== Loading Portfolio ===")
    
    # Load portfolio data (update paths to match your files)
    # For demonstration, using 2020 as proxy for 2024
    orig_file = Path("data/sample_orig_2020.txt")
    
    if not orig_file.exists():
        logger.warning(
            f"Portfolio file not found: {orig_file}\n"
            f"Update path to your 2024 portfolio data"
        )
        return None
    
    try:
        loader = FreddieMacLoader(use_dask=False)
        portfolio = loader.load_origination_file(orig_file, compute=True)
        
        logger.info(f"Loaded portfolio: {len(portfolio)} loans")
        logger.info(f"Columns: {list(portfolio.columns)[:10]}...")
        
        return portfolio
        
    except Exception as e:
        logger.error(f"Error loading portfolio: {e}")
        return None


def example_load_models():
    """Example: Load trained PD and LGD models."""
    logger.info("=== Loading Trained Models ===")
    
    pd_predictor = None
    lgd_predictor = None
    
    try:
        # Load PD predictor
        pd_model_file = Path("models/default_predictor_xgb.pkl")
        if pd_model_file.exists():
            pd_predictor = DefaultPredictor(model_type='xgboost')
            pd_predictor.load_model(pd_model_file)
            logger.info(f"Loaded PD predictor from {pd_model_file}")
        else:
            logger.warning(f"PD model not found: {pd_model_file}")
            logger.info("Train a PD model first using example_default_model.py")
    
    except Exception as e:
        logger.warning(f"Could not load PD predictor: {e}")
    
    try:
        # Load LGD predictor
        lgd_model_file = Path("models/lgd_predictor_xgb.pkl")
        if lgd_model_file.exists():
            lgd_predictor = LGDPredictor(model_type='xgboost')
            lgd_predictor.load_model(lgd_model_file)
            logger.info(f"Loaded LGD predictor from {lgd_model_file}")
        else:
            logger.warning(f"LGD model not found: {lgd_model_file}")
            logger.info("Train an LGD model first using example_lgd_model.py")
    
    except Exception as e:
        logger.warning(f"Could not load LGD predictor: {e}")
    
    return pd_predictor, lgd_predictor


def example_run_stress_scenarios(portfolio, pd_predictor, lgd_predictor):
    """Example: Run multiple stress scenarios."""
    logger.info("=== Running Stress Scenarios ===")
    
    if portfolio is None:
        logger.warning("No portfolio available. Run example_load_portfolio() first.")
        return None
    
    try:
        # Initialize backtesting engine
        engine = BacktestEngine(
            pd_predictor=pd_predictor,
            lgd_predictor=lgd_predictor
        )
        
        # Load economic data (optional)
        economic_data = None
        try:
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
                logger.info("Loaded economic indicators")
        except Exception as e:
            logger.info(f"Economic data not available: {e}")
        
        # Define scenarios
        scenarios = [
            ScenarioBuilder.moderate_correction(),
            ScenarioBuilder.severe_crisis(),
        ]
        
        # Add regional bubble scenario
        msa_declines = {
            'Los Angeles': -45.0,
            'Miami': -50.0,
            'Las Vegas': -48.0,
            'Phoenix': -47.0
        }
        scenarios.append(ScenarioBuilder.regional_bubble(msa_declines))
        
        # Run stress tests
        stress_results = engine.run_multiple_scenarios(
            loan_df=portfolio,
            scenarios=scenarios,
            economic_df=economic_data
        )
        
        logger.info(f"\nCompleted {len(stress_results)} stress test scenarios")
        
        return stress_results
        
    except Exception as e:
        logger.error(f"Error running stress scenarios: {e}")
        return None


def example_compare_to_2007_crisis(portfolio):
    """Example: Compare current portfolio to 2007 crisis performance."""
    logger.info("=== Comparing to 2007 Crisis Performance ===")
    
    if portfolio is None:
        logger.warning("No portfolio available.")
        return None
    
    try:
        # Load 2007 historical data
        orig_2007 = Path("data/sample_orig_2007.txt")
        perf_2007 = Path("data/sample_svcg_2007.txt")
        
        if not orig_2007.exists() or not perf_2007.exists():
            logger.warning(
                f"2007 historical data not found.\n"
                f"Expected: {orig_2007} and {perf_2007}"
            )
            return None
        
        loader = FreddieMacLoader(use_dask=False)
        merger = FreddieMacMerger(loader=loader, use_dask=False)
        
        logger.info("Loading 2007 historical data...")
        loans_2007 = loader.load_origination_file(orig_2007, compute=True)
        perf_2007_data = loader.load_performance_file(perf_2007, compute=True)
        
        # Initialize historical comparison
        historical = HistoricalComparison()
        
        # Analyze 2008 performance
        logger.info("Analyzing 2008 crisis performance...")
        crisis_performance = historical.analyze_2008_performance(
            historical_loans=loans_2007,
            performance_data=perf_2007_data,
            vintage_years=[2006, 2007, 2008]
        )
        
        # Calculate peak loss rates
        peak_metrics = historical.calculate_peak_loss_rates(
            historical_loans=loans_2007,
            performance_data=perf_2007_data
        )
        
        logger.info(f"\n2008 Crisis Peak Metrics:")
        logger.info(f"  Default Rate: {peak_metrics['peak_default_rate'] * 100:.2f}%")
        logger.info(f"  LGD: {peak_metrics['peak_lgd'] * 100:.2f}%")
        logger.info(f"  Loss Rate: {peak_metrics['peak_loss_rate'] * 100:.2f}%")
        
        # Compare to 2007 vintage
        logger.info("\nComparing current portfolio to 2007 vintage...")
        comparison = historical.compare_to_2007_vintage(
            current_portfolio=portfolio,
            historical_2007=loans_2007,
            performance_2007=perf_2007_data
        )
        
        logger.info(f"\nPortfolio Comparison:")
        logger.info(f"  Current portfolio: {len(portfolio)} loans")
        logger.info(f"  2007 vintage: {len(loans_2007)} loans")
        
        if len(comparison) > 0:
            logger.info(f"\nDefault Rate Comparison by Segment:")
            top_comparisons = comparison.nlargest(10, 'HISTORICAL_2007_DEFAULT_RATE')
            for _, row in top_comparisons.iterrows():
                logger.info(
                    f"  {row['SEGMENT_TYPE']}={row['SEGMENT_VALUE']}: "
                    f"2007 default rate: {row['HISTORICAL_2007_DEFAULT_RATE']:.2f}%"
                )
        
        return {
            'crisis_performance': crisis_performance,
            'peak_metrics': peak_metrics,
            'comparison': comparison
        }
        
    except Exception as e:
        logger.error(f"Error comparing to 2007 crisis: {e}")
        return None


def example_generate_reports(stress_results, portfolio):
    """Example: Generate summary reports."""
    logger.info("=== Generating Summary Reports ===")
    
    if stress_results is None or portfolio is None:
        logger.warning("No stress results or portfolio available.")
        return None
    
    try:
        analyzer = PortfolioAnalyzer()
        
        # Generate summary report
        logger.info("Generating summary report...")
        summary = analyzer.generate_summary_report(
            stress_results=stress_results,
            base_portfolio=portfolio
        )
        
        logger.info("\n=== Portfolio Stress Test Summary ===")
        for _, row in summary.iterrows():
            logger.info(f"\n{row['SCENARIO']}:")
            logger.info(f"  Total Expected Loss: ${row['TOTAL_EL']:,.2f}")
            logger.info(f"  EL Rate: {row['EL_RATE_PCT']:.2f}%")
            logger.info(f"  Avg PD: {row['AVG_PD']:.4f}")
            logger.info(f"  Avg LGD: {row['AVG_LGD']:.4f}")
            logger.info(f"  Underwater Loans: {int(row['UNDERWATER_LOANS'])} ({row['UNDERWATER_PCT']:.2f}%)")
        
        # Analyze by risk segment
        logger.info("\nAnalyzing by risk segment...")
        segment_analysis = analyzer.analyze_by_risk_segment(stress_results)
        
        logger.info(f"\nTop 10 highest loss segments (Severe Crisis):")
        if 'Severe Crisis (2008-style)' in stress_results:
            severe_results = stress_results['Severe Crisis (2008-style)']
            if 'RISK_SEGMENT' in severe_results.columns:
                top_segments = severe_results.groupby('RISK_SEGMENT').agg({
                    'EL': 'sum',
                    'EAD': 'sum'
                }).reset_index()
                top_segments['EL_RATE'] = (top_segments['EL'] / top_segments['EAD']) * 100
                top_segments = top_segments.nlargest(10, 'EL_RATE')
                
                for _, row in top_segments.iterrows():
                    logger.info(
                        f"  {row['RISK_SEGMENT']}: "
                        f"EL Rate: {row['EL_RATE']:.2f}%, "
                        f"Total EL: ${row['EL']:,.2f}"
                    )
        
        # Export results
        output_dir = Path("results/stress_tests")
        logger.info(f"\nExporting results to {output_dir}...")
        
        analyzer.export_results(stress_results, output_dir, format='csv')
        analyzer.export_results(summary, output_dir / "summary.csv", format='csv')
        analyzer.export_results(segment_analysis, output_dir / "segment_analysis.csv", format='csv')
        
        logger.info(f"Results exported to {output_dir}")
        
        return {
            'summary': summary,
            'segment_analysis': segment_analysis
        }
        
    except Exception as e:
        logger.error(f"Error generating reports: {e}")
        return None


def example_custom_scenario(portfolio, pd_predictor, lgd_predictor):
    """Example: Create and run a custom stress scenario."""
    logger.info("=== Creating Custom Stress Scenario ===")
    
    if portfolio is None:
        logger.warning("No portfolio available.")
        return None
    
    try:
        # Create custom scenario
        custom_scenario = ScenarioBuilder.custom(
            name="Custom Stress Test",
            hpi_decline=-25.0,
            unemployment=7.5,
            interest_rate_change=1.75,
            months=18,
            credit_tightening=True
        )
        
        logger.info(f"Created custom scenario: {custom_scenario.name}")
        logger.info(f"  HPI Decline: {custom_scenario.hpi_decline_pct}%")
        logger.info(f"  Unemployment: {custom_scenario.unemployment_rate}%")
        logger.info(f"  Interest Rate Change: {custom_scenario.interest_rate_change_pct}%")
        
        # Run stress test
        engine = BacktestEngine(
            pd_predictor=pd_predictor,
            lgd_predictor=lgd_predictor
        )
        
        results = engine.run_stress_test(portfolio, custom_scenario)
        
        logger.info(f"\nCustom scenario results:")
        logger.info(f"  Total EL: ${results['EL'].sum():,.2f}")
        logger.info(f"  Portfolio EL Rate: {(results['EL'].sum() / results['EAD'].sum() * 100):.2f}%")
        
        return results
        
    except Exception as e:
        logger.error(f"Error running custom scenario: {e}")
        return None


if __name__ == "__main__":
    logger.info("Starting backtesting examples...")
    
    # Example 1: Load portfolio
    portfolio = example_load_portfolio()
    
    # Example 2: Load models
    pd_predictor, lgd_predictor = example_load_models()
    
    # Example 3: Run stress scenarios
    if portfolio is not None:
        stress_results = example_run_stress_scenarios(portfolio, pd_predictor, lgd_predictor)
        
        # Example 4: Compare to 2007 crisis
        historical_comparison = example_compare_to_2007_crisis(portfolio)
        
        # Example 5: Generate reports
        if stress_results is not None:
            reports = example_generate_reports(stress_results, portfolio)
        
        # Example 6: Custom scenario
        custom_results = example_custom_scenario(portfolio, pd_predictor, lgd_predictor)
    
    logger.info("Backtesting examples completed!")

