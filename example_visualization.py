"""
Example script for generating charts and PDF reports.

This script demonstrates how to:
1. Create risk distribution comparison charts
2. Generate time series and scenario analysis visualizations
3. Create comprehensive PDF reports
"""

import logging
from pathlib import Path
import pandas as pd
from src.analysis.visualizer import ChartBuilder, ReportGenerator
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging
from src.backtester.engine import BacktestEngine, ScenarioBuilder
from src.models.default_model import DefaultPredictor
from src.models.lgd_model import LGDPredictor

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_create_risk_distribution_charts():
    """Example: Create risk distribution comparison charts."""
    logger.info("=== Creating Risk Distribution Charts ===")
    
    # Load portfolio data
    loader = FreddieMacLoader(use_dask=False)
    
    # Load 2007 portfolio
    orig_2007 = Path("data/sample_orig_2007.txt")
    if not orig_2007.exists():
        logger.warning(f"2007 portfolio not found: {orig_2007}")
        return None
    
    # Load 2024 portfolio (using 2020 as proxy)
    orig_2024 = Path("data/sample_orig_2020.txt")
    if not orig_2024.exists():
        logger.warning(f"2024 portfolio not found: {orig_2024}")
        return None
    
    try:
        portfolio_2007 = loader.load_origination_file(orig_2007, compute=True)
        portfolio_2024 = loader.load_origination_file(orig_2024, compute=True)
        
        # Initialize chart builder
        chart_builder = ChartBuilder()
        
        # Create distribution charts
        logger.info("Creating FICO distribution comparison...")
        fig_fico = chart_builder.plot_fico_distribution_comparison(
            portfolio_2007, portfolio_2024
        )
        chart_builder.save_chart(fig_fico, "fico_distribution_comparison")
        
        logger.info("Creating LTV distribution comparison...")
        fig_ltv = chart_builder.plot_ltv_distribution_comparison(
            portfolio_2007, portfolio_2024
        )
        chart_builder.save_chart(fig_ltv, "ltv_distribution_comparison")
        
        logger.info("Creating DTI distribution comparison...")
        fig_dti = chart_builder.plot_dti_distribution_comparison(
            portfolio_2007, portfolio_2024
        )
        chart_builder.save_chart(fig_dti, "dti_distribution_comparison")
        
        logger.info("Risk distribution charts created successfully")
        
        return chart_builder, portfolio_2007, portfolio_2024
        
    except Exception as e:
        logger.error(f"Error creating risk distribution charts: {e}")
        return None, None, None


def example_create_time_series_charts():
    """Example: Create time series analysis charts."""
    logger.info("=== Creating Time Series Charts ===")
    
    try:
        chart_builder = ChartBuilder()
        
        # Load performance data for default rates
        loader = FreddieMacLoader(use_dask=False)
        merger = FreddieMacMerger(loader=loader, use_dask=False)
        
        # Load multiple years
        orig_files = [
            Path("data/sample_orig_2006.txt"),
            Path("data/sample_orig_2007.txt"),
            Path("data/sample_orig_2008.txt")
        ]
        perf_files = [
            Path("data/sample_svcg_2006.txt"),
            Path("data/sample_svcg_2007.txt"),
            Path("data/sample_svcg_2008.txt")
        ]
        
        # Check if files exist
        if not all(f.exists() for f in orig_files + perf_files):
            logger.warning("Historical data files not found, skipping time series charts")
            return None
        
        # Load and merge
        merged_loans = merger.merge_multiple_years(
            origination_files=orig_files,
            performance_files=perf_files,
            how='inner',
            compute=True
        )
        
        # Extract vintage year
        if 'ORIGINATION_DATE' in merged_loans.columns:
            merged_loans['VINTAGE_YEAR'] = pd.to_datetime(
                merged_loans['ORIGINATION_DATE']
            ).dt.year
        
        # Calculate default rates by vintage (simplified)
        from src.models.default_model import DefaultRateCalculator
        default_calc = DefaultRateCalculator()
        defaults = default_calc.identify_defaults(merged_loans)
        merged_loans = merged_loans.merge(defaults, on='LOAN_ID', how='left')
        
        # Create cumulative default rates chart (simplified example)
        logger.info("Time series charts would be created here with full data")
        
        # Load economic indicators
        try:
            from src.economic.fred_fetcher import FREDFetcher
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
                
                logger.info("Creating economic indicators timeline...")
                crisis_periods = [
                    (pd.Timestamp('2007-12-01'), pd.Timestamp('2009-06-01'), '2008 Crisis')
                ]
                fig_econ = chart_builder.plot_economic_indicators_timeline(
                    economic_data, crisis_periods
                )
                chart_builder.save_chart(fig_econ, "economic_indicators_timeline")
        except Exception as e:
            logger.info(f"Economic data not available: {e}")
        
        return chart_builder
        
    except Exception as e:
        logger.error(f"Error creating time series charts: {e}")
        return None


def example_create_scenario_analysis_charts(stress_results):
    """Example: Create scenario analysis visualizations."""
    logger.info("=== Creating Scenario Analysis Charts ===")
    
    if stress_results is None:
        logger.warning("No stress results available. Run backtesting first.")
        return None
    
    try:
        chart_builder = ChartBuilder()
        
        # Waterfall chart
        logger.info("Creating waterfall losses chart...")
        fig_waterfall = chart_builder.plot_waterfall_losses(stress_results)
        chart_builder.save_chart(fig_waterfall, "waterfall_losses_by_scenario")
        
        # Loss heatmap (use first scenario)
        if stress_results:
            first_scenario = list(stress_results.keys())[0]
            results = stress_results[first_scenario]
            
            # Segment loans if not already done
            from src.models.default_model import LoanRiskSegmenter
            segmenter = LoanRiskSegmenter()
            if 'RISK_SEGMENT' not in results.columns:
                results = segmenter.segment_loans(results)
            
            logger.info("Creating loss heatmap...")
            try:
                fig_heatmap = chart_builder.plot_loss_heatmap(results)
                chart_builder.save_chart(fig_heatmap, "loss_heatmap_fico_ltv")
            except Exception as e:
                logger.warning(f"Could not create heatmap: {e}")
        
        # Loss by segment
        from src.backtester.engine import PortfolioAnalyzer
        analyzer = PortfolioAnalyzer()
        segment_analysis = analyzer.analyze_by_risk_segment(stress_results)
        
        if len(segment_analysis) > 0:
            logger.info("Creating loss by segment chart...")
            fig_segment = chart_builder.plot_loss_by_segment(segment_analysis)
            chart_builder.save_chart(fig_segment, "loss_by_risk_segment")
        
        logger.info("Scenario analysis charts created successfully")
        
        return chart_builder
        
    except Exception as e:
        logger.error(f"Error creating scenario analysis charts: {e}")
        return None


def example_create_comparison_charts(portfolio_2007, portfolio_2024):
    """Example: Create comparison charts."""
    logger.info("=== Creating Comparison Charts ===")
    
    if portfolio_2007 is None or portfolio_2024 is None:
        logger.warning("Portfolio data not available.")
        return None
    
    try:
        chart_builder = ChartBuilder()
        
        # Portfolio comparison
        logger.info("Creating portfolio comparison chart...")
        fig_comparison = chart_builder.plot_portfolio_comparison(
            portfolio_2007, portfolio_2024
        )
        chart_builder.save_chart(fig_comparison, "portfolio_comparison_2007_vs_2024")
        
        # Bubble indicators (if available)
        try:
            from src.economic.fred_fetcher import FREDFetcher, BubbleIndicatorCalculator
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
                bubble_calc = BubbleIndicatorCalculator(economic_data)
                bubble_indicators = bubble_calc.get_bubble_warning_indicators()
                
                logger.info("Creating bubble indicators chart...")
                fig_bubble = chart_builder.plot_bubble_indicators(bubble_indicators)
                chart_builder.save_chart(fig_bubble, "bubble_indicators_timeline")
        except Exception as e:
            logger.info(f"Bubble indicators not available: {e}")
        
        logger.info("Comparison charts created successfully")
        
        return chart_builder
        
    except Exception as e:
        logger.error(f"Error creating comparison charts: {e}")
        return None


def example_generate_pdf_report(
    chart_builder,
    portfolio_2007,
    portfolio_2024,
    stress_results
):
    """Example: Generate comprehensive PDF report."""
    logger.info("=== Generating PDF Report ===")
    
    if chart_builder is None:
        logger.warning("Chart builder not available.")
        return None
    
    try:
        # Initialize report generator
        report_gen = ReportGenerator()
        
        # Prepare portfolio data
        portfolio_data = {
            'total_loans': len(portfolio_2024) if portfolio_2024 is not None else 0,
            'portfolio_date': '2024'
        }
        
        # Historical comparison (simplified)
        historical_comparison = {
            'peak_metrics': {
                'peak_default_rate': 0.15,  # Example
                'peak_loss_rate': 0.06  # Example
            }
        }
        
        # Generate report
        logger.info("Generating PDF report...")
        report_path = report_gen.generate_report(
            chart_builder=chart_builder,
            portfolio_data=portfolio_data,
            stress_results=stress_results or {},
            historical_comparison=historical_comparison,
            filename="portfolio_stress_test_report"
        )
        
        logger.info(f"PDF report generated: {report_path}")
        
        return report_path
        
    except Exception as e:
        logger.error(f"Error generating PDF report: {e}")
        return None


def example_full_workflow():
    """Example: Complete visualization and reporting workflow."""
    logger.info("=== Complete Visualization Workflow ===")
    
    try:
        # Step 1: Create risk distribution charts
        chart_builder, portfolio_2007, portfolio_2024 = example_create_risk_distribution_charts()
        
        if chart_builder is None:
            logger.warning("Could not create risk distribution charts")
            return
        
        # Step 2: Create time series charts
        example_create_time_series_charts()
        
        # Step 3: Run stress tests (if models available)
        stress_results = None
        try:
            pd_predictor = DefaultPredictor(model_type='xgboost')
            pd_model_file = Path("models/default_predictor_xgb.pkl")
            if pd_model_file.exists():
                pd_predictor.load_model(pd_model_file)
                
                lgd_predictor = LGDPredictor(model_type='xgboost')
                lgd_model_file = Path("models/lgd_predictor_xgb.pkl")
                if lgd_model_file.exists():
                    lgd_predictor.load_model(lgd_model_file)
                    
                    # Run stress tests
                    engine = BacktestEngine(
                        pd_predictor=pd_predictor,
                        lgd_predictor=lgd_predictor
                    )
                    
                    scenarios = [
                        ScenarioBuilder.moderate_correction(),
                        ScenarioBuilder.severe_crisis()
                    ]
                    
                    if portfolio_2024 is not None:
                        stress_results = engine.run_multiple_scenarios(
                            loan_df=portfolio_2024,
                            scenarios=scenarios
                        )
        except Exception as e:
            logger.info(f"Stress tests not available: {e}")
        
        # Step 4: Create scenario analysis charts
        if stress_results:
            example_create_scenario_analysis_charts(stress_results)
        
        # Step 5: Create comparison charts
        example_create_comparison_charts(portfolio_2007, portfolio_2024)
        
        # Step 6: Generate PDF report
        example_generate_pdf_report(
            chart_builder,
            portfolio_2007,
            portfolio_2024,
            stress_results
        )
        
        logger.info("Complete visualization workflow finished!")
        
    except Exception as e:
        logger.error(f"Error in full workflow: {e}")


if __name__ == "__main__":
    logger.info("Starting visualization examples...")
    
    # Run complete workflow
    example_full_workflow()
    
    logger.info("Visualization examples completed!")

