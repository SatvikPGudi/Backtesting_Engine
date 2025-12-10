"""
Main backtesting engine for stress testing mortgage loan portfolios.

Integrates default prediction, LGD estimation, and economic scenarios
to project portfolio losses under various stress conditions.
"""

import logging
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any
from datetime import datetime, date
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
from src.models.default_model import DefaultPredictor, LoanRiskSegmenter
from src.models.lgd_model import LGDPredictor, ExpectedLossCalculator, LGDCalculator
from src.economic.fred_fetcher import FREDFetcher

logger = logging.getLogger(__name__)


@dataclass
class StressScenario:
    """Defines a stress testing scenario with economic parameters."""
    name: str
    description: str
    hpi_decline_pct: float  # Home price decline percentage
    hpi_decline_months: int  # Months over which decline occurs
    unemployment_rate: float  # Target unemployment rate
    interest_rate_change_pct: float  # Interest rate change
    credit_tightening: bool = False  # Whether refinancing is unavailable
    regional_variation: Optional[Dict[str, float]] = None  # MSA-specific declines
    duration_months: int = 24  # Scenario duration
    
    def to_dict(self) -> Dict:
        """Convert scenario to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'StressScenario':
        """Create scenario from dictionary."""
        return cls(**data)


class ScenarioBuilder:
    """Builder for creating custom stress scenarios."""
    
    @staticmethod
    def moderate_correction() -> StressScenario:
        """Scenario A - Moderate Correction."""
        return StressScenario(
            name="Moderate Correction",
            description="Home prices drop 20% over 18 months, unemployment to 6%",
            hpi_decline_pct=-20.0,
            hpi_decline_months=18,
            unemployment_rate=6.0,
            interest_rate_change_pct=1.5,
            credit_tightening=False,
            duration_months=18
        )
    
    @staticmethod
    def severe_crisis() -> StressScenario:
        """Scenario B - Severe Crisis (2008-style)."""
        return StressScenario(
            name="Severe Crisis (2008-style)",
            description="Home prices drop 35% over 24 months, unemployment to 9%",
            hpi_decline_pct=-35.0,
            hpi_decline_months=24,
            unemployment_rate=9.0,
            interest_rate_change_pct=2.0,
            credit_tightening=True,
            duration_months=24
        )
    
    @staticmethod
    def regional_bubble(msa_declines: Dict[str, float], national_decline: float = -15.0) -> StressScenario:
        """Scenario C - Regional Bubble."""
        return StressScenario(
            name="Regional Bubble",
            description=f"Selected MSAs drop 40-50%, national average down {abs(national_decline)}%",
            hpi_decline_pct=national_decline,
            hpi_decline_months=24,
            unemployment_rate=7.0,
            interest_rate_change_pct=1.0,
            credit_tightening=False,
            regional_variation=msa_declines,
            duration_months=24
        )
    
    @staticmethod
    def custom(
        name: str,
        hpi_decline: float,
        unemployment: float,
        interest_rate_change: float,
        months: int = 24,
        credit_tightening: bool = False
    ) -> StressScenario:
        """Create a custom stress scenario."""
        return StressScenario(
            name=name,
            description=f"Custom scenario: {hpi_decline}% HPI decline, {unemployment}% unemployment",
            hpi_decline_pct=hpi_decline,
            hpi_decline_months=months,
            unemployment_rate=unemployment,
            interest_rate_change_pct=interest_rate_change,
            credit_tightening=credit_tightening,
            duration_months=months
        )


class BacktestEngine:
    """Main backtesting engine for stress testing loan portfolios."""
    
    def __init__(
        self,
        pd_predictor: Optional[DefaultPredictor] = None,
        lgd_predictor: Optional[LGDPredictor] = None,
        segmenter: Optional[LoanRiskSegmenter] = None
    ):
        """
        Initialize backtesting engine.
        
        Args:
            pd_predictor: Trained default probability predictor.
            lgd_predictor: Trained LGD predictor.
            segmenter: Loan risk segmenter.
        """
        self.pd_predictor = pd_predictor
        self.lgd_predictor = lgd_predictor
        self.segmenter = segmenter or LoanRiskSegmenter()
        self.el_calculator = ExpectedLossCalculator()
        
        logger.info("BacktestEngine initialized")
    
    def calculate_stressed_ltv(
        self,
        loan_df: pd.DataFrame,
        scenario: StressScenario,
        original_ltv_col: str = 'ORIGINAL_LOAN_TO_VALUE',
        original_upb_col: str = 'ORIGINAL_UPB',
        msa_col: Optional[str] = None
    ) -> pd.Series:
        """
        Calculate stressed LTV after price shock.
        
        Args:
            loan_df: DataFrame with loan data.
            scenario: Stress scenario to apply.
            original_ltv_col: Column name for original LTV.
            original_upb_col: Column name for original UPB.
            msa_col: Optional column name for MSA (for regional scenarios).
        
        Returns:
            Series with stressed LTV values.
        """
        try:
            logger.info(f"Calculating stressed LTV for scenario: {scenario.name}")
            
            # Get original values
            original_ltv = pd.to_numeric(loan_df[original_ltv_col], errors='coerce')
            original_upb = pd.to_numeric(loan_df[original_upb_col], errors='coerce')
            
            # Calculate original property value
            original_property_value = original_upb / (original_ltv / 100)
            
            # Apply HPI decline
            if scenario.regional_variation and msa_col and msa_col in loan_df.columns:
                # Regional variation
                hpi_decline = loan_df[msa_col].map(scenario.regional_variation).fillna(scenario.hpi_decline_pct)
            else:
                # National decline
                hpi_decline = scenario.hpi_decline_pct
            
            current_property_value = original_property_value * (1 + hpi_decline / 100)
            
            # Calculate stressed LTV (assuming UPB hasn't changed much)
            stressed_ltv = (original_upb / current_property_value) * 100
            
            # Cap at reasonable values
            stressed_ltv = stressed_ltv.clip(0, 200)
            
            underwater_count = (stressed_ltv > 100).sum()
            logger.info(f"  Underwater loans (LTV > 100%): {underwater_count} ({underwater_count/len(stressed_ltv)*100:.2f}%)")
            logger.info(f"  Mean stressed LTV: {stressed_ltv.mean():.2f}%")
            
            return stressed_ltv
            
        except Exception as e:
            logger.error(f"Error calculating stressed LTV: {e}")
            raise
    
    def run_stress_test(
        self,
        loan_df: pd.DataFrame,
        scenario: StressScenario,
        economic_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Run stress test on loan portfolio.
        
        Args:
            loan_df: DataFrame with loan portfolio data.
            scenario: Stress scenario to apply.
            economic_df: Optional DataFrame with economic indicators.
        
        Returns:
            DataFrame with stress test results.
        """
        try:
            logger.info(f"Running stress test: {scenario.name}")
            
            results = loan_df.copy()
            
            # Segment loans
            if 'RISK_SEGMENT' not in results.columns:
                results = self.segmenter.segment_loans(results)
            
            # Calculate stressed LTV
            results['STRESSED_LTV'] = self.calculate_stressed_ltv(
                results,
                scenario,
                original_ltv_col='ORIGINAL_LOAN_TO_VALUE',
                original_upb_col='ORIGINAL_UPB'
            )
            
            # Update LTV for PD prediction (use stressed LTV)
            results['LTV_FOR_PD'] = results['STRESSED_LTV']
            
            # Predict default probability under stress
            if self.pd_predictor and self.pd_predictor.is_trained:
                logger.info("Predicting default probability under stress...")
                pd_probs = self.pd_predictor.predict_proba(
                    results,
                    economic_df=economic_df
                )
                results['STRESSED_PD'] = pd_probs / 100  # Convert to 0-1
            else:
                logger.warning("PD predictor not available, using default rate")
                results['STRESSED_PD'] = 0.05  # 5% default rate
            
            # Predict LGD under stress (accounting for lower recoveries)
            if self.lgd_predictor and self.lgd_predictor.is_trained:
                logger.info("Predicting LGD under stress...")
                lgd_predictions = self.lgd_predictor.predict(
                    results,
                    hpi_change=scenario.hpi_decline_pct,
                    economic_df=economic_df
                )
                results['STRESSED_LGD'] = lgd_predictions / 100  # Convert to 0-1
            else:
                logger.warning("LGD predictor not available, using default LGD")
                results['STRESSED_LGD'] = 0.40  # 40% LGD
            
            # Calculate Expected Loss
            logger.info("Calculating Expected Loss...")
            el_results = self.el_calculator.calculate_expected_loss(
                loan_df=results,
                pd_values=results['STRESSED_PD'],
                lgd_values=results['STRESSED_LGD'],
                ead_col='ORIGINAL_UPB'
            )
            
            # Add scenario metadata
            el_results['SCENARIO_NAME'] = scenario.name
            el_results['HPI_DECLINE'] = scenario.hpi_decline_pct
            el_results['UNEMPLOYMENT'] = scenario.unemployment_rate
            
            logger.info(f"Stress test complete: {scenario.name}")
            logger.info(f"  Total Expected Loss: ${el_results['EL'].sum():,.2f}")
            logger.info(f"  Portfolio EL Rate: {(el_results['EL'].sum() / el_results['EAD'].sum() * 100):.2f}%")
            
            return el_results
            
        except Exception as e:
            logger.error(f"Error running stress test: {e}")
            raise
    
    def run_multiple_scenarios(
        self,
        loan_df: pd.DataFrame,
        scenarios: List[StressScenario],
        economic_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Run multiple stress scenarios and compare results.
        
        Args:
            loan_df: DataFrame with loan portfolio data.
            scenarios: List of stress scenarios to run.
            economic_df: Optional DataFrame with economic indicators.
        
        Returns:
            Dictionary mapping scenario names to results DataFrames.
        """
        try:
            logger.info(f"Running {len(scenarios)} stress scenarios...")
            
            results = {}
            
            for scenario in scenarios:
                scenario_results = self.run_stress_test(loan_df, scenario, economic_df)
                results[scenario.name] = scenario_results
            
            logger.info(f"Completed {len(results)} stress test scenarios")
            
            return results
            
        except Exception as e:
            logger.error(f"Error running multiple scenarios: {e}")
            raise


class HistoricalComparison:
    """Compares current portfolio to historical 2008 crisis performance."""
    
    def __init__(self):
        """Initialize historical comparison."""
        logger.info("HistoricalComparison initialized")
    
    def analyze_2008_performance(
        self,
        historical_loans: pd.DataFrame,
        performance_data: pd.DataFrame,
        vintage_years: List[int] = [2006, 2007, 2008]
    ) -> pd.DataFrame:
        """
        Analyze how loans performed during 2008 crisis.
        
        Args:
            historical_loans: DataFrame with historical loan origination data.
            performance_data: DataFrame with historical performance data.
            vintage_years: Years to analyze.
        
        Returns:
            DataFrame with 2008 crisis performance metrics.
        """
        try:
            logger.info("Analyzing 2008 crisis performance...")
            
            from src.models.default_model import DefaultRateCalculator
            
            calculator = DefaultRateCalculator()
            
            # Identify defaults
            loan_defaults = calculator.identify_defaults(performance_data)
            
            # Merge with loan data
            merged = historical_loans.merge(loan_defaults, on='LOAN_ID', how='left')
            merged['HAS_DEFAULTED'] = merged['HAS_DEFAULTED'].fillna(False)
            
            # Extract vintage year
            if 'ORIGINATION_DATE' in merged.columns:
                orig_date = pd.to_datetime(merged['ORIGINATION_DATE'], errors='coerce')
                merged['VINTAGE_YEAR'] = orig_date.dt.year
            
            # Filter to relevant vintages
            if 'VINTAGE_YEAR' in merged.columns:
                merged = merged[merged['VINTAGE_YEAR'].isin(vintage_years)]
            
            # Segment loans
            segmenter = LoanRiskSegmenter()
            merged = segmenter.segment_loans(merged)
            
            # Calculate default rates by segment
            results = []
            
            segment_cols = ['VINTAGE_YEAR', 'FICO_BUCKET', 'LTV_BUCKET', 'DTI_BUCKET']
            available_segments = [col for col in segment_cols if col in merged.columns]
            
            for segment_col in available_segments:
                for segment_value in merged[segment_col].dropna().unique():
                    segment_data = merged[merged[segment_col] == segment_value]
                    
                    total_loans = len(segment_data)
                    defaulted_loans = segment_data['HAS_DEFAULTED'].sum()
                    default_rate = (defaulted_loans / total_loans * 100) if total_loans > 0 else 0
                    
                    results.append({
                        'SEGMENT_TYPE': segment_col,
                        'SEGMENT_VALUE': segment_value,
                        'TOTAL_LOANS': total_loans,
                        'DEFAULTED_LOANS': defaulted_loans,
                        'DEFAULT_RATE_PCT': default_rate,
                        'PERIOD': '2008_Crisis'
                    })
            
            results_df = pd.DataFrame(results)
            
            logger.info(f"Analyzed {len(merged)} historical loans from {vintage_years}")
            logger.info(f"Overall default rate: {merged['HAS_DEFAULTED'].mean() * 100:.2f}%")
            
            return results_df
            
        except Exception as e:
            logger.error(f"Error analyzing 2008 performance: {e}")
            raise
    
    def calculate_peak_loss_rates(
        self,
        historical_loans: pd.DataFrame,
        performance_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Calculate peak default and loss rates from 2008 crisis.
        
        Args:
            historical_loans: DataFrame with historical loan data.
            performance_data: DataFrame with historical performance data.
        
        Returns:
            Dictionary with peak metrics.
        """
        try:
            logger.info("Calculating peak loss rates from 2008 crisis...")
            
            from src.models.default_model import DefaultRateCalculator
            from src.models.lgd_model import LGDCalculator
            
            # Identify defaults
            default_calc = DefaultRateCalculator()
            loan_defaults = default_calc.identify_defaults(performance_data)
            
            # Merge
            merged = historical_loans.merge(loan_defaults, on='LOAN_ID', how='left')
            merged['HAS_DEFAULTED'] = merged['HAS_DEFAULTED'].fillna(False)
            
            # Calculate default rate
            peak_default_rate = merged['HAS_DEFAULTED'].mean()
            
            # Calculate LGD for defaults
            defaulted_loans = merged[merged['HAS_DEFAULTED'] == True]
            if len(defaulted_loans) > 0:
                lgd_calc = LGDCalculator()
                lgd_data = lgd_calc.calculate_lgd(
                    defaulted_loans.merge(performance_data, on='LOAN_ID', how='left'),
                    unpaid_balance_col='CURRENT_ACTUAL_UPB'
                )
                peak_lgd = lgd_data['lgd'].mean() / 100  # Convert to 0-1
            else:
                peak_lgd = 0.40  # Default assumption
            
            # Calculate peak loss rate
            peak_loss_rate = peak_default_rate * peak_lgd
            
            metrics = {
                'peak_default_rate': peak_default_rate,
                'peak_lgd': peak_lgd,
                'peak_loss_rate': peak_loss_rate,
                'total_loans': len(merged),
                'defaulted_loans': merged['HAS_DEFAULTED'].sum()
            }
            
            logger.info(f"Peak metrics from 2008 crisis:")
            logger.info(f"  Default Rate: {peak_default_rate * 100:.2f}%")
            logger.info(f"  LGD: {peak_lgd * 100:.2f}%")
            logger.info(f"  Loss Rate: {peak_loss_rate * 100:.2f}%")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating peak loss rates: {e}")
            raise
    
    def compare_to_2007_vintage(
        self,
        current_portfolio: pd.DataFrame,
        historical_2007: pd.DataFrame,
        performance_2007: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compare current portfolio to 2007 vintage performance.
        
        Args:
            current_portfolio: Current portfolio loan data.
            historical_2007: 2007 vintage loan data.
            performance_2007: 2007 vintage performance data.
        
        Returns:
            DataFrame with comparison metrics.
        """
        try:
            logger.info("Comparing current portfolio to 2007 vintage...")
            
            # Segment both portfolios
            segmenter = LoanRiskSegmenter()
            current_segmented = segmenter.segment_loans(current_portfolio)
            historical_segmented = segmenter.segment_loans(historical_2007)
            
            # Analyze 2007 performance
            from src.models.default_model import DefaultRateCalculator
            default_calc = DefaultRateCalculator()
            defaults_2007 = default_calc.identify_defaults(performance_2007)
            
            merged_2007 = historical_segmented.merge(defaults_2007, on='LOAN_ID', how='left')
            merged_2007['HAS_DEFAULTED'] = merged_2007['HAS_DEFAULTED'].fillna(False)
            
            # Compare by segment
            comparison = []
            
            for segment_col in ['FICO_BUCKET', 'LTV_BUCKET', 'DTI_BUCKET']:
                if segment_col in current_segmented.columns and segment_col in merged_2007.columns:
                    for segment_value in current_segmented[segment_col].unique():
                        current_data = current_segmented[current_segmented[segment_col] == segment_value]
                        historical_data = merged_2007[merged_2007[segment_col] == segment_value]
                        
                        if len(historical_data) > 0:
                            historical_default_rate = historical_data['HAS_DEFAULTED'].mean()
                            
                            comparison.append({
                                'SEGMENT_TYPE': segment_col,
                                'SEGMENT_VALUE': segment_value,
                                'CURRENT_PORTFOLIO_COUNT': len(current_data),
                                'HISTORICAL_2007_COUNT': len(historical_data),
                                'HISTORICAL_2007_DEFAULT_RATE': historical_default_rate * 100
                            })
            
            comparison_df = pd.DataFrame(comparison)
            
            logger.info(f"Comparison complete: {len(comparison_df)} segment comparisons")
            
            return comparison_df
            
        except Exception as e:
            logger.error(f"Error comparing to 2007 vintage: {e}")
            raise


class PortfolioAnalyzer:
    """Analyzes and reports on portfolio stress test results."""
    
    def __init__(self):
        """Initialize portfolio analyzer."""
        logger.info("PortfolioAnalyzer initialized")
    
    def generate_summary_report(
        self,
        stress_results: Dict[str, pd.DataFrame],
        base_portfolio: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate summary report comparing all scenarios.
        
        Args:
            stress_results: Dictionary of scenario results.
            base_portfolio: Base portfolio data.
        
        Returns:
            DataFrame with summary report.
        """
        try:
            logger.info("Generating summary report...")
            
            summary = []
            
            for scenario_name, results in stress_results.items():
                total_el = results['EL'].sum()
                total_ead = results['EAD'].sum()
                el_rate = (total_el / total_ead * 100) if total_ead > 0 else 0
                avg_pd = results['PD'].mean()
                avg_lgd = results['LGD'].mean()
                
                # Count underwater loans
                if 'STRESSED_LTV' in results.columns:
                    underwater = (results['STRESSED_LTV'] > 100).sum()
                    underwater_pct = (underwater / len(results)) * 100
                else:
                    underwater = 0
                    underwater_pct = 0
                
                summary.append({
                    'SCENARIO': scenario_name,
                    'TOTAL_EL': total_el,
                    'TOTAL_EAD': total_ead,
                    'EL_RATE_PCT': el_rate,
                    'AVG_PD': avg_pd,
                    'AVG_LGD': avg_lgd,
                    'UNDERWATER_LOANS': underwater,
                    'UNDERWATER_PCT': underwater_pct,
                    'TOTAL_LOANS': len(results)
                })
            
            summary_df = pd.DataFrame(summary)
            
            logger.info("Summary report generated")
            
            return summary_df
            
        except Exception as e:
            logger.error(f"Error generating summary report: {e}")
            raise
    
    def analyze_by_risk_segment(
        self,
        stress_results: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Analyze losses by risk segment across scenarios.
        
        Args:
            stress_results: Dictionary of scenario results.
        
        Returns:
            DataFrame with segment analysis.
        """
        try:
            logger.info("Analyzing losses by risk segment...")
            
            segment_results = []
            
            for scenario_name, results in stress_results.items():
                if 'RISK_SEGMENT' in results.columns:
                    for segment in results['RISK_SEGMENT'].unique():
                        segment_data = results[results['RISK_SEGMENT'] == segment]
                        
                        segment_results.append({
                            'SCENARIO': scenario_name,
                            'RISK_SEGMENT': segment,
                            'LOAN_COUNT': len(segment_data),
                            'TOTAL_EL': segment_data['EL'].sum(),
                            'AVG_EL': segment_data['EL'].mean(),
                            'EL_RATE_PCT': (segment_data['EL'].sum() / segment_data['EAD'].sum() * 100) if segment_data['EAD'].sum() > 0 else 0,
                            'AVG_PD': segment_data['PD'].mean(),
                            'AVG_LGD': segment_data['LGD'].mean()
                        })
            
            segment_df = pd.DataFrame(segment_results)
            
            logger.info(f"Analyzed {len(segment_df)} segment-scenario combinations")
            
            return segment_df
            
        except Exception as e:
            logger.error(f"Error analyzing by risk segment: {e}")
            raise
    
    def export_results(
        self,
        results: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        output_dir: Union[str, Path],
        format: str = 'csv'
    ) -> None:
        """
        Export stress test results to files.
        
        Args:
            results: DataFrame or dictionary of results to export.
            output_dir: Directory to save files.
            format: Export format ('csv' or 'json').
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            if isinstance(results, dict):
                for name, df in results.items():
                    safe_name = name.replace(' ', '_').replace('/', '_')
                    if format == 'csv':
                        file_path = output_dir / f"{safe_name}.csv"
                        df.to_csv(file_path, index=False)
                    elif format == 'json':
                        file_path = output_dir / f"{safe_name}.json"
                        df.to_json(file_path, orient='records', indent=2)
                    logger.info(f"Exported {name} to {file_path}")
            else:
                if format == 'csv':
                    file_path = output_dir / "results.csv"
                    results.to_csv(file_path, index=False)
                elif format == 'json':
                    file_path = output_dir / "results.json"
                    results.to_json(file_path, orient='records', indent=2)
                logger.info(f"Exported results to {file_path}")
            
        except Exception as e:
            logger.error(f"Error exporting results: {e}")
            raise

