"""
Comprehensive visualization and PDF reporting for mortgage loan backtesting.

Generates professional charts and multi-page PDF reports with analysis results.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any
from datetime import datetime, date
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ChartStyle:
    """Consistent styling for all charts."""
    
    # Color palette
    COLORS = {
        'primary': '#2E86AB',
        'secondary': '#A23B72',
        'accent': '#F18F01',
        'success': '#6A994E',
        'warning': '#F77F00',
        'danger': '#D62828',
        'crisis': '#8B0000',
        'neutral': '#6C757D',
        'light': '#E9ECEF',
        'dark': '#212529'
    }
    
    # Seaborn style
    STYLE = 'whitegrid'
    CONTEXT = 'paper'
    PALETTE = 'Set2'
    
    # Figure settings
    DPI = 300
    FIGURE_SIZE = (10, 6)
    FIGURE_SIZE_LARGE = (12, 8)
    FIGURE_SIZE_SMALL = (8, 5)
    
    @staticmethod
    def setup_style():
        """Set up matplotlib and seaborn styling."""
        sns.set_style(ChartStyle.STYLE)
        sns.set_context(ChartStyle.CONTEXT)
        plt.rcParams['figure.dpi'] = ChartStyle.DPI
        plt.rcParams['savefig.dpi'] = ChartStyle.DPI
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 11
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['legend.fontsize'] = 9
        plt.rcParams['figure.titlesize'] = 14


class ChartBuilder:
    """Builder for creating various types of charts."""
    
    def __init__(self, output_dir: Union[str, Path] = "outputs/visualizations"):
        """
        Initialize chart builder.
        
        Args:
            output_dir: Directory to save charts.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ChartStyle.setup_style()
        logger.info(f"ChartBuilder initialized (output: {self.output_dir})")
    
    def save_chart(self, fig: plt.Figure, filename: str, formats: List[str] = ['png', 'pdf']) -> None:
        """
        Save chart to file.
        
        Args:
            fig: Matplotlib figure.
            filename: Base filename (without extension).
            formats: List of formats to save ('png', 'pdf', 'svg').
        """
        try:
            for fmt in formats:
                file_path = self.output_dir / f"{filename}.{fmt}"
                fig.savefig(file_path, format=fmt, bbox_inches='tight', dpi=ChartStyle.DPI)
                logger.debug(f"Saved chart: {file_path}")
            plt.close(fig)
        except Exception as e:
            logger.error(f"Error saving chart {filename}: {e}")
            plt.close(fig)
            raise
    
    def plot_fico_distribution_comparison(
        self,
        portfolio_2007: pd.DataFrame,
        portfolio_2024: pd.DataFrame,
        fico_col: str = 'CREDIT_SCORE'
    ) -> plt.Figure:
        """
        Plot FICO score distribution comparison: 2007 vs 2024.
        
        Args:
            portfolio_2007: 2007 portfolio data.
            portfolio_2024: 2024 portfolio data.
            fico_col: Column name for FICO scores.
        
        Returns:
            Matplotlib figure.
        """
        try:
            logger.info("Creating FICO distribution comparison chart...")
            
            fig, axes = plt.subplots(1, 2, figsize=ChartStyle.FIGURE_SIZE, sharey=True)
            
            # 2007 distribution
            fico_2007 = pd.to_numeric(portfolio_2007[fico_col], errors='coerce').dropna()
            axes[0].hist(fico_2007, bins=30, color=ChartStyle.COLORS['crisis'], alpha=0.7, edgecolor='black')
            axes[0].axvline(fico_2007.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {fico_2007.mean():.0f}')
            axes[0].set_xlabel('FICO Score')
            axes[0].set_ylabel('Number of Loans')
            axes[0].set_title('2007 Portfolio', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 2024 distribution
            fico_2024 = pd.to_numeric(portfolio_2024[fico_col], errors='coerce').dropna()
            axes[1].hist(fico_2024, bins=30, color=ChartStyle.COLORS['primary'], alpha=0.7, edgecolor='black')
            axes[1].axvline(fico_2024.mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {fico_2024.mean():.0f}')
            axes[1].set_xlabel('FICO Score')
            axes[1].set_title('2024 Portfolio', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            fig.suptitle('FICO Score Distribution: 2007 vs 2024', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating FICO distribution chart: {e}")
            raise
    
    def plot_ltv_distribution_comparison(
        self,
        portfolio_2007: pd.DataFrame,
        portfolio_2024: pd.DataFrame,
        ltv_col: str = 'ORIGINAL_LOAN_TO_VALUE'
    ) -> plt.Figure:
        """Plot LTV distribution comparison: 2007 vs 2024."""
        try:
            logger.info("Creating LTV distribution comparison chart...")
            
            fig, axes = plt.subplots(1, 2, figsize=ChartStyle.FIGURE_SIZE, sharey=True)
            
            # 2007 distribution
            ltv_2007 = pd.to_numeric(portfolio_2007[ltv_col], errors='coerce').dropna()
            axes[0].hist(ltv_2007, bins=30, color=ChartStyle.COLORS['crisis'], alpha=0.7, edgecolor='black')
            axes[0].axvline(ltv_2007.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {ltv_2007.mean():.1f}%')
            axes[0].axvline(100, color='orange', linestyle=':', linewidth=2, label='100% LTV')
            axes[0].set_xlabel('Loan-to-Value (%)')
            axes[0].set_ylabel('Number of Loans')
            axes[0].set_title('2007 Portfolio', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 2024 distribution
            ltv_2024 = pd.to_numeric(portfolio_2024[ltv_col], errors='coerce').dropna()
            axes[1].hist(ltv_2024, bins=30, color=ChartStyle.COLORS['primary'], alpha=0.7, edgecolor='black')
            axes[1].axvline(ltv_2024.mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {ltv_2024.mean():.1f}%')
            axes[1].axvline(100, color='orange', linestyle=':', linewidth=2, label='100% LTV')
            axes[1].set_xlabel('Loan-to-Value (%)')
            axes[1].set_title('2024 Portfolio', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            fig.suptitle('LTV Distribution: 2007 vs 2024', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating LTV distribution chart: {e}")
            raise
    
    def plot_dti_distribution_comparison(
        self,
        portfolio_2007: pd.DataFrame,
        portfolio_2024: pd.DataFrame,
        dti_col: str = 'ORIGINAL_DEBT_TO_INCOME_RATIO'
    ) -> plt.Figure:
        """Plot DTI distribution comparison: 2007 vs 2024."""
        try:
            logger.info("Creating DTI distribution comparison chart...")
            
            fig, axes = plt.subplots(1, 2, figsize=ChartStyle.FIGURE_SIZE, sharey=True)
            
            # 2007 distribution
            dti_2007 = pd.to_numeric(portfolio_2007[dti_col], errors='coerce').dropna()
            axes[0].hist(dti_2007, bins=30, color=ChartStyle.COLORS['crisis'], alpha=0.7, edgecolor='black')
            axes[0].axvline(dti_2007.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {dti_2007.mean():.1f}%')
            axes[0].set_xlabel('Debt-to-Income Ratio (%)')
            axes[0].set_ylabel('Number of Loans')
            axes[0].set_title('2007 Portfolio', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 2024 distribution
            dti_2024 = pd.to_numeric(portfolio_2024[dti_col], errors='coerce').dropna()
            axes[1].hist(dti_2024, bins=30, color=ChartStyle.COLORS['primary'], alpha=0.7, edgecolor='black')
            axes[1].axvline(dti_2024.mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {dti_2024.mean():.1f}%')
            axes[1].set_xlabel('Debt-to-Income Ratio (%)')
            axes[1].set_title('2024 Portfolio', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            fig.suptitle('DTI Distribution: 2007 vs 2024', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating DTI distribution chart: {e}")
            raise
    
    def plot_cumulative_default_rates(
        self,
        default_rates_by_vintage: pd.DataFrame,
        vintage_col: str = 'VINTAGE_YEAR',
        default_rate_col: str = 'DEFAULT_RATE_PCT'
    ) -> plt.Figure:
        """Plot cumulative default rates by vintage year."""
        try:
            logger.info("Creating cumulative default rates chart...")
            
            fig, ax = plt.subplots(figsize=ChartStyle.FIGURE_SIZE)
            
            # Group by vintage and plot
            for vintage in sorted(default_rates_by_vintage[vintage_col].unique()):
                vintage_data = default_rates_by_vintage[default_rates_by_vintage[vintage_col] == vintage]
                ax.plot(vintage_data.index, vintage_data[default_rate_col], 
                       marker='o', linewidth=2, label=f'{vintage} Vintage', markersize=6)
            
            ax.set_xlabel('Months Since Origination')
            ax.set_ylabel('Cumulative Default Rate (%)')
            ax.set_title('Cumulative Default Rates by Vintage Year', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating cumulative default rates chart: {e}")
            raise
    
    def plot_economic_indicators_timeline(
        self,
        economic_data: pd.DataFrame,
        crisis_periods: Optional[List[Tuple[date, date, str]]] = None
    ) -> plt.Figure:
        """Plot economic indicators timeline with crisis periods marked."""
        try:
            logger.info("Creating economic indicators timeline chart...")
            
            fig, axes = plt.subplots(2, 2, figsize=ChartStyle.FIGURE_SIZE_LARGE)
            axes = axes.flatten()
            
            indicators = {
                'MORTGAGE30US': '30-Year Mortgage Rate (%)',
                'CSUSHPISA': 'Home Price Index',
                'UNRATE': 'Unemployment Rate (%)',
                'HOUST': 'Housing Starts (Thousands)'
            }
            
            for idx, (indicator, ylabel) in enumerate(indicators.items()):
                if indicator in economic_data.columns:
                    ax = axes[idx]
                    ax.plot(economic_data.index, economic_data[indicator], 
                           linewidth=2, color=ChartStyle.COLORS['primary'])
                    
                    # Mark crisis periods
                    if crisis_periods:
                        for start_date, end_date, label in crisis_periods:
                            ax.axvspan(start_date, end_date, alpha=0.2, color=ChartStyle.COLORS['crisis'], label=label)
                    
                    ax.set_xlabel('Date')
                    ax.set_ylabel(ylabel)
                    ax.set_title(indicator, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    if idx == 0 and crisis_periods:
                        ax.legend()
            
            fig.suptitle('Economic Indicators Timeline', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating economic indicators chart: {e}")
            raise
    
    def plot_waterfall_losses(
        self,
        scenario_results: Dict[str, pd.DataFrame]
    ) -> plt.Figure:
        """Plot waterfall chart: portfolio losses by scenario."""
        try:
            logger.info("Creating waterfall losses chart...")
            
            fig, ax = plt.subplots(figsize=ChartStyle.FIGURE_SIZE)
            
            scenarios = []
            losses = []
            colors_list = []
            
            for scenario_name, results in scenario_results.items():
                total_el = results['EL'].sum()
                scenarios.append(scenario_name)
                losses.append(total_el)
                
                if 'Severe' in scenario_name or 'Crisis' in scenario_name:
                    colors_list.append(ChartStyle.COLORS['danger'])
                elif 'Moderate' in scenario_name:
                    colors_list.append(ChartStyle.COLORS['warning'])
                else:
                    colors_list.append(ChartStyle.COLORS['primary'])
            
            bars = ax.bar(scenarios, losses, color=colors_list, alpha=0.8, edgecolor='black')
            
            # Add value labels on bars
            for bar, loss in zip(bars, losses):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'${loss/1e6:.1f}M',
                       ha='center', va='bottom', fontweight='bold')
            
            ax.set_ylabel('Expected Loss ($)')
            ax.set_title('Portfolio Losses by Stress Scenario', fontweight='bold')
            ax.set_xticklabels(scenarios, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating waterfall chart: {e}")
            raise
    
    def plot_loss_heatmap(
        self,
        stress_results: pd.DataFrame,
        fico_col: str = 'FICO_BUCKET',
        ltv_col: str = 'LTV_BUCKET',
        loss_col: str = 'EL_RATE_PCT'
    ) -> plt.Figure:
        """Plot heatmap: loss rates by FICO×LTV segment."""
        try:
            logger.info("Creating loss heatmap...")
            
            # Create pivot table
            pivot_data = stress_results.pivot_table(
                values=loss_col,
                index=fico_col,
                columns=ltv_col,
                aggfunc='mean'
            )
            
            fig, ax = plt.subplots(figsize=ChartStyle.FIGURE_SIZE)
            
            sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='YlOrRd', 
                       cbar_kws={'label': 'Loss Rate (%)'}, ax=ax)
            
            ax.set_xlabel('LTV Bucket')
            ax.set_ylabel('FICO Bucket')
            ax.set_title('Loss Rate Heatmap: FICO × LTV', fontweight='bold')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating heatmap: {e}")
            raise
    
    def plot_stressed_vs_base_defaults(
        self,
        base_pd: pd.Series,
        stressed_pd: pd.Series,
        scenario_name: str = "Stress Scenario"
    ) -> plt.Figure:
        """Plot bar chart: expected vs stressed default rates."""
        try:
            logger.info("Creating stressed vs base default rates chart...")
            
            fig, ax = plt.subplots(figsize=ChartStyle.FIGURE_SIZE_SMALL)
            
            categories = ['Base Case', scenario_name]
            values = [base_pd.mean() * 100, stressed_pd.mean() * 100]
            colors_list = [ChartStyle.COLORS['success'], ChartStyle.COLORS['danger']]
            
            bars = ax.bar(categories, values, color=colors_list, alpha=0.8, edgecolor='black')
            
            # Add value labels
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2f}%',
                       ha='center', va='bottom', fontweight='bold')
            
            ax.set_ylabel('Default Rate (%)')
            ax.set_title('Default Rate: Base vs Stressed', fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating default rates comparison chart: {e}")
            raise
    
    def plot_loss_by_segment(
        self,
        segment_analysis: pd.DataFrame,
        segment_col: str = 'RISK_SEGMENT',
        loss_col: str = 'TOTAL_EL'
    ) -> plt.Figure:
        """Plot stacked bar: loss breakdown by risk segment."""
        try:
            logger.info("Creating loss by segment chart...")
            
            # Get top segments
            top_segments = segment_analysis.nlargest(15, loss_col)
            
            fig, ax = plt.subplots(figsize=ChartStyle.FIGURE_SIZE_LARGE)
            
            bars = ax.barh(range(len(top_segments)), top_segments[loss_col], 
                          color=ChartStyle.COLORS['primary'], alpha=0.8, edgecolor='black')
            
            ax.set_yticks(range(len(top_segments)))
            ax.set_yticklabels(top_segments[segment_col])
            ax.set_xlabel('Total Expected Loss ($)')
            ax.set_title('Loss Breakdown by Risk Segment', fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add value labels
            for i, (idx, row) in enumerate(top_segments.iterrows()):
                ax.text(row[loss_col], i, f'${row[loss_col]/1e6:.1f}M',
                       va='center', ha='left', fontweight='bold')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating loss by segment chart: {e}")
            raise
    
    def plot_portfolio_comparison(
        self,
        portfolio_2007: pd.DataFrame,
        portfolio_2024: pd.DataFrame
    ) -> plt.Figure:
        """Plot side-by-side portfolio comparison metrics."""
        try:
            logger.info("Creating portfolio comparison chart...")
            
            fig, axes = plt.subplots(2, 2, figsize=ChartStyle.FIGURE_SIZE_LARGE)
            axes = axes.flatten()
            
            # Calculate metrics
            metrics = {
                'Avg FICO': [
                    portfolio_2007['CREDIT_SCORE'].mean(),
                    portfolio_2024['CREDIT_SCORE'].mean()
                ],
                'Avg LTV': [
                    portfolio_2007['ORIGINAL_LOAN_TO_VALUE'].mean(),
                    portfolio_2024['ORIGINAL_LOAN_TO_VALUE'].mean()
                ],
                'Avg DTI': [
                    portfolio_2007['ORIGINAL_DEBT_TO_INCOME_RATIO'].mean(),
                    portfolio_2024['ORIGINAL_DEBT_TO_INCOME_RATIO'].mean()
                ],
                'Portfolio Size': [
                    len(portfolio_2007),
                    len(portfolio_2024)
                ]
            }
            
            for idx, (metric_name, values) in enumerate(metrics.items()):
                ax = axes[idx]
                categories = ['2007', '2024']
                colors_list = [ChartStyle.COLORS['crisis'], ChartStyle.COLORS['primary']]
                
                bars = ax.bar(categories, values, color=colors_list, alpha=0.8, edgecolor='black')
                
                # Add value labels
                for bar, val in zip(bars, values):
                    height = bar.get_height()
                    if metric_name == 'Portfolio Size':
                        label = f'{int(val):,}'
                    else:
                        label = f'{val:.1f}'
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           label, ha='center', va='bottom', fontweight='bold')
                
                ax.set_ylabel(metric_name)
                ax.set_title(metric_name, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
            
            fig.suptitle('Portfolio Comparison: 2007 vs 2024', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating portfolio comparison chart: {e}")
            raise
    
    def plot_bubble_indicators(
        self,
        bubble_data: pd.DataFrame,
        date_col: str = 'date',
        yoy_col: str = 'yoy_hpi_growth',
        deviation_col: str = 'hpi_trend_deviation'
    ) -> plt.Figure:
        """Plot bubble indicators over time with warning zones."""
        try:
            logger.info("Creating bubble indicators chart...")
            
            fig, axes = plt.subplots(2, 1, figsize=ChartStyle.FIGURE_SIZE, sharex=True)
            
            dates = pd.to_datetime(bubble_data[date_col])
            
            # YoY HPI Growth
            axes[0].plot(dates, bubble_data[yoy_col], linewidth=2, color=ChartStyle.COLORS['primary'])
            axes[0].axhline(10, color=ChartStyle.COLORS['warning'], linestyle='--', 
                           linewidth=2, label='Warning Threshold (10%)')
            axes[0].fill_between(dates, 10, bubble_data[yoy_col].max(), 
                               where=(bubble_data[yoy_col] > 10), alpha=0.3, color=ChartStyle.COLORS['warning'])
            axes[0].set_ylabel('YoY HPI Growth (%)')
            axes[0].set_title('Year-over-Year Home Price Index Growth', fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Trend Deviation
            axes[1].plot(dates, bubble_data[deviation_col], linewidth=2, color=ChartStyle.COLORS['secondary'])
            axes[1].axhline(20, color=ChartStyle.COLORS['danger'], linestyle='--', 
                           linewidth=2, label='Warning Threshold (20%)')
            axes[1].axhline(-20, color=ChartStyle.COLORS['danger'], linestyle='--', linewidth=2)
            axes[1].fill_between(dates, -20, 20, alpha=0.3, color=ChartStyle.COLORS['danger'])
            axes[1].set_xlabel('Date')
            axes[1].set_ylabel('HPI Trend Deviation (%)')
            axes[1].set_title('HPI Deviation from Long-term Trend', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            fig.suptitle('Housing Bubble Warning Indicators', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating bubble indicators chart: {e}")
            raise


class ReportGenerator:
    """Generates comprehensive PDF reports."""
    
    def __init__(self, output_dir: Union[str, Path] = "outputs/reports"):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save reports.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
        logger.info(f"ReportGenerator initialized (output: {self.output_dir})")
    
    def _setup_custom_styles(self):
        """Set up custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2E86AB'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2E86AB'),
            spaceAfter=12,
            spaceBefore=12
        ))
    
    def generate_report(
        self,
        chart_builder: ChartBuilder,
        portfolio_data: Dict[str, Any],
        stress_results: Dict[str, pd.DataFrame],
        historical_comparison: Optional[Dict[str, Any]] = None,
        filename: str = "portfolio_stress_test_report"
    ) -> Path:
        """
        Generate comprehensive PDF report.
        
        Args:
            chart_builder: ChartBuilder instance with charts.
            portfolio_data: Dictionary with portfolio information.
            stress_results: Dictionary of stress test results.
            historical_comparison: Optional historical comparison data.
            filename: Base filename for report.
        
        Returns:
            Path to generated PDF.
        """
        try:
            logger.info(f"Generating PDF report: {filename}")
            
            report_path = self.output_dir / f"{filename}.pdf"
            doc = SimpleDocTemplate(str(report_path), pagesize=letter)
            story = []
            
            # Title page
            story.append(Paragraph("Mortgage Loan Portfolio Stress Test Report", self.styles['CustomTitle']))
            story.append(Spacer(1, 0.5*inch))
            story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}", self.styles['Normal']))
            story.append(PageBreak())
            
            # Executive Summary
            story.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
            story.append(self._create_executive_summary(portfolio_data, stress_results, historical_comparison))
            story.append(PageBreak())
            
            # Methodology
            story.append(Paragraph("Methodology", self.styles['SectionHeader']))
            story.append(self._create_methodology_section())
            story.append(PageBreak())
            
            # Results
            story.append(Paragraph("Results", self.styles['SectionHeader']))
            story.append(self._create_results_section(chart_builder, stress_results))
            story.append(PageBreak())
            
            # Recommendations
            story.append(Paragraph("Recommendations", self.styles['SectionHeader']))
            story.append(self._create_recommendations_section(stress_results))
            
            # Build PDF
            doc.build(story)
            
            logger.info(f"PDF report generated: {report_path}")
            return report_path
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {e}")
            raise
    
    def _create_executive_summary(
        self,
        portfolio_data: Dict[str, Any],
        stress_results: Dict[str, pd.DataFrame],
        historical_comparison: Optional[Dict[str, Any]]
    ) -> List:
        """Create executive summary section."""
        elements = []
        
        # Key findings
        elements.append(Paragraph("<b>Key Findings</b>", self.styles['Heading3']))
        
        total_loans = portfolio_data.get('total_loans', 0)
        elements.append(Paragraph(f"• Portfolio contains {total_loans:,} loans", self.styles['Normal']))
        
        # Loss projections
        elements.append(Paragraph("<b>Portfolio Loss Projections</b>", self.styles['Heading3']))
        loss_data = []
        loss_data.append(['Scenario', 'Expected Loss', 'EL Rate (%)'])
        
        for scenario_name, results in stress_results.items():
            total_el = results['EL'].sum()
            el_rate = (total_el / results['EAD'].sum() * 100) if results['EAD'].sum() > 0 else 0
            loss_data.append([
                scenario_name,
                f"${total_el:,.0f}",
                f"{el_rate:.2f}%"
            ])
        
        loss_table = Table(loss_data)
        loss_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E86AB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(loss_table)
        elements.append(Spacer(1, 0.2*inch))
        
        # Historical comparison
        if historical_comparison and 'peak_metrics' in historical_comparison:
            elements.append(Paragraph("<b>Comparison to 2008 Crisis</b>", self.styles['Heading3']))
            peak = historical_comparison['peak_metrics']
            elements.append(Paragraph(
                f"• 2008 Peak Default Rate: {peak.get('peak_default_rate', 0) * 100:.2f}%",
                self.styles['Normal']
            ))
            elements.append(Paragraph(
                f"• 2008 Peak Loss Rate: {peak.get('peak_loss_rate', 0) * 100:.2f}%",
                self.styles['Normal']
            ))
        
        return elements
    
    def _create_methodology_section(self) -> List:
        """Create methodology section."""
        elements = []
        
        elements.append(Paragraph("<b>Data Sources</b>", self.styles['Heading3']))
        elements.append(Paragraph(
            "• Freddie Mac Single-Family Loan-Level Dataset", self.styles['Normal']
        ))
        elements.append(Paragraph(
            "• FRED Economic Indicators (Federal Reserve Economic Data)", self.styles['Normal']
        ))
        
        elements.append(Spacer(1, 0.2*inch))
        elements.append(Paragraph("<b>Models</b>", self.styles['Heading3']))
        elements.append(Paragraph(
            "• Default Prediction: XGBoost classifier trained on 2006-2008 crisis data", 
            self.styles['Normal']
        ))
        elements.append(Paragraph(
            "• LGD Prediction: XGBoost regressor trained on historical foreclosure data", 
            self.styles['Normal']
        ))
        
        elements.append(Spacer(1, 0.2*inch))
        elements.append(Paragraph("<b>Stress Scenarios</b>", self.styles['Heading3']))
        elements.append(Paragraph(
            "• Moderate Correction: 20% HPI decline, 6% unemployment", self.styles['Normal']
        ))
        elements.append(Paragraph(
            "• Severe Crisis: 35% HPI decline, 9% unemployment", self.styles['Normal']
        ))
        
        return elements
    
    def _create_results_section(
        self,
        chart_builder: ChartBuilder,
        stress_results: Dict[str, pd.DataFrame]
    ) -> List:
        """Create results section with embedded charts."""
        elements = []
        
        elements.append(Paragraph(
            "The following charts and tables present detailed stress test results.",
            self.styles['Normal']
        ))
        elements.append(Spacer(1, 0.2*inch))
        
        # Add chart placeholders (charts should be saved separately)
        elements.append(Paragraph(
            "<i>Note: Charts are saved separately in the visualizations directory.</i>",
            self.styles['Normal']
        ))
        
        return elements
    
    def _create_recommendations_section(
        self,
        stress_results: Dict[str, pd.DataFrame]
    ) -> List:
        """Create recommendations section."""
        elements = []
        
        elements.append(Paragraph("<b>High-Risk Loan Identification</b>", self.styles['Heading3']))
        elements.append(Paragraph(
            "Loans with high LTV (>95%), low FICO (<660), and high DTI (>43%) "
            "show significantly higher default probabilities under stress scenarios.",
            self.styles['Normal']
        ))
        
        elements.append(Spacer(1, 0.2*inch))
        elements.append(Paragraph("<b>Portfolio Risk Mitigation</b>", self.styles['Heading3']))
        elements.append(Paragraph(
            "• Consider reducing exposure to high-risk segments", self.styles['Normal']
        ))
        elements.append(Paragraph(
            "• Implement stricter underwriting standards for high-LTV loans", self.styles['Normal']
        ))
        elements.append(Paragraph(
            "• Monitor economic indicators for early warning signals", self.styles['Normal']
        ))
        
        return elements

