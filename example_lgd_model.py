"""
Example script for LGD (Loss Given Default) model workflow.

This script demonstrates how to:
1. Calculate actual LGD from historical default data
2. Analyze LGD by risk factors
3. Train ML models to predict LGD
4. Calculate Expected Loss (PD × LGD × EAD)
"""

import logging
from pathlib import Path
from src.models.lgd_model import (
    LGDCalculator,
    LGDPredictor,
    ExpectedLossCalculator
)
from src.models.default_model import DefaultPredictor
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging
from src.economic.fred_fetcher import FREDFetcher

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_calculate_historical_lgd():
    """Example: Calculate actual LGD from historical default data."""
    logger.info("=== Calculating Historical LGD ===")
    
    # Load loan data (update paths to match your files)
    orig_file = Path("data/sample_orig_2008.txt")
    perf_file = Path("data/sample_svcg_2008.txt")
    
    if not orig_file.exists() or not perf_file.exists():
        logger.warning(
            f"Loan data files not found. Update paths in script.\n"
            f"Expected: {orig_file} and {perf_file}"
        )
        return None, None
    
    try:
        # Load and merge loan data
        loader = FreddieMacLoader(use_dask=False)
        merger = FreddieMacMerger(loader=loader, use_dask=False)
        
        logger.info("Loading loan data...")
        merged_loans = merger.merge_from_files(
            origination_file=orig_file,
            performance_file=perf_file,
            how='inner',
            compute=True
        )
        
        # Identify defaults
        from src.models.default_model import DefaultRateCalculator
        calculator = DefaultRateCalculator()
        loan_defaults = calculator.identify_defaults(merged_loans)
        
        # Filter to defaulted loans only
        defaulted_loans = merged_loans.merge(loan_defaults, on='LOAN_ID', how='inner')
        defaulted_loans = defaulted_loans[defaulted_loans['HAS_DEFAULTED'] == True]
        
        logger.info(f"Found {len(defaulted_loans)} defaulted loans")
        
        # Calculate LGD
        lgd_calc = LGDCalculator()
        lgd_data = lgd_calc.calculate_lgd(
            default_df=defaulted_loans,
            unpaid_balance_col='CURRENT_ACTUAL_UPB'
        )
        
        logger.info(f"\nLGD Statistics:")
        logger.info(f"  Mean LGD: {lgd_data['lgd'].mean():.2f}%")
        logger.info(f"  Median LGD: {lgd_data['lgd'].median():.2f}%")
        logger.info(f"  Std Dev: {lgd_data['lgd'].std():.2f}%")
        logger.info(f"  Min: {lgd_data['lgd'].min():.2f}%")
        logger.info(f"  Max: {lgd_data['lgd'].max():.2f}%")
        
        # Save results
        output_file = Path("data/historical_lgd.csv")
        lgd_data[['LOAN_ID', 'unpaid_balance', 'total_recoveries', 'loss_amount', 'lgd']].to_csv(
            output_file, index=False
        )
        logger.info(f"\nHistorical LGD data saved to {output_file}")
        
        return lgd_data, defaulted_loans
        
    except Exception as e:
        logger.error(f"Error calculating historical LGD: {e}")
        return None, None


def example_analyze_lgd_by_factors(lgd_data, defaulted_loans):
    """Example: Analyze LGD by risk factors."""
    logger.info("=== Analyzing LGD by Risk Factors ===")
    
    if lgd_data is None or defaulted_loans is None:
        logger.warning("No LGD data available. Run example_calculate_historical_lgd() first.")
        return None
    
    try:
        lgd_calc = LGDCalculator()
        
        # Merge LGD with loan characteristics
        lgd_with_loans = lgd_data.merge(
            defaulted_loans[['LOAN_ID', 'ORIGINAL_LOAN_TO_VALUE', 'PROPERTY_TYPE', 'ORIGINATION_DATE']],
            on='LOAN_ID',
            how='left'
        )
        
        # Analyze by factors
        lgd_analysis = lgd_calc.analyze_lgd_by_factors(
            lgd_df=lgd_with_loans,
            ltv_col='ORIGINAL_LOAN_TO_VALUE',
            property_type_col='PROPERTY_TYPE',
            date_col='ORIGINATION_DATE'
        )
        
        logger.info(f"\nLGD Analysis by Factors:")
        logger.info(f"\nBy LTV:")
        ltv_analysis = lgd_analysis[lgd_analysis['factor'] == 'LTV'].sort_values('mean_lgd', ascending=False)
        for _, row in ltv_analysis.iterrows():
            logger.info(
                f"  {row['value']}: {row['mean_lgd']:.2f}% "
                f"(median: {row['median_lgd']:.2f}%, n={int(row['count'])})"
            )
        
        logger.info(f"\nBy Property Type:")
        prop_analysis = lgd_analysis[lgd_analysis['factor'] == 'Property_Type'].sort_values('mean_lgd', ascending=False)
        for _, row in prop_analysis.iterrows():
            logger.info(
                f"  {row['value']}: {row['mean_lgd']:.2f}% "
                f"(median: {row['median_lgd']:.2f}%, n={int(row['count'])})"
            )
        
        # Save analysis
        output_file = Path("data/lgd_analysis_by_factors.csv")
        lgd_analysis.to_csv(output_file, index=False)
        logger.info(f"\nLGD analysis saved to {output_file}")
        
        return lgd_analysis
        
    except Exception as e:
        logger.error(f"Error analyzing LGD by factors: {e}")
        return None


def example_train_lgd_model(lgd_data, defaulted_loans):
    """Example: Train LGD prediction model."""
    logger.info("=== Training LGD Prediction Model ===")
    
    if lgd_data is None or defaulted_loans is None:
        logger.warning("No LGD data available. Run example_calculate_historical_lgd() first.")
        return None
    
    try:
        # Merge LGD with loan characteristics
        training_data = lgd_data.merge(
            defaulted_loans[['LOAN_ID', 'ORIGINAL_LOAN_TO_VALUE', 'CREDIT_SCORE', 
                           'ORIGINAL_DEBT_TO_INCOME_RATIO', 'PROPERTY_TYPE', 
                           'OCCUPANCY_STATUS', 'ORIGINAL_UPB']],
            on='LOAN_ID',
            how='left'
        )
        
        # Filter to valid LGD values
        training_data = training_data[training_data['lgd'].notna()]
        training_data = training_data[training_data['lgd'] >= 0]
        training_data = training_data[training_data['lgd'] <= 100]
        
        logger.info(f"Training on {len(training_data)} defaulted loans with valid LGD")
        
        # Try to load economic data for HPI changes
        hpi_change = -20.0  # Example: 20% price decline (2008 crisis)
        economic_data = None
        try:
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
                logger.info("Loaded economic indicators for training")
        except Exception as e:
            logger.info(f"Economic data not available, using default HPI change: {hpi_change}%")
        
        # Train XGBoost model
        logger.info("\nTraining XGBoost LGD model...")
        predictor_xgb = LGDPredictor(model_type='xgboost', use_hpi_features=True)
        
        metrics_xgb = predictor_xgb.train(
            loan_df=training_data,
            lgd_labels=training_data['lgd'],
            hpi_change=hpi_change,
            economic_df=economic_data,
            test_size=0.2,
            random_state=42,
            cv_folds=5
        )
        
        # Show feature importance
        logger.info("\nTop 10 most important features (XGBoost):")
        importance = predictor_xgb.get_feature_importance(top_n=10)
        for _, row in importance.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Train Random Forest model for comparison
        logger.info("\nTraining Random Forest LGD model...")
        predictor_rf = LGDPredictor(model_type='random_forest', use_hpi_features=True)
        
        metrics_rf = predictor_rf.train(
            loan_df=training_data,
            lgd_labels=training_data['lgd'],
            hpi_change=hpi_change,
            economic_df=economic_data,
            test_size=0.2,
            random_state=42,
            cv_folds=5
        )
        
        # Compare models
        logger.info("\n=== Model Comparison ===")
        logger.info(f"XGBoost - Test RMSE: {metrics_xgb['test_rmse']:.4f}, MAE: {metrics_xgb['test_mae']:.4f}, R²: {metrics_xgb['test_r2']:.4f}")
        logger.info(f"Random Forest - Test RMSE: {metrics_rf['test_rmse']:.4f}, MAE: {metrics_rf['test_mae']:.4f}, R²: {metrics_rf['test_r2']:.4f}")
        
        # Save best model (XGBoost typically performs better)
        model_file = Path("models/lgd_predictor_xgb.pkl")
        predictor_xgb.save_model(model_file)
        logger.info(f"\nModel saved to {model_file}")
        
        return predictor_xgb, metrics_xgb
        
    except Exception as e:
        logger.error(f"Error training LGD model: {e}")
        return None, None


def example_predict_lgd(predictor, loan_data, hpi_change=-20.0):
    """Example: Predict LGD for loans."""
    logger.info("=== Predicting LGD for Loans ===")
    
    if predictor is None or loan_data is None:
        logger.warning("No model or loan data available.")
        return None
    
    try:
        # Predict LGD
        logger.info(f"Predicting LGD with HPI change: {hpi_change}%")
        lgd_predictions = predictor.predict(
            loan_df=loan_data,
            hpi_change=hpi_change
        )
        
        # Add predictions to loan data
        results = loan_data.copy()
        results['PREDICTED_LGD'] = lgd_predictions
        
        # Show predictions by LTV
        logger.info("\nAverage predicted LGD by original LTV:")
        if 'ORIGINAL_LOAN_TO_VALUE' in results.columns:
            ltv_buckets = [(0, 80, '<80%'), (80, 90, '80-90%'), (90, 95, '90-95%'), (95, 100, '95-100%'), (100, 200, '>100%')]
            results['ltv_bucket'] = results['ORIGINAL_LOAN_TO_VALUE'].apply(
                lambda x: next((label for min_val, max_val, label in ltv_buckets if min_val <= x < max_val), 'Unknown')
            )
            ltv_lgd = results.groupby('ltv_bucket')['PREDICTED_LGD'].agg(['mean', 'count'])
            for bucket, row in ltv_lgd.iterrows():
                logger.info(f"  {bucket}: {row['mean']:.2f}% ({int(row['count'])} loans)")
        
        # Show high LGD loans
        high_lgd = results.nlargest(10, 'PREDICTED_LGD')[
            ['LOAN_ID', 'ORIGINAL_LOAN_TO_VALUE', 'CREDIT_SCORE', 'PREDICTED_LGD']
        ]
        logger.info("\nTop 10 highest predicted LGD loans:")
        for _, row in high_lgd.iterrows():
            logger.info(
                f"  Loan {row['LOAN_ID']}: "
                f"LTV={row['ORIGINAL_LOAN_TO_VALUE']:.1f}%, "
                f"FICO={row['CREDIT_SCORE']:.0f}, "
                f"LGD={row['PREDICTED_LGD']:.2f}%"
            )
        
        # Save predictions
        output_file = Path("data/loan_lgd_predictions.csv")
        results[['LOAN_ID', 'ORIGINAL_LOAN_TO_VALUE', 'CREDIT_SCORE', 'PREDICTED_LGD']].to_csv(
            output_file, index=False
        )
        logger.info(f"\nLGD predictions saved to {output_file}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error predicting LGD: {e}")
        return None


def example_calculate_expected_loss(loan_data, pd_predictor, lgd_predictor):
    """Example: Calculate Expected Loss (PD × LGD × EAD)."""
    logger.info("=== Calculating Expected Loss ===")
    
    if loan_data is None:
        logger.warning("No loan data available.")
        return None
    
    try:
        # Predict PD (if model available)
        pd_values = None
        try:
            if pd_predictor and pd_predictor.is_trained:
                logger.info("Predicting Probability of Default...")
                pd_probs = pd_predictor.predict_proba(loan_data)
                pd_values = pd_probs / 100  # Convert to 0-1
                logger.info(f"Mean PD: {pd_values.mean():.4f}")
            else:
                # Use default rate as proxy
                logger.info("Using default rate as proxy for PD...")
                default_rate = 0.05  # 5% default rate
                pd_values = pd.Series([default_rate] * len(loan_data), index=loan_data.index)
        except Exception as e:
            logger.warning(f"Could not predict PD: {e}, using default rate")
            default_rate = 0.05
            pd_values = pd.Series([default_rate] * len(loan_data), index=loan_data.index)
        
        # Predict LGD
        logger.info("Predicting Loss Given Default...")
        hpi_change = -20.0  # 20% price decline scenario
        lgd_values = lgd_predictor.predict(loan_data, hpi_change=hpi_change) / 100  # Convert to 0-1
        
        # Calculate Expected Loss
        el_calc = ExpectedLossCalculator()
        el_results = el_calc.calculate_expected_loss(
            loan_df=loan_data,
            pd_values=pd_values,
            lgd_values=lgd_values,
            ead_col='ORIGINAL_UPB'
        )
        
        # Portfolio-level EL
        portfolio_el = el_calc.calculate_portfolio_el(el_results)
        logger.info(f"\nPortfolio Expected Loss:")
        logger.info(f"  Total EL: ${portfolio_el['EL'].iloc[0]:,.2f}")
        logger.info(f"  Total EAD: ${portfolio_el['EAD'].iloc[0]:,.2f}")
        logger.info(f"  EL Rate: {portfolio_el['EL_RATE'].iloc[0]:.2f}%")
        logger.info(f"  Average PD: {portfolio_el['PD'].iloc[0]:.4f}")
        logger.info(f"  Average LGD: {portfolio_el['LGD'].iloc[0]:.4f}")
        
        # EL by risk segment
        if 'ORIGINAL_LOAN_TO_VALUE' in el_results.columns:
            ltv_buckets = [(0, 80, '<80%'), (80, 90, '80-90%'), (90, 95, '90-95%'), (95, 100, '95-100%'), (100, 200, '>100%')]
            el_results['ltv_bucket'] = el_results['ORIGINAL_LOAN_TO_VALUE'].apply(
                lambda x: next((label for min_val, max_val, label in ltv_buckets if min_val <= x < max_val), 'Unknown')
            )
            
            el_by_ltv = el_calc.calculate_portfolio_el(el_results, group_by=['ltv_bucket'])
            logger.info(f"\nExpected Loss by LTV:")
            for _, row in el_by_ltv.iterrows():
                logger.info(
                    f"  {row['ltv_bucket']}: EL=${row['EL']:,.2f}, "
                    f"EL Rate={row['EL_RATE']:.2f}%, "
                    f"Avg PD={row['PD']:.4f}, Avg LGD={row['LGD']:.4f}"
                )
        
        # Save results
        output_file = Path("data/expected_loss.csv")
        el_results[['LOAN_ID', 'PD', 'LGD', 'EAD', 'EL', 'EL_PCT']].to_csv(
            output_file, index=False
        )
        logger.info(f"\nExpected Loss results saved to {output_file}")
        
        return el_results
        
    except Exception as e:
        logger.error(f"Error calculating expected loss: {e}")
        return None


if __name__ == "__main__":
    logger.info("Starting LGD model examples...")
    
    # Example 1: Calculate historical LGD
    lgd_data, defaulted_loans = example_calculate_historical_lgd()
    
    # Example 2: Analyze LGD by factors
    if lgd_data is not None:
        lgd_analysis = example_analyze_lgd_by_factors(lgd_data, defaulted_loans)
    
    # Example 3: Train LGD model
    if lgd_data is not None:
        lgd_predictor, metrics = example_train_lgd_model(lgd_data, defaulted_loans)
        
        # Example 4: Predict LGD for new loans
        if lgd_predictor is not None:
            # Load new loan data for prediction
            orig_file = Path("data/sample_orig_2007.txt")
            if orig_file.exists():
                loader = FreddieMacLoader(use_dask=False)
                new_loans = loader.load_origination_file(orig_file, compute=True)
                lgd_predictions = example_predict_lgd(lgd_predictor, new_loans, hpi_change=-20.0)
                
                # Example 5: Calculate Expected Loss
                # Try to load PD predictor if available
                pd_predictor = None
                try:
                    pd_predictor = DefaultPredictor(model_type='xgboost')
                    pd_model_file = Path("models/default_predictor_xgb.pkl")
                    if pd_model_file.exists():
                        pd_predictor.load_model(pd_model_file)
                        logger.info("Loaded PD predictor model")
                except Exception as e:
                    logger.info(f"PD predictor not available: {e}")
                
                el_results = example_calculate_expected_loss(new_loans, pd_predictor, lgd_predictor)
    
    logger.info("Examples completed!")

