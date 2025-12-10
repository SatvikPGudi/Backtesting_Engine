"""
Example script for training and using default prediction models.

This script demonstrates how to:
1. Segment loans by risk characteristics
2. Calculate historical default rates by segment
3. Train ML models to predict default probability
4. Evaluate model performance
5. Make predictions on new loans
"""

import logging
from pathlib import Path
from src.models.default_model import (
    LoanRiskSegmenter,
    DefaultRateCalculator,
    DefaultPredictor
)
from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging
from src.economic.fred_fetcher import FREDFetcher

# Set up logging
setup_logging(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_segment_loans():
    """Example: Segment loans by risk characteristics."""
    logger.info("=== Segmenting Loans by Risk Characteristics ===")
    
    # Load loan data (update paths to match your files)
    orig_file = Path("data/sample_orig_2006.txt")
    perf_file = Path("data/sample_svcg_2006.txt")
    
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
        
        # Segment loans
        segmenter = LoanRiskSegmenter()
        segmented_loans = segmenter.segment_loans(merged_loans)
        
        logger.info(f"Segmented {len(segmented_loans)} loans")
        logger.info(f"Risk segments: {segmented_loans['RISK_SEGMENT'].value_counts().head(10)}")
        
        return segmented_loans, merged_loans
        
    except Exception as e:
        logger.error(f"Error segmenting loans: {e}")
        return None, None


def example_calculate_default_rates(segmented_loans, merged_loans):
    """Example: Calculate historical default rates by segment."""
    logger.info("=== Calculating Historical Default Rates ===")
    
    if segmented_loans is None or merged_loans is None:
        logger.warning("No loan data available. Run example_segment_loans() first.")
        return None
    
    try:
        # Load performance data separately for default calculation
        # (We already have it in merged_loans, but this shows the process)
        perf_file = Path("data/sample_svcg_2006.txt")
        
        if not perf_file.exists():
            logger.warning(f"Performance file not found: {perf_file}")
            return None
        
        loader = FreddieMacLoader(use_dask=False)
        performance_df = loader.load_performance_file(perf_file, compute=True)
        
        # Calculate default rates
        calculator = DefaultRateCalculator(default_threshold_days=90)
        default_rates = calculator.calculate_default_rates(
            loan_df=segmented_loans,
            performance_df=performance_df,
            months=[12, 24, 36]
        )
        
        logger.info(f"Calculated default rates for {len(default_rates)} segment combinations")
        logger.info("\nTop 10 highest default rate segments:")
        top_segments = default_rates.nlargest(10, 'DEFAULT_RATE_PCT')
        for _, row in top_segments.iterrows():
            logger.info(
                f"  {row['SEGMENT_TYPE']}={row['SEGMENT_VALUE']}: "
                f"{row['DEFAULT_RATE_PCT']:.2f}% "
                f"({row['DEFAULTED_LOANS']}/{row['TOTAL_LOANS']} loans)"
            )
        
        # Save results
        output_file = Path("data/default_rates_by_segment.csv")
        default_rates.to_csv(output_file, index=False)
        logger.info(f"\nDefault rates saved to {output_file}")
        
        return default_rates
        
    except Exception as e:
        logger.error(f"Error calculating default rates: {e}")
        return None


def example_train_model(segmented_loans, merged_loans):
    """Example: Train default prediction model."""
    logger.info("=== Training Default Prediction Model ===")
    
    if segmented_loans is None or merged_loans is None:
        logger.warning("No loan data available. Run example_segment_loans() first.")
        return None
    
    try:
        # Prepare default labels
        calculator = DefaultRateCalculator()
        
        # Use performance data from merged_loans
        # Extract performance columns
        perf_cols = ['CURRENT_LOAN_DELINQUENCY_STATUS', 'FORECLOSURE_DATE', 'ZERO_BALANCE_CODE']
        perf_data = merged_loans[['LOAN_ID'] + [col for col in perf_cols if col in merged_loans.columns]]
        
        loan_defaults = calculator.identify_defaults(perf_data)
        
        # Merge with segmented loans
        training_data = segmented_loans.merge(loan_defaults, on='LOAN_ID', how='left')
        training_data['HAS_DEFAULTED'] = training_data['HAS_DEFAULTED'].fillna(False)
        
        default_rate = training_data['HAS_DEFAULTED'].mean() * 100
        logger.info(f"Overall default rate: {default_rate:.2f}%")
        logger.info(f"Defaulted loans: {training_data['HAS_DEFAULTED'].sum()} / {len(training_data)}")
        
        # Try to load economic data (optional)
        economic_data = None
        try:
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
                logger.info("Loaded economic indicators for training")
        except Exception as e:
            logger.info(f"Economic data not available: {e}")
        
        # Train XGBoost model
        logger.info("\nTraining XGBoost model...")
        predictor_xgb = DefaultPredictor(model_type='xgboost', use_economic_features=(economic_data is not None))
        
        metrics_xgb = predictor_xgb.train(
            loan_df=training_data,
            default_labels=training_data['HAS_DEFAULTED'],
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
        
        # Train Logistic Regression model for comparison
        logger.info("\nTraining Logistic Regression model...")
        predictor_lr = DefaultPredictor(model_type='logistic', use_economic_features=(economic_data is not None))
        
        metrics_lr = predictor_lr.train(
            loan_df=training_data,
            default_labels=training_data['HAS_DEFAULTED'],
            economic_df=economic_data,
            test_size=0.2,
            random_state=42,
            cv_folds=5
        )
        
        # Compare models
        logger.info("\n=== Model Comparison ===")
        logger.info(f"XGBoost - Test AUC: {metrics_xgb['test_auc']:.4f}, Precision: {metrics_xgb['test_precision']:.4f}, Recall: {metrics_xgb['test_recall']:.4f}")
        logger.info(f"Logistic - Test AUC: {metrics_lr['test_auc']:.4f}, Precision: {metrics_lr['test_precision']:.4f}, Recall: {metrics_lr['test_recall']:.4f}")
        
        # Save best model (XGBoost typically performs better)
        model_file = Path("models/default_predictor_xgb.pkl")
        predictor_xgb.save_model(model_file)
        logger.info(f"\nModel saved to {model_file}")
        
        return predictor_xgb, metrics_xgb
        
    except Exception as e:
        logger.error(f"Error training model: {e}")
        return None, None


def example_predict_defaults(predictor, segmented_loans):
    """Example: Predict default probabilities for loans."""
    logger.info("=== Predicting Default Probabilities ===")
    
    if predictor is None or segmented_loans is None:
        logger.warning("No model or loan data available.")
        return None
    
    try:
        # Try to load economic data (optional)
        economic_data = None
        try:
            fetcher = FREDFetcher(require_api_key=False)
            econ_file = Path("data/economic/fred_indicators.csv")
            if econ_file.exists():
                economic_data = fetcher.load_from_csv(econ_file)
        except Exception:
            pass
        
        # Predict default probabilities
        logger.info("Predicting default probabilities...")
        default_probs = predictor.predict_proba(
            loan_df=segmented_loans,
            economic_df=economic_data
        )
        
        # Add predictions to loan data
        results = segmented_loans.copy()
        results['DEFAULT_PROBABILITY'] = default_probs
        
        # Show predictions by risk segment
        logger.info("\nAverage default probability by FICO bucket:")
        fico_probs = results.groupby('FICO_BUCKET')['DEFAULT_PROBABILITY'].agg(['mean', 'count'])
        for bucket, row in fico_probs.iterrows():
            logger.info(f"  {bucket}: {row['mean']:.4f} ({int(row['count'])} loans)")
        
        logger.info("\nAverage default probability by LTV bucket:")
        ltv_probs = results.groupby('LTV_BUCKET')['DEFAULT_PROBABILITY'].agg(['mean', 'count'])
        for bucket, row in ltv_probs.iterrows():
            logger.info(f"  {bucket}: {row['mean']:.4f} ({int(row['count'])} loans)")
        
        # Show high-risk loans
        high_risk = results.nlargest(10, 'DEFAULT_PROBABILITY')[
            ['LOAN_ID', 'FICO_BUCKET', 'LTV_BUCKET', 'DTI_BUCKET', 'DEFAULT_PROBABILITY']
        ]
        logger.info("\nTop 10 highest risk loans:")
        for _, row in high_risk.iterrows():
            logger.info(
                f"  Loan {row['LOAN_ID']}: "
                f"FICO={row['FICO_BUCKET']}, LTV={row['LTV_BUCKET']}, "
                f"DTI={row['DTI_BUCKET']}, Prob={row['DEFAULT_PROBABILITY']:.4f}"
            )
        
        # Save predictions
        output_file = Path("data/loan_default_predictions.csv")
        results[['LOAN_ID', 'FICO_BUCKET', 'LTV_BUCKET', 'DTI_BUCKET', 'DEFAULT_PROBABILITY']].to_csv(
            output_file, index=False
        )
        logger.info(f"\nPredictions saved to {output_file}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error predicting defaults: {e}")
        return None


def example_load_and_predict():
    """Example: Load saved model and make predictions."""
    logger.info("=== Loading Saved Model and Making Predictions ===")
    
    model_file = Path("models/default_predictor_xgb.pkl")
    
    if not model_file.exists():
        logger.warning(f"Model file not found: {model_file}")
        logger.info("Train a model first using example_train_model()")
        return None
    
    try:
        # Load model
        predictor = DefaultPredictor(model_type='xgboost')
        predictor.load_model(model_file)
        logger.info(f"Model loaded from {model_file}")
        
        # Load new loan data for prediction
        orig_file = Path("data/sample_orig_2007.txt")
        
        if not orig_file.exists():
            logger.warning(f"Loan data file not found: {orig_file}")
            logger.info("Update path to your loan data file")
            return None
        
        loader = FreddieMacLoader(use_dask=False)
        orig_loans = loader.load_origination_file(orig_file, compute=True)
        
        # Segment loans
        segmenter = LoanRiskSegmenter()
        segmented_loans = segmenter.segment_loans(orig_loans)
        
        # Make predictions
        results = example_predict_defaults(predictor, segmented_loans)
        
        return results
        
    except Exception as e:
        logger.error(f"Error loading model and predicting: {e}")
        return None


if __name__ == "__main__":
    logger.info("Starting default model examples...")
    
    # Example 1: Segment loans
    segmented_loans, merged_loans = example_segment_loans()
    
    # Example 2: Calculate default rates
    if segmented_loans is not None:
        default_rates = example_calculate_default_rates(segmented_loans, merged_loans)
    
    # Example 3: Train model
    if segmented_loans is not None:
        predictor, metrics = example_train_model(segmented_loans, merged_loans)
        
        # Example 4: Make predictions
        if predictor is not None:
            predictions = example_predict_defaults(predictor, segmented_loans)
    
    # Example 5: Load saved model and predict (commented out - uncomment when model is saved)
    # example_load_and_predict()
    
    logger.info("Examples completed!")

