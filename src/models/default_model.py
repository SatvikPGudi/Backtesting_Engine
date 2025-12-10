"""
Default prediction model based on historical 2006-2008 crisis data.

Includes loan segmentation, historical default rate calculation,
and ML-based default probability prediction.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any
from datetime import datetime, date
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class LoanRiskSegmenter:
    """Segments loans by risk characteristics."""
    
    # Default bucket definitions
    FICO_BUCKETS = [
        (0, 620, '<620'),
        (620, 660, '620-660'),
        (660, 700, '660-700'),
        (700, 740, '700-740'),
        (740, 850, '740+')
    ]
    
    LTV_BUCKETS = [
        (0, 80, '<80%'),
        (80, 90, '80-90%'),
        (90, 95, '90-95%'),
        (95, 100, '95-100%'),
        (100, 200, '>100%')
    ]
    
    DTI_BUCKETS = [
        (0, 36, '<36%'),
        (36, 43, '36-43%'),
        (43, 50, '43-50%'),
        (50, 100, '>50%')
    ]
    
    def __init__(
        self,
        fico_buckets: Optional[List[Tuple[float, float, str]]] = None,
        ltv_buckets: Optional[List[Tuple[float, float, str]]] = None,
        dti_buckets: Optional[List[Tuple[float, float, str]]] = None
    ):
        """
        Initialize the loan risk segmenter.
        
        Args:
            fico_buckets: Custom FICO score buckets [(min, max, label), ...].
            ltv_buckets: Custom LTV buckets [(min, max, label), ...].
            dti_buckets: Custom DTI buckets [(min, max, label), ...].
        """
        self.fico_buckets = fico_buckets or self.FICO_BUCKETS
        self.ltv_buckets = ltv_buckets or self.LTV_BUCKETS
        self.dti_buckets = dti_buckets or self.DTI_BUCKETS
        
        logger.info("LoanRiskSegmenter initialized")
    
    def _bucketize(
        self,
        value: float,
        buckets: List[Tuple[float, float, str]],
        default: str = 'Unknown'
    ) -> str:
        """Assign value to appropriate bucket."""
        if pd.isna(value):
            return default
        
        for min_val, max_val, label in buckets:
            if min_val <= value < max_val:
                return label
        
        return default
    
    def segment_fico(self, fico_scores: pd.Series) -> pd.Series:
        """Segment FICO scores into buckets."""
        return fico_scores.apply(lambda x: self._bucketize(x, self.fico_buckets))
    
    def segment_ltv(self, ltv_values: pd.Series) -> pd.Series:
        """Segment LTV ratios into buckets."""
        return ltv_values.apply(lambda x: self._bucketize(x, self.ltv_buckets))
    
    def segment_dti(self, dti_values: pd.Series) -> pd.Series:
        """Segment DTI ratios into buckets."""
        return dti_values.apply(lambda x: self._bucketize(x, self.dti_buckets))
    
    def segment_loans(self, loan_df: pd.DataFrame) -> pd.DataFrame:
        """
        Segment loans by all risk characteristics.
        
        Args:
            loan_df: DataFrame with loan data. Must contain:
                    - CREDIT_SCORE or FICO score column
                    - ORIGINAL_LOAN_TO_VALUE or LTV column
                    - ORIGINAL_DEBT_TO_INCOME_RATIO or DTI column
                    - PROPERTY_TYPE (optional)
                    - OCCUPANCY_STATUS (optional)
        
        Returns:
            DataFrame with added segmentation columns.
        """
        try:
            logger.info("Segmenting loans by risk characteristics...")
            
            df = loan_df.copy()
            
            # Map column names (handle variations)
            fico_col = None
            ltv_col = None
            dti_col = None
            
            for col in df.columns:
                col_upper = col.upper()
                if 'FICO' in col_upper or 'CREDIT_SCORE' in col_upper:
                    fico_col = col
                elif 'LTV' in col_upper or 'LOAN_TO_VALUE' in col_upper:
                    ltv_col = col
                elif 'DTI' in col_upper or 'DEBT_TO_INCOME' in col_upper:
                    dti_col = col
            
            # Segment FICO
            if fico_col:
                df['FICO_BUCKET'] = self.segment_fico(df[fico_col])
            else:
                logger.warning("FICO/CREDIT_SCORE column not found")
                df['FICO_BUCKET'] = 'Unknown'
            
            # Segment LTV
            if ltv_col:
                df['LTV_BUCKET'] = self.segment_ltv(df[ltv_col])
            else:
                logger.warning("LTV/LOAN_TO_VALUE column not found")
                df['LTV_BUCKET'] = 'Unknown'
            
            # Segment DTI
            if dti_col:
                df['DTI_BUCKET'] = self.segment_dti(df[dti_col])
            else:
                logger.warning("DTI/DEBT_TO_INCOME column not found")
                df['DTI_BUCKET'] = 'Unknown'
            
            # Property type (categorical, no bucketing needed)
            if 'PROPERTY_TYPE' in df.columns:
                df['PROPERTY_TYPE_BUCKET'] = df['PROPERTY_TYPE'].fillna('Unknown').astype(str)
            else:
                logger.warning("PROPERTY_TYPE column not found")
                df['PROPERTY_TYPE_BUCKET'] = 'Unknown'
            
            # Occupancy status (categorical, no bucketing needed)
            if 'OCCUPANCY_STATUS' in df.columns:
                df['OCCUPANCY_BUCKET'] = df['OCCUPANCY_STATUS'].fillna('Unknown').astype(str)
            else:
                logger.warning("OCCUPANCY_STATUS column not found")
                df['OCCUPANCY_BUCKET'] = 'Unknown'
            
            # Create composite segment
            df['RISK_SEGMENT'] = (
                df['FICO_BUCKET'].astype(str) + '_' +
                df['LTV_BUCKET'].astype(str) + '_' +
                df['DTI_BUCKET'].astype(str)
            )
            
            logger.info(f"Segmented {len(df)} loans into {df['RISK_SEGMENT'].nunique()} risk segments")
            
            return df
            
        except Exception as e:
            logger.error(f"Error segmenting loans: {e}")
            raise


class DefaultRateCalculator:
    """Calculates historical default rates by segment."""
    
    def __init__(self, default_threshold_days: int = 90):
        """
        Initialize default rate calculator.
        
        Args:
            default_threshold_days: Days delinquent to consider as default (default: 90).
        """
        self.default_threshold_days = default_threshold_days
        logger.info(f"DefaultRateCalculator initialized (threshold: {default_threshold_days} days)")
    
    def identify_defaults(
        self,
        performance_df: pd.DataFrame,
        loan_id_col: str = 'LOAN_ID',
        delinquency_col: str = 'CURRENT_LOAN_DELINQUENCY_STATUS',
        foreclosure_col: str = 'FORECLOSURE_DATE',
        zero_balance_col: str = 'ZERO_BALANCE_CODE'
    ) -> pd.DataFrame:
        """
        Identify defaulted loans from performance data.
        
        Default definition:
        - 90+ days delinquent (delinquency status >= 3)
        - OR has foreclosure date
        - OR zero balance code indicates default/foreclosure
        
        Args:
            performance_df: DataFrame with performance data.
            loan_id_col: Name of loan ID column.
            delinquency_col: Name of delinquency status column.
            foreclosure_col: Name of foreclosure date column.
            zero_balance_col: Name of zero balance code column.
        
        Returns:
            DataFrame with default flags per loan.
        """
        try:
            logger.info("Identifying defaulted loans...")
            
            df = performance_df.copy()
            
            # Convert delinquency status to numeric if needed
            if delinquency_col in df.columns:
                df[delinquency_col] = pd.to_numeric(df[delinquency_col], errors='coerce')
            
            # Identify defaults
            default_conditions = []
            
            # 90+ days delinquent
            if delinquency_col in df.columns:
                default_conditions.append(df[delinquency_col] >= 3)
            
            # Has foreclosure date
            if foreclosure_col in df.columns:
                default_conditions.append(df[foreclosure_col].notna())
            
            # Zero balance code indicates default (common codes: 03, 09, 15, 16)
            if zero_balance_col in df.columns:
                default_codes = ['03', '09', '15', '16', 3, 9, 15, 16]
                default_conditions.append(df[zero_balance_col].isin(default_codes))
            
            # Combine conditions
            if default_conditions:
                df['IS_DEFAULT'] = pd.concat(default_conditions, axis=1).any(axis=1)
            else:
                logger.warning("No default identification columns found, setting all to False")
                df['IS_DEFAULT'] = False
            
            # Aggregate by loan (a loan defaults if it ever defaults)
            loan_defaults = df.groupby(loan_id_col)['IS_DEFAULT'].max().reset_index()
            loan_defaults.columns = [loan_id_col, 'HAS_DEFAULTED']
            
            default_count = loan_defaults['HAS_DEFAULTED'].sum()
            logger.info(f"Identified {default_count} defaulted loans out of {len(loan_defaults)} total loans")
            
            return loan_defaults
            
        except Exception as e:
            logger.error(f"Error identifying defaults: {e}")
            raise
    
    def calculate_default_rates(
        self,
        loan_df: pd.DataFrame,
        performance_df: pd.DataFrame,
        months: List[int] = [12, 24, 36],
        vintage_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Calculate cumulative default rates by segment over time.
        
        Args:
            loan_df: DataFrame with loan origination data (must be segmented).
            performance_df: DataFrame with performance data.
            months: List of months to calculate default rates for.
            vintage_col: Optional column name for origination vintage year.
        
        Returns:
            DataFrame with default rates by segment and time period.
        """
        try:
            logger.info(f"Calculating default rates for {months} months...")
            
            # Identify defaults
            loan_defaults = self.identify_defaults(performance_df)
            
            # Merge with loan data
            loan_id_col = 'LOAN_ID'
            if loan_id_col not in loan_df.columns:
                # Try to find loan ID column
                for col in loan_df.columns:
                    if 'LOAN_ID' in col.upper() or 'ID' in col.upper():
                        loan_id_col = col
                        break
            
            merged = loan_df.merge(loan_defaults, on=loan_id_col, how='left')
            merged['HAS_DEFAULTED'] = merged['HAS_DEFAULTED'].fillna(False)
            
            # Extract vintage year if available
            if vintage_col is None:
                # Try to find origination date column
                for col in merged.columns:
                    if 'ORIGINATION_DATE' in col.upper() or 'ORIG_DATE' in col.upper():
                        if pd.api.types.is_datetime64_any_dtype(merged[col]):
                            merged['VINTAGE_YEAR'] = merged[col].dt.year
                            vintage_col = 'VINTAGE_YEAR'
                            break
                        elif pd.api.types.is_object_dtype(merged[col]):
                            try:
                                merged['VINTAGE_YEAR'] = pd.to_datetime(merged[col]).dt.year
                                vintage_col = 'VINTAGE_YEAR'
                                break
                            except:
                                pass
            
            # Calculate default rates by segment
            segment_cols = ['RISK_SEGMENT', 'FICO_BUCKET', 'LTV_BUCKET', 'DTI_BUCKET',
                          'PROPERTY_TYPE_BUCKET', 'OCCUPANCY_BUCKET']
            available_segments = [col for col in segment_cols if col in merged.columns]
            
            if vintage_col and vintage_col in merged.columns:
                available_segments.append(vintage_col)
            
            results = []
            
            for segment_col in available_segments:
                for segment_value in merged[segment_col].unique():
                    segment_data = merged[merged[segment_col] == segment_value]
                    
                    total_loans = len(segment_data)
                    defaulted_loans = segment_data['HAS_DEFAULTED'].sum()
                    default_rate = (defaulted_loans / total_loans * 100) if total_loans > 0 else 0
                    
                    results.append({
                        'SEGMENT_TYPE': segment_col,
                        'SEGMENT_VALUE': segment_value,
                        'TOTAL_LOANS': total_loans,
                        'DEFAULTED_LOANS': defaulted_loans,
                        'DEFAULT_RATE_PCT': default_rate
                    })
            
            results_df = pd.DataFrame(results)
            
            logger.info(f"Calculated default rates for {len(results_df)} segment combinations")
            
            return results_df
            
        except Exception as e:
            logger.error(f"Error calculating default rates: {e}")
            raise


class DefaultPredictor:
    """Trains and predicts default probability using ML models."""
    
    def __init__(
        self,
        model_type: str = 'xgboost',
        use_economic_features: bool = True
    ):
        """
        Initialize default predictor.
        
        Args:
            model_type: Model type ('xgboost' or 'logistic').
            use_economic_features: Whether to include economic indicators as features.
        """
        self.model_type = model_type.lower()
        self.use_economic_features = use_economic_features
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
        
        if self.model_type not in ['xgboost', 'logistic']:
            raise ValueError(f"Unknown model type: {model_type}. Use 'xgboost' or 'logistic'")
        
        logger.info(f"DefaultPredictor initialized (model: {model_type}, economic features: {use_economic_features})")
    
    def _prepare_features(
        self,
        loan_df: pd.DataFrame,
        economic_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features for model training/prediction.
        
        Args:
            loan_df: DataFrame with loan data.
            economic_df: Optional DataFrame with economic indicators.
        
        Returns:
            Tuple of (feature DataFrame, feature names).
        """
        try:
            features = pd.DataFrame(index=loan_df.index)
            
            # Map column names
            col_mapping = {}
            for col in loan_df.columns:
                col_upper = col.upper()
                if 'FICO' in col_upper or 'CREDIT_SCORE' in col_upper:
                    col_mapping['FICO'] = col
                elif 'LTV' in col_upper or 'LOAN_TO_VALUE' in col_upper:
                    col_mapping['LTV'] = col
                elif 'DTI' in col_upper or 'DEBT_TO_INCOME' in col_upper:
                    col_mapping['DTI'] = col
                elif 'INTEREST_RATE' in col_upper or 'RATE' in col_upper:
                    col_mapping['INTEREST_RATE'] = col
                elif 'UPB' in col_upper or 'PRINCIPAL' in col_upper:
                    col_mapping['UPB'] = col
                elif 'ORIGINATION_DATE' in col_upper or 'ORIG_DATE' in col_upper:
                    col_mapping['ORIGINATION_DATE'] = col
            
            # Extract numeric features
            if 'FICO' in col_mapping:
                features['fico'] = pd.to_numeric(loan_df[col_mapping['FICO']], errors='coerce')
            if 'LTV' in col_mapping:
                features['ltv'] = pd.to_numeric(loan_df[col_mapping['LTV']], errors='coerce')
            if 'DTI' in col_mapping:
                features['dti'] = pd.to_numeric(loan_df[col_mapping['DTI']], errors='coerce')
            if 'INTEREST_RATE' in col_mapping:
                features['interest_rate'] = pd.to_numeric(loan_df[col_mapping['INTEREST_RATE']], errors='coerce')
            if 'UPB' in col_mapping:
                features['upb'] = pd.to_numeric(loan_df[col_mapping['UPB']], errors='coerce')
            
            # Calculate loan age if origination date available
            if 'ORIGINATION_DATE' in col_mapping:
                orig_date = pd.to_datetime(loan_df[col_mapping['ORIGINATION_DATE']], errors='coerce')
                if orig_date.notna().any():
                    # Use current date or a reference date
                    reference_date = pd.Timestamp.now()
                    features['loan_age_months'] = ((reference_date - orig_date) / pd.Timedelta(days=30)).fillna(0)
            
            # Categorical features (one-hot encode)
            if 'PROPERTY_TYPE' in loan_df.columns:
                prop_dummies = pd.get_dummies(loan_df['PROPERTY_TYPE'].fillna('Unknown'), prefix='prop')
                features = pd.concat([features, prop_dummies], axis=1)
            
            if 'OCCUPANCY_STATUS' in loan_df.columns:
                occ_dummies = pd.get_dummies(loan_df['OCCUPANCY_STATUS'].fillna('Unknown'), prefix='occ')
                features = pd.concat([features, occ_dummies], axis=1)
            
            # Economic indicators (if available)
            if self.use_economic_features and economic_df is not None:
                # Merge economic data by date
                if 'ORIGINATION_DATE' in col_mapping:
                    orig_date = pd.to_datetime(loan_df[col_mapping['ORIGINATION_DATE']], errors='coerce')
                    
                    # Create temporary index for merging
                    features_temp = features.copy()
                    features_temp['_temp_date'] = orig_date.values
                    
                    # Ensure economic data index is datetime
                    econ_df = economic_df.copy()
                    if not isinstance(econ_df.index, pd.DatetimeIndex):
                        econ_df.index = pd.to_datetime(econ_df.index)
                    
                    # Merge using nearest date
                    features_temp = features_temp.set_index('_temp_date')
                    features_temp = features_temp.join(econ_df, how='left')
                    features = features_temp.reset_index(drop=True)
            
            # Fill missing values
            features = features.fillna(features.median())
            features = features.fillna(0)  # Fill any remaining NaNs with 0
            
            feature_names = features.columns.tolist()
            
            return features, feature_names
            
        except Exception as e:
            logger.error(f"Error preparing features: {e}")
            raise
    
    def train(
        self,
        loan_df: pd.DataFrame,
        default_labels: pd.Series,
        economic_df: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Train the default prediction model.
        
        Args:
            loan_df: DataFrame with loan data.
            default_labels: Series with default labels (True/False or 1/0).
            economic_df: Optional DataFrame with economic indicators.
            test_size: Proportion of data for testing.
            random_state: Random seed.
            cv_folds: Number of cross-validation folds.
        
        Returns:
            Dictionary with training metrics.
        """
        try:
            logger.info("Training default prediction model...")
            
            # Prepare features
            X, feature_names = self._prepare_features(loan_df, economic_df)
            self.feature_names = feature_names
            
            y = default_labels.astype(int)
            
            # Train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
            
            # Scale features (for logistic regression)
            if self.model_type == 'logistic':
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
            else:
                X_train_scaled = X_train
                X_test_scaled = X_test
            
            # Initialize model
            if self.model_type == 'xgboost':
                self.model = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=random_state,
                    eval_metric='logloss'
                )
            else:  # logistic
                self.model = LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                    class_weight='balanced'
                )
            
            # Train model
            logger.info(f"Training {self.model_type} model...")
            self.model.fit(X_train_scaled, y_train)
            
            # Predictions
            y_train_pred = self.model.predict(X_train_scaled)
            y_test_pred = self.model.predict(X_test_scaled)
            y_train_proba = self.model.predict_proba(X_train_scaled)[:, 1]
            y_test_proba = self.model.predict_proba(X_test_scaled)[:, 1]
            
            # Metrics
            train_auc = roc_auc_score(y_train, y_train_proba)
            test_auc = roc_auc_score(y_test, y_test_proba)
            train_precision = precision_score(y_train, y_train_pred)
            test_precision = precision_score(y_test, y_test_pred)
            train_recall = recall_score(y_train, y_train_pred)
            test_recall = recall_score(y_test, y_test_pred)
            train_f1 = f1_score(y_train, y_train_pred)
            test_f1 = f1_score(y_test, y_test_pred)
            
            # Cross-validation
            logger.info(f"Performing {cv_folds}-fold cross-validation...")
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train,
                cv=KFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
                scoring='roc_auc'
            )
            
            metrics = {
                'train_auc': train_auc,
                'test_auc': test_auc,
                'train_precision': train_precision,
                'test_precision': test_precision,
                'train_recall': train_recall,
                'test_recall': test_recall,
                'train_f1': train_f1,
                'test_f1': test_f1,
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std(),
                'feature_names': feature_names
            }
            
            logger.info(f"Training complete!")
            logger.info(f"  Test AUC: {test_auc:.4f}")
            logger.info(f"  Test Precision: {test_precision:.4f}")
            logger.info(f"  Test Recall: {test_recall:.4f}")
            logger.info(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            self.is_trained = True
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    def predict_proba(
        self,
        loan_df: pd.DataFrame,
        economic_df: Optional[pd.DataFrame] = None
    ) -> pd.Series:
        """
        Predict default probability for loans.
        
        Args:
            loan_df: DataFrame with loan data.
            economic_df: Optional DataFrame with economic indicators.
        
        Returns:
            Series with default probabilities.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            # Prepare features
            X, _ = self._prepare_features(loan_df, economic_df)
            
            # Ensure same features as training
            missing_cols = set(self.feature_names) - set(X.columns)
            extra_cols = set(X.columns) - set(self.feature_names)
            
            if missing_cols:
                for col in missing_cols:
                    X[col] = 0
                logger.warning(f"Added missing features: {missing_cols}")
            
            if extra_cols:
                X = X[self.feature_names]
                logger.warning(f"Removed extra features: {extra_cols}")
            
            X = X[self.feature_names]
            
            # Scale if needed
            if self.model_type == 'logistic':
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X
            
            # Predict
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            
            return pd.Series(probabilities, index=loan_df.index)
            
        except Exception as e:
            logger.error(f"Error predicting probabilities: {e}")
            raise
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Args:
            top_n: Number of top features to return.
        
        Returns:
            DataFrame with feature importance.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            if self.model_type == 'xgboost':
                importances = self.model.feature_importances_
            else:  # logistic
                importances = np.abs(self.model.coef_[0])
            
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(top_n)
            
            return importance_df
            
        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")
            raise
    
    def save_model(self, file_path: Union[str, Path]) -> None:
        """Save trained model to file."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            file_path = Path(file_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'model_type': self.model_type,
                'use_economic_features': self.use_economic_features
            }
            
            with open(file_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"Model saved to {file_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, file_path: Union[str, Path]) -> None:
        """Load trained model from file."""
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                raise FileNotFoundError(f"Model file not found: {file_path}")
            
            with open(file_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.model_type = model_data['model_type']
            self.use_economic_features = model_data['use_economic_features']
            self.is_trained = True
            
            logger.info(f"Model loaded from {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

