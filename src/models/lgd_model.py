"""
Loss Given Default (LGD) model for mortgage loan backtesting.

Calculates actual losses from historical defaults, predicts LGD using ML models,
and computes expected loss (PD × LGD × EAD).
"""

import logging
import pickle
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any
from datetime import datetime, date
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class LGDCalculator:
    """Calculates actual Loss Given Default from historical foreclosure data."""
    
    def __init__(self):
        """Initialize LGD calculator."""
        logger.info("LGDCalculator initialized")
    
    def calculate_lgd(
        self,
        default_df: pd.DataFrame,
        unpaid_balance_col: str = 'CURRENT_ACTUAL_UPB',
        net_proceeds_col: Optional[str] = None,
        mi_recovery_col: Optional[str] = None,
        non_mi_recovery_col: Optional[str] = None,
        expenses_col: Optional[str] = None,
        zero_balance_col: str = 'ZERO_BALANCE_CODE',
        zero_balance_amount_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Calculate Loss Given Default from historical default data.
        
        LGD Formula: (Unpaid Balance - Recoveries - Net Proceeds + Expenses) / Unpaid Balance
        
        Args:
            default_df: DataFrame with defaulted loan data.
            unpaid_balance_col: Column name for unpaid balance at default.
            net_proceeds_col: Optional column name for net sales proceeds.
            mi_recovery_col: Optional column name for MI recoveries.
            non_mi_recovery_col: Optional column name for non-MI recoveries.
            expenses_col: Optional column name for expenses.
            zero_balance_col: Column name for zero balance code.
            zero_balance_amount_col: Optional column name for zero balance amount.
        
        Returns:
            DataFrame with calculated LGD values.
        """
        try:
            logger.info("Calculating Loss Given Default from historical data...")
            
            df = default_df.copy()
            
            # Map column names (handle variations)
            col_mapping = {}
            for col in df.columns:
                col_upper = col.upper()
                if 'UPB' in col_upper or 'UNPAID' in col_upper or 'BALANCE' in col_upper:
                    if unpaid_balance_col.upper() in col_upper or col_upper in unpaid_balance_col.upper():
                        col_mapping['unpaid_balance'] = col
                elif 'PROCEED' in col_upper or 'SALE' in col_upper:
                    if net_proceeds_col and (net_proceeds_col.upper() in col_upper or col_upper in net_proceeds_col.upper()):
                        col_mapping['net_proceeds'] = col
                elif 'MI' in col_upper and 'RECOVERY' in col_upper:
                    if mi_recovery_col and (mi_recovery_col.upper() in col_upper or col_upper in mi_recovery_col.upper()):
                        col_mapping['mi_recovery'] = col
                elif 'RECOVERY' in col_upper and 'MI' not in col_upper:
                    if non_mi_recovery_col and (non_mi_recovery_col.upper() in col_upper or col_upper in non_mi_recovery_col.upper()):
                        col_mapping['non_mi_recovery'] = col
                elif 'EXPENSE' in col_upper or 'COST' in col_upper:
                    if expenses_col and (expenses_col.upper() in col_upper or col_upper in expenses_col.upper()):
                        col_mapping['expenses'] = col
                elif 'ZERO_BALANCE' in col_upper and 'AMOUNT' in col_upper:
                    if zero_balance_amount_col and (zero_balance_amount_col.upper() in col_upper or col_upper in zero_balance_amount_col.upper()):
                        col_mapping['zero_balance_amount'] = col
            
            # Extract unpaid balance
            if 'unpaid_balance' in col_mapping:
                df['unpaid_balance'] = pd.to_numeric(df[col_mapping['unpaid_balance']], errors='coerce')
            elif unpaid_balance_col in df.columns:
                df['unpaid_balance'] = pd.to_numeric(df[unpaid_balance_col], errors='coerce')
            else:
                raise ValueError("Unpaid balance column not found")
            
            # Extract recoveries and proceeds
            df['net_proceeds'] = 0.0
            if 'net_proceeds' in col_mapping:
                df['net_proceeds'] = pd.to_numeric(df[col_mapping['net_proceeds']], errors='coerce').fillna(0)
            elif net_proceeds_col and net_proceeds_col in df.columns:
                df['net_proceeds'] = pd.to_numeric(df[net_proceeds_col], errors='coerce').fillna(0)
            
            df['mi_recovery'] = 0.0
            if 'mi_recovery' in col_mapping:
                df['mi_recovery'] = pd.to_numeric(df[col_mapping['mi_recovery']], errors='coerce').fillna(0)
            elif mi_recovery_col and mi_recovery_col in df.columns:
                df['mi_recovery'] = pd.to_numeric(df[mi_recovery_col], errors='coerce').fillna(0)
            
            df['non_mi_recovery'] = 0.0
            if 'non_mi_recovery' in col_mapping:
                df['non_mi_recovery'] = pd.to_numeric(df[col_mapping['non_mi_recovery']], errors='coerce').fillna(0)
            elif non_mi_recovery_col and non_mi_recovery_col in df.columns:
                df['non_mi_recovery'] = pd.to_numeric(df[non_mi_recovery_col], errors='coerce').fillna(0)
            
            df['expenses'] = 0.0
            if 'expenses' in col_mapping:
                df['expenses'] = pd.to_numeric(df[col_mapping['expenses']], errors='coerce').fillna(0)
            elif expenses_col and expenses_col in df.columns:
                df['expenses'] = pd.to_numeric(df[expenses_col], errors='coerce').fillna(0)
            
            # Use zero balance amount as proxy for net proceeds if available
            if 'zero_balance_amount' in col_mapping:
                zero_balance_amt = pd.to_numeric(df[col_mapping['zero_balance_amount']], errors='coerce')
                # If zero balance amount exists and net proceeds is missing, use it
                df.loc[df['net_proceeds'] == 0, 'net_proceeds'] = zero_balance_amt.fillna(0)
            elif zero_balance_amount_col and zero_balance_amount_col in df.columns:
                zero_balance_amt = pd.to_numeric(df[zero_balance_amount_col], errors='coerce')
                df.loc[df['net_proceeds'] == 0, 'net_proceeds'] = zero_balance_amt.fillna(0)
            
            # Calculate total recoveries
            df['total_recoveries'] = df['net_proceeds'] + df['mi_recovery'] + df['non_mi_recovery']
            
            # Calculate loss
            df['loss_amount'] = df['unpaid_balance'] - df['total_recoveries'] + df['expenses']
            
            # Calculate LGD (as percentage)
            df['lgd'] = (df['loss_amount'] / df['unpaid_balance']) * 100
            
            # Cap LGD between 0% and 100% (can exceed 100% if expenses are high)
            df['lgd'] = df['lgd'].clip(0, 100)
            
            # Handle edge cases
            df.loc[df['unpaid_balance'] <= 0, 'lgd'] = 0
            df.loc[df['total_recoveries'] >= df['unpaid_balance'] + df['expenses'], 'lgd'] = 0
            
            valid_lgd = df['lgd'].notna().sum()
            logger.info(f"Calculated LGD for {valid_lgd} defaults")
            logger.info(f"  Mean LGD: {df['lgd'].mean():.2f}%")
            logger.info(f"  Median LGD: {df['lgd'].median():.2f}%")
            logger.info(f"  Min LGD: {df['lgd'].min():.2f}%")
            logger.info(f"  Max LGD: {df['lgd'].max():.2f}%")
            
            return df
            
        except Exception as e:
            logger.error(f"Error calculating LGD: {e}")
            raise
    
    def analyze_lgd_by_factors(
        self,
        lgd_df: pd.DataFrame,
        ltv_col: Optional[str] = None,
        property_type_col: Optional[str] = None,
        location_col: Optional[str] = None,
        date_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Analyze LGD by various factors.
        
        Args:
            lgd_df: DataFrame with calculated LGD values.
            ltv_col: Column name for LTV (original or current).
            property_type_col: Column name for property type.
            location_col: Column name for location (MSA, state, etc.).
            date_col: Column name for default date or period.
        
        Returns:
            DataFrame with LGD statistics by factor.
        """
        try:
            logger.info("Analyzing LGD by risk factors...")
            
            results = []
            
            # Analyze by LTV
            if ltv_col:
                if ltv_col in lgd_df.columns:
                    ltv_buckets = [(0, 80, '<80%'), (80, 90, '80-90%'), (90, 95, '90-95%'), (95, 100, '95-100%'), (100, 200, '>100%')]
                    lgd_df['ltv_bucket'] = lgd_df[ltv_col].apply(
                        lambda x: next((label for min_val, max_val, label in ltv_buckets if min_val <= x < max_val), 'Unknown')
                    )
                    
                    for bucket in lgd_df['ltv_bucket'].unique():
                        bucket_data = lgd_df[lgd_df['ltv_bucket'] == bucket]
                        results.append({
                            'factor': 'LTV',
                            'value': bucket,
                            'count': len(bucket_data),
                            'mean_lgd': bucket_data['lgd'].mean(),
                            'median_lgd': bucket_data['lgd'].median(),
                            'std_lgd': bucket_data['lgd'].std()
                        })
            
            # Analyze by property type
            if property_type_col:
                prop_col = property_type_col if property_type_col in lgd_df.columns else 'PROPERTY_TYPE'
                if prop_col in lgd_df.columns:
                    for prop_type in lgd_df[prop_col].unique():
                        prop_data = lgd_df[lgd_df[prop_col] == prop_type]
                        results.append({
                            'factor': 'Property_Type',
                            'value': str(prop_type),
                            'count': len(prop_data),
                            'mean_lgd': prop_data['lgd'].mean(),
                            'median_lgd': prop_data['lgd'].median(),
                            'std_lgd': prop_data['lgd'].std()
                        })
            
            # Analyze by location
            if location_col and location_col in lgd_df.columns:
                for location in lgd_df[location_col].dropna().unique():
                    loc_data = lgd_df[lgd_df[location_col] == location]
                    results.append({
                        'factor': 'Location',
                        'value': str(location),
                        'count': len(loc_data),
                        'mean_lgd': loc_data['lgd'].mean(),
                        'median_lgd': loc_data['lgd'].median(),
                        'std_lgd': loc_data['lgd'].std()
                    })
            
            # Analyze by time period
            if date_col and date_col in lgd_df.columns:
                date_series = pd.to_datetime(lgd_df[date_col], errors='coerce')
                if date_series.notna().any():
                    lgd_df['period'] = date_series.dt.to_period('Q')
                    for period in lgd_df['period'].dropna().unique():
                        period_data = lgd_df[lgd_df['period'] == period]
                        results.append({
                            'factor': 'Time_Period',
                            'value': str(period),
                            'count': len(period_data),
                            'mean_lgd': period_data['lgd'].mean(),
                            'median_lgd': period_data['lgd'].median(),
                            'std_lgd': period_data['lgd'].std()
                        })
            
            results_df = pd.DataFrame(results)
            
            if len(results_df) > 0:
                logger.info(f"Analyzed LGD by {len(results_df)} factor combinations")
            else:
                logger.warning("No factor analysis results (columns may be missing)")
            
            return results_df
            
        except Exception as e:
            logger.error(f"Error analyzing LGD by factors: {e}")
            raise
    
    def calculate_current_ltv(
        self,
        loan_df: pd.DataFrame,
        original_ltv_col: str = 'ORIGINAL_LOAN_TO_VALUE',
        original_upb_col: str = 'ORIGINAL_UPB',
        origination_date_col: str = 'ORIGINATION_DATE',
        hpi_change: float = 0.0
    ) -> pd.Series:
        """
        Calculate current LTV using HPI changes.
        
        Args:
            loan_df: DataFrame with loan data.
            original_ltv_col: Column name for original LTV.
            original_upb_col: Column name for original UPB.
            origination_date_col: Column name for origination date.
            hpi_change: HPI change percentage (negative for price declines).
        
        Returns:
            Series with current LTV values.
        """
        try:
            logger.info(f"Calculating current LTV with HPI change: {hpi_change:.2f}%")
            
            # Get original values
            original_ltv = pd.to_numeric(loan_df[original_ltv_col], errors='coerce')
            original_upb = pd.to_numeric(loan_df[original_upb_col], errors='coerce')
            
            # Calculate original property value
            original_property_value = original_upb / (original_ltv / 100)
            
            # Apply HPI change
            current_property_value = original_property_value * (1 + hpi_change / 100)
            
            # Calculate current LTV (assuming UPB hasn't changed much, or use current UPB if available)
            current_ltv = (original_upb / current_property_value) * 100
            
            # Cap at reasonable values
            current_ltv = current_ltv.clip(0, 200)
            
            logger.info(f"Calculated current LTV for {current_ltv.notna().sum()} loans")
            
            return current_ltv
            
        except Exception as e:
            logger.error(f"Error calculating current LTV: {e}")
            raise


class LGDPredictor:
    """ML model to predict Loss Given Default."""
    
    def __init__(
        self,
        model_type: str = 'xgboost',
        use_hpi_features: bool = True
    ):
        """
        Initialize LGD predictor.
        
        Args:
            model_type: Model type ('xgboost', 'random_forest', or 'linear').
            use_hpi_features: Whether to include HPI change as a feature.
        """
        self.model_type = model_type.lower()
        self.use_hpi_features = use_hpi_features
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
        
        if self.model_type not in ['xgboost', 'random_forest', 'linear']:
            raise ValueError(f"Unknown model type: {model_type}. Use 'xgboost', 'random_forest', or 'linear'")
        
        logger.info(f"LGDPredictor initialized (model: {model_type}, HPI features: {use_hpi_features})")
    
    def _prepare_features(
        self,
        loan_df: pd.DataFrame,
        hpi_change: Optional[float] = None,
        economic_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features for LGD prediction.
        
        Args:
            loan_df: DataFrame with loan data.
            hpi_change: Optional HPI change percentage.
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
                if 'LTV' in col_upper or 'LOAN_TO_VALUE' in col_upper:
                    col_mapping['LTV'] = col
                elif 'FICO' in col_upper or 'CREDIT_SCORE' in col_upper:
                    col_mapping['FICO'] = col
                elif 'DTI' in col_upper or 'DEBT_TO_INCOME' in col_upper:
                    col_mapping['DTI'] = col
                elif 'UPB' in col_upper or 'PRINCIPAL' in col_upper:
                    col_mapping['UPB'] = col
                elif 'ORIGINATION_DATE' in col_upper or 'ORIG_DATE' in col_upper:
                    col_mapping['ORIGINATION_DATE'] = col
            
            # Extract numeric features
            if 'LTV' in col_mapping:
                features['ltv'] = pd.to_numeric(loan_df[col_mapping['LTV']], errors='coerce')
            if 'FICO' in col_mapping:
                features['fico'] = pd.to_numeric(loan_df[col_mapping['FICO']], errors='coerce')
            if 'DTI' in col_mapping:
                features['dti'] = pd.to_numeric(loan_df[col_mapping['DTI']], errors='coerce')
            if 'UPB' in col_mapping:
                features['upb'] = pd.to_numeric(loan_df[col_mapping['UPB']], errors='coerce')
            
            # HPI change feature
            if self.use_hpi_features:
                if hpi_change is not None:
                    features['hpi_change'] = hpi_change
                elif economic_df is not None and 'CSUSHPISA' in economic_df.columns:
                    # Calculate HPI change from economic data
                    # This would need to be merged by date - simplified here
                    features['hpi_change'] = 0  # Placeholder
                else:
                    features['hpi_change'] = 0
            
            # Categorical features (one-hot encode)
            if 'PROPERTY_TYPE' in loan_df.columns:
                prop_dummies = pd.get_dummies(loan_df['PROPERTY_TYPE'].fillna('Unknown'), prefix='prop')
                features = pd.concat([features, prop_dummies], axis=1)
            
            if 'OCCUPANCY_STATUS' in loan_df.columns:
                occ_dummies = pd.get_dummies(loan_df['OCCUPANCY_STATUS'].fillna('Unknown'), prefix='occ')
                features = pd.concat([features, occ_dummies], axis=1)
            
            # Location features (if available)
            location_cols = [col for col in loan_df.columns if 'MSA' in col.upper() or 'STATE' in col.upper() or 'REGION' in col.upper()]
            for loc_col in location_cols[:3]:  # Limit to first 3 location columns
                loc_dummies = pd.get_dummies(loan_df[loc_col].fillna('Unknown'), prefix=f'loc_{loc_col[:10]}')
                features = pd.concat([features, loc_dummies], axis=1)
            
            # Fill missing values
            features = features.fillna(features.median())
            features = features.fillna(0)
            
            feature_names = features.columns.tolist()
            
            return features, feature_names
            
        except Exception as e:
            logger.error(f"Error preparing features: {e}")
            raise
    
    def train(
        self,
        loan_df: pd.DataFrame,
        lgd_labels: pd.Series,
        hpi_change: Optional[float] = None,
        economic_df: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Train the LGD prediction model.
        
        Args:
            loan_df: DataFrame with loan data.
            lgd_labels: Series with LGD values (0-100%).
            hpi_change: Optional HPI change percentage.
            economic_df: Optional DataFrame with economic indicators.
            test_size: Proportion of data for testing.
            random_state: Random seed.
            cv_folds: Number of cross-validation folds.
        
        Returns:
            Dictionary with training metrics.
        """
        try:
            logger.info("Training LGD prediction model...")
            
            # Prepare features
            X, feature_names = self._prepare_features(loan_df, hpi_change, economic_df)
            self.feature_names = feature_names
            
            y = lgd_labels.values
            
            # Train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
            
            # Scale features (for linear regression)
            if self.model_type == 'linear':
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
            else:
                X_train_scaled = X_train
                X_test_scaled = X_test
            
            # Initialize model
            if self.model_type == 'xgboost':
                self.model = xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=random_state
                )
            elif self.model_type == 'random_forest':
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=random_state
                )
            else:  # linear
                self.model = LinearRegression()
            
            # Train model
            logger.info(f"Training {self.model_type} model...")
            self.model.fit(X_train_scaled, y_train)
            
            # Predictions
            y_train_pred = self.model.predict(X_train_scaled)
            y_test_pred = self.model.predict(X_test_scaled)
            
            # Metrics
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            
            # Cross-validation
            logger.info(f"Performing {cv_folds}-fold cross-validation...")
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train,
                cv=KFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
                scoring='neg_mean_squared_error'
            )
            cv_rmse = np.sqrt(-cv_scores)
            
            metrics = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'cv_rmse_mean': cv_rmse.mean(),
                'cv_rmse_std': cv_rmse.std(),
                'feature_names': feature_names
            }
            
            logger.info(f"Training complete!")
            logger.info(f"  Test RMSE: {test_rmse:.4f}")
            logger.info(f"  Test MAE: {test_mae:.4f}")
            logger.info(f"  Test R²: {test_r2:.4f}")
            logger.info(f"  CV RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
            
            self.is_trained = True
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    def predict(
        self,
        loan_df: pd.DataFrame,
        hpi_change: Optional[float] = None,
        economic_df: Optional[pd.DataFrame] = None
    ) -> pd.Series:
        """
        Predict LGD for loans.
        
        Args:
            loan_df: DataFrame with loan data.
            hpi_change: Optional HPI change percentage.
            economic_df: Optional DataFrame with economic indicators.
        
        Returns:
            Series with predicted LGD values (0-100%).
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            # Prepare features
            X, _ = self._prepare_features(loan_df, hpi_change, economic_df)
            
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
            if self.model_type == 'linear':
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X
            
            # Predict
            predictions = self.model.predict(X_scaled)
            
            # Clip predictions to 0-100%
            predictions = np.clip(predictions, 0, 100)
            
            return pd.Series(predictions, index=loan_df.index)
            
        except Exception as e:
            logger.error(f"Error predicting LGD: {e}")
            raise
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance from trained model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        try:
            if self.model_type == 'xgboost':
                importances = self.model.feature_importances_
            elif self.model_type == 'random_forest':
                importances = self.model.feature_importances_
            else:  # linear
                importances = np.abs(self.model.coef_)
            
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
                'use_hpi_features': self.use_hpi_features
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
            self.use_hpi_features = model_data['use_hpi_features']
            self.is_trained = True
            
            logger.info(f"Model loaded from {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise


class ExpectedLossCalculator:
    """Calculates Expected Loss (EL = PD × LGD × EAD)."""
    
    def __init__(self):
        """Initialize expected loss calculator."""
        logger.info("ExpectedLossCalculator initialized")
    
    def calculate_expected_loss(
        self,
        loan_df: pd.DataFrame,
        pd_values: pd.Series,
        lgd_values: pd.Series,
        ead_col: Optional[str] = None,
        ead_values: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Calculate Expected Loss for each loan.
        
        EL = PD × LGD × EAD
        
        Args:
            loan_df: DataFrame with loan data.
            pd_values: Series with Probability of Default (0-1 or 0-100%).
            lgd_values: Series with Loss Given Default (0-100%).
            ead_col: Column name for Exposure at Default (EAD).
            ead_values: Optional Series with EAD values.
        
        Returns:
            DataFrame with EL calculations.
        """
        try:
            logger.info("Calculating Expected Loss...")
            
            result_df = loan_df.copy()
            
            # Normalize PD to 0-1 if needed
            if pd_values.max() > 1:
                pd_normalized = pd_values / 100
            else:
                pd_normalized = pd_values
            
            # Normalize LGD to 0-1 if needed
            if lgd_values.max() > 1:
                lgd_normalized = lgd_values / 100
            else:
                lgd_normalized = lgd_values
            
            # Get EAD
            if ead_values is not None:
                ead = ead_values
            elif ead_col and ead_col in loan_df.columns:
                ead = pd.to_numeric(loan_df[ead_col], errors='coerce')
            else:
                # Use UPB as proxy for EAD
                upb_cols = [col for col in loan_df.columns if 'UPB' in col.upper() or 'PRINCIPAL' in col.upper()]
                if upb_cols:
                    ead = pd.to_numeric(loan_df[upb_cols[0]], errors='coerce')
                    logger.info(f"Using {upb_cols[0]} as proxy for EAD")
                else:
                    raise ValueError("EAD column or values not found")
            
            # Calculate Expected Loss
            result_df['PD'] = pd_normalized
            result_df['LGD'] = lgd_normalized
            result_df['EAD'] = ead
            result_df['EL'] = pd_normalized * lgd_normalized * ead
            
            # Calculate EL as percentage of EAD
            result_df['EL_PCT'] = (result_df['EL'] / result_df['EAD']) * 100
            
            total_el = result_df['EL'].sum()
            total_ead = result_df['EAD'].sum()
            portfolio_el_rate = (total_el / total_ead) * 100 if total_ead > 0 else 0
            
            logger.info(f"Calculated Expected Loss for {len(result_df)} loans")
            logger.info(f"  Total EL: ${total_el:,.2f}")
            logger.info(f"  Total EAD: ${total_ead:,.2f}")
            logger.info(f"  Portfolio EL Rate: {portfolio_el_rate:.2f}%")
            
            return result_df
            
        except Exception as e:
            logger.error(f"Error calculating expected loss: {e}")
            raise
    
    def calculate_portfolio_el(
        self,
        el_df: pd.DataFrame,
        group_by: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Calculate portfolio-level Expected Loss.
        
        Args:
            el_df: DataFrame with EL calculations.
            group_by: Optional list of columns to group by.
        
        Returns:
            DataFrame with portfolio EL statistics.
        """
        try:
            logger.info("Calculating portfolio Expected Loss...")
            
            if group_by:
                portfolio_stats = el_df.groupby(group_by).agg({
                    'EL': 'sum',
                    'EAD': 'sum',
                    'PD': 'mean',
                    'LGD': 'mean'
                }).reset_index()
                portfolio_stats['EL_RATE'] = (portfolio_stats['EL'] / portfolio_stats['EAD']) * 100
            else:
                portfolio_stats = pd.DataFrame({
                    'EL': [el_df['EL'].sum()],
                    'EAD': [el_df['EAD'].sum()],
                    'PD': [el_df['PD'].mean()],
                    'LGD': [el_df['LGD'].mean()],
                    'EL_RATE': [(el_df['EL'].sum() / el_df['EAD'].sum()) * 100 if el_df['EAD'].sum() > 0 else 0]
                })
            
            logger.info(f"Portfolio EL calculated for {len(portfolio_stats)} group(s)")
            
            return portfolio_stats
            
        except Exception as e:
            logger.error(f"Error calculating portfolio EL: {e}")
            raise

