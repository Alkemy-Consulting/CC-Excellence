"""
Prophet Core Business Logic Module
Pure business logic without UI dependencies - Enterprise Architecture Layer
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from typing import Tuple, Dict, Optional, Any, List
import logging
from datetime import datetime
import hashlib
from functools import lru_cache

# Configure logging
logger = logging.getLogger(__name__)

class ProphetForecastResult:
    """Data class to encapsulate forecast results"""
    def __init__(self, success: bool, error: Optional[str] = None, 
                 model: Optional['Prophet'] = None, raw_forecast: Optional[pd.DataFrame] = None,
                 metrics: Optional[Dict[str, float]] = None):
        self.success = success
        self.error = error
        self.model = model
        self.raw_forecast = raw_forecast
        self.metrics = metrics if metrics is not None else {}

class ProphetForecaster:
    """Core Prophet forecasting engine - pure business logic"""
    
    def __init__(self):
        self.model = None
        self.forecast_data = None
        self.metrics = {}
        
    def validate_inputs(self, df: pd.DataFrame, date_col: str, target_col: str, 
                       model_config: Optional[Dict] = None, base_config: Optional[Dict] = None) -> Tuple[bool, Optional[str]]:
        """
        Validate inputs for Prophet forecasting
        Returns: (is_valid, error_message)
        """
        try:
            # Type validation
            if not isinstance(df, pd.DataFrame):
                return False, "Input must be a pandas DataFrame"
            
            if df.empty:
                return False, "DataFrame cannot be empty"
                
            if not isinstance(date_col, str) or not date_col:
                return False, "date_col must be a non-empty string"
                
            if not isinstance(target_col, str) or not target_col:
                return False, "target_col must be a non-empty string"
            
            # Sanitize column names to prevent injection attacks
            safe_date_col = str(date_col).strip()
            safe_target_col = str(target_col).strip()
            
            if safe_date_col not in df.columns:
                return False, f"Date column '{safe_date_col}' not found in DataFrame"
                
            if safe_target_col not in df.columns:
                return False, f"Target column '{safe_target_col}' not found in DataFrame"
            
            # Check for minimum data requirements
            if len(df) < 10:
                return False, f"Insufficient data points: {len(df)} (minimum 10 required for Prophet)"
            
            # Check for maximum data size to prevent memory issues
            if len(df) > 100000:
                logger.warning(f"Large dataset detected: {len(df)} rows. Consider data sampling for better performance.")
            
            # Validate target column data type and missing values
            target_series = df[safe_target_col]
            if target_series.isna().sum() > len(df) * 0.3:
                return False, f"Too many missing values in target column: {target_series.isna().sum()}/{len(df)} (>30%)"
            
            # Check for numeric target values
            try:
                numeric_values = pd.to_numeric(target_series.dropna(), errors='raise')
                # Check for infinite or extremely large values
                if np.isinf(numeric_values).any():
                    return False, "Target column contains infinite values"
                if (np.abs(numeric_values) > 1e10).any():
                    logger.warning("Target column contains very large values which may cause numerical instability")
            except (ValueError, TypeError):
                return False, "Target column contains non-numeric values"
            
            # Validate date column
            try:
                date_values = pd.to_datetime(df[safe_date_col], errors='raise')
                # Check for reasonable date range
                if date_values.min().year < 1900 or date_values.max().year > 2100:
                    logger.warning("Date values outside reasonable range (1900-2100)")
            except (ValueError, TypeError):
                return False, "Date column contains invalid date values"
            
            # Check for zero variance
            numeric_target = pd.to_numeric(target_series.dropna(), errors='coerce')
            if numeric_target.std() == 0:
                return False, "Target column has zero variance - cannot forecast constant values"
            
            return True, None
            
        except Exception as e:
            return False, f"Validation error: {str(e)}"

    def optimize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize DataFrame memory usage for Prophet processing
        """
        try:
            optimized_df = df.copy()
            
            # Convert datetime column to more efficient format
            if 'ds' in optimized_df.columns:
                optimized_df['ds'] = pd.to_datetime(optimized_df['ds'])
            
            # Convert numeric columns to more efficient dtypes
            if 'y' in optimized_df.columns:
                optimized_df['y'] = pd.to_numeric(optimized_df['y'], downcast='float')
            
            logger.info(f"DataFrame optimized - Memory usage reduced from {df.memory_usage(deep=True).sum()} to {optimized_df.memory_usage(deep=True).sum()} bytes")
            return optimized_df
        except Exception as e:
            logger.warning(f"DataFrame optimization failed: {e}. Using original DataFrame.")
            return df

    @lru_cache(maxsize=32)
    def _get_cached_model_params(self, seasonality_mode: str, changepoint_prior_scale: float,
                                seasonality_prior_scale: float, interval_width: float,
                                yearly_seasonality: str, weekly_seasonality: str, 
                                daily_seasonality: str) -> dict:
        """Cache Prophet model parameters to avoid repeated parameter processing"""
        
        # Convert seasonality parameters properly
        def convert_seasonality(value):
            if isinstance(value, bool):
                return value
            elif isinstance(value, str):
                if value.lower() in ['true', '1', 'yes', 'on']:
                    return True
                elif value.lower() in ['false', '0', 'no', 'off']:
                    return False
                elif value.lower() == 'auto':
                    return 'auto'
                else:
                    return 'auto'  # Default fallback
            else:
                return 'auto'  # Default fallback
        
        return {
            'yearly_seasonality': convert_seasonality(yearly_seasonality),
            'weekly_seasonality': convert_seasonality(weekly_seasonality),
            'daily_seasonality': convert_seasonality(daily_seasonality),
            'seasonality_mode': seasonality_mode,
            'changepoint_prior_scale': changepoint_prior_scale,
            'seasonality_prior_scale': seasonality_prior_scale,
            'interval_width': interval_width
        }

    def prepare_data(self, df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
        """
        Prepare data for Prophet processing
        """
        # Prepare data for Prophet
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.dropna()
        
        # Optimize DataFrame for performance
        prophet_df = self.optimize_dataframe(prophet_df)
        logger.info(f"Prepared Prophet data - Shape: {prophet_df.shape}")
        
        return prophet_df

    def split_data(self, prophet_df: pd.DataFrame, train_size: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data for training and evaluation
        Returns: (train_df, test_df)
        """
        prophet_df = prophet_df.sort_values("ds").reset_index(drop=True)
        if prophet_df.ds.duplicated().any() or not 0 < train_size < 1 or not 2 <= int(len(prophet_df)*train_size) < len(prophet_df):
            raise ValueError("Provide unique timestamps and a non-empty chronological split")
        split_point = int(len(prophet_df) * train_size)
        
        # FIXED: Proper train/test split for accurate metrics calculation
        train_df = prophet_df[:split_point]  # Use only training portion
        test_df = prophet_df[split_point:]   # Keep test split for evaluation
        logger.info(f"Data split - Using {len(train_df)} rows for training, {len(test_df)} rows for evaluation")
        
        return train_df, test_df

    def _add_regressors(self, model: Prophet, df: pd.DataFrame, external_regressors: Optional[Dict[str, Any]]) -> None:
        """
        Add external regressors to Prophet model.
        
        Args:
            model: Prophet model instance
            df: DataFrame with historical data (must include regressor columns)
            external_regressors: Dict with 'selected_regressors' list and 'regressor_configs' dict
        """
        if not external_regressors or not external_regressors.get('selected_regressors'):
            logger.debug("No external regressors to add")
            return
        
        selected_regressors = external_regressors.get('selected_regressors', [])
        regressor_configs = external_regressors.get('regressor_configs', {})
        
        for regressor in selected_regressors:
            if regressor not in df.columns:
                logger.warning(f"Regressor '{regressor}' not found in DataFrame columns. Skipping.")
                continue
            
            # Get regressor-specific config (prior_scale, mode)
            reg_config = regressor_configs.get(regressor, {})
            prior_scale = reg_config.get('prior_scale', None)
            mode = reg_config.get('mode', 'additive')
            
            try:
                model.add_regressor(regressor, prior_scale=prior_scale, mode=mode)
                logger.info(f"Added regressor '{regressor}' (mode={mode}, prior_scale={prior_scale})")
            except Exception as e:
                logger.error(f"Error adding regressor '{regressor}': {str(e)}")
    
    def _create_future_regressors(self, df: pd.DataFrame, future_df: pd.DataFrame, 
                                  external_regressors: Optional[Dict[str, Any]]) -> pd.DataFrame:
        """
        Create future regressor values for forecast DataFrame.
        
        Args:
            df: Historical DataFrame with regressor columns
            future_df: Future DataFrame from model.make_future_dataframe
            external_regressors: Dict with regressor configs and future methods
            
        Returns:
            future_df with populated regressor columns
        """
        if not external_regressors or not external_regressors.get('selected_regressors'):
            return future_df
        
        selected_regressors = external_regressors.get('selected_regressors', [])
        regressor_configs = external_regressors.get('regressor_configs', {})
        
        for regressor in selected_regressors:
            if regressor not in df.columns:
                logger.warning(f"Regressor '{regressor}' not found in historical data. Skipping future values.")
                continue
            
            reg_config = regressor_configs.get(regressor, {})
            future_method = reg_config.get('future_method', 'last_value')
            
            try:
                if future_method == 'last_value':
                    future_df[regressor] = df[regressor].iloc[-1]
                    logger.debug(f"Regressor '{regressor}': using last_value = {df[regressor].iloc[-1]:.4f}")
                    
                elif future_method == 'mean':
                    future_df[regressor] = df[regressor].mean()
                    logger.debug(f"Regressor '{regressor}': using mean = {df[regressor].mean():.4f}")
                    
                elif future_method == 'trend':
                    n_points = max(10, int(0.3 * len(df)))
                    df_tail = df[regressor].tail(n_points).values
                    x_hist = np.arange(len(df_tail))
                    z = np.polyfit(x_hist, df_tail, 1)
                    trend_fn = np.poly1d(z)
                    x_future = np.arange(len(df_tail), len(df_tail) + len(future_df))
                    future_df[regressor] = trend_fn(x_future)
                    logger.debug(f"Regressor '{regressor}': using linear trend extrapolation")
                    
                elif future_method == 'manual':
                    manual_value = reg_config.get('future_value', df[regressor].mean())
                    future_df[regressor] = manual_value
                    logger.debug(f"Regressor '{regressor}': using manual value = {manual_value:.4f}")
                    
                else:
                    logger.warning(f"Unknown future_method '{future_method}' for '{regressor}'. Using last_value.")
                    future_df[regressor] = df[regressor].iloc[-1]
                    
            except Exception as e:
                logger.error(f"Error creating future values for '{regressor}': {str(e)}. Using last_value as fallback.")
                future_df[regressor] = df[regressor].iloc[-1]
        
        return future_df

    def create_model(self, model_config: dict, confidence_interval: float = 0.95) -> Prophet:
        """
        Create and configure Prophet model with ALL user parameters
        """
        # Convert confidence interval to Prophet's interval_width format
        if confidence_interval > 1.0:
            interval_width = confidence_interval / 100.0
        else:
            interval_width = confidence_interval
        
        # Ensure interval_width is within valid range [0.1, 0.99]
        interval_width = max(0.1, min(0.99, interval_width))
        logger.info(f"Using confidence interval: {confidence_interval} -> interval_width: {interval_width}")
        
        # Convert seasonality parameters properly
        def convert_seasonality(value):
            if isinstance(value, bool):
                return value
            elif isinstance(value, str):
                if value.lower() in ['true', '1', 'yes', 'on']:
                    return True
                elif value.lower() in ['false', '0', 'no', 'off']:
                    return False
                elif value.lower() == 'auto':
                    return 'auto'
                else:
                    return 'auto'  # Default fallback
            else:
                return 'auto'  # Default fallback
        
        # Build Prophet parameters from user configuration
        prophet_params = {
            'yearly_seasonality': convert_seasonality(model_config.get('yearly_seasonality', 'auto')),
            'weekly_seasonality': convert_seasonality(model_config.get('weekly_seasonality', 'auto')),
            'daily_seasonality': convert_seasonality(model_config.get('daily_seasonality', 'auto')),
            'seasonality_mode': model_config.get('seasonality_mode', 'additive'),
            'changepoint_prior_scale': model_config.get('changepoint_prior_scale', 0.05),
            'seasonality_prior_scale': model_config.get('seasonality_prior_scale', 10.0),
            'holidays_prior_scale': model_config.get('holidays_prior_scale', 10.0),
            'n_changepoints': model_config.get('n_changepoints', 25),
            'changepoint_range': model_config.get('changepoint_range', 0.8),
            'interval_width': interval_width
        }
        
        # Add growth model if specified
        if model_config.get('growth') == 'logistic':
            prophet_params['growth'] = 'logistic'
        else:
            prophet_params['growth'] = 'linear'
        
        # Initialize Prophet model
        logger.info("Initializing Prophet model with parameters:")
        for key, value in prophet_params.items():
            logger.info(f"  - {key}: {value}")
        
        model = Prophet(**prophet_params)
        
        # Add holidays if specified
        if model_config.get('add_holidays', False):
            self._add_holidays(model, model_config)
        
        return model

    def _add_holidays(self, model: Prophet, model_config: dict):
        """Add holidays to Prophet model"""
        logger.info("Adding holidays to Prophet model")
        try:
            import holidays
            
            # Get country from config, default to US
            country_code = model_config.get('holidays_country', 'US').upper()
            logger.info(f"Using holidays for country: {country_code}")
            
            # Mapping of country codes to holiday functions
            country_holidays_map = {
                'US': holidays.US, 'CA': holidays.Canada, 'UK': holidays.UK,
                'GB': holidays.UK, 'DE': holidays.Germany, 'FR': holidays.France,
                'IT': holidays.Italy, 'ES': holidays.Spain, 'AU': holidays.Australia,
                'JP': holidays.Japan, 'CN': holidays.China, 'IN': holidays.India
            }
            
            if country_code in country_holidays_map:
                country_holidays = country_holidays_map[country_code]()
            else:
                logger.warning(f"Country code '{country_code}' not supported, using US holidays as fallback")
                country_holidays = holidays.US()
            
            # Use add_country_holidays for supported countries
            supported_countries = ['US', 'CA', 'UK', 'GB']
            if country_code in supported_countries:
                model.add_country_holidays(country_name=country_code)
                logger.info(f"Added {country_code} holidays to model")
            else:
                # Create custom holiday DataFrame for unsupported countries
                # FIX: keys are dates, values are holiday names - swap them correctly
                holiday_dates = pd.to_datetime(list(country_holidays.keys()))
                holiday_names = list(country_holidays.values())
                holiday_df = pd.DataFrame({
                    'ds': holiday_dates,
                    'holiday': holiday_names,
                })
                # Drop any duplicates and ensure data types
                holiday_df = holiday_df.drop_duplicates(subset=['ds']).reset_index(drop=True)
                if not holiday_df.empty:
                    model.holidays = holiday_df
                    logger.info(f"Added {len(holiday_df)} custom holidays for {country_code}")
                else:
                    logger.warning(f"No holidays found for {country_code}")
                
        except ImportError:
            logger.error("holidays package not available. Install with: pip install holidays")
        except Exception as e:
            logger.error(f"Error adding holidays: {str(e)}")

    def calculate_metrics(self, actual_values: np.ndarray, predicted_values: np.ndarray) -> Dict[str, float]:
        """
        Calculate forecast metrics from actual and predicted values
        """
        try:
            if len(actual_values) == 0 or len(predicted_values) == 0:
                return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}
            
            # Ensure both arrays have same length
            min_len = min(len(actual_values), len(predicted_values))
            actual = actual_values[:min_len]
            predicted = predicted_values[:min_len]
            
            # Calculate metrics
            mae = np.mean(np.abs(actual - predicted))
            mse = np.mean((actual - predicted) ** 2)
            rmse = np.sqrt(mse)
            
            # MAPE with zero-division protection
            mask = actual != 0
            if mask.sum() > 0:
                mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
            else:
                mape = np.nan
            
            # R²
            ss_res = np.sum((actual - predicted) ** 2)
            ss_tot = np.sum((actual - np.mean(actual)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            return {
                'mape': float(mape),
                'mae': float(mae),
                'rmse': float(rmse),
                'r2': float(r2)
            }
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}

    def calculate_metrics_from_dataframes(self, forecast: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate forecast metrics on test set with improved matching
        """
        if test_df.empty:
            logger.info("No test data available for metrics calculation")
            return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}
        
        logger.info(f"Calculating metrics on test set - Test dates: {len(test_df)}, Forecast dates: {len(forecast)}")
        
        try:
            # Normalize datetime formats for both test_df and forecast to ensure proper matching
            test_df_copy = test_df.copy()
            forecast_copy = forecast.copy()
            
            # Ensure both have proper datetime format (remove time component for date-based matching)
            test_df_copy['ds'] = pd.to_datetime(test_df_copy['ds']).dt.normalize()
            forecast_copy['ds'] = pd.to_datetime(forecast_copy['ds']).dt.normalize()
            
            # Merge forecast and test data on date column for proper alignment
            test_with_forecast = test_df_copy.merge(
                forecast_copy[['ds', 'yhat']], 
                on='ds', 
                how='inner'
            )
            
            if test_with_forecast.empty:
                logger.warning(f"No matching dates between test data and forecast")
                return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}
            
            actual_values = test_with_forecast['y'].values
            predicted_values = test_with_forecast['yhat'].values
            
            # Calculate metrics with the properly aligned data
            metrics = self.calculate_metrics(actual_values, predicted_values)
            logger.info(f"Calculated metrics: MAPE={metrics['mape']:.2f}%, MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error in metrics calculation: {str(e)}")
            return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}

    def run_forecast_core(self, df: pd.DataFrame, date_col: str, target_col: str, 
                         model_config: dict, forecast_config: dict,
                         external_regressors: Optional[Dict[str, Any]] = None) -> ProphetForecastResult:
        """
        Run Prophet forecast using parameters from Forecast Settings section.
        
        Args:
            df: Historical DataFrame
            date_col: Name of date column
            target_col: Name of target column
            model_config: Prophet model parameters (changepoint, seasonality, etc.)
            forecast_config: Forecast settings (horizon, confidence, cv options, etc.)
            external_regressors: Optional dict with 'selected_regressors' and 'regressor_configs'
        """
        try:
            logger.info(f"Starting Prophet forecast - Data shape: {df.shape}, Date col: {date_col}, Target col: {target_col}")
            logger.info(f"Model config: {model_config}")
            logger.info(f"Forecast config: {forecast_config}")
            if external_regressors:
                logger.info(f"External regressors: {external_regressors.get('selected_regressors', [])}")
            
            # Step 1: Comprehensive input validation
            is_valid, error_msg = self.validate_inputs(df, date_col, target_col, model_config)
            if not is_valid:
                return ProphetForecastResult(
                    success=False,
                    error=error_msg,
                    model=None,
                    raw_forecast=pd.DataFrame(),
                    metrics={}
                )
            
            # Step 2: Prepare data with quality checks
            prophet_df = self.prepare_data(df, date_col, target_col)
            
            # Add regressor columns to prophet_df if provided
            if external_regressors and external_regressors.get('selected_regressors'):
                for regressor in external_regressors.get('selected_regressors', []):
                    if regressor in df.columns:
                        prophet_df[regressor] = df[regressor].values[:len(prophet_df)]
            
            # --- PHASE 1: VALIDATION (Metrics Calculation) ---
            # Scientific Approach: Train on subset, test on OOS data to get honest metrics
            logger.info("Phase 1: Validation Model (Metrics Calculation)")
            train_size = forecast_config.get('train_size', 0.8)
            train_df, test_df = self.split_data(prophet_df, train_size)
            
            # 1.1 Configure Validation Model
            confidence_level = forecast_config.get('confidence_level', 0.95)
            model_val = self.create_model(model_config, confidence_level)
            if external_regressors:
                self._add_regressors(model_val, prophet_df, external_regressors)
            
            # 1.2 Train on Training Set (e.g. 80%)
            logger.info(f"Training validation model on {len(train_df)} rows")
            model_val.fit(train_df)
            
            # 1.3 Predict on Test Set (e.g. 20%)
            # Create future df covering only the test period for efficiency
            future_val = pd.DataFrame({'ds': test_df['ds']})
            if external_regressors:
                # For validation, use ACTUAL regressor values (since we are in the past)
                for reg in external_regressors.get('selected_regressors', []):
                    if reg in test_df.columns:
                        future_val[reg] = test_df[reg].values
            
            forecast_val = model_val.predict(future_val)
            
            # 1.4 Calculate Metrics (OOS)
            # Use direct calculation since we have guaranteed alignment
            metrics = self.calculate_metrics(test_df['y'].values, forecast_val['yhat'].values)
            logger.info(f"Validation Metrics: {metrics}")
            
            # --- PHASE 2: PRODUCTION (Final Forecast) ---
            # Scientific Approach: Train on 100% data to give best future prediction
            logger.info("Phase 2: Production Model (Full Training)")
            
            # 2.1 Configure Production Model
            model_prod = self.create_model(model_config, confidence_level)
            if external_regressors:
                self._add_regressors(model_prod, prophet_df, external_regressors)
            
            # 2.2 Train on Full Dataset (100%)
            logger.info(f"Training production model on {len(prophet_df)} rows")
            model_prod.fit(prophet_df)
            
            # Step 6: Apply cross-validation if enabled in Forecast Settings
            # We check for explicit enable OR if a robust strategy is selected
            is_cv_strategy = forecast_config.get('backtest_strategy') in ['Rolling Window', 'Expanding Window', 'Walk-Forward']
            if forecast_config.get('enable_cross_validation', False) or is_cv_strategy:
                logger.info("Cross-validation enabled. Starting robust validation procedure...")
                try:
                    from prophet.diagnostics import cross_validation
                    
                    # 1. Extract and Format Parameters
                    # Prophet expects strings like '730 days'
                    cv_horizon_days = forecast_config.get('cv_horizon', 30)
                    cv_initial_days = forecast_config.get('cv_initial', 365)
                    cv_period_days = forecast_config.get('cv_period', 180)
                    
                    # Safety check: Ensure we have enough data for initial training
                    total_days = (df[date_col].max() - df[date_col].min()).days
                    if total_days < cv_initial_days:
                        logger.warning(f"Insufficient data for CV initial period ({total_days} < {cv_initial_days}). Skipping CV.")
                        # Fallback to standard metrics is automatic since we don't overwrite 'metrics' variable yet
                    else:
                        param_initial = f"{cv_initial_days} days"
                        param_period = f"{cv_period_days} days"
                        param_horizon = f"{cv_horizon_days} days"
                        
                        logger.info(f"CV Parameters: initial={param_initial}, period={param_period}, horizon={param_horizon}")
                        
                        # 2. Run Cross-Validation
                        # We use model_prod which has the full history attached
                        df_cv = cross_validation(
                            model_prod, 
                            initial=param_initial, 
                            period=param_period, 
                            horizon=param_horizon,
                            parallel=None 
                        )
                        
                        # 3. Calculate Global Metrics from CV results
                        cv_metrics = self.calculate_metrics(df_cv['y'].values, df_cv['yhat'].values)
                        logger.info(f"CV Metrics calculated: {cv_metrics}")
                        
                        # OVERWRITE Phase 1 metrics with robust CV metrics
                        metrics = cv_metrics
                        
                except Exception as e:
                    logger.error(f"Cross-validation failed: {str(e)}")
                    logger.warning("Falling back to standard validation metrics (Phase 1)")

            # 2.3 Generate Future Forecast
            forecast_horizon = forecast_config.get('horizon', forecast_config.get('forecast_periods', 30))
            if forecast_horizon <= 0:
                logger.warning(f"Invalid forecast horizon: {forecast_horizon}, defaulting to 30")
                forecast_horizon = 30
                
            future_prod = model_prod.make_future_dataframe(periods=forecast_horizon)
            
            # Handle future regressors (estimated or manual)
            if external_regressors:
                future_prod = self._create_future_regressors(df, future_prod, external_regressors)
            
            # Handle logistic growth cap
            if model_config.get('growth') == 'logistic' and 'cap' in df.columns:
                future_prod['cap'] = df['cap'].iloc[-1]  # Use last cap value
            
            logger.info(f"Generating final forecast for {forecast_horizon} periods...")
            forecast_prod = model_prod.predict(future_prod)
            logger.info(f"Forecast generated successfully - Shape: {forecast_prod.shape}")
            
            # Step 9: Return success result
            return ProphetForecastResult(
                success=True,
                error=None,
                model=model_prod,      # Model trained on ALL data
                raw_forecast=forecast_prod, # Forecast based on ALL data
                metrics=metrics        # Metrics based on OOS validation
            )
            
        except Exception as e:
            error_msg = f"Error in Prophet forecasting: {str(e)}"
            logger.error(error_msg)
            return ProphetForecastResult(
                success=False,
                error=error_msg,
                model=None,
                raw_forecast=None,
                metrics={}
            )
    
    def calculate_metrics_from_dataframes(self, forecast: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate forecast metrics on test set (original method for backward compatibility)
        """
        metrics = {}
        if not test_df.empty:
            logger.info("Calculating metrics on test set")
            # Get predictions for test period
            test_forecast = forecast[forecast['ds'].isin(test_df['ds'])]
            if not test_forecast.empty:
                actual_values = test_df['y'].values
                predicted_values = test_forecast['yhat'].values
                
                return self.calculate_metrics(actual_values, predicted_values)
            else:
                logger.warning("No test forecast data available for metrics calculation")
        else:
            logger.info("No test data available for metrics calculation")
        
        # Provide fallback metrics if calculation fails
        return {'mape': np.nan, 'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}

# Factory function for easy instantiation
def create_prophet_forecaster() -> ProphetForecaster:
    """Factory function to create ProphetForecaster instance"""
    return ProphetForecaster()
