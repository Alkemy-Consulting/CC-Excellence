"""
Enhanced forecasting execution module that integrates all the advanced model implementations.
Provides a unified interface for running Prophet, ARIMA, SARIMA, and Holt-Winters models with advanced features.
"""

from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
import streamlit as st
import warnings
import logging
warnings.filterwarnings('ignore')

# Configure logging
logger = logging.getLogger(__name__)

from .prophet_module import run_prophet_forecast, run_prophet_diagnostics
from .arima_enhanced import run_arima_forecast
from src.modules.forecasting.sarima_enhanced import run_sarima_forecast  
from .holtwinters_module import run_holtwinters_forecast

def normalize_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize metrics from different models to standard format.
    All models should return: {mape, mae, rmse, r2}
    """
    if not metrics or not isinstance(metrics, dict):
        return {'mape': np.nan, 'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
    
    normalized = {}
    
    # Extract MAPE - handle various naming conventions
    for key in ['mape', 'train_mape', 'MAPE']:
        if key in metrics:
            normalized['mape'] = float(metrics[key]) if isinstance(metrics[key], (int, float)) else np.nan
            break
    if 'mape' not in normalized:
        normalized['mape'] = np.nan
    
    # Extract MAE
    for key in ['mae', 'train_mae', 'MAE']:
        if key in metrics:
            normalized['mae'] = float(metrics[key]) if isinstance(metrics[key], (int, float)) else 0.0
            break
    if 'mae' not in normalized:
        normalized['mae'] = 0.0
    
    # Extract RMSE
    for key in ['rmse', 'train_rmse', 'RMSE']:
        if key in metrics:
            normalized['rmse'] = float(metrics[key]) if isinstance(metrics[key], (int, float)) else 0.0
            break
    if 'rmse' not in normalized:
        normalized['rmse'] = 0.0
    
    # Extract R²
    for key in ['r2', 'train_r2', 'R2']:
        if key in metrics:
            normalized['r2'] = float(metrics[key]) if isinstance(metrics[key], (int, float)) else 0.0
            break
    if 'r2' not in normalized:
        normalized['r2'] = 0.0
    
    return normalized

def prediction_series(frame):
    """Select prediction values explicitly, never the trailing actual or flag."""
    for column in frame:
        if column in ("forecast", "yhat") or (column.endswith("_forecast") and column != "is_forecast"):
            return frame[column]
    raise ValueError("Missing predicted values")


def run_enhanced_forecast(df, date_col, target_col, model_name, model_config, base_config):
    from src.modules.utils.metrics_module import compute_all_metrics
    from sklearn.metrics import r2_score

    if df.empty or not {date_col, target_col} <= set(df):
        raise ValueError("Provide timestamp and volume columns")
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values(date_col).reset_index(drop=True)
    dates = data[date_col]
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Use one observation per timestamp")
    if len(data) >= 3 and not pd.infer_freq(dates) and model_name != "Prophet":
        raise ValueError("Resample to regular intervals before fitting this model")
    if model_name == "Prophet":
        result, metrics, plots = _fit(data, date_col, target_col, model_name, model_config, base_config)
    else:
        config = {**base_config, "train_size": 1.0}
        fraction = base_config.get("train_size", 0.8)
        metrics = dict.fromkeys(("mape", "mae", "rmse", "r2"), np.nan)
        if fraction != 1:
            cut = int(len(data) * fraction)
            if not 10 <= cut < len(data):
                raise ValueError("Need at least ten training observations and a holdout")
            test = data.iloc[cut:]
            validation, _, _ = _fit(data.iloc[:cut].copy(), date_col, target_col, model_name,
                                    model_config, {**config, "forecast_periods": len(test)})
            if validation.empty:
                return pd.DataFrame(), {}, {}
            stamp = "ds" if "ds" in validation else date_col
            if not pd.DatetimeIndex(validation[stamp]).equals(pd.DatetimeIndex(test[date_col])):
                raise ValueError("Forecast and validation timestamps differ")
            actual, predicted = test[target_col].to_numpy(), prediction_series(validation).to_numpy()
            if not np.isfinite(predicted).all():
                raise ValueError("Non-finite predictions in holdout")
            scores = compute_all_metrics(actual, predicted)
            metrics = {key.lower(): value for key, value in scores.items()}
            metrics["r2"] = r2_score(actual, predicted) if len(test) > 1 else np.nan
        result, _, plots = _fit(data, date_col, target_col, model_name, model_config, config)
    if not result.empty:
        result = result.loc[result["is_forecast"]].copy() if "is_forecast" in result else result
        result["yhat"] = prediction_series(result)
    return result, metrics, plots


def _fit(df: pd.DataFrame, date_col: str, target_col: str,
                         model_name: str, model_config: Dict[str, Any], 
                         base_config: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Run enhanced forecasting with the specified model
    """
    try:
        print(f"DEBUG: Running {model_name} with model_config: {model_config}")
        print(f"DEBUG: Base config: {base_config}")
        print(f"DEBUG: Data validation - shape: {df.shape}, date_col: {date_col}, target_col: {target_col}")
        
        # Structured logging for audit
        logger.info(f"Starting forecast execution - Model: {model_name}")
        logger.info(f"Input Data: {len(df)} rows, Date: {date_col}, Target: {target_col}")
        logger.info(f"Model Configuration: {model_config}")
        logger.info(f"Base Configuration: {base_config}")
        
        # Basic data validation
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        if date_col not in df.columns:
            raise ValueError(f"Date column '{date_col}' not found in DataFrame")
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame")
        if len(df) < 10:
            raise ValueError(f"Insufficient data points: {len(df)} (minimum 10 required)")
            
        # Check for model-specific requirements
        if model_name in ["SARIMA", "Holt-Winters"]:
            seasonal_periods = model_config.get('seasonal_periods', model_config.get('seasonal_period', 12))
            if len(df) < seasonal_periods * 2:
                raise ValueError(f"Insufficient data for seasonal model: {len(df)} points, need at least {seasonal_periods * 2}")
        
        if model_name == "Prophet":
            # Convert base_config to forecast_config format for Prophet
            # NOTE: Do NOT force enable_cross_validation to False - respect UI settings from base_config
            forecast_config = {
                'horizon': base_config.get('forecast_periods', 30),
                'confidence_level': base_config.get('confidence_interval', 0.95),
                'train_size': base_config.get('train_size', 0.8),
                'enable_cross_validation': base_config.get('enable_cross_validation', False),
                'cv_folds': base_config.get('cv_folds', 5),
                'cv_horizon': base_config.get('cv_horizon', 14),
                'cv_initial': base_config.get('cv_initial', 90),
                'cv_period': base_config.get('cv_period', 7),
                'backtest_strategy': base_config.get('backtest_strategy', None)
            }
            # Extract external_regressors if present in base_config
            external_regressors = base_config.get('external_regressors', None)
            forecast_df, metrics, plots = run_prophet_forecast(df, date_col, target_col, model_config, forecast_config, external_regressors)
            return forecast_df, normalize_metrics(metrics), plots
        elif model_name == "ARIMA":
            forecast_df, metrics, plots = run_arima_forecast(df, date_col, target_col, model_config, base_config)
            return forecast_df, normalize_metrics(metrics), plots
        elif model_name == "SARIMA":
            forecast_df, metrics, plots = run_sarima_forecast(df, date_col, target_col, model_config, base_config)
            return forecast_df, normalize_metrics(metrics), plots
        elif model_name == "Holt-Winters":
            forecast_df, metrics, plots = run_holtwinters_forecast(df, date_col, target_col, model_config, base_config)
            return forecast_df, normalize_metrics(metrics), plots
        else:
            st.error(f"Unknown model: {model_name}")
            return pd.DataFrame(), {}, {}
            
    except Exception as e:
        error_msg = f"Error in {model_name} forecasting: {str(e)}"
        st.error(error_msg)
        print(f"DEBUG: {error_msg}")
        import traceback
        print(f"DEBUG: Full traceback: {traceback.format_exc()}")
        return pd.DataFrame(), {}, {}

def run_auto_select_forecast(df: pd.DataFrame, date_col: str, target_col: str,
                           model_configs: Dict[str, Any], base_config: Dict[str, Any]) -> Tuple[str, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Run auto-select forecast with robust metrics validation
    """
    results = {}
    config = {**base_config, "enable_cross_validation": False, "backtest_strategy": None,
              "external_regressors": None}
    if config.get("train_size", 1) == 1:
        config["train_size"] = 0.8
    st.caption(f"Chronological holdout · {config['train_size']:.0%} training · no external regressors")
    for name in ("Prophet", "ARIMA", "SARIMA", "Holt-Winters"):
        try:
            frame, scores, plots = run_enhanced_forecast(
                df, date_col, target_col, name, model_configs.get(name, {}), config)
            if not frame.empty and np.isfinite(scores.get("mape", np.nan)):
                results[name] = (frame, scores, plots)
            else:
                st.warning(f"{name} excluded because validation MAPE is unavailable.")
        except Exception as error:
            st.warning(f"{name} excluded. {error}")
    if not results:
        return "None", pd.DataFrame(), {}, {}
    comparison = pd.DataFrame({key: value[1] for key, value in results.items()}).T.sort_values("mape")
    st.dataframe(comparison)
    st.download_button("Download model comparison", comparison.to_csv(), "validation.csv")
    best = comparison.index[0]
    return best, *results[best]


def validate_sarima_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and convert SARIMA configuration parameters to correct types"""
    validated = config.copy()
    
    # If config is empty, provide safe defaults
    if not validated:
        validated = {
            'auto_sarima': True,
            'max_p': 3, 'max_d': 2, 'max_q': 3,
            'max_P': 2, 'max_D': 1, 'max_Q': 2,
            'seasonal_period': 12,
            'information_criterion': 'aic'
        }
        print(f"DEBUG: Using default SARIMA config: {validated}")
        return validated
    
    # Convert string parameters to integers
    int_params = ['p', 'd', 'q', 'P', 'D', 'Q', 'seasonal_period', 'max_p', 'max_d', 'max_q', 'max_P', 'max_D', 'max_Q']
    for param in int_params:
        if param in validated and validated[param] is not None:
            try:
                validated[param] = int(float(str(validated[param])))  # Handle both string and float inputs
            except (ValueError, TypeError):
                # Use defaults if conversion fails
                defaults = {
                    'p': 1, 'd': 1, 'q': 1, 'P': 1, 'D': 1, 'Q': 1, 
                    'seasonal_period': 12, 'max_p': 3, 'max_d': 2, 'max_q': 3,
                    'max_P': 2, 'max_D': 1, 'max_Q': 2
                }
                validated[param] = defaults.get(param, 1)
                print(f"DEBUG: SARIMA param {param} conversion failed, using default: {validated[param]}")
    
    # Ensure auto_sarima is boolean
    if 'auto_sarima' not in validated:
        validated['auto_sarima'] = True
        
    print(f"DEBUG: Validated SARIMA config: {validated}")
    return validated

def validate_holtwinters_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and convert Holt-Winters configuration parameters to correct types"""
    validated = config.copy()
    
    # If config is empty, provide safe defaults
    if not validated:
        validated = {
            'auto_holtwinters': True,
            'trend_type': 'add',
            'seasonal_type': 'add',
            'damped_trend': False,
            'seasonal_periods': 12,
            'alpha': None,  # Auto-optimize
            'beta': None,   # Auto-optimize  
            'gamma': None   # Auto-optimize
        }
        print(f"DEBUG: Using default Holt-Winters config: {validated}")
        return validated
    
    # Convert string parameters to integers
    if 'seasonal_periods' in validated and validated['seasonal_periods'] is not None:
        try:
            validated['seasonal_periods'] = int(float(str(validated['seasonal_periods'])))
        except (ValueError, TypeError):
            validated['seasonal_periods'] = 12
            print(f"DEBUG: Holt-Winters seasonal_periods conversion failed, using default: 12")
    else:
        validated['seasonal_periods'] = 12
    
    # Convert string parameters to floats (smoothing parameters)
    float_params = ['alpha', 'beta', 'gamma']
    for param in float_params:
        if param in validated and validated[param] is not None:
            try:
                validated[param] = float(str(validated[param]))
            except (ValueError, TypeError):
                validated[param] = None  # Let the model auto-optimize
                print(f"DEBUG: Holt-Winters param {param} conversion failed, using None for auto-optimization")
    
    # Ensure auto_holtwinters is boolean
    if 'auto_holtwinters' not in validated:
        validated['auto_holtwinters'] = True
        
    # Ensure trend and seasonal types are valid
    if 'trend_type' not in validated or validated['trend_type'] not in ['add', 'mul', None]:
        validated['trend_type'] = 'add'
        
    if 'seasonal_type' not in validated or validated['seasonal_type'] not in ['add', 'mul', None]:
        validated['seasonal_type'] = 'add'
        
    if 'damped_trend' not in validated:
        validated['damped_trend'] = False
        
    print(f"DEBUG: Validated Holt-Winters config: {validated}")
    return validated

def display_forecast_results(model_name: str, forecast_df: pd.DataFrame, metrics: Dict[str, Any], plots: Dict[str, Any]):
    """Display forecast results without header text"""
    try:
        # Save data for Advanced Diagnostic tab
        st.session_state.last_forecast_metrics = metrics
        st.session_state.last_forecast_df = forecast_df
        st.session_state.last_model_name = model_name
        st.session_state.last_forecast_plots = plots
        # Reset cached summary exports to ensure fresh aggregations for new forecasts
        st.session_state.pop('summary_exports_cache', None)
        
        if not np.isfinite(metrics.get("mape", np.nan)):
            st.info("MAPE unavailable. Enable validation and include nonzero observations.")
        # Display metrics with scientific rigor - 2 decimal places for all forecast metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MAPE", f"{metrics.get('mape', 0):.2f}%")
        with col2:
            st.metric("MAE", f"{metrics.get('mae', 0):.2f}")
        with col3:
            st.metric("RMSE", f"{metrics.get('rmse', 0):.2f}")
        with col4:
            st.metric("R²", f"{metrics.get('r2', 0):.2f}")
        
        # Determine max date for default 6M range
        max_date = None
        try:
            if 'ds' in forecast_df.columns:
                max_date = pd.to_datetime(forecast_df['ds']).max()
            elif 'date' in forecast_df.columns:
                max_date = pd.to_datetime(forecast_df['date']).max()
            else:
                # Check for any datetime column
                for col in forecast_df.columns:
                    if pd.api.types.is_datetime64_any_dtype(forecast_df[col]):
                        max_date = forecast_df[col].max()
                        break
                if max_date is None and isinstance(forecast_df.index, pd.DatetimeIndex):
                    max_date = forecast_df.index.max()
        except Exception:
            pass

        # Define range selector update function
        def update_fig_layout(fig):
            xaxis_args = dict(
                rangeselector=dict(
                    buttons=list([
                        dict(count=1, label="1M", step="month", stepmode="backward"),
                        dict(count=3, label="3M", step="month", stepmode="backward"),
                        dict(count=6, label="6M", step="month", stepmode="backward"),
                        dict(count=1, label="1Y", step="year", stepmode="backward"),
                        dict(count=2, label="2Y", step="year", stepmode="backward"),
                        dict(step="all", label="All")
                    ]),
                    x=0.02,
                    xanchor="left",
                    y=1.02,
                    yanchor="bottom"
                ),
                rangeslider=dict(
                    visible=True
                ),
                type="date"
            )
            
            if max_date:
                start_date = max_date - pd.DateOffset(months=6)
                xaxis_args['range'] = [start_date, max_date]
                
            fig.update_layout(xaxis=xaxis_args)

        # Display forecast plot if available
        if 'forecast_plot' in plots:
            update_fig_layout(plots['forecast_plot'])
            st.plotly_chart(plots['forecast_plot'], use_container_width=True)
        
        # Add expandable box with all forecast parameters and technical results
        with st.expander("**Dettagli Tecnici e Parametri del Modello**", expanded=False):
            st.markdown("### Metriche Complete del Forecast")
            
            # Create comprehensive metrics table
            metrics_data = []
            for metric_name, metric_value in metrics.items():
                if isinstance(metric_value, (int, float)):
                    metrics_data.append({
                        'Metrica': metric_name.upper(),
                        'Valore': f"{metric_value:.2f}" if metric_name.lower() != 'r2' else f"{metric_value:.4f}",
                        'Unità': '%' if metric_name.lower() in ['mape', 'smape'] else 'unità originali' if metric_name.lower() in ['mae', 'rmse'] else 'adimensionale'
                    })
            
            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                st.dataframe(metrics_df, use_container_width=True)
            
            st.markdown("### Parametri del Modello")
            
            # Display model-specific parameters based on model name
            if 'prophet' in model_name.lower():
                st.markdown("""
                **Parametri Prophet utilizzati:**
                - **Crescita**: Lineare con rilevamento automatico changepoints
                - **Stagionalità**: Annuale e settimanale automatiche
                - **Incertezza**: Intervalli di confidenza Monte Carlo
                - **Trend flessibilità**: Ottimizzata automaticamente
                """)
            elif 'arima' in model_name.lower():
                st.markdown("""
                **Parametri ARIMA utilizzati:**
                - **Ordine (p,d,q)**: Selezionato automaticamente via AIC/BIC
                - **Stazionarietà**: Testata con Augmented Dickey-Fuller
                - **Stagionalità**: Rilevata automaticamente se presente
                - **Residui**: Testati per autocorrelazione (Ljung-Box)
                """)
            elif 'holt' in model_name.lower():
                st.markdown("""
                **Parametri Holt-Winters utilizzati:**
                - **Tipo stagionalità**: Additiva/Moltiplicativa (auto-selezionata)
                - **Periodo stagionale**: Rilevato automaticamente
                - **Smorzamento trend**: Configurabile per previsioni conservative
                - **Parametri smoothing**: Ottimizzati via MLE
                """)
            
            st.markdown("### Informazioni Statistiche")
            
            if not forecast_df.empty:
                forecast_stats = {
                    'Numero previsioni': len(forecast_df),
                    'Valore medio previsto': f"{forecast_df.get('yhat', forecast_df.iloc[:, -1]).mean():.2f}",
                    'Deviazione standard previsioni': f"{forecast_df.get('yhat', forecast_df.iloc[:, -1]).std():.2f}",
                    'Valore minimo previsto': f"{forecast_df.get('yhat', forecast_df.iloc[:, -1]).min():.2f}",
                    'Valore massimo previsto': f"{forecast_df.get('yhat', forecast_df.iloc[:, -1]).max():.2f}"
                }
                
                for stat_name, stat_value in forecast_stats.items():
                    st.markdown(f"- **{stat_name}**: {stat_value}")
        
        # Display additional plots if available
        for plot_name, plot_fig in plots.items():
            if plot_name == 'fitting_log':
                # Special handling for Holt-Winters fitting log
                if 'holt' in model_name.lower() or 'winters' in model_name.lower():
                    from modules.holtwinters_module import create_fitting_log_dropdown
                    create_fitting_log_dropdown(plot_fig)
            elif plot_name != 'forecast_plot' and plot_fig is not None:
                try:
                    # Handle different plot types
                    if hasattr(plot_fig, 'show'):  # Plotly figure
                        update_fig_layout(plot_fig)
                        st.plotly_chart(plot_fig, use_container_width=True)
                    elif hasattr(plot_fig, 'savefig'):  # Matplotlib figure
                        # Special handling for Prophet components plot
                        if plot_name == 'components_plot':
                            st.subheader("Prophet Components Analysis")
                            st.pyplot(plot_fig, clear_figure=True)
                        else:
                            st.pyplot(plot_fig, clear_figure=True)
                    else:
                        logger.warning(f"Unknown plot type for {plot_name}: {type(plot_fig)}")
                except Exception as plot_error:
                    logger.error(f"Error displaying plot {plot_name}: {plot_error}")
                    # For Prophet components, show a more specific message
                    if plot_name == 'components_plot':
                        st.info("Prophet Components plot not available - this is optional and doesn't affect forecast quality")
                    else:
                        st.warning(f"Could not display {plot_name} plot")
        
        # Display forecast data table
        if not forecast_df.empty:
            with st.expander("Forecast Data Table"):
                st.dataframe(forecast_df)
                
                # Download forecast data
                csv = forecast_df.to_csv(index=False)
                st.download_button(
                    label="Download Forecast Data (CSV)",
                    data=csv,
                    file_name=f"{model_name}_forecast.csv",
                    mime="text/csv"
                )
        
    except Exception as e:
        st.error(f"Error displaying forecast results: {str(e)}")
