"""
Unified Prophet Forecasting Module
Complete implementation with all user parameters, robust validation, and proper execution order.
This module contains all Prophet-related functionality in a single, efficient file.
"""

from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import warnings
import logging
import hashlib
from functools import lru_cache
from prophet import Prophet
from datetime import datetime, timedelta
from dataclasses import dataclass
import holidays
warnings.filterwarnings('ignore')

# Configure logging
logger = logging.getLogger(__name__)

from src.modules.forecasting.prophet_core import ProphetForecaster, ProphetForecastResult

# Removed duplicate ProphetForecaster class definition
# Using the unified implementation from src.modules.forecasting.prophet_core

def render_prophet_config():
    """Renderizza i parametri di configurazione per Prophet"""
    with st.expander("Prophet Configuration", expanded=False):
        config = {}

        # Holiday Effects
        st.subheader("Holiday Effects")
        config['add_holidays'] = st.checkbox(
            "Add Holiday Effects",
            value=False,
            help="Include country-specific holidays in the model"
        )

        if config['add_holidays']:
            config['holidays_country'] = st.selectbox(
                "Select Country",
                options=['US', 'CA', 'UK', 'DE', 'FR', 'IT', 'ES', 'AU', 'JP'],
                index=0,
                help="Country for holiday calendar"
            )

            config['holidays_prior_scale'] = st.slider(
                "Holidays Impact Strength",
                min_value=0.01,
                max_value=50.0,
                value=10.0,
                step=0.01,
                help="Controls the strength of holiday effects. Higher values = stronger impact."
            )

        # Core parameters
        st.subheader("Core Parameters")

        config['changepoint_prior_scale'] = st.slider(
            "Trend Flexibility",
            min_value=0.001,
            max_value=0.5,
            value=0.05,
            step=0.001,
            format="%.3f",
            help="Controls trend flexibility. Higher values = more flexible trend"
        )

        config['n_changepoints'] = st.slider(
            "Number of Changepoints",
            min_value=1,
            max_value=50,
            value=25,
            step=1,
            help="Number of potential changepoints to include. Default is 25."
        )

        config['changepoint_range'] = st.slider(
            "Changepoint Range",
            min_value=0.5,
            max_value=1.0,
            value=0.8,
            step=0.05,
            help="Proportion of history in which trend changes are allowed. Default is 0.8 (80%)."
        )

        config['seasonality_prior_scale'] = st.slider(
            "Seasonality Strength",
            min_value=0.01,
            max_value=100.0,
            value=10.0,
            step=0.01,
            help="Controls seasonality strength. Higher values = stronger seasonality"
        )

        config['seasonality_mode'] = st.selectbox(
            "Seasonality Mode",
            ['additive', 'multiplicative'],
            index=0,
            help="How seasonality affects the trend"
        )

        # Seasonality configuration
        st.subheader("Seasonality Configuration")

        config['yearly_seasonality'] = st.selectbox(
            "Yearly Seasonality",
            ['auto', True, False],
            index=0,
            help="Automatically detect or manually set yearly patterns"
        )

        config['weekly_seasonality'] = st.selectbox(
            "Weekly Seasonality", 
            ['auto', True, False],
            index=0,
            help="Automatically detect or manually set weekly patterns"
        )

        config['daily_seasonality'] = st.selectbox(
            "Daily Seasonality",
            ['auto', True, False],
            index=0,
            help="Automatically detect or manually set daily patterns"
        )

        # Growth Model Configuration
        st.subheader("Growth Model")
        config['growth'] = st.selectbox(
            "Growth Model",
            options=['linear', 'logistic'],
            index=0,
            help="Type of growth trend"
        )

        if config['growth'] == 'logistic':
            config["cap"] = st.number_input("Saturation capacity", min_value=0.01, value=1000.0)
        return config




def run_prophet_forecast(df: pd.DataFrame, date_col: str, target_col: str, 
                        model_config: dict, forecast_config: dict,
                        external_regressors: Optional[Dict[str, Any]] = None):
    """
    Main Prophet forecast interface - uses Forecast Settings parameters.
    
    Args:
        df: Historical DataFrame
        date_col: Name of date column
        target_col: Name of target column
        model_config: Prophet model parameters
        forecast_config: Forecast settings
        external_regressors: Optional dict with external regressors config
    """
    try:
        logger.info("Using unified Prophet forecasting architecture")
        
        # Initialize Prophet forecaster
        forecaster = ProphetForecaster()
        
        # Run forecast using forecast_config from Forecast Settings
        result = forecaster.run_forecast_core(df, date_col, target_col, model_config, forecast_config, external_regressors)
        
        if result.success:
            # Store results in session state for diagnostics
            st.session_state.last_prophet_result = result
            st.session_state.last_prophet_data = {
                'df': df.copy(),
                'date_col': date_col,
                'target_col': target_col
            }
            
            # Create visualizations
            plots = create_prophet_plots(result, df, date_col, target_col)
            
            # Convert to legacy format for backward compatibility
            forecast_output = result.raw_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            forecast_output.columns = [date_col, f'{target_col}_forecast', f'{target_col}_lower', f'{target_col}_upper']
            
            # CRITICAL: Add is_forecast column to distinguish future predictions from historical data
            last_actual_date = pd.to_datetime(df[date_col]).max()
            forecast_output['is_forecast'] = pd.to_datetime(forecast_output[date_col]) > last_actual_date
            
            # Add actual values column for historical period (for comparison)
            forecast_output[target_col] = None
            historical_mask = ~forecast_output['is_forecast']
            if historical_mask.any():
                # Merge actual values for historical period
                df_historical = df[[date_col, target_col]].copy()
                df_historical[date_col] = pd.to_datetime(df_historical[date_col])
                forecast_output[date_col] = pd.to_datetime(forecast_output[date_col])
                forecast_output = forecast_output.merge(
                    df_historical, on=date_col, how='left', suffixes=('', '_actual')
                )
                if f'{target_col}_actual' in forecast_output.columns:
                    forecast_output[target_col] = forecast_output[f'{target_col}_actual']
                    forecast_output.drop(columns=[f'{target_col}_actual'], inplace=True)
            
            logger.info(f"Unified Prophet forecast completed successfully - Output shape: {forecast_output.shape}")
            logger.info(f"Historical periods: {(~forecast_output['is_forecast']).sum()}, Future periods: {forecast_output['is_forecast'].sum()}")
            return forecast_output, result.metrics, plots
            
        else:
            logger.error(f"Prophet forecast failed: {result.error}")
            st.error(f"Prophet forecast failed: {result.error}")
            return pd.DataFrame(), {}, {}
            
    except Exception as e:
        logger.error(f"Error in unified Prophet forecast interface: {str(e)}")
        st.error(f"Error in Prophet forecasting: {str(e)}")
        return pd.DataFrame(), {}, {}

def create_prophet_plots(result: ProphetForecastResult, df: pd.DataFrame, 
                        date_col: str, target_col: str) -> Dict[str, Any]:
    """
    Create comprehensive Prophet visualization plots
    """
    plots = {}
    
    try:
        if not result.success or result.raw_forecast is None:
            return plots
        
        # Main forecast plot
        fig = go.Figure()
        
        # Historical actual data (blue line)
        fig.add_trace(go.Scatter(
            x=df[date_col],
            y=df[target_col],
            mode='lines',
            name='Historical Data',
            line=dict(color='blue', width=2)
        ))
        
        # Forecast completo (storico + futuro) come trendline rossa
        forecast = result.raw_forecast
        fig.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color='red', width=2)
        ))
        
        # Confidence intervals (intero range come in precedenza)
        fig.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat_upper'],
            mode='lines',
            name='Upper Bound',
            line=dict(color='rgba(255,0,0,0.3)', width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat_lower'],
            mode='lines',
            name='Confidence Interval',
            line=dict(color='rgba(255,0,0,0.3)', width=0),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.1)',
            showlegend=True
        ))
        
        # Aggiungi pulsanti di filtro temporale
        fig.update_layout(
            title=f"Prophet Forecast: {target_col}",
            xaxis_title="Date",
            yaxis_title=target_col,
            height=500,
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=0.95
            ),
            xaxis=dict(
                rangeselector=dict(
                    buttons=list([
                        dict(count=30, label="1M", step="day", stepmode="backward"),
                        dict(count=90, label="3M", step="day", stepmode="backward"),
                        dict(count=180, label="6M", step="day", stepmode="backward"),
                        dict(count=365, label="1Y", step="day", stepmode="backward"),
                        dict(count=730, label="2Y", step="day", stepmode="backward"),
                        dict(step="all", label="All")
                    ]),
                    x=0.02,
                    xanchor="left",
                    y=1.02,
                    yanchor="bottom"
                ),
                rangeslider=dict(visible=True),
                type="date"
            )
        )
        
        plots['forecast_plot'] = fig
        
        # Components plot if model is available - create a Plotly version instead
        if result.model is not None:
            try:
                # Create a simplified components analysis using Plotly
                components_fig = create_prophet_components_plotly(forecast, target_col)
                if components_fig is not None:
                    plots['components_plot'] = components_fig
                    logger.info("Prophet components plot created successfully (Plotly version)")
            except Exception as e:
                logger.warning(f"Could not create components plot: {e}")
                # Skip components plot - forecast will still work
                logger.info("Skipping components plot - forecast will still work")
        
    except Exception as e:
        logger.error(f"Error creating Prophet plots: {e}")
    
    return plots

def create_prophet_components_plotly(forecast: pd.DataFrame, target_col: str) -> go.Figure:
    """
    Create Prophet components plot using Plotly (alternative to matplotlib version)
    """
    try:
        from plotly.subplots import make_subplots
        
        # Create subplots for trend and seasonality components
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Trend', 'Weekly Seasonality', 'Yearly Seasonality'),
            vertical_spacing=0.15
        )
        
        # Trend component
        if 'trend' in forecast.columns:
            fig.add_trace(
                go.Scatter(x=forecast['ds'], y=forecast['trend'],
                          mode='lines', name='Trend',
                          line=dict(color='blue', width=2)),
                row=1, col=1
            )
        
        # Weekly seasonality
        if 'weekly' in forecast.columns:
            fig.add_trace(
                go.Scatter(x=forecast['ds'], y=forecast['weekly'],
                          mode='lines', name='Weekly',
                          line=dict(color='green', width=2)),
                row=2, col=1
            )
        
        # Yearly seasonality
        if 'yearly' in forecast.columns:
            fig.add_trace(
                go.Scatter(x=forecast['ds'], y=forecast['yearly'],
                          mode='lines', name='Yearly',
                          line=dict(color='orange', width=2)),
                row=3, col=1
            )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"Prophet Components Analysis - {target_col}",
            showlegend=False
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Trend", row=1, col=1)
        fig.update_yaxes(title_text="Weekly", row=2, col=1)
        fig.update_yaxes(title_text="Yearly", row=3, col=1)
        
        return fig
        
    except Exception as e:
        logger.error(f"Error creating Plotly components plot: {e}")
        return None

def run_prophet_diagnostics(df: pd.DataFrame, date_col: str, target_col: str,
                           result: ProphetForecastResult, show_diagnostic_plots: bool = True) -> Dict[str, Any]:
    """
    Run comprehensive Prophet diagnostics
    """
    diagnostic_results = {}
    
    try:
        if not result.success or result.raw_forecast is None:
            return diagnostic_results
        
        # Residual analysis
        if not df.empty and date_col in df.columns and target_col in df.columns:
            # Get historical data
            historical = df.set_index(date_col)[target_col]
            
            # Get forecast for historical period
            forecast_historical = result.raw_forecast[
                result.raw_forecast['ds'].isin(df[date_col])
            ].set_index('ds')['yhat']
            
            # Calculate residuals
            residuals = historical - forecast_historical
            residuals = residuals.dropna()
            
            if len(residuals) > 0:
                diagnostic_results['residual_analysis'] = {
                    'mean': float(residuals.mean()),
                    'std': float(residuals.std()),
                    'skewness': float(residuals.skew()),
                    'kurtosis': float(residuals.kurtosis()),
                    'count': len(residuals)
                }
        
        # Model performance metrics
        if result.metrics:
            diagnostic_results['performance_metrics'] = result.metrics
        
        # Forecast quality assessment
        if not result.raw_forecast.empty:
            forecast_values = result.raw_forecast['yhat']
            diagnostic_results['forecast_quality'] = {
                'mean_forecast': float(forecast_values.mean()),
                'std_forecast': float(forecast_values.std()),
                'forecast_range': float(forecast_values.max() - forecast_values.min()),
                'trend_direction': 'increasing' if forecast_values.iloc[-1] > forecast_values.iloc[0] else 'decreasing'
            }
        
    except Exception as e:
        logger.error(f"Error in Prophet diagnostics: {e}")
    
    return diagnostic_results

# Legacy function for backward compatibility
def run_prophet_forecast_legacy(df: pd.DataFrame, date_col: str, target_col: str, 
                        model_config: dict, base_config: dict):
    """
    Legacy Prophet forecast implementation - converts base_config to forecast_config
    """
    logger.warning("Legacy Prophet forecast called - converting base_config to forecast_config")
    # Convert old base_config format to new forecast_config format
    forecast_config = {
        'forecast_periods': base_config.get('forecast_periods', 30),  # Keep original name
        'horizon': base_config.get('forecast_periods', 30),          # Add for compatibility
        'confidence_level': base_config.get('confidence_interval', 0.95),
        'train_size': base_config.get('train_size', 0.8),
        'enable_cross_validation': False
    }
    return run_prophet_forecast(df, date_col, target_col, model_config, forecast_config)

# Factory function for easy instantiation
def create_prophet_forecaster() -> ProphetForecaster:
    """Factory function to create ProphetForecaster instance"""
    return ProphetForecaster()


