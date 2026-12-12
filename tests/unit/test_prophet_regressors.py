"""
Unit tests for Prophet external regressors functionality.
Tests verify that regressors are correctly added, configured, and used in forecasts.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from modules.prophet_module import ProphetForecaster


@pytest.fixture
def sample_data_with_regressors():
    """
    Create sample time series data with multiple regressors.
    """
    dates = pd.date_range(start='2020-01-01', periods=365, freq='D')
    np.random.seed(42)
    
    # Target variable
    trend = np.arange(365) * 0.5
    seasonality = 10 * np.sin(np.arange(365) * 2 * np.pi / 365)
    noise = np.random.normal(0, 2, 365)
    y = 100 + trend + seasonality + noise
    
    # Regressor 1: positively correlated with target
    regressor1 = 50 + trend + np.random.normal(0, 1, 365)
    
    # Regressor 2: uncorrelated with target
    regressor2 = 30 + np.random.normal(0, 3, 365)
    
    df = pd.DataFrame({
        'date': dates,
        'volume': y,
        'temperature': regressor1,
        'promotion_active': regressor2
    })
    
    return df


@pytest.fixture
def external_regressors_config():
    """
    Configuration for external regressors.
    """
    return {
        'selected_regressors': ['temperature', 'promotion_active'],
        'regressor_configs': {
            'temperature': {
                'future_method': 'last_value',
                'prior_scale': 0.1,
                'mode': 'additive'
            },
            'promotion_active': {
                'future_method': 'mean',
                'prior_scale': None,
                'mode': 'additive'
            }
        }
    }


class TestProphetRegressors:
    """Test suite for Prophet regressor functionality."""
    
    def test_add_regressors_success(self, sample_data_with_regressors, external_regressors_config):
        """
        Test that regressors are successfully added to the model.
        """
        forecaster = ProphetForecaster()
        from prophet import Prophet
        
        # Create a simple Prophet model
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
        
        # Add regressors using _add_regressors method
        forecaster._add_regressors(model, sample_data_with_regressors, external_regressors_config)
        
        # Check that regressors were added
        assert len(model.extra_regressors) == 2, "Expected 2 regressors to be added"
        assert 'temperature' in model.extra_regressors, "Temperature regressor not added"
        assert 'promotion_active' in model.extra_regressors, "Promotion_active regressor not added"
    
    def test_create_future_regressors_last_value(self, sample_data_with_regressors):
        """
        Test future regressor creation using last_value method.
        """
        forecaster = ProphetForecaster()
        
        config = {
            'selected_regressors': ['temperature'],
            'regressor_configs': {
                'temperature': {'future_method': 'last_value'}
            }
        }
        
        # Create future DataFrame
        future_df = pd.DataFrame({
            'ds': pd.date_range(start=sample_data_with_regressors['date'].max() + timedelta(days=1), periods=30, freq='D')
        })
        
        # Create future regressors
        future_df = forecaster._create_future_regressors(sample_data_with_regressors, future_df, config)
        
        # Check that temperature column was added and has constant value (last value)
        assert 'temperature' in future_df.columns, "Temperature column not added to future DataFrame"
        last_temp = sample_data_with_regressors['temperature'].iloc[-1]
        assert np.allclose(future_df['temperature'].values, last_temp), \
            "Future temperature values should be constant (last_value)"
    
    def test_create_future_regressors_mean(self, sample_data_with_regressors):
        """
        Test future regressor creation using mean method.
        """
        forecaster = ProphetForecaster()
        
        config = {
            'selected_regressors': ['promotion_active'],
            'regressor_configs': {
                'promotion_active': {'future_method': 'mean'}
            }
        }
        
        future_df = pd.DataFrame({
            'ds': pd.date_range(start=sample_data_with_regressors['date'].max() + timedelta(days=1), periods=30, freq='D')
        })
        
        future_df = forecaster._create_future_regressors(sample_data_with_regressors, future_df, config)
        
        assert 'promotion_active' in future_df.columns, "Promotion_active column not added to future DataFrame"
        expected_mean = sample_data_with_regressors['promotion_active'].mean()
        assert np.allclose(future_df['promotion_active'].values, expected_mean), \
            "Future promotion_active values should be constant (mean)"
    
    def test_create_future_regressors_manual(self, sample_data_with_regressors):
        """
        Test future regressor creation using manual value method.
        """
        forecaster = ProphetForecaster()
        manual_value = 42.0
        
        config = {
            'selected_regressors': ['temperature'],
            'regressor_configs': {
                'temperature': {
                    'future_method': 'manual',
                    'future_value': manual_value
                }
            }
        }
        
        future_df = pd.DataFrame({
            'ds': pd.date_range(start=sample_data_with_regressors['date'].max() + timedelta(days=1), periods=30, freq='D')
        })
        
        future_df = forecaster._create_future_regressors(sample_data_with_regressors, future_df, config)
        
        assert 'temperature' in future_df.columns, "Temperature column not added to future DataFrame"
        assert np.allclose(future_df['temperature'].values, manual_value), \
            f"Future temperature values should be constant ({manual_value})"
    
    def test_create_future_regressors_trend(self, sample_data_with_regressors):
        """
        Test future regressor creation using trend extrapolation method.
        """
        forecaster = ProphetForecaster()
        
        config = {
            'selected_regressors': ['temperature'],
            'regressor_configs': {
                'temperature': {'future_method': 'trend'}
            }
        }
        
        future_df = pd.DataFrame({
            'ds': pd.date_range(start=sample_data_with_regressors['date'].max() + timedelta(days=1), periods=30, freq='D')
        })
        
        future_df = forecaster._create_future_regressors(sample_data_with_regressors, future_df, config)
        
        assert 'temperature' in future_df.columns, "Temperature column not added to future DataFrame"
        # Trend extrapolation should produce non-constant values
        assert not np.allclose(future_df['temperature'].values, future_df['temperature'].iloc[0]), \
            "Trend extrapolation should produce varying values"
    
    def test_missing_regressor_handled_gracefully(self, sample_data_with_regressors):
        """
        Test that missing regressors are handled gracefully (logged as warning, not crashed).
        """
        forecaster = ProphetForecaster()
        
        config = {
            'selected_regressors': ['nonexistent_column'],
            'regressor_configs': {
                'nonexistent_column': {'future_method': 'last_value'}
            }
        }
        
        future_df = pd.DataFrame({
            'ds': pd.date_range(start=sample_data_with_regressors['date'].max() + timedelta(days=1), periods=30, freq='D')
        })
        
        # Should not raise exception - should return future_df unchanged
        future_df_result = forecaster._create_future_regressors(sample_data_with_regressors, future_df, config)
        
        assert 'nonexistent_column' not in future_df_result.columns, \
            "Missing regressor column should not be added"
        assert len(future_df_result) == 30, "Future DataFrame should still have 30 rows"
    
    def test_end_to_end_forecast_with_regressors(self, sample_data_with_regressors, external_regressors_config):
        """
        Integration test: Run full forecast with regressors.
        Verify that regressors are incorporated into the model.
        """
        forecaster = ProphetForecaster()
        
        model_config = {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'seasonality_mode': 'additive',
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10.0,
            'growth': 'linear',
            'add_holidays': False
        }
        
        forecast_config = {
            'horizon': 30,
            'confidence_level': 0.95,
            'train_size': 0.8,
            'enable_cross_validation': False
        }
        
        # Run forecast with regressors
        result = forecaster.run_forecast_core(
            sample_data_with_regressors,
            'date',
            'volume',
            model_config,
            forecast_config,
            external_regressors_config
        )
        
        # Check that forecast was successful
        assert result.success, f"Forecast failed: {result.error}"
        assert result.raw_forecast is not None, "Raw forecast should not be None"
        assert not result.raw_forecast.empty, "Raw forecast should not be empty"
        
        # Check that forecast has expected columns
        assert 'yhat' in result.raw_forecast.columns, "Forecast should have 'yhat' column"
        assert 'yhat_lower' in result.raw_forecast.columns, "Forecast should have 'yhat_lower' column"
        assert 'yhat_upper' in result.raw_forecast.columns, "Forecast should have 'yhat_upper' column"
        
        # Check metrics are calculated
        assert result.metrics is not None, "Metrics should not be None"
        assert isinstance(result.metrics, dict), "Metrics should be a dict"
        assert 'mape' in result.metrics, "Metrics should include MAPE"
    
    def test_regressors_affect_forecast(self, sample_data_with_regressors):
        """
        Test that including regressors produces different forecast than without regressors.
        This is a heuristic test - it checks that regressors have measurable impact.
        """
        forecaster = ProphetForecaster()
        
        model_config = {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'seasonality_mode': 'additive',
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10.0,
            'growth': 'linear',
            'add_holidays': False
        }
        
        forecast_config = {
            'horizon': 30,
            'confidence_level': 0.95,
            'train_size': 0.8,
            'enable_cross_validation': False
        }
        
        # Forecast WITHOUT regressors
        result_no_regressors = forecaster.run_forecast_core(
            sample_data_with_regressors,
            'date',
            'volume',
            model_config,
            forecast_config,
            None  # No external regressors
        )
        
        # Forecast WITH regressors
        external_regressors_config = {
            'selected_regressors': ['temperature', 'promotion_active'],
            'regressor_configs': {
                'temperature': {'future_method': 'last_value', 'prior_scale': 0.1, 'mode': 'additive'},
                'promotion_active': {'future_method': 'mean', 'prior_scale': None, 'mode': 'additive'}
            }
        }
        
        result_with_regressors = forecaster.run_forecast_core(
            sample_data_with_regressors,
            'date',
            'volume',
            model_config,
            forecast_config,
            external_regressors_config
        )
        
        # Both should succeed
        assert result_no_regressors.success, "Forecast without regressors failed"
        assert result_with_regressors.success, "Forecast with regressors failed"
        
        # Forecasts should be different (not identical - regressors have impact)
        forecast_1 = result_no_regressors.raw_forecast['yhat'].values
        forecast_2 = result_with_regressors.raw_forecast['yhat'].values
        
        # They might not be drastically different, but should have some variance
        assert not np.allclose(forecast_1, forecast_2, atol=0.1), \
            "Forecasts with and without regressors should differ"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
