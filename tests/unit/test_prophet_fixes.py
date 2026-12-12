
import pytest
import pandas as pd
import numpy as np
from src.modules.forecasting.prophet_core import ProphetForecaster
from prophet import Prophet

class TestProphetFixes:
    
    def test_split_data_logic(self):
        """Test that split_data correctly splits into train and test sets"""
        forecaster = ProphetForecaster()
        df = pd.DataFrame({
            'ds': pd.date_range('2023-01-01', periods=100),
            'y': np.random.randn(100)
        })
        
        train_df, test_df = forecaster.split_data(df, train_size=0.8)
        
        assert len(train_df) == 80
        assert len(test_df) == 20
        # Ensure no overlap
        assert train_df['ds'].max() < test_df['ds'].min()
        
    def test_create_model_parameters(self):
        """Test that create_model passes new parameters to Prophet"""
        forecaster = ProphetForecaster()
        model_config = {
            'changepoint_prior_scale': 0.1,
            'seasonality_prior_scale': 5.0,
            'holidays_prior_scale': 2.0,
            'n_changepoints': 30,
            'changepoint_range': 0.9,
            'yearly_seasonality': True,
            'weekly_seasonality': False,
            'daily_seasonality': 'auto'
        }
        
        model = forecaster.create_model(model_config)
        
        assert isinstance(model, Prophet)
        assert model.changepoint_prior_scale == 0.1
        assert model.seasonality_prior_scale == 5.0
        assert model.holidays_prior_scale == 2.0
        assert model.n_changepoints == 30
        assert model.changepoint_range == 0.9
        
    def test_create_model_defaults(self):
        """Test default parameters"""
        forecaster = ProphetForecaster()
        model_config = {}
        
        model = forecaster.create_model(model_config)
        
        # Check defaults from code
        assert model.changepoint_prior_scale == 0.05
        assert model.seasonality_prior_scale == 10.0
        assert model.holidays_prior_scale == 10.0
        assert model.n_changepoints == 25
        assert model.changepoint_range == 0.8

    def test_add_holidays_integration(self):
        """Test that holidays are added if requested"""
        forecaster = ProphetForecaster()
        model_config = {
            'add_holidays': True,
            'holidays_country': 'US',
            'holidays_prior_scale': 5.0
        }
        
        model = forecaster.create_model(model_config)
        
        assert model.holidays_prior_scale == 5.0
        # Check if holidays attribute is populated (Prophet adds it when fit is called or if passed in constructor? 
        # No, add_country_holidays adds to self.holidays if it's None, or appends)
        # But add_country_holidays is called in create_model.
        # However, Prophet.add_country_holidays doesn't populate model.holidays immediately if I recall correctly, 
        # it sets a flag or similar. 
        # Actually, looking at Prophet source, add_country_holidays sets self.country_holidays.
        # And _add_holidays in our code calls model.add_country_holidays.
        
        # Let's check if we can verify it without fitting.
        # Prophet 1.1+ stores it in model.country_holidays
        assert hasattr(model, 'country_holidays')
        assert model.country_holidays == 'US'

