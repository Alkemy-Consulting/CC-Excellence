"""
Componenti UI riutilizzabili per l'applicazione di forecasting
Include widgets avanzati, sidebar, expander e controlli per parametri dei modelli
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta

from ..utils.config import *
from ..utils.data_utils import *
from ..utils.config import SUPPORTED_HOLIDAY_COUNTRIES
from ..utils.data_utils import get_holidays_for_country, parse_manual_holidays

# Import model configuration functions
try:
    from ...prophet_module import render_prophet_config
except ImportError:
    def render_prophet_config():
        """Renderizza i parametri di configurazione per Prophet"""
        with st.expander("⚙️ Prophet Configuration", expanded=False):
            config = {}
            
            # Holiday Effects
            st.subheader("🎉 Holiday Effects")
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
            st.subheader("🔧 Core Parameters")
            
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
            st.subheader("📊 Seasonality Configuration")
            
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
            st.subheader("📈 Growth Model")
            config['growth'] = st.selectbox(
                "Growth Model",
                options=['linear', 'logistic'],
                index=0,
                help="Type of growth trend"
            )
            
            if config['growth'] == 'logistic':
                st.warning("⚠️ Logistic growth requires 'cap' column in data")
            
        
           

try:
    from ...arima_module import render_arima_config
except ImportError:
    def render_arima_config():
        """Renderizza i parametri di configurazione per ARIMA"""
        with st.expander("⚙️ ARIMA Configuration", expanded=False):
            config = {}
            
            # Auto-ARIMA
            config['auto_arima'] = st.checkbox(
                "Auto-ARIMA",
                value=True,
                help="Automatically find optimal parameters using statistical tests"
            )
            
            # Manual parameters - sempre visibili ma disabilitati quando auto è attivo
            st.subheader("📊 Manual ARIMA Parameters")
            
            is_disabled = config['auto_arima']
            
            config['p'] = st.number_input(
                "AR Order (p)",
                min_value=0,
                max_value=10,
                value=1,
                help="Autoregressive order - number of lag observations"
            )
            
            config['d'] = st.number_input(
                "Differencing (d)",
                min_value=0,
                max_value=5,
                value=1,
                help="Degree of differencing to make series stationary"
            )
            
            config['q'] = st.number_input(
                "MA Order (q)",
                min_value=0,
                max_value=10,
                value=1,
                help="Moving average order - size of moving average window"
            )
            
            if config['auto_arima']:
                st.subheader("🔍 Auto-ARIMA Configuration")
                
                config['max_p'] = st.number_input("Max AR Order", min_value=1, max_value=10, value=5)
                config['max_d'] = st.number_input("Max Differencing", min_value=1, max_value=3, value=2)
                config['max_q'] = st.number_input("Max MA Order", min_value=1, max_value=10, value=5)
                
                config['information_criterion'] = st.selectbox(
                    "Information Criterion",
                    ['aic', 'bic', 'hqic'],
                    help="Criterion for model selection"
                )
                config['stepwise'] = st.checkbox("Stepwise Search", value=True)
                config['suppress_warnings'] = st.checkbox("Suppress Warnings", value=True)
            
            return config

try:
    from ..forecasting.sarima_module import render_sarima_config
except ImportError:
    def render_sarima_config():
        """Render SARIMA configuration with proper type conversion"""
        with st.expander("⚙️ SARIMA Configuration", expanded=False):
            config = {}
            
            # Auto-SARIMA toggle
            config['auto_sarima'] = st.checkbox("Auto-SARIMA", value=True, 
                                               help="Automatically optimize SARIMA parameters")
            
            is_disabled = config['auto_sarima']
            
            # Manual configuration - sempre visibili ma disabilitati quando auto è attivo
            st.markdown("**Non-seasonal Parameters**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                config['p'] = int(st.number_input("p (AR order)", min_value=0, max_value=5, value=1, disabled=is_disabled))
            with col2:
                config['d'] = int(st.number_input("d (Differencing)", min_value=0, max_value=2, value=1, disabled=is_disabled))
            with col3:
                config['q'] = int(st.number_input("q (MA order)", min_value=0, max_value=5, value=1, disabled=is_disabled))
            
            st.markdown("**Seasonal Parameters**")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                config['P'] = int(st.number_input("P (Seasonal AR)", min_value=0, max_value=3, value=1, disabled=is_disabled))
            with col2:
                config['D'] = int(st.number_input("D (Seasonal Diff)", min_value=0, max_value=1, value=1, disabled=is_disabled))
            with col3:
                config['Q'] = int(st.number_input("Q (Seasonal MA)", min_value=0, max_value=3, value=1, disabled=is_disabled))
            with col4:
                config['seasonal_period'] = int(st.number_input("Seasonal Period", min_value=2, max_value=365, value=12, disabled=is_disabled))
                
            if config['auto_sarima']:
                # Auto-SARIMA configuration con parametri avanzati
                st.markdown("**🔍 Auto-SARIMA Configuration**")
                config.update({
                    'max_p': 3, 'max_d': 2, 'max_q': 3,
                    'max_P': 2, 'max_D': 1, 'max_Q': 2,
                    'information_criterion': 'aic'
                })
            
            return config

try:
    from ...holtwinters_module import render_holtwinters_config
except ImportError:
    def render_holtwinters_config():
        """Render Holt-Winters configuration with proper type conversion"""
        with st.expander("⚙️ Holt-Winters Configuration", expanded=False):
            config = {}
            
            # Auto-Holt-Winters toggle
            config['auto_holtwinters'] = st.checkbox("Auto-Holt-Winters", value=True,
                                                    help="Automatically optimize all Holt-Winters parameters")
            
            is_disabled = config['auto_holtwinters']
            
            # Manual configuration - sempre visibili ma disabilitati quando auto è attivo
            st.markdown("**Core Parameters**")
            
            config['trend_type'] = st.selectbox("Trend Type", 
                                              options=['add', 'mul', None], 
                                              index=0,
                                              help="Type of trend component")
            
            config['seasonal_type'] = st.selectbox("Seasonal Type", 
                                              options=['add', 'mul', None], 
                                              index=0,
                                              help="Type of seasonal component")
            
            config['damped_trend'] = st.checkbox("Damped Trend", value=False,
                                               help="Apply damping to trend component")
            
            config['seasonal_periods'] = int(st.number_input("Seasonal Periods", 
                                                           min_value=2, max_value=365, value=12,
                                                           help="Number of periods in seasonal cycle"))
            
            # Smoothing parameters - sempre visibili ma con logica migliorata
            st.markdown("**Smoothing Parameters**")
            
            # Alpha (Level) - Prima riga
            config['alpha'] = float(st.slider("Alpha (Level)", min_value=0.01, max_value=1.0, value=0.2, step=0.01, disabled=is_disabled))
            if is_disabled:
                config['alpha'] = None
            
            # Beta (Trend) - Seconda riga
            config['beta'] = float(st.slider("Beta (Trend)", min_value=0.01, max_value=1.0, value=0.1, step=0.01, disabled=is_disabled or not config['trend_type']))
            if is_disabled or not config['trend_type']:
                config['beta'] = None
            
            # Gamma (Seasonal) - Terza riga
            config['gamma'] = float(st.slider("Gamma (Seasonal)", min_value=0.01, max_value=1.0, value=0.1, step=0.01, disabled=is_disabled or not config['seasonal_type']))
            if is_disabled or not config['seasonal_type']:
                config['gamma'] = None
                    
            if config['auto_holtwinters']:
                # Auto configuration reminder
                st.info("🔍 **Auto-optimization enabled** - parameters will be automatically optimized")
            
            return config

def render_data_upload_section() -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[str], Dict[str, Any]]:
    """
    Renderizza la sezione di upload e configurazione dei dati
    
    Returns:
        Tuple: (dataframe, date_column, target_column, upload_config)
    """
    st.header("1. Data Source")

    # Data source selection
    use_sample_dataset = st.checkbox(
        "Use Sample Dataset",
        value=False,
        help="Check to use a generated sample dataset with trend and seasonality"
    )

    df = None
    date_col = None
    target_col = None
    upload_config = {}

    if use_sample_dataset:
        df = generate_sample_data()
        date_col = 'date'
        target_col = 'volume'
        upload_config = {
            'source': 'sample',
            'delimiter': ',',
            'date_format': '%Y-%m-%d'
        }
    else:  # Upload file
        with st.expander("📂 File Upload Configuration", expanded=False):
            # File format detection
            uploaded_file = st.file_uploader(
                "Choose a CSV or Excel file",
                type=['csv', 'xlsx', 'xls'],
                help="Upload your time series data file"
            )
            if uploaded_file:
                file_format = detect_file_format(uploaded_file)
                st.success(f"✅ Detected format: {file_format.upper()}")

                # Format-specific options
                if uploaded_file:
                    file_format = detect_file_format(uploaded_file)

                    if file_format == 'csv':
                        delimiter = st.selectbox(
                            "CSV Delimiter",
                            [",", ";", "|", "\t"],
                            help="Character that separates columns in your CSV file"
                        )

                        encoding = st.selectbox(
                            "File Encoding",
                            ["utf-8", "latin-1", "cp1252"],
                            help="Text encoding of your CSV file"
                        )
                    else:
                        delimiter = ","
                        encoding = "utf-8"

                    # Date format selection
                    user_friendly_format = st.selectbox(
                        "Date Format",
                        list(DATE_FORMATS.keys()),
                        help="Select the date format used in your file"
                    )
                    date_format = DATE_FORMATS[user_friendly_format]

                    upload_config = {
                        'source': 'upload',
                        'delimiter': delimiter,
                        'encoding': encoding,
                        'date_format': date_format,
                        'file_format': file_format
                    }

                    # Load and preview data
                    try:
                        if file_format == 'csv':
                            df = pd.read_csv(uploaded_file, delimiter=delimiter, encoding=encoding)
                        else:
                            df = pd.read_excel(uploaded_file)

                        st.success(f"✅ File loaded successfully: {len(df)} rows, {len(df.columns)} columns")

                        # Robust datetime parsing for selected format and common columns
                        try:
                            if date_format == "%Y-%m-%d %H:%M:%S":
                                # Attempt to parse common datetime columns
                                candidate_cols = [c for c in df.columns if c.upper() in ["DATA_CHIAMATA", "DATETIME", "TIMESTAMP"]]
                                for c in candidate_cols:
                                    try:
                                        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d %H:%M:%S", errors="coerce")
                                    except Exception:
                                        pass
                            # Example: handle DATA_CHIAMATA in format like 10Sep25:14:30:00
                            if "DATA_CHIAMATA" in df.columns:
                                try:
                                    df["DATA_CHIAMATA"] = pd.to_datetime(df["DATA_CHIAMATA"], format="%d%b%y:%H:%M:%S", errors="ignore")
                                except Exception:
                                    pass
                        except Exception:
                            pass

                        # Auto-detect date and target columns
                        detected_date, detected_target = auto_detect_columns(df)

                        # Column selection
                        col1, col2 = st.columns(2)
                        with col1:
                            date_col = st.selectbox(
                                "📅 Date Column",
                                options=df.columns.tolist(),
                                index=df.columns.tolist().index(detected_date) if detected_date in df.columns else 0,
                                help="Column containing date/timestamp values"
                            )
                        with col2:
                            target_col = st.selectbox(
                                "🎯 Target Column", 
                                options=df.columns.tolist(),
                                index=df.columns.tolist().index(detected_target) if detected_target in df.columns else 1,
                                help="Column containing the values to forecast"
                            )

                    except Exception as e:
                        st.error(f"❌ Error loading file: {str(e)}")
                        return None, None, None, upload_config

    return df, date_col, target_col, upload_config

def render_data_preview_section(df: pd.DataFrame, date_col: str, target_col: str, 
                               upload_config: Dict[str, Any]) -> pd.DataFrame:
    """
    Renderizza la sezione di anteprima e statistiche dei dati
    
    Args:
        df: DataFrame dei dati
        date_col: Nome colonna data
        target_col: Nome colonna target
        upload_config: Configurazione upload
        
    Returns:
        pd.DataFrame: DataFrame processato
    """
    st.header("2. 📊 Data Preview & Statistics")
    
    # Convert date column
    if upload_config['source'] == 'upload':
        df[date_col] = pd.to_datetime(df[date_col], format=upload_config['date_format'], errors='coerce')
    else:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    
    # Remove rows with invalid dates
    initial_rows = len(df)
    df = df.dropna(subset=[date_col])
    if len(df) < initial_rows:
        st.warning(f"⚠️ Removed {initial_rows - len(df)} rows with invalid dates")
    
    # Data statistics
    stats = get_data_statistics(df, date_col, target_col)
    
    # Display statistics - layout verticale per la pagina principale
    st.metric("📈 Records", stats['total_records'])
    st.metric("📈 Mean", f"{stats['mean_value']:.2f}")
    st.metric("📈 Std", f"{stats['std_value']:.2f}")
    st.metric("📈 Min", f"{stats['min_value']:.2f}")
    st.metric("📈 Max", f"{stats['max_value']:.2f}")
    st.metric("� Days", f"{stats['date_range_days']}")
    
    # Missing values e duplicati in verticale
    if stats['missing_values'] > 0:
        st.metric("❌ Missing", f"{stats['missing_values']} ({stats['missing_percentage']:.1f}%)")
    if stats['duplicate_dates'] > 0:
        st.metric("🔄 Duplicates", stats['duplicate_dates'])
    
    # Data preview
    with st.expander("🔍 Data Preview", expanded=False):
        st.subheader("First 5 rows")
        st.dataframe(df.head(5), height=150)
        
        st.subheader("Last 5 rows") 
        st.dataframe(df.tail(5), height=150)
        
        # Basic time series plot
        st.subheader("📈 Quick Time Series Plot")
        fig = px.line(df.sort_values(date_col), x=date_col, y=target_col, 
                     title=f"Time Series: {target_col}")
        fig.update_layout(height=300)
        st.plotly_chart(fig, width='stretch')
    
    return df

def render_data_cleaning_section(df: pd.DataFrame, date_col: str, target_col: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Renderizza la sezione di pulizia e pre-processing dei dati
    
    Returns:
        Tuple: (cleaned_dataframe, cleaning_config)
    """
    st.header("2. Data Cleaning")
    
    cleaning_config = {}
    
    with st.expander("📅 Time Range Filter", expanded=False):
        # Date range selection - ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        
        start_date = st.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            help="Filter data starting from this date"
        )
        end_date = st.date_input(
            "End Date", 
            value=max_date,
            min_value=start_date,
            max_value=max_date,
            help="Filter data ending at this date"
        )
        
        # Apply date filter
        df_filtered = df[
            (df[date_col] >= pd.to_datetime(start_date)) & 
            (df[date_col] <= pd.to_datetime(end_date))
        ].copy()
        
        if len(df_filtered) != len(df):
            st.info(f"📊 Filtered from {len(df)} to {len(df_filtered)} records")
        
        cleaning_config['date_range'] = {'start': start_date, 'end': end_date}
    
    with st.expander("⏱️ Frequency & Aggregation", expanded=False):
        # Detect current frequency
        try:
            df_sorted = df_filtered.sort_values(date_col)
            detected_freq = pd.infer_freq(df_sorted[date_col])
            if detected_freq is None:
                detected_freq = "D"
        except:
            detected_freq = "D"
        
        current_freq_label = {v: k for k, v in FREQUENCY_MAP.items()}.get(detected_freq, "Daily")
        # Removed the message displaying detected frequency
        # st.info(f"🔍 Detected frequency: {current_freq_label} ({detected_freq})")
        
        # Frequency selection
        target_freq_label = st.selectbox(
            "Target Frequency",
            list(FREQUENCY_MAP.keys()),
            index=list(FREQUENCY_MAP.keys()).index(current_freq_label) if current_freq_label in FREQUENCY_MAP else 0,
            help="Aggregate data to this frequency"
        )
        target_freq = FREQUENCY_MAP[target_freq_label]
        
        # Aggregation method
        aggregation_method = st.selectbox(
            "Aggregation Method",
            AGGREGATION_METHODS,
            help="How to combine multiple values when aggregating"
        )
        
        # Apply aggregation if frequency changed
        if target_freq != detected_freq:
            df_agg = aggregate_data(df_filtered, date_col, target_col, target_freq, aggregation_method)
            st.success(f"✅ Aggregated to {target_freq_label} frequency: {len(df_agg)} periods")
        else:
            df_agg = df_filtered.copy()
        
        cleaning_config['frequency'] = {
            'original': detected_freq,
            'target': target_freq,
            'aggregation_method': aggregation_method
        }
    
    with st.expander("❌ Missing Values", expanded=False):
        # Check for missing values
        missing_stats = get_missing_value_stats(df_agg, target_col)
        
        if missing_stats['count'] > 0:
            st.warning(f"⚠️ Found {missing_stats['count']} missing values ({missing_stats['percentage']:.1f}%)")
            
            missing_method = st.selectbox(
                "Missing Value Handling",
                MISSING_HANDLING_OPTIONS,
                help="How to handle missing values in the target column"
            )
            
            # Apply missing value handling
            df_agg = handle_missing_values(df_agg, target_col, missing_method)
            st.success(f"✅ Applied {missing_method} for missing values")
        else:
            st.success("✅ No missing values found")
            missing_method = "None"
        
        cleaning_config['missing_values'] = {
            'method': missing_method,
            'original_count': missing_stats['count']
        }
    
    with st.expander("📊 Outlier Detection & Handling", expanded=False):
        # Outlier detection
        outlier_stats = detect_outliers(df_agg, target_col)

        if outlier_stats['count'] > 0:
            st.warning(f"⚠️ Found {outlier_stats['count']} outliers ({outlier_stats['percentage']:.1f}%)")

            handle_outliers = st.checkbox("Handle Outliers", value=False)

            if handle_outliers:
                outlier_method = st.selectbox(
                    "Outlier Handling Method",
                    ["Replace with median", "Replace with mean", "Remove outliers", "Winsorize (clip)"],
                    help="How to handle detected outliers"
                )

                # Apply outlier handling
                df_agg = handle_outliers_data(df_agg, target_col, outlier_method)
                st.success(f"✅ Applied {outlier_method} for outliers")
            else:
                outlier_method = "None"
        else:
            st.success("✅ No outliers detected")
            outlier_method = "None"
        
        cleaning_config['outliers'] = {
            'method': outlier_method,
            'original_count': outlier_stats.get('count', 0)
        }
    
    with st.expander("🔧 Additional Cleaning Options", expanded=False):
        remove_zeros = st.checkbox(
            "Remove Zero Values",
            value=False,
            help="Remove records where target value is exactly zero"
        )
        
        clip_negatives = st.checkbox(
            "Clip Negative Values",
            value=True,
            help="Convert negative values to zero"
        )
        
        remove_duplicates = st.checkbox(
            "Remove Duplicate Dates",
            value=True,
            help="Keep only the last value for duplicate dates"
        )
        
        validate_data = st.checkbox(
            "Data Validation",
            value=True,
            help="Perform additional data quality checks"
        )
        
        # Apply additional cleaning
        if remove_zeros:
            initial_len = len(df_agg)
            df_agg = df_agg[df_agg[target_col] != 0]
            if len(df_agg) < initial_len:
                st.info(f"📊 Removed {initial_len - len(df_agg)} zero values")
        
        if clip_negatives:
            negative_count = (df_agg[target_col] < 0).sum()
            if negative_count > 0:
                df_agg[target_col] = df_agg[target_col].clip(lower=0)
                st.info(f"📊 Clipped {negative_count} negative values to zero")
        
        if remove_duplicates:
            initial_len = len(df_agg)
            df_agg = df_agg.drop_duplicates(subset=[date_col], keep='last')
            if len(df_agg) < initial_len:
                st.info(f"📊 Removed {initial_len - len(df_agg)} duplicate dates")
        
        if validate_data:
            validation_results = validate_data_quality(df_agg, date_col, target_col)
            if validation_results['errors']:
                for error in validation_results['errors']:
                    st.error(f"❌ {error}")
            if validation_results['warnings']:
                for warning in validation_results['warnings']:
                    st.warning(f"⚠️ {warning}")
        
        cleaning_config['additional'] = {
            'remove_zeros': remove_zeros,
            'clip_negatives': clip_negatives,
            'remove_duplicates': remove_duplicates,
            'validate_data': validate_data
        }
    
    # Final data summary
    # Removed Cleaned Data Summary section from sidebar
    # st.subheader("📋 Cleaned Data Summary")
    # final_stats = get_data_statistics(df_agg, date_col, target_col)
    # col1, col2 = st.columns(2)
    # with col1:
    #     st.metric("📊 Records", final_stats['total_records'])
    #     st.metric("📈 Mean", f"{final_stats['mean_value']:.2f}")
    # with col2:
    #     st.metric("📅 Days", f"{final_stats['date_range_days']}")
    #     st.metric("📈 Std", f"{final_stats['std_value']:.2f}")
    
    return df_agg, cleaning_config

def render_model_selection_section() -> Tuple[str, Dict[str, Any]]:
    """
    Renderizza la sezione di selezione del modello e configurazione
    
    Returns:
        Tuple: (selected_model, model_configs)
    """
    st.header("4. Model Configuration")

    # Model selection
    model = st.selectbox(
        "Select Forecasting Model",
        list(MODEL_DESCRIPTIONS.keys()),
        help="Choose the forecasting algorithm to use"
    )

    # Show model description
    st.info(f"ℹ️ {MODEL_DESCRIPTIONS[model]}")

    model_configs = {}

    # Model-specific configurations
    if model == "Prophet":
        model_configs["Prophet"] = render_prophet_config()
    elif model == "ARIMA":
        model_configs["ARIMA"] = render_arima_config()
    elif model == "SARIMA":
        model_configs["SARIMA"] = render_sarima_config()
    elif model == "Holt-Winters":
        model_configs["Holt-Winters"] = render_holtwinters_config()
    elif model == "Auto-Select":
        model_configs["Prophet"] = render_prophet_config()
        model_configs["ARIMA"] = render_arima_config() 
        model_configs["SARIMA"] = render_sarima_config()
        model_configs["Holt-Winters"] = render_holtwinters_config()

    return model, model_configs

def render_external_regressors_section(df: pd.DataFrame, date_col: str, target_col: str) -> Dict[str, Any]:
    """
    Renderizza la sezione per la configurazione dei regressori esterni
    """
    st.header("3. External Regressors")

    regressor_config = {
        'holidays_df': None,
        'selected_regressors': []
    }
    
    with st.expander("📊 External Regressors", expanded=False):
        # Get potential regressor columns
        potential_regressors = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in potential_regressors:
            potential_regressors.remove(target_col)
        
        if not potential_regressors:
            st.info("No numerical columns available to use as external regressors.")
            selected_regressors = []
        else:
            selected_regressors = st.multiselect(
                "Select External Regressors",
                options=potential_regressors,
                help="Select additional numerical columns to include in the model."
            )
        
        if selected_regressors:
            st.success(f"✅ Selected {len(selected_regressors)} regressors.")
            regressor_config['selected_regressors'] = selected_regressors
            
            # Configure future value methods for each regressor
            st.markdown("**Regressor Configuration:**")
            regressor_configs = {}
            
            for regressor in selected_regressors:
                with st.container():
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"**{regressor}**")
                        future_method = st.selectbox(
                            f"Future values method",
                            options=['last_value', 'mean', 'trend', 'manual'],
                            index=0,
                            key=f"method_{regressor}",
                            help="How to handle future values for this regressor"
                        )
                    
                    with col2:
                        if future_method == 'manual':
                            future_value = st.number_input(
                                f"Future value",
                                value=0.0,
                                key=f"value_{regressor}",
                                help="Constant value for future periods"
                            )
                            regressor_configs[regressor] = {
                                'future_method': future_method,
                                'future_value': future_value
                            }
                        else:
                            regressor_configs[regressor] = {'future_method': future_method}
            
            regressor_config['regressor_configs'] = regressor_configs

    return regressor_config

def render_forecast_horizon_section(df: pd.DataFrame, date_col: str, 
                                    freq: str) -> Tuple[int, pd.Timestamp, pd.Timestamp]:
    """
    Renderizza la sezione per la configurazione dell'orizzonte di previsione
    """
    st.header("5. 📅 Forecast Horizon")
    
    # Default values
    default_horizon = 30
    min_horizon = 1
    max_horizon = 365
    
    with st.expander("⚙️ Horizon Parameters", expanded=False):
        # Forecast horizon
        horizon = st.number_input(
            "Forecast Horizon (days)",
            min_value=min_horizon,
            max_value=max_horizon,
            value=default_horizon,
            help="Number of days to forecast into the future"
        )
        
        # Frequency
        frequency = st.selectbox(
            "Forecast Frequency",
            ['D', 'W', 'M', 'Q', 'Y'],
            index=0,
            help="Frequency of the forecasted data"
        )
        
        # Start date
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date() + timedelta(days=horizon)
        start_date = st.date_input(
            "Forecast Start Date",
            value=max_date - timedelta(days=default_horizon),
            min_value=min_date,
            max_value=max_date,
            help="Start date for the forecast"
        )
    
    # Calculate end date based on horizon
    end_date = start_date + timedelta(days=horizon)
    
    st.info(f"📅 Forecasting from {start_date} to {end_date} ({horizon} days)")
    
    return horizon, start_date, end_date

def render_forecast_config_section() -> Dict[str, Any]:
    """
    Renderizza la sezione per la configurazione del forecast con Forecast Horizon intelligente
    """
    st.header("5. Forecast Settings")
    
    with st.expander("⚙️ Forecast Parameters", expanded=False):
        config = {}
        
        # ===== FORECAST HORIZON - INTELLIGENT CALCULATION =====
        # Calculate intelligent defaults based on data length
        if 'cleaned_data' in st.session_state and st.session_state.cleaned_data is not None:
            hist_data_len = len(st.session_state.cleaned_data)
            date_col = st.session_state.date_col
            
            # Get last date of available data
            last_date = pd.to_datetime(st.session_state.cleaned_data[date_col]).max()
            first_date = pd.to_datetime(st.session_state.cleaned_data[date_col]).min()
            data_range_days = (last_date - first_date).days
            
            # Best practice: forecast horizon = 1/3 of historical data length
            # But minimum 30 days, maximum 1 year
            intelligent_default = max(30, min(365, hist_data_len // 3))
            max_possible_horizon = max(180, hist_data_len)  # At least 180 days, or full data length
            
            st.info(f"📊 **Data Summary**: {hist_data_len} records from {first_date.date()} to {last_date.date()} ({data_range_days} days)")
        else:
            intelligent_default = DEFAULT_HORIZON
            max_possible_horizon = 365
            last_date = None
        
        # Forecast horizon selection method
        st.markdown("**Forecast Horizon Configuration**")
        
        horizon_method = st.radio(
            "Select Method",
            ["Days Ahead", "Until Date"],
            help="Choose how to specify the forecast horizon from the last available data point"
        )
        
        if horizon_method == "Days Ahead":
            config['forecast_periods'] = st.number_input(
                "Days to Forecast",
                min_value=1,
                max_value=max_possible_horizon,
                value=intelligent_default,
                step=7,
                help=f"Number of days to forecast starting from the last data point ({last_date.date() if last_date else 'N/A'}). \n"
                     f"Suggested: ~1/3 of historical data ({intelligent_default} days) for best accuracy."
            )
        else:  # Until Date
            if last_date:
                suggested_end_date = last_date + pd.Timedelta(days=intelligent_default)
                min_end_date = last_date + pd.Timedelta(days=1)
            else:
                suggested_end_date = pd.Timestamp.now() + pd.Timedelta(days=intelligent_default)
                min_end_date = pd.Timestamp.now() + pd.Timedelta(days=1)
            
            end_date = st.date_input(
                "Forecast Until",
                value=suggested_end_date,
                min_value=min_end_date,
                help="Specify the end date for forecast. Starting point is the last available data."
            )
            
            # Calculate days from last_date
            days_diff = (pd.Timestamp(end_date) - last_date).days if last_date else (pd.Timestamp(end_date) - pd.Timestamp.now()).days
            config['forecast_periods'] = max(1, days_diff)
        
        # Display confirmation
        if last_date:
            forecast_end_date = last_date + pd.Timedelta(days=config['forecast_periods'])
            st.success(f"✅ **Forecast Horizon**: {config['forecast_periods']} days | From: {last_date.date()} | To: {forecast_end_date.date()}")
        else:
            st.success(f"✅ **Forecast Horizon**: {config['forecast_periods']} days")
        
        # Frequency
        config['frequency'] = st.selectbox(
            "Forecast Frequency",
            ['D', 'W', 'M', 'Q', 'Y'],
            index=0,
            help="Frequency of the forecasted data"
        )
        
        # Aggregation method
        config['aggregation'] = st.selectbox(
            "Aggregation Method",
            AGGREGATION_METHODS,
            help="Method to aggregate data at the desired frequency"
        )
        
        # Confidence intervals
        config['include_confidence'] = st.checkbox(
            "Include Confidence Intervals",
            value=True,
            help="Generate prediction intervals for uncertainty quantification"
        )
        
        if config['include_confidence']:
            config['confidence_level'] = st.slider(
                "Confidence Level",
                min_value=0.5,
                max_value=0.99,
                value=DEFAULT_CI_LEVEL,
                step=0.01,
                format="%.2f",
                help="Confidence level for prediction intervals"
            )
            
            config['interval_width'] = st.selectbox(
                "Interval Width",
                [0.80, 0.90, 0.95, 0.99],
                index=0,
                help="Width of confidence intervals"
            )
        
    with st.expander("⚙️ Backtesting Parameters", expanded=False):
        # Backtesting configuration
        config['enable_backtesting'] = st.checkbox(
            "Enable Backtesting",
            value=True,
            help="Perform backtesting to evaluate model performance"
        )

        if config['enable_backtesting']:
            # Backtesting strategy
            config['backtest_strategy'] = st.selectbox(
                "Backtesting Strategy",
                ['Time Series Split', 'Walk-Forward', 'Expanding Window', 'Rolling Window'],
                index=0,
                help="Strategy for splitting data during backtesting"
            )
            
            # Training/Test split
            config['train_size'] = st.slider(
                "Training Data Ratio",
                min_value=0.5,
                max_value=0.9,
                value=0.8,
                step=0.05,
                help="Proportion of data to use for training (rest for testing)"
            )
            
            config['enable_cross_validation'] = st.checkbox(
                "Enable Cross-Validation",
                value=False,
                help="Perform cross-validation to evaluate model robustness"
            )

            if config['enable_cross_validation']:
                # Removed cv_folds as it is not used by Prophet CV
                # config['cv_folds'] = st.number_input(...)
                
                config['cv_horizon'] = st.number_input(
                    "CV Forecast Horizon",
                    min_value=1,
                    max_value=60,
                    value=14,
                    help="Forecast horizon for each CV fold"
                )
                
                config['cv_initial'] = st.number_input(
                    "Initial Training Size (days)",
                    min_value=30,
                    max_value=365,
                    value=90,
                    help="Initial training period for time series CV"
                )
                
                config['cv_period'] = st.number_input(
                    "CV Period (days)",
                    min_value=1,
                    max_value=30,
                    value=7,
                    help="Period between cutoff dates"
                )
            
            # Walk-forward settings
            if config['backtest_strategy'] == 'Walk-Forward':
                config['wf_window_size'] = st.number_input(
                    "Walk-Forward Window Size",
                    min_value=30,
                    max_value=365,
                    value=90,
                    help="Size of the moving training window"
                )
                
                config['wf_step_size'] = st.number_input(
                    "Walk-Forward Step Size",
                    min_value=1,
                    max_value=30,
                    value=7,
                    help="Number of periods to step forward"
                )
            
            # Rolling window settings
            if config['backtest_strategy'] == 'Rolling Window':
                config['rolling_window'] = st.number_input(
                    "Rolling Window Size",
                    min_value=30,
                    max_value=730,
                    value=180,
                    help="Fixed size of the rolling training window"
                )
            
            # Advanced backtesting options
            config['enable_ensemble'] = st.checkbox(
                "Enable Ensemble Backtesting",
                value=False,
                help="Test ensemble of multiple models"
            )
            
            if config['enable_ensemble']:
                config['ensemble_models'] = st.multiselect(
                    "Models for Ensemble",
                    ['Prophet', 'ARIMA', 'SARIMA', 'Holt-Winters'],
                    default=['Prophet', 'ARIMA'],
                    help="Models to include in ensemble backtesting"
                )
                
                config['ensemble_method'] = st.selectbox(
                    "Ensemble Method",
                    ['Average', 'Weighted Average', 'Best Model Selection'],
                    help="How to combine ensemble predictions"
                )
            
            # Performance thresholds
            config['set_performance_thresholds'] = st.checkbox(
                "Set Performance Thresholds",
                value=False,
                help="Define minimum acceptable performance levels"
            )
            
            if config['set_performance_thresholds']:
                config['mape_threshold'] = st.number_input(
                    "Maximum MAPE (%)",
                    min_value=1.0,
                    max_value=50.0,
                    value=10.0,
                    help="Maximum acceptable MAPE percentage"
                )
                
                config['rmse_threshold'] = st.number_input(
                    "Maximum RMSE",
                    min_value=0.1,
                    value=100.0,
                    help="Maximum acceptable RMSE value"
                )
            
            # Backtesting visualization
            config['show_backtest_plots'] = st.checkbox(
                "Show Backtesting Plots",
                value=True,
                help="Display detailed backtesting visualization"
            )
            
            if config['show_backtest_plots']:
                config['backtest_plot_options'] = st.multiselect(
                    "Backtesting Plot Types",
                    ['Predictions vs Actuals', 'Residuals', 'Error Distribution', 'Performance Over Time'],
                    default=['Predictions vs Actuals', 'Residuals'],
                    help="Types of backtesting plots to show"
                )
        else:
            # When backtesting is disabled use full history and skip advanced options
            config['train_size'] = 1.0
            config['enable_cross_validation'] = False
            config['backtest_strategy'] = None
            config['enable_ensemble'] = False
            config['set_performance_thresholds'] = False
            config['show_backtest_plots'] = False
    
    return config

# Output configuration section removed as requested


