# GitHub Copilot Instructions - CC-Excellence Forecasting Tool

> Quick summary (agent primer):
> - Multi-layer architecture: UI pages (`app.py` & `pages/*`) -> UI components (`src/modules/visualization`) -> orchestrator (`modules/forecast_engine.py`) -> business logic (`src/modules/forecasting/*`).
> - Workflows: venv setup -> `pip install -r requirements.txt` -> `streamlit run app.py` -> `bash tests/run_tests.sh` to run tests and generate coverage.
> - Conventions: `render_*_config()` returns dicts (do not mutate `st.session_state`). `src/modules/forecasting/*` = pure logic, `modules/*` = UI/integration layer.

## Agent Quick Checklist (ACTIONABLE)
- Use `src/modules/forecasting/` for pure business logic changes and `modules/` for Streamlit UI/integration wrappers.
- For forecasting calls use `modules/forecast_engine.py` helpers: `run_enhanced_forecast`, `run_auto_select_forecast`, `display_forecast_results`.
- To add a new model: implement core logic under `src/modules/forecasting/`, expose via `modules/` with the same `df,date_col,target_col,model_config,base_config` pattern, and add tests under `tests/`.
- For UI controls use `render_*_config()` patterns in `src/modules/visualization/ui_components.py`, returning a dict (no session state mutation).
- Use constants from `src/modules/utils/config.py` to keep consistent defaults: `DEFAULT_HORIZON`, `PROPHET_DEFAULTS`, `PLOT_CONFIG`.
- When adding features: update `tests/run_tests.sh` and add unit tests (pytest markers) to `tests/unit` or `tests/integration`.

---

## Quick Examples (copy-paste)
- Call a model via forecast engine:
```python
from modules.forecast_engine import run_enhanced_forecast
forecast_df, metrics, plots = run_enhanced_forecast(df, 'date', 'volume', 'Prophet', model_config, base_config)
```
- Render Prophet config from UI components:
```python
from src.modules.visualization.ui_components import render_prophet_config
prophet_cfg = render_prophet_config()
```

## Troubleshooting & Important Patterns
- Prophet requires a larger minimum historical dataset (~30 rows) and checks are strict; other models (ARIMA/SARIMA) may require seasonal_periods * 2 samples.
- Logistic growth requires a `cap` column in the input DataFrame (see `ProphetForecaster._add_regressors` / `create_model`).
- When adding regressors, ensure the regressor column exists in historical `df` and future values are generated using `last_value`, `mean`, `trend`, or `manual` methods.
- Use `st.session_state.last_prophet_result` for diagnostics and reuse the stored `raw_forecast` DataFrame if needed.



## Project Overview
This is a modular Streamlit-based contact center forecasting application with enterprise-grade time series analysis capabilities. The architecture follows a multi-page Streamlit app pattern with centralized state management and advanced Prophet/ARIMA/SARIMA forecasting models.

## Core Architecture

### Module Structure
- **`modules/`**: Core business logic and forecasting engines
  - `forecast_engine.py`: Central orchestrator for all forecasting models
  - `prophet_*.py`: Layered Prophet implementation (core, performance, diagnostics, presentation)
  - `*_enhanced.py`: Advanced implementations of ARIMA, SARIMA, Holt-Winters
  - `ui_components.py`: Reusable Streamlit UI components with configuration widgets
  - `data_utils.py`: Data preprocessing, validation, and sample data generation
  - `config.py`: Central configuration constants and mappings

### Session State Management
Critical state variables stored in `st.session_state`:
```python
# Data pipeline state
'data_loaded', 'cleaned_data', 'date_col', 'target_col'
# Model configuration state  
'model_configs', 'forecast_config', 'selected_model'
# Results state
'forecast_results_available', 'last_forecast_metrics', 'last_forecast_df'
```

### Multi-Page Navigation
- `app.py`: Main entry point with basic navigation
- `pages/1_📈Forecasting.py`: Primary forecasting interface with 3-tab layout
- `pages/2_🧮Capacity Sizing.py`, etc.: Additional contact center tools

## Key Development Patterns

### Prophet Architecture (Enterprise Pattern)
The Prophet implementation uses a sophisticated multi-layer architecture:
```python
# Core layer: ProphetForecaster, ProphetForecastResult dataclasses
from .prophet_core import ProphetForecaster
# Performance layer: Caching, optimization, monitoring
from .prophet_performance import OptimizedProphetForecaster, performance_monitor
# Diagnostics layer: Advanced model analysis
from .prophet_diagnostics import ProphetDiagnosticAnalyzer
```

### UI Component Pattern
UI components in `ui_components.py` follow this pattern:
```python
def render_*_config() -> Dict[str, Any]:
    """Returns configuration dict for model parameters"""
    # Always return Dict[str, Any] for model configs
    # Use st.expander for grouping related parameters
    # Include help text and validation
```

### State Management Workflow
1. **Data Loading**: `render_data_upload_section()` → updates `st.session_state.data_loaded`
2. **Configuration**: Various `render_*_config()` → updates `st.session_state.model_configs`
3. **Execution**: `run_enhanced_forecast()` → updates `st.session_state.forecast_results_available`
4. **Display**: Multi-tab results display with Advanced Diagnostic tab

## Critical Implementation Details

### Forecasting Engine Flow
```python
# Always use this pattern for model execution:
df, metrics, plots = run_enhanced_forecast(
    df, date_col, target_col, model_name, model_config, base_config
)
# Store results in session state for Advanced Diagnostic tab
st.session_state.last_forecast_metrics = metrics
st.session_state.last_forecast_df = df
```

### Error Handling Pattern
- Use `try/except` blocks with informative `st.error()` messages
- Validate data requirements before model execution
- Check minimum data points: `len(df) < 10` for basic, `< seasonal_periods * 2` for seasonal models

### Performance Optimization
- Prophet uses `@lru_cache` decorators for expensive operations
- `DataFrameOptimizer` for memory-efficient data handling
- Performance monitoring with `PerformanceMonitor` context manager

### Dependencies & Environment
- **Key packages**: `streamlit`, `prophet==1.1.7`, `pmdarima>=2.0.0`, `plotly`, `psutil`
- **Virtual environment**: Uses `.venv/` with specific package versions
- **Testing**: Extensive test files for each component (prefix `test_*`)

## Advanced Diagnostic Tab
The Advanced Diagnostic tab (`tab3` in Forecasting.py) provides comprehensive model analysis:
- Performance metrics interpretation (MAPE, R², MAE, RMSE)
- Residual analysis with Prophet diagnostics
- Forecast quality assessment with confidence intervals
- Time series decomposition and seasonality analysis
- Statistical logging and export functionality

## Development Guidelines & Standards

### Code Quality & Architecture
- **Clean old code**: Always review and remove legacy code or replaced functions
- **Stay on scope**: Never make changes outside the current request
- **Respect core principles**: Never modify against project's fundamental architecture
- **Enterprise readiness**: Code must be production-ready with scientific rigor in algorithms
- **Modularity**: Develop modular, scalable, and easily replicable functionality

### UX/UI Consistency Rules
- **Visual consistency**: Maintain same graphics for buttons across different model components
- **Single column layout**: All development must use single-column layout
- **Sidebar structure**: All parameters in vertical layout (no horizontal alignment)
- **No sidebar metrics**: Sidebar for parameters only, no metrics or charts
- **Parameter help**: Every input must have help text with business-friendly examples

### Module Development Workflow
```python
# Required pattern for new modules:
# 1. Define architectural details with user first
# 2. Specify data processing phases and file structure  
# 3. Design UX/UI layout before coding
# 4. All parameters in sidebar → launch button → main results display
```

### Critical Analysis Pattern
- **Deep prompt analysis**: Always analyze requirements against full system architecture
- **Technical specification**: Elaborate detailed technical requirements with correct function calls
- **Critical evaluation**: If inconsistencies found, recommend alternatives instead of proceeding
- **Architecture integration**: Ensure new code integrates with existing patterns

### Formatting Standards
- **Metrics precision**: All metrics display with exactly 2 decimal places
- **No new files**: Never create files without explicit user request
- **Function consistency**: Use established patterns from `ui_components.py`

## Common Anti-Patterns to Avoid
- Don't modify session state directly in UI components (return configs instead)
- Don't use global variables (use `modules/config.py` constants)
- Don't import modules circularly (follow the dependency hierarchy)
- Avoid hardcoded values (use `config.py` mappings like `DATE_FORMATS`, `FREQUENCY_MAP`)
- Never place multiple parameters horizontally in sidebar
- Never add charts or metrics to sidebar sections

## Testing & Debugging
- Run `python test_*.py` files for component testing
- Use `streamlit run app.py` for full application testing
- Debug state issues by checking `st.session_state` in sidebar
- Performance issues: Check `prophet_performance.py` monitoring output

## External Integrations
- Holiday data via `modules/holidays.py` with country-specific calendars
- Plotly for all visualizations (consistent styling via `PLOT_CONFIG`)
- CSV/Excel file upload with automatic column detection
- Export functionality for forecasts and diagnostic reports
