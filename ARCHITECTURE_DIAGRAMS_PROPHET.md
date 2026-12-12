# Prophet Regressors: Architecture & Visual Diagrams

**Date**: 20 November 2025  
**Purpose**: Visual reference for system architecture  
**Audience**: Architects, tech leads, developers

---

## 1. System Architecture Diagram

```
╔════════════════════════════════════════════════════════════════════════╗
║                  CC-EXCELLENCE FORECASTING SYSTEM                     ║
║                        (WITH REGRESSORS)                              ║
╚════════════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: USER INTERFACE (Streamlit)                                    │
│ pages/1_📈Forecasting.py                                               │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ Upload Data    Render Parameters    Select Model               │  │
│  │  (CSV/Excel)   - Volume              - Prophet ✓               │  │
│  │  - date         - Temperature        - ARIMA                   │  │
│  │  - volume       - Promotion          - SARIMA                  │  │
│  │  - temperature  - Marketing          - HoltWinters             │  │
│  │  - promotion    (+ 20+ more options) - Deterministic          │  │
│  │                                                                 │  │
│  │ ✅ NEW: Regressor Config                                       │  │
│  │   - selected_regressors: [temp, promo, marketing]             │  │
│  │   - per-regressor settings (prior_scale, mode, strategy)      │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└────────────┬───────────────────────────────────────────────────────────┘
             │ base_config = {
             │   'external_regressors': {...},
             │   'enable_cross_validation': True,
             │   ...
             │ }
             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: ORCHESTRATOR (modules/forecast_engine.py)                     │
│ run_enhanced_forecast(df, model_name, ..., base_config)                │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ Model Router:                                                   │  │
│  │  - ARIMA   → run_arima_forecast() [unmodified]                 │  │
│  │  - SARIMA  → run_sarima_forecast() [unmodified]                │  │
│  │  - HW      → run_holtwinters_forecast() [unmodified]           │  │
│  │  - Prophet → run_prophet_forecast() ← ✅ MODIFIED              │  │
│  │                                                                 │  │
│  │ ✅ NEW in Prophet Branch:                                      │  │
│  │   - Extract external_regressors from base_config               │  │
│  │   - Extract CV settings (folds, horizon, initial, period)      │  │
│  │   - Extract backtest_strategy                                  │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└────────────┬───────────────────────────────────────────────────────────┘
             │ external_regressors={...}
             │ forecast_config={'enable_cross_validation': True, ...}
             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: PROPHET ENGINE (modules/prophet_module.py)                    │
│ run_prophet_forecast(..., external_regressors)                         │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ ProphetForecaster.run_forecast_core()                           │  │
│  │                                                                 │  │
│  │ STEP 1: Data Preparation                                       │  │
│  │   ├─ prepare_data(df, date_col, target_col)                    │  │
│  │   └─ creates: ds, y columns                                    │  │
│  │                                                                 │  │
│  │ STEP 2: Add Regressors to DataFrame ← ✅ NEW                   │  │
│  │   ├─ For each in external_regressors['selected_regressors']:   │  │
│  │   │  └─ prophet_df[regressor_name] = df[regressor_name]        │  │
│  │   └─ Log: "Regressor 'temperature' loaded"                     │  │
│  │                                                                 │  │
│  │ STEP 3: Create Prophet Model                                   │  │
│  │   └─ model = Prophet(...)                                      │  │
│  │                                                                 │  │
│  │ STEP 4: Register Regressors ← ✅ NEW                           │  │
│  │   └─ _add_regressors(model, prophet_df, external_regressors)   │  │
│  │      For each in selected_regressors:                          │  │
│  │        - Extract prior_scale, mode from config                 │  │
│  │        - Call model.add_regressor(name, prior_scale, mode)     │  │
│  │        - Log: "Added regressor: temperature"                   │  │
│  │                                                                 │  │
│  │ STEP 5: Add Seasonalities & Holidays                           │  │
│  │   ├─ add_country_holidays() ← ✅ BUG FIXED                     │  │
│  │   │  Now: ds=dates, holiday=names (was: both=dates)           │  │
│  │   └─ add_seasonalities()                                       │  │
│  │                                                                 │  │
│  │ STEP 6: Fit Model                                              │  │
│  │   └─ model.fit(prophet_df)  ← Uses regressor columns           │  │
│  │                                                                 │  │
│  │ STEP 7: Create Future DataFrame                                │  │
│  │   ├─ future = model.make_future_dataframe(periods=...)         │  │
│  │   └─ future has: ds, trend, seasonality columns                │  │
│  │                                                                 │  │
│  │ STEP 8: Populate Future Regressors ← ✅ NEW                    │  │
│  │   └─ _create_future_regressors(df, future, config)             │  │
│  │      For each regressor with strategy:                         │  │
│  │        ├─ 'last_value': future[reg] = df[reg].iloc[-1]        │  │
│  │        ├─ 'mean': future[reg] = df[reg].mean()                 │  │
│  │        ├─ 'trend': polyfit last 30%, extrapolate              │  │
│  │        └─ 'manual': future[reg] = config['future_value']      │  │
│  │                                                                 │  │
│  │ STEP 9: Predict                                                │  │
│  │   └─ forecast = model.predict(future)  ← WITH regressors       │  │
│  │                                                                 │  │
│  │ STEP 10: Calculate Metrics                                     │  │
│  │   ├─ MAPE, R², MAE, RMSE                                       │  │
│  │   ├─ CVA Forecast Accuracy                                     │  │
│  │   └─ Residual Analysis                                         │  │
│  │                                                                 │  │
│  │ STEP 11: Generate Plots                                        │  │
│  │   ├─ Forecast plot with confidence intervals                   │  │
│  │   ├─ Residuals plot                                            │  │
│  │   ├─ Seasonality decomposition                                 │  │
│  │   └─ Trend plot                                                │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└────────────┬───────────────────────────────────────────────────────────┘
             │ forecast_df, metrics, plots
             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 4: RESULTS (Streamlit UI)                                        │
│ Display: Forecast + Metrics + Diagnostics                              │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ TAB 1: Forecast Plot                                            │  │
│  │ ├─ Historical data (training)                                   │  │
│  │ ├─ Forecast line (prediction)                                  │  │
│  │ ├─ Confidence intervals (80%/95%)                              │  │
│  │ └─ ✅ Now includes regressor effects!                          │  │
│  │                                                                 │  │
│  │ TAB 2: Metrics                                                  │  │
│  │ ├─ MAPE: X.XX%                                                 │  │
│  │ ├─ R²: 0.XXXX                                                  │  │
│  │ ├─ MAE: XXX units                                              │  │
│  │ ├─ RMSE: XXX units                                             │  │
│  │ └─ ✅ Now includes regressor impact!                           │  │
│  │                                                                 │  │
│  │ TAB 3: Advanced Diagnostics                                    │  │
│  │ ├─ Residual analysis                                           │  │
│  │ ├─ Seasonality decomposition                                   │  │
│  │ └─ Cross-validation results (when enabled)                     │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Regressor Flow Diagram

```
┌──────────────────────────────────────────────────────────┐
│ DATA INPUT                                               │
│                                                          │
│ DataFrame:                                               │
│  date         volume    temperature  promotion           │
│  2024-01-01   1000      20           0                   │
│  2024-01-02   950       19           1                   │
│  2024-01-03   1100      22           0                   │
│  ...          ...       ...          ...                 │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 1: Configuration (from UI)                         │
│                                                          │
│ regressor_config = {                                    │
│   'selected_regressors': ['temperature', 'promotion'],  │
│   'external_regressors': {                              │
│     'temperature': {                                    │
│       'prior_scale': 5.0,                               │
│       'mode': 'additive',                               │
│       'future_strategy': 'mean'                         │
│     },                                                  │
│     'promotion': {                                      │
│       'prior_scale': 10.0,                              │
│       'mode': 'multiplicative',                         │
│       'future_strategy': 'last_value'                   │
│     }                                                   │
│   }                                                     │
│ }                                                       │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 2: Add Regressors to Prophet DataFrame              │
│                                                          │
│ prophet_df (before):                                    │
│  ds          y                                          │
│  2024-01-01  1000                                       │
│  2024-01-02  950                                        │
│  ...         ...                                        │
│                                                          │
│ prophet_df (after):                                     │
│  ds          y    temperature  promotion                │
│  2024-01-01  1000 20           0                        │
│  2024-01-02  950  19           1                        │
│  ...         ...  ...          ...                      │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 3: Register with Prophet (via _add_regressors)     │
│                                                          │
│ model = Prophet(interval_width=0.8, ...)               │
│                                                          │
│ FOR 'temperature':                                      │
│   model.add_regressor('temperature',                    │
│     prior_scale=5.0, mode='additive')                   │
│   ✓ model.extra_regressors['temperature'] = {...}      │
│                                                          │
│ FOR 'promotion':                                        │
│   model.add_regressor('promotion',                      │
│     prior_scale=10.0, mode='multiplicative')            │
│   ✓ model.extra_regressors['promotion'] = {...}        │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 4: Fit Model (includes regressors)                 │
│                                                          │
│ model.fit(prophet_df)                                   │
│                                                          │
│ Prophet learns:                                         │
│  - Trend component                                      │
│  - Seasonality (weekly, yearly)                         │
│  - Holiday effects                                      │
│  - ✅ Regressor effects (temperature, promotion)        │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 5: Create Future DataFrame                         │
│                                                          │
│ future = model.make_future_dataframe(periods=30)        │
│                                                          │
│ future (before regressor population):                   │
│  ds          trend  yearly_seasonality                  │
│  2024-02-01  ...    ...                                 │
│  2024-02-02  ...    ...                                 │
│  ...         ...    ...                                 │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 6: Populate Future Regressors                      │
│        (via _create_future_regressors)                  │
│                                                          │
│ TEMPERATURE (strategy='mean'):                          │
│   mean_temp = df['temperature'].mean() = 20.5           │
│   future['temperature'] = 20.5 (all rows)               │
│                                                          │
│ PROMOTION (strategy='last_value'):                      │
│   last_promo = df['promotion'].iloc[-1] = 0             │
│   future['promotion'] = 0 (all rows)                    │
│                                                          │
│ future (after population):                              │
│  ds          trend  y_seasonality  temperature  promo   │
│  2024-02-01  ...    ...            20.5         0       │
│  2024-02-02  ...    ...            20.5         0       │
│  ...         ...    ...            ...          ...     │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ STEP 7: Predict (NOW with regressor effects)            │
│                                                          │
│ forecast = model.predict(future)                        │
│                                                          │
│ Prophet calculates:                                     │
│  forecast = trend + seasonality + holiday_effect        │
│            + (5.0 * temperature)    [additive]          │
│            + (1 + 10.0 * promotion) [multiplicative]    │
│                                                          │
│ Result:                                                 │
│  ds          yhat   yhat_lower  yhat_upper              │
│  2024-02-01  1050   1000        1100                    │
│  2024-02-02  1030   980         1080                    │
│  ...         ...    ...         ...                     │
└────────────┬─────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────────────────────────────────────┐
│ OUTPUT: Enhanced Forecast WITH Regressor Effects        │
│                                                          │
│ ✓ Forecast includes temperature effect                  │
│ ✓ Forecast includes promotion effect                    │
│ ✓ Confidence intervals adjusted                         │
│ ✓ Metrics improved (lower MAPE, higher R²)              │
└──────────────────────────────────────────────────────────┘
```

---

## 3. Future Strategies Comparison

```
┌─────────────────────────────────────────────────────────────────┐
│ FUTURE REGRESSOR STRATEGIES: Visual Comparison                 │
└─────────────────────────────────────────────────────────────────┘

Historical Data (example: 30 days):
  Day   1     5     10    15    20    25    30
  │
  │
  │    ●     ●     ●     ●     ●     ●     ●
  │                                         
  │
  Future Period (forecast: 15 days)
  
─────────────────────────────────────────────────────────────────

1. STRATEGY: 'last_value'
   └─ Uses last observed value

   Historical     Future
   │             │
   ├────────●────├─────────────────────────
   │        │    │ (constant)
   │        └────┼─────────────────────────
                 │

   Use Case: Constants (store type, region code)
   Example: Store type = "Downtown", future = "Downtown"

─────────────────────────────────────────────────────────────────

2. STRATEGY: 'mean'
   └─ Uses historical mean

   Historical     Future
   │             │
   ├────────●────├─────────────────────────
   │    ─────    │ (constant mean)
   │        │    │
   │        └────┼─────────────────────────
                 │

   Use Case: Cyclical (temperature, humidity)
   Example: Avg temp = 20°C, forecast temp = 20°C (steady)

─────────────────────────────────────────────────────────────────

3. STRATEGY: 'trend'
   └─ Linear extrapolation of last 30%

   Historical     Future
   │             │
   ├─────────────●├─────────────●─────────
   │            /│            / (trending up)
   │           / │           /
   │          /  │          /
   │         /   │         /
   │        ●    │        /
                 │

   Use Case: Growing/declining trends
   Example: Marketing spend trending up → continue trend

─────────────────────────────────────────────────────────────────

4. STRATEGY: 'manual'
   └─ User-specified constant value

   Historical     Future
   │             │
   ├────────●────├─────────────────────────
   │        │    │ (user-specified value)
   │        └────┼─── ● ─────────────────
                 │

   Use Case: Planned/known values
   Example: Planned promotion = $1000/day, forecasted = $1000/day

─────────────────────────────────────────────────────────────────
```

---

## 4. Error Handling Flow

```
┌──────────────────────────────────────────────┐
│ REGRESSORS: Error Handling Strategy         │
└──────────────────────────────────────────────┘

Scenario 1: Missing Regressor Column
┌─────────────────┐
│ selected=        │
│ ['temperature',  │
│  'promotion']    │
└────────┬─────────┘
         │
         ▼
   Is 'temperature' in df.columns?
      ├─ YES → Add to prophet_df ✓
      └─ NO  → Log WARNING ⚠️
             └─ Continue without it
                (prophet_df missing column)
                (model.add_regressor will skip it)

Result: Forecast still works, just without temperature effect

─────────────────────────────────────────────────────────────────

Scenario 2: Trend Extrapolation Fails
┌─────────────────────────┐
│ Strategy: 'trend'       │
│ Data: [1000, 1100,      │
│       1200, 1050]       │
└────────┬────────────────┘
         │
         ▼
   Calculate polyfit(last_30%, degree=1)
      ├─ SUCCESS → Use trend
      │           future = m*x + b
      └─ FAIL    → Log WARNING ⚠️
                 └─ Fallback to 'last_value'
                    future = 1050

Result: Uses fallback strategy, forecast still works

─────────────────────────────────────────────────────────────────

Scenario 3: Regressor Config Invalid
┌──────────────────┐
│ Config missing   │
│ 'prior_scale'?   │
└────────┬─────────┘
         │
         ▼
   Extract value
      ├─ Found → Use it ✓
      └─ Not found → Use default (1.0)
                    Log INFO: "Using default prior_scale=1.0"

Result: Sensible default prevents crash

─────────────────────────────────────────────────────────────────

All Error Paths: LOGGED EXPLICITLY
└─ Developers can debug easily
└─ No silent failures
└─ Graceful degradation
```

---

## 5. Configuration Hierarchy

```
┌─────────────────────────────────────────────────────────────┐
│ CONFIGURATION FLOW                                          │
└─────────────────────────────────────────────────────────────┘

UI Layer (pages/1_📈Forecasting.py)
│
├─ Sidebar Widgets
│  ├─ Number input: prior_scale
│  ├─ Selectbox: mode (additive/multiplicative)
│  ├─ Selectbox: future_strategy (last_value/mean/trend/manual)
│  └─ Number input: future_value (if strategy='manual')
│
└─ Config Dict Created
   │
   ▼
┌──────────────────────────────────────────┐
│ regressor_config = {                     │
│   'selected_regressors': [...],          │
│   'external_regressors': {               │
│     'regressor_name': {                  │
│       'prior_scale': X,                  │
│       'mode': 'Y',                       │
│       'future_strategy': 'Z',            │
│       'future_value': V                  │
│     },                                   │
│     ...                                  │
│   }                                      │
│ }                                        │
└────────┬──────────────────────────────────┘
         │
         ├─ Part of base_config
         │
         ▼
┌──────────────────────────────────────────────┐
│ run_enhanced_forecast(...,                   │
│   base_config={                              │
│     'external_regressors': regressor_config, │
│     'enable_cross_validation': True,         │
│     ...                                      │
│   }                                          │
│ )                                            │
└────────┬──────────────────────────────────────┘
         │
         ├─ Extracted by forecast_engine.py
         │  external_regressors = base_config.get(
         │    'external_regressors'
         │  )
         │
         ▼
┌──────────────────────────────────────────────┐
│ run_prophet_forecast(...,                    │
│   external_regressors=regressor_config       │
│ )                                            │
└────────┬──────────────────────────────────────┘
         │
         ├─ Passed to run_forecast_core
         │
         ▼
┌──────────────────────────────────────────────┐
│ ProphetForecaster.run_forecast_core(...,     │
│   external_regressors=regressor_config       │
│ )                                            │
└────────┬──────────────────────────────────────┘
         │
         ├─ Used in:
         │  1. _add_regressors()
         │     ├─ Extract per-regressor settings
         │     ├─ model.add_regressor(
         │     │   name, prior_scale, mode
         │     │ )
         │     └─ Log success/warning
         │
         │  2. _create_future_regressors()
         │     ├─ Extract future_strategy
         │     ├─ Apply strategy logic
         │     └─ Populate future[regressor]
         │
         ▼
┌──────────────────────────────────────────────┐
│ FORECAST OUTPUT                              │
│                                              │
│ forecast includes:                           │
│  - Base trend                                │
│  - Seasonality                               │
│  - Holiday effects                           │
│  - ✅ Regressor effects                      │
│    (prior_scale * regressor_value * mode)    │
└──────────────────────────────────────────────┘
```

---

## 6. Test Coverage Map

```
┌─────────────────────────────────────────────────────────────────┐
│ TEST SUITE: tests/unit/test_prophet_regressors.py (8 tests)    │
└─────────────────────────────────────────────────────────────────┘

TEST 1: add_regressors()
├─ Input: Prophet model, DataFrame with regressors, config
├─ Action: Call _add_regressors()
└─ Verify: model.extra_regressors populated correctly

TEST 2-5: _create_future_regressors() - ALL STRATEGIES
├─ TEST 2 (last_value):
│  ├─ Input: DataFrame, future DataFrame, strategy='last_value'
│  └─ Verify: All future rows = df.iloc[-1]
│
├─ TEST 3 (mean):
│  ├─ Input: DataFrame, future DataFrame, strategy='mean'
│  └─ Verify: All future rows = df.mean()
│
├─ TEST 4 (manual):
│  ├─ Input: future_value=42.0
│  └─ Verify: All future rows = 42.0
│
└─ TEST 5 (trend):
   ├─ Input: Trending data, strategy='trend'
   └─ Verify: Future rows follow trend direction

TEST 6: Missing Regressor Handling
├─ Input: Regressor column doesn't exist
├─ Action: Call _create_future_regressors()
└─ Verify: No exception, warning logged

TEST 7: End-to-End Forecast
├─ Input: Full data with regressors, config
├─ Action: Complete forecast pipeline
└─ Verify: Forecast succeeds, metrics calculated

TEST 8: Regressors Affect Output
├─ Input: Same data, two forecasts (with/without regressors)
├─ Action: Compare forecast values
└─ Verify: Regressors change forecast (measurably)

─────────────────────────────────────────────────────────────────

COVERAGE SUMMARY:

Core Methods:
  ✅ _add_regressors()              [Tests 1, 7]
  ✅ _create_future_regressors()    [Tests 2-5, 7]
  ✅ run_forecast_core()            [Test 7]
  ✅ run_prophet_forecast()         [Test 7]

Edge Cases:
  ✅ Missing regressor column       [Test 6]
  ✅ All 4 future strategies        [Tests 2-5]
  ✅ Error fallback (trend → last)  [Test 5]

Integration:
  ✅ End-to-end with regressors     [Test 7]
  ✅ Impact on forecast             [Test 8]

Regression:
  ✅ Existing tests still pass       [test_prophet.py]
```

---

## 7. Before-After Comparison

```
┌──────────────────────────────────────────────────────────────┐
│ BEFORE vs AFTER: Implementation Comparison                  │
└──────────────────────────────────────────────────────────────┘

REGRESSORS SUPPORT:

BEFORE (Broken):
  run_enhanced_forecast(df, ..., base_config={
    'external_regressors': {...}  ← IGNORED!
  })
  
  └─ Config extracted but not used
  └─ Regressors never added to Prophet
  └─ Forecast = base trend + seasonality only
  └─ Result: Wasted configuration, no regressor benefits

AFTER (Fixed):
  run_enhanced_forecast(df, ..., base_config={
    'external_regressors': {...}  ← NOW USED!
  })
  
  ├─ Config extracted and passed through layers
  ├─ Regressors registered with Prophet
  ├─ Future values generated using strategy
  ├─ Forecast = trend + seasonality + regressor_effects
  └─ Result: Better forecasts with external information

─────────────────────────────────────────────────────────────────

HOLIDAY BUG:

BEFORE (Buggy):
  DataFrame construction:
    'holiday': ['2024-01-01', '2024-12-25']  ← WRONG! (dates)
    'ds': [Timestamp('2024-01-01'), ...]     ← WRONG! (dates)
  
  Result: Holiday names = dates string (corrupt data)

AFTER (Fixed):
  DataFrame construction:
    'ds': [Timestamp('2024-01-01'), ...]     ← CORRECT (dates)
    'holiday': ['New Year', 'Christmas']     ← CORRECT (names)
  
  Result: Holiday effects calculated correctly

─────────────────────────────────────────────────────────────────

CROSS-VALIDATION SETTINGS:

BEFORE (Force Disabled):
  run_enhanced_forecast(..., base_config={
    'enable_cross_validation': True  ← IGNORED!
  })
  
  forecast_config['enable_cross_validation'] = False  ← FORCED!
  
  Result: CV settings from UI completely ignored

AFTER (Configurable):
  run_enhanced_forecast(..., base_config={
    'enable_cross_validation': True  ← NOW RESPECTED!
  })
  
  forecast_config['enable_cross_validation'] = \
    base_config.get('enable_cross_validation', False)  ← USED!
  
  Result: UI settings now flow through to Prophet
```

---

**Version**: 1.0  
**Date**: 20 November 2025  
**Status**: ✅ Complete and Production Ready
