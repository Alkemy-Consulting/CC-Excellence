"""
Streamlit Capacity Sizing Tool – Versione 2.0
Enterprise-grade capacity planning with multi-model support,
queue-level configuration, and advanced workforce optimization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Optional, Tuple, List
import io
from datetime import datetime

from modules.capacity_sizing_engine import (
    CapacityModel,
    QueueConfig,
    ErlangParams,
    DeterministicParams,
    FTEParams,
    CapacitySizingEngine,
)


# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="Capacity sizing",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Capacity sizing")
st.markdown("---")


# ============================================================================
# Session State Initialization
# ============================================================================

if 'volumes_df' not in st.session_state:
    st.session_state.volumes_df = None
if 'queues_available' not in st.session_state:
    st.session_state.queues_available = []
if 'capacity_loaded' not in st.session_state:
    st.session_state.capacity_loaded = False
if 'capacity_results_available' not in st.session_state:
    st.session_state.capacity_results_available = False
if 'last_capacity_results' not in st.session_state:
    st.session_state.last_capacity_results = None
if 'last_fte_results' not in st.session_state:
    st.session_state.last_fte_results = None


# ============================================================================
# Funzioni Helper
# ============================================================================

@st.cache_data
def load_template_excel() -> pd.DataFrame:
    """
    Carica il template Excel precaricato (se esiste).
    Per questa versione, retorna un DataFrame di esempio con struttura:
    [slot_time, queue_name, day, volume]
    """
    # Template di esempio
    queues = ['Queue_A', 'Queue_B', 'Queue_C']
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    slots = ['08:00', '08:30', '09:00', '09:30', '10:00', '10:30', '11:00', 
             '11:30', '12:00', '12:30', '13:00', '13:30', '14:00', '14:30', 
             '15:00', '15:30', '16:00', '16:30', '17:00', '17:30', '18:00']
    
    rows = []
    rng = np.random.RandomState(42)
    for queue in queues:
        for day in days:
            for slot in slots:
                hour = int(slot.split(':')[0])
                # Simulazione di volumi con picchi
                base_vol = 15 + rng.randint(0, 20)
                if 11 <= hour <= 13:  # Picco pranzo
                    base_vol = int(base_vol * 1.3)
                if 15 <= hour <= 17:  # Picco pomeriggio
                    base_vol = int(base_vol * 1.2)
                
                rows.append({
                    'slot_time': slot,
                    'queue_name': queue,
                    'day': day,
                    'volume': base_vol
                })
    
    return pd.DataFrame(rows)


def parse_excel_file(uploaded_file) -> Tuple[pd.DataFrame, List[str]]:
    """
    Parse un file Excel caricato e ritorna DataFrame standardizzato.
    
    Assunzione: ogni foglio = una coda, colonna 1 = orari, altre colonne = volumi per giorno.
    """
    xls = pd.ExcelFile(uploaded_file)
    queue_names = xls.sheet_names
    
    rows = []
    for queue_name in queue_names:
        df_queue = pd.read_excel(uploaded_file, sheet_name=queue_name)
        
        # Prima colonna = slot_time
        if df_queue.empty or len(df_queue.columns) < 2:
            raise ValueError(f"{queue_name} needs time slots and at least one day.")
        time_col = df_queue.columns[0]
        times = pd.to_datetime(df_queue[time_col].astype(str), format="mixed", errors="coerce")
        df_queue[time_col] = times.dt.strftime("%H:%M")
        if times.isna().any() or df_queue[time_col].duplicated().any():
            raise ValueError(f"{queue_name} needs unique HH:MM times.")
        
        # Altre colonne = giorni con volumi
        for day_col in df_queue.columns[1:]:
            for idx, row in df_queue.iterrows():
                slot_time = row[time_col]
                volume = row[day_col]
                
                if pd.isna(volume):
                    continue
                volume = float(volume)
                if not np.isfinite(volume) or volume < 0:
                    raise ValueError(f"Invalid volume in {queue_name}, {day_col}, {slot_time}")

                rows.append({
                    'slot_time': slot_time,
                    'queue_name': queue_name,
                    'day': str(day_col),
                    'volume': volume
                })
    
    return pd.DataFrame(rows), queue_names


def export_capacity_results(capacity_df: pd.DataFrame, fte_results: Dict) -> bytes:
    """Esporta i risultati in Excel (multi-sheet)."""
    output = io.BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        pd.DataFrame([fte_results["settings"]]).to_excel(writer, sheet_name="Parameters", index=False)
        capacity_df.to_excel(writer, sheet_name='Capacity per Slot', index=False)
        
        # FTE summary
        fte_summary = pd.DataFrame([
            {'Coda': queue, 'FTE Richiesti': fte}
            for queue, fte in fte_results['fte_per_queue'].items()
        ])
        fte_summary['FTE'] = fte_summary['FTE Richiesti'].apply(lambda x: f"{x:.2f}")
        fte_summary.to_excel(writer, sheet_name='FTE Summary', index=False)
    
    output.seek(0)
    return output.getvalue()


# ============================================================================
# SIDEBAR – Workflow Configuration (Following Forecasting Module Style)
# ============================================================================

with st.sidebar:
    
    # Step 1: Data Source
    st.header("1. Data Source")
    
    # Checkbox at top (like Forecasting)
    use_sample_dataset = st.checkbox(
        "Use Sample Dataset",
        value=False,
        help="Check to use a generated sample dataset with multi-queue volume patterns"
    )
    
    volumes_df = None
    
    if use_sample_dataset:
        volumes_df = load_template_excel()
        st.success("Sample dataset loaded successfully")
    else:
        with st.expander("File Upload", expanded=False):
            uploaded_file = st.file_uploader(
                "Choose an Excel file",
                type=['xlsx'],
                help="Upload your volume data file. Each sheet represents a queue, first column = time slots (HH:MM), other columns = volumes per day"
            )
            
            if uploaded_file:
                try:
                    volumes_df, queues = parse_excel_file(uploaded_file)
                    st.success(f"File loaded successfully: {len(queues)} queues detected")
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")
    
    # Save to session state
    st.session_state.capacity_loaded = False
    if volumes_df is not None and volumes_df.empty:
        st.error("Provide at least one time slot and one numeric day column.")
        st.stop()
    if volumes_df is not None:
        st.session_state.volumes_df = volumes_df
        st.session_state.queues_available = volumes_df['queue_name'].unique().tolist()
        st.session_state.capacity_loaded = True
    
    # Only show remaining steps if data is loaded
    if st.session_state.capacity_loaded:
        
        # Step 2: Sizing Model Selection
        st.markdown("---")
        st.header("2. Sizing Model")
        
        model_name = st.selectbox("Model", ["Erlang C", "Erlang A"])
        patience = st.number_input("Mean patience (seconds)", 1, 7200, 120) if model_name == "Erlang A" else None
        target_kpi = st.selectbox("Target KPI", ["Service Level"] if patience else ["Service Level", "ASA"])

        with st.expander(f"{model_name} Configuration", expanded=False):
            
            # Service Level target (always shown)
            sl_target = st.slider(
                "Service Level Target (%)",
                min_value=50,
                max_value=99,
                value=80,
                step=1,
                help="Percentage of calls to be answered within the threshold time (e.g., 80%)"
            )
            
            # Target Answer Time (for ASA target KPI)
            target_answer_time = st.number_input(
                "Target Answer Time (seconds)",
                min_value=1,
                max_value=180,
                value=20,
                step=1,
                help="Target Average Speed to Answer (e.g., 20 seconds)"
            )
            
            # AHT - Average Handling Time
            aht = st.number_input(
                "AHT - Average Handling Time (seconds)",
                min_value=1,
                max_value=3600,
                value=300,
                step=10,
                help="Average time to handle a contact (talk time + hold time)"
            )
            
            # ACW - After Contact Work
            acw = st.number_input(
                "ACW - After Contact Work (seconds)",
                min_value=0,
                max_value=3600,
                value=30,
                step=5,
                help="Average time for post-contact work (notes, follow-up, wrap-up)"
            )
            
            # Slot Duration
            slot_duration = st.selectbox(
                "Slot Duration",
                [15, 30, 60],
                index=1,  # Default to 30 minutes
                help="Time interval for capacity calculation"
            )
        
        # Step 4: Productivity Parameters
        st.markdown("---")
        st.header("4. Productivity")
        
        # Max Occupancy
        max_occupancy = st.slider(
            "Max Occupancy (%)",
            min_value=50,
            max_value=95,
            value=85,
            step=1,
            help="Maximum percentage of time agents can be actively handling contacts"
        )
        
        # Shrinkage
        shrinkage_pct = st.slider(
            "Shrinkage (%)",
            min_value=0,
            max_value=50,
            value=20,
            step=1,
            help="Total percentage of non-productive time (absences, training, breaks, meetings, etc.)"
        )
        
        # Annual Salary (RAL)
        annual_salary = st.number_input(
            "Average Annual Salary - RAL (€)",
            min_value=0,
            max_value=200000,
            value=30000,
            step=1000,
            help="Average gross annual salary per FTE (RAL annuale)"
        )
        
        # Company Burden (Costo Azienda)
        company_burden = st.slider(
            "Company Burden (%)",
            min_value=0,
            max_value=100,
            value=40,
            step=1,
            help="Additional employer costs as percentage (taxes, benefits, overhead). Typical range: 30-50%"
        )
        
        # Working Hours per Week
        weekly_hours = st.number_input(
            "Weekly Working Hours",
            min_value=20.0,
            max_value=50.0,
            value=37.5,
            step=0.5,
            help="Standard weekly working hours (default: 37.5 hours)"
        )
        
        # Run Calculation Button
        st.markdown("---")
        
        if not use_sample_dataset:
            for queue, group in volumes_df.groupby("queue_name"):
                times = pd.to_datetime(group.slot_time.drop_duplicates(), format="%H:%M").sort_values()
                gaps = times.diff().dropna().dt.total_seconds() / 60
                if len(gaps) and ((gaps % slot_duration != 0).any() or gaps.min() != slot_duration):
                    st.error(f"Check slot duration for {queue}. Shortest gap is {gaps.min():g} minutes.")
                    st.stop()
        scenario = dict(model=model_name, target=target_kpi, patience=patience, sl_pct=sl_target,
                        threshold_s=target_answer_time, aht_s=aht, acw_s=acw, slot_min=slot_duration,
                        occupancy_pct=max_occupancy, shrinkage_pct=shrinkage_pct,
                        weekly_hours=weekly_hours, salary=annual_salary, burden_pct=company_burden,
                        client=st.session_state.get("client", "Demo"))
        signature = (scenario, pd.util.hash_pandas_object(volumes_df).sum())
        if st.session_state.get("capacity_signature") != signature:
            st.session_state.capacity_results_available = False
            st.session_state.capacity_signature = signature
        run_button = st.button(
            "Calculate Capacity Sizing",
            type="primary",
            key="capacity_submit"
        )
        
        if run_button:
            st.session_state.run_capacity_calc = True
            st.rerun()
        
        if st.session_state.get('capacity_results_available', False):
            st.success("Calculation completed! Results shown below.")

# ============================================================================
# MAIN CONTENT – Results Display (Following Forecasting Module Pattern)
# ============================================================================

# Main content area - FIXED STATE MANAGEMENT
if not st.session_state.capacity_loaded:
    # Initial state: prompt user to load data from the sidebar
    st.info("**Start by loading your volume data or selecting a sample dataset from the sidebar.**")

elif st.session_state.capacity_loaded and not st.session_state.get('capacity_results_available', False):
    # Data loaded but no results yet - show data preview
    
    volumes_df = st.session_state.volumes_df
    
    if volumes_df is None:
        st.error("Volume data not properly loaded. Please check the sidebar configuration.")
        st.stop()
    
    # Display volume data overview
    st.markdown("## Volume Data Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(volumes_df):,}")
    with col2:
        st.metric("Queues", f"{len(st.session_state.queues_available)}")
    with col3:
        st.metric("Time Slots", f"{volumes_df['slot_time'].nunique()}")
    with col4:
        st.metric("Total Volume", f"{volumes_df['volume'].sum():,.0f}")
    
    # Volume data preview
    st.markdown("### Volume Data Preview")
    st.dataframe(volumes_df.head(20), use_container_width=True)
    
    # Volume visualization
    st.markdown("### Volume Distribution by Queue")
    
    queue_totals = volumes_df.groupby('queue_name')['volume'].sum().reset_index()
    fig = px.bar(
        queue_totals,
        x='queue_name',
        y='volume',
        title='Total Volume by Queue',
        labels={'queue_name': 'Queue', 'volume': 'Total Volume'},
        color_discrete_sequence=['#0369A1']
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Intraday pattern
    st.markdown("### Intraday Volume Pattern")
    
    slot_pattern = volumes_df.groupby('slot_time')['volume'].mean().reset_index()
    slot_pattern = slot_pattern.sort_values('slot_time')
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=slot_pattern['slot_time'],
        y=slot_pattern['volume'],
        mode='lines+markers',
        name='Average Volume',
        line=dict(color='#2ca02c', width=2)
    ))
    fig2.update_layout(
        title='Average Volume by Time Slot',
        xaxis_title='Time Slot',
        yaxis_title='Average Volume',
        height=400,
        hovermode='x unified'
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    st.info("**Configure your capacity model parameters in the sidebar and click 'Calculate Capacity Sizing' to proceed.**")

elif st.session_state.get('capacity_results_available', False):
    # Results available - display comprehensive results
    
    capacity_results = st.session_state.last_capacity_results
    fte_results = st.session_state.last_fte_results
    
    if capacity_results is None or fte_results is None:
        st.error("Results not properly stored. Please recalculate.")
        st.stop()
    
    # Success message
    st.success("**Capacity Sizing calculation completed successfully!**")
    
    # Key Performance Indicators
    st.markdown("## Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total FTE Required", f"{fte_results['total_fte_required']:.2f}")
    with col2:
        st.metric("⏰ Total Hours/Week", f"{fte_results['total_hours_per_week']:.0f}")
    with col3:
        # Get shrinkage from fte_params if available
        shrinkage_display = st.session_state.get('shrinkage_pct', 0)
        st.metric("Shrinkage", f"{shrinkage_display:.0f}%")
    with col4:
        calc_mode = st.session_state.get('calc_level_display', 'Per Queue')
        st.metric("Calculation Mode", calc_mode)
    
    # Create tabs for organizing results
    tab1, tab2, tab3, tab4 = st.tabs([
        "Capacity Details",
        "FTE Summary",
        "Visualizations",
        "Export Results"
    ])
    
    with tab1:
        st.markdown("### Staffing Requirements by Time Slot")
        
        st.metric("Annual staffing cost (EUR)", f"{fte_results['total_fte_required'] * annual_salary * (1 + company_burden / 100):,.0f}")
        # Prepare display columns
        cols_display = ['slot_time', 'queue_name', 'day', 'volume', 'agents_required']
        
        if 'occupancy' in capacity_results.columns:
            cols_display.append('occupancy')
        if 'sl_actual' in capacity_results.columns:
            cols_display.append('sl_actual')
        cols_display.extend(c for c in ['asa_actual', 'abandonment_pct'] if c in capacity_results)
        
        # Format the dataframe for better readability
        display_df = capacity_results[cols_display].copy()
        
        # Format numeric columns
        if 'occupancy' in display_df.columns:
            display_df['occupancy'] = display_df['occupancy'].apply(lambda x: f"{x:.1f}%")
        if 'sl_actual' in display_df.columns:
            display_df['sl_actual'] = display_df['sl_actual'].apply(lambda x: f"{x:.1f}%")
        if 'asa_actual' in display_df.columns:
            display_df['asa_actual'] = display_df['asa_actual'].apply(lambda x: f"{x:.1f}s")
        
        st.dataframe(display_df, use_container_width=True, height=400)
        
        # Download detailed results as CSV
        csv = capacity_results.to_csv(index=False)
        st.download_button(
            label="Download Detailed Results (CSV)",
            data=csv,
            file_name=f"capacity_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with tab2:
        st.markdown("### FTE Requirements by Queue")
        
        # Create FTE summary dataframe
        fte_df = pd.DataFrame([
            {
                'Queue': queue,
                'FTE Required': f"{fte:.2f}",
                'Hours/Week': f"{fte_results['total_hours_per_queue'].get(queue, 0):.0f}"
            }
            for queue, fte in fte_results['fte_per_queue'].items()
        ])
        
        st.dataframe(fte_df, use_container_width=True)
        
        # FTE distribution chart
        st.markdown("#### FTE Distribution")
        
        fte_chart_df = pd.DataFrame([
            {'Queue': queue, 'FTE': fte}
            for queue, fte in fte_results['fte_per_queue'].items()
        ])
        
        fig = px.bar(
            fte_chart_df,
            x='Queue',
            y='FTE',
            title='FTE Requirements by Queue',
            labels={'FTE': 'FTE Required'},
            color_discrete_sequence=['#2ca02c']
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Total FTE summary
        st.markdown("#### Overall FTE Summary")
        
        summary_col1, summary_col2 = st.columns(2)
        
        with summary_col1:
            st.metric("Total FTE (Baseline)", f"{fte_results['total_fte_required']:.2f}")
            st.metric("⏰ Total Weekly Hours", f"{fte_results['total_hours_per_week']:.0f}")
        
        with summary_col2:
            # Calculate with and without shrinkage for comparison
            productive_hours = fte_results['total_hours_per_week']
            st.metric("Productive Hours/Week", f"{productive_hours:.0f}")
            
            if 'shrinkage_pct' in st.session_state:
                total_with_shrinkage = productive_hours / (1 - st.session_state['shrinkage_pct'] / 100)
                st.metric("Total Hours (with Shrinkage)", f"{total_with_shrinkage:.0f}")
    
    with tab3:
        st.markdown("### Capacity Visualizations")
        
        # Agents required by time slot (aggregated across queues)
        st.markdown("#### Staffing Requirements by Time Slot")
        
        day = st.selectbox('Day', capacity_results.day.unique())
        daily = capacity_results[capacity_results.day == day]
        slot_agents = (
            daily.groupby('slot_time')['agents_required'].sum()
            .reset_index()
            .sort_values('slot_time')
        )
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=slot_agents['slot_time'],
            y=slot_agents['agents_required'],
            name='Agents Required',
            marker_color='#0369A1'
        ))
        fig.update_layout(
            title='Total Agents Required by Time Slot',
            xaxis_title='Time Slot',
            yaxis_title='Number of Agents',
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Volume vs Agents comparison
        st.markdown("#### Volume vs Staffing Comparison")
        
        slot_comparison = daily.groupby('slot_time').agg({
            'volume': 'sum',
            'agents_required': 'sum'
        }).reset_index().sort_values('slot_time')
        
        fig2 = go.Figure()
        
        fig2.add_trace(go.Scatter(
            x=slot_comparison['slot_time'],
            y=slot_comparison['volume'],
            mode='lines+markers',
            name='Volume',
            yaxis='y',
            line=dict(color='#974600', width=2, dash='dot')
        ))
        
        fig2.add_trace(go.Scatter(
            x=slot_comparison['slot_time'],
            y=slot_comparison['agents_required'],
            mode='lines+markers',
            name='Agents Required',
            yaxis='y2',
            line=dict(color='#0369A1', width=2)
        ))
        
        fig2.update_layout(
            title='Volume vs Agents Required by Time Slot',
            xaxis_title='Time Slot',
            yaxis=dict(
                title='Volume',
                title_font=dict(color='#974600'),
                tickfont=dict(color='#974600')
            ),
            yaxis2=dict(
                title='Agents Required',
                title_font=dict(color='#0369A1'),
                tickfont=dict(color='#0369A1'),
                anchor='x',
                overlaying='y',
                side='right'
            ),
            height=400,
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        # Queue-level breakdown (if calculated per queue)
        if len(fte_results['fte_per_queue']) > 1:
            st.markdown("#### Queue-Level Breakdown")
            
            # Agents by queue and time slot
            queue_pivot = capacity_results.pivot_table(
                index='slot_time',
                columns='queue_name',
                values='agents_required',
                aggfunc='sum'
            ).fillna(0)
            
            fig3 = go.Figure()
            
            for queue in queue_pivot.columns:
                fig3.add_trace(go.Scatter(
                    x=queue_pivot.index,
                    y=queue_pivot[queue],
                    mode='lines',
                    name=queue,
                    stackgroup='one'
                ))
            
            fig3.update_layout(
                title='Agents Required by Queue (Stacked)',
                xaxis_title='Time Slot',
                yaxis_title='Number of Agents',
                height=400,
                hovermode='x unified'
            )
            st.plotly_chart(fig3, use_container_width=True)
    
    with tab4:
        st.markdown("### Export Capacity Sizing Results")
        
        st.markdown("#### Download Options")
        
        # Excel export with multiple sheets
        excel_bytes = export_capacity_results(capacity_results, fte_results)
        st.download_button(
            label="Download Complete Results (Excel)",
            data=excel_bytes,
            file_name=f"CapacitySizing_Results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        
        # Individual CSV exports
        st.markdown("#### Individual Data Exports")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Capacity details CSV
            csv_capacity = capacity_results.to_csv(index=False)
            st.download_button(
                label="Capacity Details (CSV)",
                data=csv_capacity,
                file_name=f"capacity_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            # FTE summary CSV
            fte_summary = pd.DataFrame([
                {'Queue': queue, 'FTE_Required': fte, 'Hours_Per_Week': fte_results['total_hours_per_queue'].get(queue, 0)}
                for queue, fte in fte_results['fte_per_queue'].items()
            ])
            csv_fte = fte_summary.to_csv(index=False)
            st.download_button(
                label="FTE Summary (CSV)",
                data=csv_fte,
                file_name=f"fte_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

# Handle calculation trigger
if st.session_state.get('run_capacity_calc', False):
    st.session_state.run_capacity_calc = False  # Reset trigger
    
    volumes_df = st.session_state.volumes_df
    
    if volumes_df is None:
        st.error("No volume data loaded. Please load data first.")
        st.stop()
    
    # Get configuration from session state or sidebar
    queues_config = {}
    
    for queue in st.session_state.queues_available:
        # These would normally come from the sidebar inputs
        # For now, use defaults - will be populated by actual sidebar values
        queues_config[queue] = QueueConfig(
            name=queue,
            growth_factor=0.0,
            aht_sec=aht,
            acw_sec=acw
        )
    
    if not queues_config:
        st.error("Please configure at least one queue.")
        st.stop()
    
    try:
        model_enum = CapacityModel.ERLANG_ASA if target_kpi == "ASA" else CapacityModel.ERLANG_SL
        calc_level_key = "per_coda"
        
        # Instantiate engine
        engine = CapacitySizingEngine(
            volumes_df=volumes_df,
            queues_config=queues_config,
            model=model_enum,
            calc_level=calc_level_key
        )
        
        # Calculate capacity (using sample parameters - will use sidebar values)
        erlang_params = ErlangParams(
            sl_target_pct=sl_target,
            sl_threshold_sec=target_answer_time, asa_target_sec=target_answer_time,
            occupancy_max_pct=max_occupancy,
            auto_search_enabled=True
        )
        
        capacity_results = engine.calculate_capacity(erlang_params=erlang_params, slot_duration_min=slot_duration, patience_sec=patience)
        
        # Calculate FTE
        fte_params = FTEParams(
            daily_hours_per_fte=weekly_hours / 5,
            working_days_per_week=5.0,
            shrinkage_pct=shrinkage_pct
        )
        
        fte_results = CapacitySizingEngine.calculate_fte(
            capacity_results=capacity_results,
            fte_params=fte_params,
            slot_duration_min=slot_duration
        )
        
        # Store results in session state
        st.session_state.last_capacity_results = capacity_results
        st.session_state.last_fte_results = fte_results
        st.session_state.capacity_results_available = True
        st.session_state.calc_level_display = "Per Queue (Separate)"
        st.session_state.shrinkage_pct = shrinkage_pct
        fte_results["settings"] = scenario
        
        st.rerun()
        
    except Exception as e:
        st.error(f"Error in calculation: {str(e)}")
        st.exception(e)

