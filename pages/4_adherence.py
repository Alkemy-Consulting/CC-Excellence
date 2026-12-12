from modules.adherence import calculate_adherence
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta

st.set_page_config(layout="wide")

st.title("Adherence")
st.markdown("Questo strumento analizza l'aderenza degli agenti confrontando la pianificazione dei turni con i log di stato effettivi.")

# --- Funzioni di Supporto e UI ---

@st.cache_data
def get_default_schedule():
    """Genera un DataFrame di esempio per la pianificazione."""
    agents = [f"Agente {i+1}" for i in range(5)]
    days = ["2023-01-23"] * 5 # Un solo giorno per semplicità
    shifts = [
        ("09:00", "17:00"), ("09:00", "13:00"), ("13:00", "17:00"),
        ("09:00", "17:00"), ("10:00", "14:00")
    ]
    data = []
    for i, agent in enumerate(agents):
        start = f"{days[i]} {shifts[i][0]}"
        end = f"{days[i]} {shifts[i][1]}"
        data.append({'Agent': agent, 'ShiftStart': pd.to_datetime(start), 'ShiftEnd': pd.to_datetime(end)})
    return pd.DataFrame(data)

@st.cache_data
def get_default_activity_logs():
    """Genera un DataFrame di esempio per i log di attività."""
    rng = np.random.default_rng(42)
    schedule = get_default_schedule()
    logs = []
    statuses = ['On Call', 'Available', 'Break', 'On Call', 'Available', 'Away']
    for _, row in schedule.iterrows():
        current_time = row['ShiftStart'] - timedelta(minutes=int(rng.integers(5, 15)))
        end_time = row['ShiftEnd'] + timedelta(minutes=int(rng.integers(5, 30)))
        while current_time < end_time:
            status = rng.choice(statuses, p=[0.4, 0.3, 0.15, 0.1, 0.04, 0.01])
            # Simula una non aderenza
            if row['Agent'] == 'Agente 2' and pd.to_datetime("11:00").time() <= current_time.time() < pd.to_datetime("11:30").time():
                status = 'Away'
            logs.append({'Agent': row['Agent'], 'Timestamp': current_time, 'Status': status})
            current_time += timedelta(minutes=int(rng.integers(1, 10)))
    return pd.DataFrame(logs)

@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

def read_csv(file):
    try:
        return pd.read_csv(file)
    except (ValueError, UnicodeError) as error:
        st.error(f"Check CSV format and encoding. {error}")
        st.stop()


# --- Sidebar ---
with st.sidebar:
    st.header("1. Dati di Input")
    use_default_data = st.checkbox("Usa dati di esempio", value=True, help="Usa dati pre-caricati per vedere subito come funziona lo strumento.")

    schedule_df, activity_df = None, None

    if use_default_data:
        schedule_df = get_default_schedule()
        activity_df = get_default_activity_logs()
        st.info("Dati di esempio caricati.")
    else:
        st.subheader("Pianificazione Turni")
        schedule_file = st.file_uploader("Carica CSV Pianificazione", type=["csv"], help="Deve contenere: Agent, ShiftStart (YYYY-MM-DD HH:MM), ShiftEnd (YYYY-MM-DD HH:MM)")
        if schedule_file:
            schedule_df = read_csv(schedule_file)

        st.subheader("Log di Attività Agenti")
        activity_file = st.file_uploader("Carica CSV Log Attività", type=["csv"], help="Deve contenere: Agent, Timestamp (YYYY-MM-DD HH:MM), Status")
        if activity_file:
            activity_df = read_csv(activity_file)

    if schedule_df is not None and activity_df is not None:
        signature = tuple(pd.util.hash_pandas_object(frame).sum() for frame in (schedule_df, activity_df))
        if st.button("Calcola Aderenza", type="primary"):
            st.session_state.adherence_run = signature
        run_button = st.session_state.get("adherence_run") == signature

# --- Main App ---
if 'run_button' in locals() and run_button and schedule_df is not None and activity_df is not None:
    with st.spinner("Calcolo dell'aderenza in corso..."):
        try:
            adherence_results = calculate_adherence(schedule_df, activity_df)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            st.stop()
        st.caption("On Call and Available count until the next event. Unobserved time contributes zero.")

    st.markdown("---")
    st.markdown("### Risultati di Aderenza")

    # KPI Principale
    overall_adherence = adherence_results['Adherence (%)'].mean()
    st.metric("Aderenza Media Complessiva", f"{overall_adherence:.2f}%")

    tab1, tab2, tab3 = st.tabs(["Grafici di Aderenza", "Timeline Agente", "Tabella Dettagliata"])

    with tab1:
        st.markdown("#### Aderenza per Agente")
        fig_bar = px.bar(
            adherence_results.sort_values('Adherence (%)'),
            x='Adherence (%)', y='Agent', orientation='h',
            title="Percentuale di Aderenza per Agente",
            text='Adherence (%)'
        )
        fig_bar.update_traces(textposition='outside', texttemplate='%{x:.1f}%')
        st.plotly_chart(fig_bar, width='stretch')

    with tab2:
        st.markdown("#### Analisi Timeline Individuale")
        st.info("Seleziona un agente per visualizzare il confronto tra il suo turno pianificato e le attività svolte.")
        selected_agent = st.selectbox("Seleziona un Agente", options=schedule_df['Agent'].unique())

        agent_schedule = schedule_df[schedule_df['Agent'] == selected_agent]
        agent_activity = activity_df[activity_df['Agent'] == selected_agent].sort_values('Timestamp')

        intervals = agent_activity.assign(End=agent_activity.Timestamp.shift(-1), Track="Activity")
        plan = agent_schedule.rename(columns={"ShiftStart": "Timestamp", "ShiftEnd": "End"}).assign(
            Track="Schedule", Status="Scheduled")
        timeline = pd.concat([plan, intervals.dropna(subset=["End"])], ignore_index=True)
        fig_gantt = px.timeline(timeline, x_start="Timestamp", x_end="End", y="Track",
                                color="Status", text="Status", hover_name="Status")
        st.plotly_chart(fig_gantt, width='stretch')

    with tab3:
        st.markdown("#### Dati di Aderenza Dettagliati")
        st.dataframe(adherence_results)
        csv = convert_df_to_csv(adherence_results)
        st.download_button(
            label="Scarica Risultati in CSV",
            data=csv,
            file_name=f'adherence_results_{pd.Timestamp.now().strftime("%Y%m%d_%H%M")}.csv',
            mime='text/csv',
        )

elif not ('run_button' in locals()):
    st.info("Per iniziare, carica i file di pianificazione e attività o usa i dati di esempio, poi clicca 'Calcola Aderenza' nella sidebar.")
