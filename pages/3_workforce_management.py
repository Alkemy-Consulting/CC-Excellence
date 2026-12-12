import io
from datetime import datetime

import pandas as pd
import streamlit as st

from ccx_engine.scheduling import DAY_LIST, get_coverage_by_day, parse_uploaded_excel, solve_schedule, export_excel


st.set_page_config(page_title="Turnistica CP-SAT", layout="wide")
st.title("Workforce management")


with st.sidebar:
    st.header("Parametri")
    # Input management
    time_col = st.text_input("Colonna orari (TIME_COL)", value="SLOT ORARIO")
    day_cols = st.text_input("Colonne giorni (CSV)", value="LUN,MAR,MER,GIO,VEN,SAB") # DOM rimosso da default
    day_cols_list = [c.strip() for c in day_cols.split(",") if c.strip()]

    slot_min = st.text_input("Slot min (HH:MM)", value="00:00")
    slot_max = st.text_input("Slot max (HH:MM)", value="20:00")

    # Organico
    n_ft = st.number_input("N. FTE 40h", min_value=0, max_value=200, value=22, step=1)
    pt32_names = st.text_input("Nomi PT32 (CSV)", value="PT01,PT02,PT03")
    pt32_list = [x.strip() for x in pt32_names.split(",") if x.strip()]

    ft_weekly_max = st.number_input("FT max ore/settimana", min_value=0, max_value=60, value=40, step=1)
    pt_weekly_max = st.number_input("PT32 max ore/settimana", min_value=0, max_value=60, value=32, step=1)

    max_weekly_shifts = st.number_input("Max turni per agente/settimana", min_value=0, max_value=7, value=6, step=1)

    # Turni consentiti
    allow_4h = st.checkbox("Consenti turno 4h", value=True)
    allow_6h = st.checkbox("Consenti turno 6h", value=True)
    allow_8h_l = st.checkbox("Consenti 8h con pranzo", value=True)
    allow_8h_frag = st.checkbox("Consenti 8h spezzato (break lungo)", value=True)

    # Finestre pranzo 8h+L (semplice input)
    st.caption("Finestre pranzo per 8h+L (formato es. 12:00-13:00;13:00-14:00)")
    lw_text = st.text_input("Lunch windows", value="12:00-13:00;13:00-14:00;14:00-15:00")
    lw_pairs = []
    for part in [p for p in lw_text.split(";") if p.strip()]:
        try:
            a,b = part.split("-",1)
            lw_pairs.append((a.strip(), b.strip()))
        except:
            pass

    # Spezzato: break flessibile
    brk_min_slots = st.number_input("Spezzato: break minimo (slot da 30')", min_value=0, max_value=24, value=4, step=1)
    brk_max_slots = st.number_input("Spezzato: break massimo (slot da 30')", min_value=0, max_value=24, value=12, step=1)
    
    max_frag_agent = st.number_input("Max spezzati / agente / settimana", min_value=0, max_value=6, value=1, step=1)
    max_frag_day = st.number_input("Max spezzati / giorno / globale", min_value=0, max_value=20, value=8, step=1)


    # Deficit
    max_def_slot = st.number_input("Max deficit per slot", min_value=0, max_value=100, value=13, step=1)
    weights_text = st.text_input("Pesi deficit (CSV)", value="1,2,4,8,16,32,64,85,90,100,110,130")
    weights = [int(x.strip()) for x in weights_text.split(",") if x.strip().isdigit()]
    
    # Costo surplus (piccolo, per preferire la copertura esatta)
    surplus_cost = st.number_input("Costo Surplus / slot (0.0 = OFF)", min_value=0.0, max_value=10.0, value=0.1, step=0.1)


    # Requisiti extra
    pt32_weekday_off = st.checkbox("PT32: almeno 1 OFF tra LUN–VEN", value=True)
    pt32_saturday_off = st.checkbox("PT32: sabato OFF", value=True)
    require_guard = st.checkbox("Richiedi guardia non-spezzato nello slot", value=True)
    guard_slot_hhmm = st.text_input("Slot guardia (HH:MM)", value="19:30")
    guard_days_map = {"LUN":0,"MAR":1,"MER":2,"GIO":3,"VEN":4,"SAB":5}
    guard_days = st.multiselect("Giorni guardia (LUN–SAB)", options=list(guard_days_map.keys()),
                                 default=list(guard_days_map.keys()))
    guard_idx = [guard_days_map[g] for g in guard_days]

    # Solver
    max_time = st.number_input("Max time (sec)", min_value=10, max_value=3600, value=360, step=10)
    workers = st.number_input("Num workers", min_value=1, max_value=32, value=8, step=1)
    seed = st.number_input("Random seed", min_value=0, max_value=10**9, value=42, step=1)

    # Upload fabbisogno
    st.header("Fabbisogno")
    if st.checkbox("Use sample demand"):
        import numpy as np
        hours = np.arange(8, 20.5, 0.5)
        peak = 12 * np.exp(-((hours - 11) ** 2) / 4) + 10 * np.exp(-((hours - 16) ** 2) / 5)
        sample = pd.DataFrame({time_col: [slot_to_hhmm(int(h * 2)) for h in hours]})
        for day in day_cols_list:
            sample[day] = (2 + peak * (0.5 if day in ("SAB", "DOM") else 1)).round().astype(int)
        uploaded = io.BytesIO(export_excel({"Demand": sample}))
        st.download_button("Download demand template", uploaded.getvalue(), "demand.xlsx")
    else:
        uploaded = st.file_uploader("Carica Excel fabbisogno", type=["xlsx"])

    run_btn = st.button("Esegui ottimizzazione")

st.info("Suggerimento: carica un file Excel **pulito** con intestazione in riga 1, imposta i parametri e premi **Esegui ottimizzazione**.")

# -----------------------------
# Esecuzione
# -----------------------------
if run_btn:
    try:
        if not uploaded:
            st.error("Carica un file Excel di fabbisogno prima di eseguire.")
            st.stop()

        # 1. Parsing Dati
        with st.status("Preparazione dati…", expanded=False) as status:
            demand, ALL_SLOTS = parse_uploaded_excel(
                uploaded,
                time_col=time_col,
                day_cols=day_cols_list,
                slot_min_hhmm=slot_min,
                slot_max_hhmm=slot_max
            )
            status.update(label="Dati pronti.", state="complete")

        # 2. Configurazione
        cfg = {
            "TIME_COL": time_col,
            "DAY_COLS": day_cols_list,
            "SLOT_MIN_HHMM": slot_min,
            "SLOT_MAX_HHMM": slot_max,

            "N_FT_NORMAL": int(n_ft),
            "PT32_NAMES": pt32_list,

            "FT_WEEKLY_HOURS_MAX": int(ft_weekly_max),
            "PT_WEEKLY_HOURS_MAX": int(pt_weekly_max),

            "MAX_WEEKLY_SHIFTS": int(max_weekly_shifts),
            "MAX_FRAGMENTED_PER_AGENT_WEEK": int(max_frag_agent),
            "MAX_FRAGMENTED_PER_DAY_GLOBAL": int(max_frag_day),

            "MAX_DEFICIT_PER_SLOT": int(max_def_slot),
            "DEFICIT_WEIGHTS": weights,
            "SURPLUS_COST": float(surplus_cost),

            "ALLOW_4H": bool(allow_4h),
            "ALLOW_6H": bool(allow_6h),
            "ALLOW_8H_LUNCH": bool(allow_8h_l),
            "ALLOW_8H_FRAGMENTED": bool(allow_8h_frag),

            "FRAGMENTED_BREAK_MIN_SLOTS": int(brk_min_slots),
            "FRAGMENTED_BREAK_MAX_SLOTS": int(brk_max_slots),

            "LUNCH_WINDOWS": lw_pairs,

            "PT32_REQUIRE_WEEKDAY_OFF": bool(pt32_weekday_off),
            "PT32_SATURDAY_OFF": bool(pt32_saturday_off),

            "REQUIRE_NON_FRAGMENTED_GUARD": bool(require_guard),
            "GUARD_SLOT_HHMM": guard_slot_hhmm,
            "GUARD_DAYS_INDEXES": guard_idx,

            "MAX_TIME_SECONDS": int(max_time),
            "NUM_WORKERS": int(workers),
            "RANDOM_SEED": int(seed),
        }
        
        with st.status("Ottimizzazione in corso?", expanded=True) as status:
            result = solve_schedule(demand, ALL_SLOTS, cfg)
            status.update(label=f"Solver: {result.status} - Tempo: {result.wall_time_s:.1f}s", state="complete")

        st.write(f"**Stato solver**: {result.status}")
        if not result.solved:
            if result.status == "UNKNOWN":
                st.warning("Time limit reached. Increase the solver time or reduce shift combinations.")
                st.stop()
            st.error("Nessuna soluzione trovata con i vincoli attuali.")
            st.stop()

        st.subheader("Risultati Ottimizzazione")
        roster_df = result.roster
        weekly_summary = result.weekly_summary
        operator_summary = result.operator_summary
        day_coverage_views = get_coverage_by_day(result.coverage)
        roster_matrices = result.matrices
        operator_day_detail = result.operator_day_detail

        # 5. Layout risultati Streamlit
        st.subheader("Riepilogo Settimanale (LUN–SAB)")
        st.dataframe(weekly_summary, use_container_width=True)

        st.subheader("Riepilogo Operatori")
        st.dataframe(operator_summary, use_container_width=True)

        st.subheader("Dettaglio Copertura per Giorno (LUN–SAB)")
        tabs = st.tabs(list(day_coverage_views.keys()))
        for i, (day_name, df_view) in enumerate(day_coverage_views.items()):
            with tabs[i]:
                st.dataframe(df_view, use_container_width=True)

        st.subheader("Matrici Turni Operatore (LUN–SAB)")
        tabs2 = st.tabs([f"Roster - {d}" for d in DAY_LIST[:-1]])
        for i, day in enumerate(DAY_LIST[:-1]):
            with tabs2[i]:
                mat = roster_matrices.get(day, pd.DataFrame())
                if mat.empty:
                     st.info(f"Nessun turno assegnato per {day}.")
                else:
                    st.dataframe(mat.astype(str), use_container_width=True)

        st.subheader("Dettaglio turni per Operatore/Giorno")
        st.dataframe(operator_day_detail, use_container_width=True)

        # 6. Export Excel
        st.subheader("Export Excel")
        dfs_to_export = {
            'Riepilogo Settimanale': weekly_summary.reset_index().rename(columns={'index':'Giorno'}),
            'Riepilogo Operatori': operator_summary.reset_index().rename(columns={'index':'Agente'}),
            'Operatori - Giorni (dettaglio)': operator_day_detail,
            'Lista Assegnazioni': roster_df.drop(columns=['day_idx', 'work_slots']),
        }
        for day_name, df_view in day_coverage_views.items():
            # I DataFrame di copertura hanno 'Slot' come indice, resetta l'indice per l'export
            dfs_to_export[f'Copertura - {day_name}'] = df_view.reset_index()
        for day_name in DAY_LIST[:-1]:
            mat = roster_matrices.get(day_name, pd.DataFrame())
            if not mat.empty:
                # I DataFrame matrice hanno 'Operatore' come indice, resetta l'indice per l'export
                dfs_to_export[f'Roster - {day_name}'] = mat.reset_index().rename(columns={'index':'Operatore'})
                
        st.download_button("Download assignments CSV", dfs_to_export["Lista Assegnazioni"].to_csv(index=False), "assignments.csv", on_click="ignore")
        dfs_to_export["Parameters"] = pd.DataFrame([(k, str(v)) for k, v in cfg.items()], columns=["Parameter", "Value"])
        xlsx_bytes = export_excel(dfs_to_export, base_name="Report_Turnistica_Ottimale")
        
        st.download_button(
            label="Scarica Excel completo",
            data=xlsx_bytes,
            file_name=f"Report_Turnistica_Ottimale_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except ValueError as ve:
        st.error(f"Errore di Validazione/Input: {ve}")
        st.stop()
    except Exception as e:
        st.exception(e)