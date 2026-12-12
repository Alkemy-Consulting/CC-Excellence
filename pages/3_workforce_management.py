# streamlit_app.py (o Turni_nuovo.py)
# ---------------------------------------------
# Web App Streamlit per la turnistica CP-SAT (Versione SENZA Solution Callback Live UI)
# ---------------------------------------------
# Requisiti: streamlit ortools pandas openpyxl openpyxl

import io
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import pandas as pd
import streamlit as st
from ortools.sat.python import cp_model

# -----------------------------
# Utility base
# -----------------------------
DAY_MAP = {"LUN":0, "MAR":1, "MER":2, "GIO":3, "VEN":4, "SAB":5, "DOM":6}
DAY_LIST = ["LUN","MAR","MER","GIO","VEN","SAB","DOM"]

def hhmm_to_slot(hhmm: str) -> int:
    """Converte un orario HH:MM in un indice di slot (0 = 00:00, 1 = 00:30, etc.)."""
    try:
        h, m = map(int, hhmm.split(":"))
        return h*2 + (1 if m>=30 else 0)
    except:
        return 0 # Fallback in caso di errore di parsing

def slot_to_hhmm(slot_idx: int) -> str:
    """Converte un indice di slot in un orario HH:MM."""
    h = slot_idx // 2
    m = 30 if slot_idx % 2 else 0
    return f"{h:02d}:{m:02d}"

# -----------------------------
# Template turni
# -----------------------------
@dataclass
class Template:
    name: str
    work_slots_len: int
    span_len: Optional[int]  # per spezzato è variabile (8 + break + 8)
    lunch_window: Optional[Tuple[str,str]] = None
    is_fragmented: bool = False

def build_templates(cfg: dict) -> List[Template]:
    templ: List[Template] = []
    if cfg["ALLOW_4H"]:
        templ.append(Template("4h", work_slots_len=8, span_len=8))
    if cfg["ALLOW_6H"]:
        templ.append(Template("6h", work_slots_len=12, span_len=12))
    if cfg["ALLOW_8H_LUNCH"]:
        for (h0,h1) in cfg["LUNCH_WINDOWS"]:
            templ.append(Template(f"8h+L@{h0}-{h1}", work_slots_len=16, span_len=18, lunch_window=(h0,h1)))
    if cfg["ALLOW_8H_FRAGMENTED"]:
        templ.append(Template("8h_Spezzato", work_slots_len=16, span_len=None, is_fragmented=True))
    return templ

def get_absolute_work_slots_continuous(start: int, tpl: Template, all_slots) -> Optional[List[int]]:
    """Turni NON spezzati: restituisce gli slot di lavoro (esclude pausa pranzo)."""
    if tpl.span_len is None: return None # Solo per non-fragmented
    
    span_slots = list(range(start, start + tpl.span_len))
    
    # Controllo che il turno sia all'interno del range di slot coperti dalla domanda
    if span_slots[0] < min(all_slots) or span_slots[-1] > max(all_slots):
        return None
        
    if tpl.lunch_window is None:
        # 4h / 6h: lavoro continuo = span completo
        return span_slots
    else:
        # 8h + Lunch: escludi la pausa pranzo
        l0, l1 = tpl.lunch_window
        lunch_slots = list(range(hhmm_to_slot(l0), hhmm_to_slot(l1)))
        
        # Verifica che la pausa pranzo sia completamente inclusa nello span
        if all(s in span_slots for s in lunch_slots):
            return [t for t in span_slots if t not in lunch_slots]
        else:
            return None

# -----------------------------
# Caricamento domanda
# -----------------------------
def parse_uploaded_excel(file, time_col: str, day_cols: List[str], slot_min_hhmm: str, slot_max_hhmm: str):
    # La logica è stata semplificata per gestire file Excel che non hanno righe sopra l'header.
    # Se il file fosse un CSV, servirebbe pd.read_csv. Assumiamo file .xlsx/xls qui.
    raw = pd.read_excel(file, header=None)
    if raw.empty or not day_cols or not set(day_cols) <= set(DAY_MAP):
        raise ValueError("Provide data and valid weekday codes (LUN to DOM).")
    TIME_COL = time_col; DAY_COLS = day_cols

    # Logica semplificata per trovare l'header (Assume che l'header sia una delle prime righe)
    hdr = 0
    header_row_idx = raw.index[raw.apply(
        lambda r: any(str(v).strip().upper()==TIME_COL.upper() for v in r), axis=1
    )].tolist()
    if header_row_idx:
        hdr = header_row_idx[0]
    
    df = raw.iloc[hdr:].copy()
    df.columns = df.iloc[0]
    df = df.iloc[1:].reset_index(drop=True)

    # Seleziona colonne
    df.columns = df.columns.astype(str)
    # Tenta di normalizzare i nomi delle colonne per farli matchare
    col_map = {c.strip().upper(): c for c in df.columns}
    
    # Verifica la colonna orario
    time_col_key = TIME_COL.upper()
    if time_col_key not in col_map:
        raise ValueError(f"Colonna orari '{TIME_COL}' non trovata nell'input (controllare maiuscole/minuscole/spaziature). Colonne disponibili: {list(df.columns)}")
    time_col_matched = col_map[time_col_key]

    # Verifica le colonne giorno
    day_cols_matched = []
    missing_days = []
    for day_col in DAY_COLS:
        day_col_key = day_col.upper()
        if day_col_key in col_map:
            day_cols_matched.append(col_map[day_col_key])
        else:
            missing_days.append(day_col)
            
    if missing_days:
        raise ValueError(f"Colonne giorno mancanti nell'input: {missing_days}. Colonne disponibili: {list(df.columns)}")
        
    df = df[[time_col_matched] + day_cols_matched].copy()
    df.columns = [TIME_COL] + DAY_COLS # Rinominare per consistenza

    # Normalizza orari
    def _fmt_time(x):
        if isinstance(x, (pd.Timestamp, datetime)):
            return x.strftime("%H:%M")
        try:
            t = pd.to_datetime(str(x)).time()
            return f"{t.hour:02d}:{t.minute:02d}"
        except Exception:
            s = str(x)
            if ":" in s:
                h,m,*_ = s.split(":")
                try:
                    return f"{int(h):02d}:{int(m):02d}"
                except ValueError:
                    return s # Ritorna la stringa se non è un numero valido
            return s

    df[TIME_COL] = df[TIME_COL].apply(_fmt_time)
    if df[TIME_COL].duplicated().any() or not df[TIME_COL].str.fullmatch(r"(?:[01][0-9]|2[0-3]):(?:00|30)").all():
        raise ValueError("Use unique half-hour slots in HH:MM format.")
    for c in DAY_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    slot_min = hhmm_to_slot(slot_min_hhmm)
    slot_max = hhmm_to_slot(slot_max_hhmm)

    T = df.melt(id_vars=[TIME_COL], value_vars=DAY_COLS, var_name="day", value_name="required")
    T["slot_idx"] = T[TIME_COL].apply(hhmm_to_slot)
    T["day_idx"] = T["day"].map(DAY_MAP)
    # Filtra per il range di slot richiesto
    T = T[(T["slot_idx"] >= slot_min) & (T["slot_idx"] <= slot_max)].sort_values(["day_idx","slot_idx"]).reset_index(drop=True)

    demand = {d:{} for d in range(7)}
    if T.empty:
        all_slots = []
        # Non si può procedere senza dati
        raise ValueError("Nessun dato di fabbisogno trovato nel range di slot selezionato o nel file.")

    min_slot_available = T["slot_idx"].min()
    max_slot_available = T["slot_idx"].max()
    all_slots = list(range(min_slot_available, max_slot_available+1))
    
    for _,r in T.iterrows():
        # day_idx può essere NaN se la colonna è DOM e non è mappata
        day_idx = r["day_idx"]
        if pd.isna(day_idx): continue
        demand[int(day_idx)][int(r["slot_idx"])] = int(r["required"])
        
    # Assicura che tutti gli slot all_slots abbiano una voce di domanda (anche 0) per i giorni LUN-SAB
    for d in range(6): # LUN..SAB
        for t in all_slots:
            demand[d].setdefault(t, 0)
            
    return demand, all_slots

# -----------------------------
# Callback per tracciamento live (DISATTIVATO per Streamlit)
# -----------------------------
class FeasibleLogCallback(cp_model.CpSolverSolutionCallback):
    """Callback per tracciare soluzioni trovate, solo su console."""
    def __init__(self, placeholder):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self._start_time = time.time()
        self._sol_count = 0
        self._best = None
        self._ph = placeholder # Mantenuto solo per compatibilità, non usato

    def on_solution_callback(self):
        self._sol_count += 1
        best = self.ObjectiveValue()
        self._best = best if self._best is None else min(self._best, best)
        elapsed = time.time() - self._start_time
        
        # *** IL PROBLEMA ERA QUI! Rimosso self._ph.write per evitare NoSessionContext() ***
        print(f"Soluzione #{self._sol_count} trovata in {elapsed:.1f}s, "
                f"obiettivo attuale: {best:.0f}, best: {self._best:.0f}")


# -----------------------------
# Costruzione e solve modello
# -----------------------------
def build_and_solve_model(demand: dict, all_slots: list, cfg: dict, log_placeholder=None):
    model = cp_model.CpModel()
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg["MAX_TIME_SECONDS"]
    solver.parameters.num_search_workers = cfg["NUM_WORKERS"]
    solver.parameters.random_seed = cfg["RANDOM_SEED"]

    # Agenti
    FT = [f"FT{idx:02d}" for idx in range(1, cfg["N_FT_NORMAL"]+1)]
    PT = cfg["PT32_NAMES"]
    AGENTS = FT + PT

    # Turni
    TEMPLATES = build_templates(cfg)

    # Variabili assegnazione
    Y: Dict[Tuple[str,int,int,str], cp_model.IntVar] = {}
    WORKS: Dict[Tuple[str,int,int,str], List[int]] = {}

    brk_min = int(cfg["FRAGMENTED_BREAK_MIN_SLOTS"])
    brk_max = int(cfg["FRAGMENTED_BREAK_MAX_SLOTS"])
    
    if not all_slots:
        st.warning("Nessun slot definito nel fabbisogno. Impossibile creare il modello.")
        return cp_model.UNKNOWN, solver, Y, WORKS, TEMPLATES
        
    min_slot_global = min(all_slots)
    max_slot_global = max(all_slots)

    for a in AGENTS:
        for d in range(6):  # LUN..SAB (DOM esclusa)
            start_slot_limit = min_slot_global
            last_slot = max_slot_global
            
            for tpl in TEMPLATES:
                if not tpl.is_fragmented:
                    # Turni non spezzati (4h, 6h, 8h+L)
                    last_start = last_slot - tpl.span_len + 1
                    for s in range(start_slot_limit, last_start + 1):
                        work = get_absolute_work_slots_continuous(s, tpl, all_slots)
                        if work is None:
                            continue
                        var = model.NewBoolVar(f"y_{a}_{d}_{s}_{tpl.name}")
                        Y[(a,d,s,tpl.name)] = var
                        WORKS[(a,d,s,tpl.name)] = work
                else:
                    # Turni 8h spezzati
                    for brk in range(brk_min, brk_max + 1):
                        span_len = 16 + brk # 8 slot lavoro + break + 8 slot lavoro
                        last_start = last_slot - span_len + 1
                        
                        for s in range(start_slot_limit, last_start + 1):
                            first_stint = list(range(s, s + 8))
                            second_stint_start = s + 8 + brk
                            second_stint = list(range(second_stint_start, second_stint_start + 8))
                            
                            if first_stint[0] < min_slot_global or second_stint[-1] > last_slot:
                                continue
                                
                            work = first_stint + second_stint
                            tname = f"8h_Spezzato(brk={brk})"
                            var = model.NewBoolVar(f"y_{a}_{d}_{s}_{tname}")
                            Y[(a,d,s,tname)] = var
                            WORKS[(a,d,s,tname)] = work

    # Supply / Surplus / Deficit con costo non-lineare
    MAX_DEF = int(cfg["MAX_DEFICIT_PER_SLOT"])
    weights = list(cfg["DEFICIT_WEIGHTS"])
    # Estendi i pesi se MAX_DEF è maggiore del numero di pesi forniti
    if len(weights) < MAX_DEF:
        if not weights:
             weights = [1] * MAX_DEF # Se non ci sono pesi, usa 1
        else:
            weights = weights + [weights[-1]]*(MAX_DEF - len(weights))
    weights = weights[:MAX_DEF]

    SUPPLY: Dict[Tuple[int,int], cp_model.IntVar] = {}
    SURPLUS: Dict[Tuple[int,int], cp_model.IntVar] = {}
    DEFICIT: Dict[Tuple[int,int], cp_model.IntVar] = {}
    ZTH: Dict[Tuple[int,int,int], cp_model.IntVar] = {}

    obj_terms = []

    for d in range(6):  # LUN..SAB
        for t in all_slots:
            lits = [Y[key] for key in Y if key[1]==d and t in WORKS[key]]
            max_supply = max(0,len(lits))
            
            sup = model.NewIntVar(0, max_supply, f"supply_{d}_{t}")
            if lits:
                model.Add(sup == sum(lits))
            else:
                model.Add(sup == 0)
            SUPPLY[(d,t)] = sup

            demand_val = demand[d].get(t,0)
            
            # Non creare variabili surplus/deficit se non c'è domanda e non ci sono lit.
            if demand_val == 0 and max_supply == 0:
                continue

            surplus = model.NewIntVar(0, max_supply, f"surplus_{d}_{t}")
            deficit = model.NewIntVar(0, MAX_DEF, f"deficit_{d}_{t}")
            
            # Range di bilancio: da -MAX_DEF (max deficit) a max_supply (max surplus)
            bal = model.NewIntVar(-MAX_DEF, max_supply, f"balance_{d}_{t}")
            
            # Vincolo: Bilancio = Offerta - Domanda
            model.Add(bal == sup - demand_val)
            
            # Vincolo: Bilancio = Surplus - Deficit
            model.Add(bal == surplus - deficit)

            SURPLUS[(d,t)] = surplus
            DEFICIT[(d,t)] = deficit

            # Costo non-lineare per il deficit (Minimizza il costo totale)
            for k in range(1, MAX_DEF+1):
                z = model.NewBoolVar(f"z_deficit_ge_{k}_{d}_{t}")
                ZTH[(d,t,k)] = z
                
                # Usiamo la formulazione standard: z = (deficit >= k)
                model.Add(deficit >= k).OnlyEnforceIf(z)
                model.Add(deficit <= k - 1).OnlyEnforceIf(z.Not()) 
                
                obj_terms.append(weights[k-1] * z)
                
    # Aggiungi un piccolo costo per il surplus (opzionale, per preferire turni precisi)
    SURPLUS_COST_PER_SLOT = cfg.get("SURPLUS_COST", 0.1) 
    if SURPLUS_COST_PER_SLOT > 0:
        for (d,t), var in SURPLUS.items():
            # Moltiplica per 100 per lavorare con interi e minimizzare il costo (minimizzando il deficit)
            obj_terms.append(int(SURPLUS_COST_PER_SLOT * 100) * var) 

    # Vincoli per-agente
    # 1) Max 1 turno/giorno
    for a in AGENTS:
        for d in range(6):
            day_lits = [Y[key] for key in Y if key[0]==a and key[1]==d]
            if day_lits:
                model.Add(sum(day_lits) <= 1)
    # 2) Max turni/settimana
    for a in AGENTS:
        weekly_lits = [Y[key] for key in Y if key[0]==a]
        if weekly_lits:
            model.Add(sum(weekly_lits) <= cfg["MAX_WEEKLY_SHIFTS"])
    # 3) Ore settimanali (massimi)
    FT_WEEKLY_SLOTS_MAX = cfg["FT_WEEKLY_HOURS_MAX"] * 2
    PT_WEEKLY_SLOTS_MAX = cfg["PT_WEEKLY_HOURS_MAX"] * 2
    for a in FT:
        # Crea la lista dei termini: (variabile turno) * (lunghezza turno in slot)
        tot = [var * len(WORKS[key]) for key, var in Y.items() if key[0]==a]
        if tot: model.Add(sum(tot) <= FT_WEEKLY_SLOTS_MAX)
    for a in PT:
        tot = [var * len(WORKS[key]) for key, var in Y.items() if key[0]==a]
        if tot: model.Add(sum(tot) <= PT_WEEKLY_SLOTS_MAX)

    # 4) PT32 OFF LUN–VEN (almeno 1 giorno) e sabato OFF (se richiesto)
    if cfg["PT32_REQUIRE_WEEKDAY_OFF"]:
        for a in PT:
            z_days = []
            for d in range(5):  # LUN..VEN (0..4)
                lits = [Y[key] for key in Y if key[0]==a and key[1]==d]
                if lits:
                    # z = 1 se l'agente a lavora nel giorno d
                    z = model.NewBoolVar(f"worked_{a}_{d}")
                    model.Add(sum(lits) >= 1).OnlyEnforceIf(z)
                    model.Add(sum(lits) == 0).OnlyEnforceIf(z.Not())
                    z_days.append(z)
            
            if z_days:
                # La somma deve essere <= 4 (max 4 giorni lavorati su 5), quindi almeno 1 giorno OFF
                model.Add(sum(z_days) <= 4)
                
    if cfg["PT32_SATURDAY_OFF"]:
        for a in PT:
            d = 5  # SAB (5)
            lits = [Y[key] for key in Y if key[0]==a and key[1]==d]
            if lits:
                model.Add(sum(lits) == 0)

    # 5) Cap turni spezzati (per agente e globale/giorno)
    if cfg["ALLOW_8H_FRAGMENTED"]:
        for a in AGENTS:
            frag = [Y[key] for key in Y if key[0]==a and str(key[3]).startswith("8h_Spezzato")]
            if frag:
                model.Add(sum(frag) <= cfg["MAX_FRAGMENTED_PER_AGENT_WEEK"])
        for d in range(6):
            frag_day = [Y[key] for key in Y if key[1]==d and str(key[3]).startswith("8h_Spezzato")]
            if frag_day:
                model.Add(sum(frag_day) <= cfg["MAX_FRAGMENTED_PER_DAY_GLOBAL"])

    # 6) Guardia NON-spezzato nello slot (es. 19:30), sui giorni selezionati
    if cfg["REQUIRE_NON_FRAGMENTED_GUARD"]:
        try:
            guard_slot = hhmm_to_slot(cfg["GUARD_SLOT_HHMM"])
        except:
            st.warning(f"Formato orario guardia non valido: {cfg['GUARD_SLOT_HHMM']}. Ignoro il vincolo.")
            guard_idx = []
        else:
            guard_idx = cfg["GUARD_DAYS_INDEXES"]
            
        for d in guard_idx:
            non_frag_cover = []
            for key, var in Y.items():
                a, dd, s, tname = key
                if dd != d: continue
                # Controlla se lo slot è coperto da un turno NON spezzato
                if guard_slot in WORKS[key] and not str(tname).startswith("8h_Spezzato"):
                    non_frag_cover.append(var)
            
            if non_frag_cover:
                # Richiedi che almeno 1 agente copra lo slot con un turno NON spezzato
                model.Add(sum(non_frag_cover) >= 1)

    # Obiettivo
    if obj_terms:
        model.Minimize(sum(obj_terms))
    else:
        # Fallback se non ci sono costi definiti
        model.Minimize(sum(Y.values()))

    # Tracciamento live con callback (USATO SOLO PER LOG CONSOLE)
    cb = None
    if log_placeholder is not None:
        cb = FeasibleLogCallback(log_placeholder)

    # Chiama Solve SENZA usare Streamlit nel callback
    res = solver.SolveWithSolutionCallback(model, cb) if cb else solver.Solve(model)
    return res, solver, Y, WORKS, TEMPLATES

# -----------------------------
# Report helpers
# -----------------------------
# Variabile globale per TEMPLATES (necessaria in get_assignments)
TEMPLATES: List[Template] = []
def set_global_templates(templates: List[Template]):
    global TEMPLATES
    TEMPLATES = templates

def get_assignments(solver_result, Y, WORKS, DAY_LIST, final_solver) -> pd.DataFrame:
    assignments = []
    global TEMPLATES # Usa la variabile globale impostata dopo il parsing della config
    if solver_result in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for key, var in Y.items():
            if final_solver.Value(var) == 1:
                a, d, s, tname = key
                work = sorted(WORKS[key])
                
                span_len_search = None
                
                # Trova la lunghezza dello span senza usare l'operatore walrus
                for t in TEMPLATES:
                    if t.name == tname or tname.startswith(t.name.split('@')[0]):
                        span_len_search = t.span_len
                        break
                        
                if not str(tname).startswith("8h_Spezzato"):
                    if span_len_search is not None:
                        end_slot_span = s + span_len_search # L'orario di fine dello span
                    else: # Fallback
                        end_slot_span = max(work) + 1 
                else:
                    # Per spezzato, la fine del *periodo* del turno spezzato è la fine del secondo stint + 1 slot
                    end_slot_span = max(work) + 1
                    
                assignments.append({
                    "Giorno": DAY_LIST[d],
                    "day_idx": d,
                    "Agente": a,
                    "Turno": tname,
                    "Inizio span (copertura)": slot_to_hhmm(s),
                    "Fine span (uscita)": slot_to_hhmm(end_slot_span),
                    "Ore lavorate": 0.5 * len(work),
                    "work_slots": work,
                })
    df = pd.DataFrame(assignments)
    if df.empty:
        return df
    return df.sort_values(["day_idx","Agente"]).reset_index(drop=True)

def get_coverage(roster_df: pd.DataFrame, demand: dict, all_slots: list) -> pd.DataFrame:
    rows = []
    for d in range(6):  # LUN..SAB
        day_name = DAY_LIST[d]
        ass_day = roster_df[roster_df['Giorno'] == day_name] if not roster_df.empty else pd.DataFrame()
        for t in all_slots:
            required = demand[d].get(t, 0)
            covered = 0
            if not ass_day.empty:
                for _, row in ass_day.iterrows():
                    if t in row['work_slots']:
                        covered += 1
            diff = covered - required
            rows.append({
                "Giorno": day_name,
                "Slot": slot_to_hhmm(t),
                "Domanda": required,
                "Coperti": covered,
                "Diff": diff,
                "Surplus": max(diff,0),
                "Deficit": min(diff,0), # Sarà <= 0
            })
    return pd.DataFrame(rows)

def get_weekly_summary(roster_df: pd.DataFrame, coverage_df: pd.DataFrame) -> pd.DataFrame:
    if coverage_df.empty:
        return pd.DataFrame()
    
    summary_by_day = coverage_df.groupby('Giorno').agg(
        Domanda_Totale=('Domanda', 'sum'),
        Coperto_Totale=('Coperti', 'sum'),
        Differenza=('Diff', 'sum'),
        Surplus_Slots_Sum=('Surplus', 'sum'),
        Deficit_Slots_Sum=('Deficit', 'sum'),
        Numero_Surplus_Slots=('Surplus', lambda x: (x > 0).sum()),
        Numero_Deficit_Slots=('Deficit', lambda x: (x < 0).sum()),
        Balance_Slots=('Diff', lambda x: (x == 0).sum()),
    ).reindex(DAY_LIST[:-1])
    
    summary_by_day['Domanda (Ore)'] = summary_by_day['Domanda_Totale'] * 0.5
    summary_by_day['Coperto (Ore)'] = summary_by_day['Coperto_Totale'] * 0.5
    
    max_surplus_by_day = coverage_df.groupby('Giorno')['Surplus'].max().reindex(DAY_LIST[:-1]).fillna(0)
    max_deficit_by_day = coverage_df.groupby('Giorno')['Deficit'].min().reindex(DAY_LIST[:-1]).fillna(0)
    summary_by_day['Max_Surplus'] = max_surplus_by_day.astype(int)
    summary_by_day['Max_Deficit'] = max_deficit_by_day.astype(int)
    summary_by_day['Rapporto_Diff_Domanda'] = (summary_by_day['Differenza'] / summary_by_day['Domanda_Totale']).fillna(0).round(4)

    total_row = summary_by_day.sum(numeric_only=True)
    total_row['Rapporto_Diff_Domanda'] = (total_row['Differenza'] / total_row['Domanda_Totale']) if total_row['Domanda_Totale'] != 0 else 0
    total_row['Max_Surplus'] = summary_by_day['Max_Surplus'].max()
    total_row['Max_Deficit'] = summary_by_day['Max_Deficit'].min()
    total_row.name = 'TOTALE (LUN-SAB)'

    summary_by_day = pd.concat([summary_by_day, pd.DataFrame(total_row).T])
    
    cols_to_int = {
        'Domanda_Totale': int, 'Coperto_Totale': int, 'Differenza': int,
        'Surplus_Slots_Sum': int, 'Deficit_Slots_Sum': int, 
        'Numero_Surplus_Slots': int, 'Numero_Deficit_Slots': int, 'Balance_Slots': int
    }
    return summary_by_day.fillna(0).astype(cols_to_int)

def get_operator_summary(roster_df: pd.DataFrame):
    if roster_df.empty:
        return pd.DataFrame()
    summary = pd.DataFrame()
    summary['Ore lavorate totali'] = roster_df.groupby('Agente')['Ore lavorate'].sum()
    summary['N° turni'] = roster_df.groupby('Agente')['Giorno'].count()
    for day in DAY_LIST[:-1]:
        s = roster_df[roster_df['Giorno'] == day].groupby('Agente')['Ore lavorate'].sum()
        summary[f'Ore {day}'] = s
    
    # Riordina le colonne per avere le ore totali, il numero di turni e poi i giorni
    cols = ['Ore lavorate totali', 'N° turni'] + [f'Ore {day}' for day in DAY_LIST[:-1]]
    summary = summary.reindex(columns=cols)
    
    return summary.fillna(0)

def get_coverage_by_day(coverage_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out = {}
    for day_name in DAY_LIST[:-1]:
        day_df = coverage_df[coverage_df['Giorno'] == day_name].copy()
        day_df = day_df.drop(columns=['Giorno', 'Diff'])
        day_df = day_df[['Slot', 'Domanda', 'Coperti', 'Surplus', 'Deficit']]
        out[day_name] = day_df.set_index('Slot')
    return out

def get_roster_matrices(roster_df: pd.DataFrame, all_slots: list) -> Dict[str, pd.DataFrame]:
    matrices: Dict[str, pd.DataFrame] = {}
    if roster_df.empty:
        for d in range(6):
            matrices[DAY_LIST[d]] = pd.DataFrame()
        return matrices

    all_agents_in_roster = sorted(roster_df['Agente'].unique().tolist())
    slot_labels = [slot_to_hhmm(t) for t in all_slots]

    for d in range(6):  # LUN..SAB
        day_name = DAY_LIST[d]
        mat = pd.DataFrame(' ', index=all_agents_in_roster, columns=slot_labels)
        day_roster = roster_df[roster_df["Giorno"] == day_name]
        
        for _, row in day_roster.iterrows():
            ws = sorted(row["work_slots"])
            
            # 1. Segna gli slot lavorati
            for t in ws:
                col = slot_to_hhmm(t)
                if col in mat.columns:
                    mat.at[row["Agente"], col] = 1
                    
            # 2. Segna le pause pranzo (8h+L)
            if isinstance(row["Turno"], str) and row["Turno"].startswith("8h+L@"):
                try:
                    rng = row["Turno"].split("@", 1)[1]
                    l0,l1 = rng.split("-")
                    for t in range(hhmm_to_slot(l0), hhmm_to_slot(l1)):
                        col = slot_to_hhmm(t)
                        if col in mat.columns:
                            mat.at[row["Agente"], col] = 'P' # Pausa Pranzo
                except Exception:
                    pass
            
            # 3. Segna le pause spezzato (8h_Spezzato)
            elif str(row["Turno"]).startswith("8h_Spezzato"):
                # Trova il buco nel mezzo del turno spezzato
                if len(ws) >= 16:
                    first_stint_end = ws[7]
                    second_stint_start = ws[8]
                    break_start = ws[7] + 1
                    break_end   = ws[8] - 1 # Slot prima del secondo stint
                    
                    if break_end >= break_start:
                         for t in range(break_start, break_end + 1):
                            col = slot_to_hhmm(t)
                            if col in mat.columns:
                                mat.at[row["Agente"], col] = 'S' # Pausa Spezzato
                                
        matrices[day_name] = mat
    return matrices

def get_operator_day_detail(roster_df: pd.DataFrame) -> pd.DataFrame:
    if roster_df.empty:
        return pd.DataFrame(columns=[
            "Agente","Giorno","Tipo turno","Ore lavorate", "Ingresso","Uscita",
            "Pausa pranzo (da)","Pausa pranzo (a)","Pausa spezzato (da)","Pausa spezzato (a)"
        ])

    agents = sorted(roster_df['Agente'].unique().tolist())
    rows = []

    def _infer_split_break(work_slots: List[int]) -> Optional[Tuple[int, int]]:
        ws = sorted(work_slots)
        if len(ws) < 16: return None # Non un 8h spezzato
        # Si assume 2 stint di 8 slot.
        try:
            break_start_slot = ws[7] + 1
            break_end_slot = ws[8] - 1
            if break_end_slot >= break_start_slot:
                return break_start_slot, break_end_slot
        except IndexError:
             return None
        return None

    for a in agents:
        for day_name in DAY_LIST[:-1]:  # LUN..SAB
            day_assign = roster_df[(roster_df['Agente'] == a) & (roster_df['Giorno'] == day_name)]
            
            if day_assign.empty:
                rows.append({
                    "Agente": a, "Giorno": day_name,
                    "Tipo turno": "OFF", "Ore lavorate": 0, "Ingresso": "", "Uscita": "",
                    "Pausa pranzo (da)": "", "Pausa pranzo (a)": "",
                    "Pausa spezzato (da)": "", "Pausa spezzato (a)": "",
                })
                continue
                
            r = day_assign.iloc[0]
            turno = str(r["Turno"])
            ws = sorted(r["work_slots"])
            
            ingresso = slot_to_hhmm(min(ws)) if ws else ""
            # Uscita è l'inizio dello slot successivo all'ultimo slot lavorato (Fine span)
            # Inizio/Fine span è più chiaro per l'orario di lavoro/copertura totale.
            uscita = r['Fine span (uscita)']
            
            pausa_pranzo_da = pausa_pranzo_a = ""
            pausa_spezz_da = pausa_spezz_a = ""
            
            if turno.startswith("8h+L@"):
                try:
                    rng = turno.split("@", 1)[1]
                    l0, l1 = rng.split("-")
                    pausa_pranzo_da, pausa_pranzo_a = l0.strip(), l1.strip()
                except Exception:
                    pass
            
            if turno.startswith("8h_Spezzato"):
                gap = _infer_split_break(ws)
                if gap:
                    pausa_spezz_da, pausa_spezz_a = slot_to_hhmm(gap[0]), slot_to_hhmm(gap[1]+1) # Fine pausa = inizio slot dopo la pausa
            
            rows.append({
                "Agente": a, "Giorno": day_name, "Tipo turno": turno,
                "Ore lavorate": r["Ore lavorate"],
                "Ingresso": ingresso, "Uscita": uscita,
                "Pausa pranzo (da)": pausa_pranzo_da, "Pausa pranzo (a)": pausa_pranzo_a,
                "Pausa spezzato (da)": pausa_spezz_da, "Pausa spezzato (a)": pausa_spezz_a,
            })
            
    return pd.DataFrame(rows)

def export_excel(dfs: dict, base_name: str = "Report_Turnistica_Ottimale") -> bytes:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{base_name}_{ts}.xlsx"
    output = io.BytesIO()
    
    # Utilizza pd.ExcelWriter con openpyxl come motore
    try:
        with pd.ExcelWriter(output, engine='openpyxl') as w:
            for sheet_name, df in dfs.items():
                # Rimuovi caratteri non validi e tronca il nome del foglio
                safe = "".join(ch if ch not in '[]:*?/\\' else ' ' for ch in sheet_name).strip()[:31]
                
                # Scrivi il DataFrame nel foglio
                if not df.empty:
                    # Assicurati che 'Giorno' sia la prima colonna se è l'indice in alcuni DF
                    if 'Giorno' in df.columns:
                         df.to_excel(w, sheet_name=safe, index=False)
                    elif df.index.name and df.index.name in ['Giorno', 'Agente', 'Slot']:
                         df.reset_index().to_excel(w, sheet_name=safe, index=False)
                    else:
                        df.to_excel(w, sheet_name=safe, index=False)
                else:
                    # Crea un foglio vuoto se il DataFrame è vuoto
                    df_empty = pd.DataFrame(['Nessun dato'], columns=['Info'])
                    df_empty.to_excel(w, sheet_name=safe, index=False)
                    
    except Exception as e:
        # In caso di errore durante la creazione dell'Excel, logs e restituisci un output vuoto
        st.error(f"Errore durante la creazione del file Excel: {e}")
        return io.BytesIO().getvalue() # Ritorna un byte vuoto in caso di fallimento

    output.seek(0)
    return output.getvalue()

# -----------------------------
# UI Streamlit
# -----------------------------
st.set_page_config(page_title="Turnistica CP-SAT", layout="wide")
st.title("Workforce management")

# Imposta TEMPLATES a una lista vuota per l'inizializzazione globale
TEMPLATES: List[Template] = []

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
    allow_8h_frag = st.checkbox("Consenti 8h spezzato (break lungo)", value=False)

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
        
        # 3. Costruzione e Risoluzione
        st.subheader("Tracciamento risoluzione (Vedi log console per aggiornamenti in tempo reale)")
        
        # log_placeholder = st.empty() <--- NON USIAMO ST.EMPTY() PER EVITARE NoSessionContext
        
        # Imposta i template globali prima di chiamare il solver
        templates_list = build_templates(cfg)
        set_global_templates(templates_list)

        with st.status("Ottimizzazione in corso…", expanded=True) as status:
            res, solver, Y, WORKS, _ = build_and_solve_model(
                demand=demand, all_slots=ALL_SLOTS, cfg=cfg, 
                log_placeholder="ConsoleLog" # Passiamo un valore per attivare il log su console
            )
            status.update(label=f"Solver: {solver.StatusName(res)} - Tempo: {solver.WallTime():.1f}s", state="complete")
            
        # Log finale per chiudere il placeholder
        # log_placeholder.write(f"Ottimizzazione terminata. Stato finale: **{solver.StatusName(res)}** in {solver.WallTime():.1f}s.")
        
        st.write(f"**Stato solver**: {solver.StatusName(res)}")
        if res not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            if res == cp_model.UNKNOWN:
                st.warning("Time limit reached. Increase the solver time or reduce shift combinations.")
                st.stop()
            st.error("Nessuna soluzione trovata con i vincoli attuali.")
            st.stop()

        # 4. Generazione Report
        st.subheader("Risultati Ottimizzazione")
        
        roster_df = get_assignments(res, Y, WORKS, DAY_LIST, solver)
        coverage_df = get_coverage(roster_df, demand, ALL_SLOTS)
        weekly_summary = get_weekly_summary(roster_df, coverage_df)
        operator_summary = get_operator_summary(roster_df)
        day_coverage_views = get_coverage_by_day(coverage_df)
        roster_matrices = get_roster_matrices(roster_df, ALL_SLOTS)
        operator_day_detail = get_operator_day_detail(roster_df)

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