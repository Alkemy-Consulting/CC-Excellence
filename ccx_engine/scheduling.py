"""Weekly shift scheduling with OR-Tools CP-SAT.

Pure engine code: no UI dependency. Slots are 30 minutes (slot 0 = 00:00).
Days are indexed 0..5 (Monday..Saturday); Sunday is not scheduled.
"""

from __future__ import annotations

import io
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
from ortools.sat.python import cp_model

DAY_MAP = {"LUN": 0, "MAR": 1, "MER": 2, "GIO": 3, "VEN": 4, "SAB": 5, "DOM": 6}
DAY_LIST = ["LUN", "MAR", "MER", "GIO", "VEN", "SAB", "DOM"]
SCHEDULED_DAYS = range(6)
SPLIT_PREFIX = "8h_Spezzato"

DEFAULT_CONFIG: Dict = {
    "N_FT_NORMAL": 22,
    "PT32_NAMES": ["PT01", "PT02", "PT03"],
    "FT_WEEKLY_HOURS_MAX": 40,
    "PT_WEEKLY_HOURS_MAX": 32,
    "MAX_WEEKLY_SHIFTS": 6,
    "ALLOW_4H": True,
    "ALLOW_6H": True,
    "ALLOW_8H_LUNCH": True,
    "ALLOW_8H_FRAGMENTED": True,
    "LUNCH_WINDOWS": [("12:00", "13:00"), ("13:00", "14:00"), ("14:00", "15:00")],
    "FRAGMENTED_BREAK_MIN_SLOTS": 4,
    "FRAGMENTED_BREAK_MAX_SLOTS": 12,
    "MAX_FRAGMENTED_PER_AGENT_WEEK": 1,
    "MAX_FRAGMENTED_PER_DAY_GLOBAL": 8,
    "MAX_DEFICIT_PER_SLOT": 13,
    "DEFICIT_WEIGHTS": [1, 2, 4, 8, 16, 32, 64, 85, 90, 100, 110, 130],
    "SURPLUS_COST": 0.1,
    "PT32_REQUIRE_WEEKDAY_OFF": True,
    "PT32_SATURDAY_OFF": True,
    "REQUIRE_NON_FRAGMENTED_GUARD": True,
    "GUARD_SLOT_HHMM": "19:30",
    "GUARD_DAYS_INDEXES": [0, 1, 2, 3, 4, 5],
    "MAX_TIME_SECONDS": 60,
    "NUM_WORKERS": 8,
    "RANDOM_SEED": 42,
    "SYMMETRY_BREAKING": True,
}


def hhmm_to_slot(hhmm: str) -> int:
    """Convert HH:MM to a half-hour slot index (00:30 -> 1)."""
    h, m = map(int, str(hhmm).strip().split(":")[:2])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid time {hhmm!r}")
    return h * 2 + (1 if m >= 30 else 0)


def slot_to_hhmm(slot_idx: int) -> str:
    h = slot_idx // 2
    m = 30 if slot_idx % 2 else 0
    return f"{h:02d}:{m:02d}"


@dataclass
class Template:
    name: str
    work_slots_len: int
    span_len: Optional[int]
    lunch_window: Optional[Tuple[str, str]] = None
    is_fragmented: bool = False


def build_templates(cfg: dict) -> List[Template]:
    templ: List[Template] = []
    if cfg["ALLOW_4H"]:
        templ.append(Template("4h", work_slots_len=8, span_len=8))
    if cfg["ALLOW_6H"]:
        templ.append(Template("6h", work_slots_len=12, span_len=12))
    if cfg["ALLOW_8H_LUNCH"]:
        for (h0, h1) in cfg["LUNCH_WINDOWS"]:
            templ.append(Template(f"8h+L@{h0}-{h1}", work_slots_len=16, span_len=18, lunch_window=(h0, h1)))
    if cfg["ALLOW_8H_FRAGMENTED"]:
        templ.append(Template(SPLIT_PREFIX, work_slots_len=16, span_len=None, is_fragmented=True))
    return templ


def get_absolute_work_slots_continuous(start: int, tpl: Template, all_slots) -> Optional[List[int]]:
    """Worked slots of a non-split shift starting at ``start`` (lunch excluded)."""
    if tpl.span_len is None:
        return None
    span_slots = list(range(start, start + tpl.span_len))
    if span_slots[0] < min(all_slots) or span_slots[-1] > max(all_slots):
        return None
    if tpl.lunch_window is None:
        return span_slots
    l0, l1 = tpl.lunch_window
    lunch_slots = list(range(hhmm_to_slot(l0), hhmm_to_slot(l1)))
    if all(s in span_slots for s in lunch_slots):
        return [t for t in span_slots if t not in lunch_slots]
    return None


# ---------------------------------------------------------------------------
# Demand input
# ---------------------------------------------------------------------------

def _fmt_time(x) -> str:
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.strftime("%H:%M")
    s = str(x).strip()
    if ":" in s:
        h, m, *_ = s.split(":")
        try:
            return f"{int(h):02d}:{int(m):02d}"
        except ValueError:
            return s
    try:
        t = pd.to_datetime(s).time()
        return f"{t.hour:02d}:{t.minute:02d}"
    except Exception:
        return s


def demand_from_frame(df: pd.DataFrame, time_col: str, day_cols: List[str],
                      slot_min_hhmm: str = "00:00", slot_max_hhmm: str = "23:30"):
    """Build ``(demand, all_slots)`` from a wide table: one time column, one column per weekday."""
    if df.empty or not day_cols or not set(day_cols) <= set(DAY_MAP):
        raise ValueError("Provide data and valid weekday codes (LUN to DOM).")
    col_map = {str(c).strip().upper(): c for c in df.columns}
    if time_col.upper() not in col_map:
        raise ValueError(f"Time column '{time_col}' not found. Available columns: {list(df.columns)}")
    missing = [d for d in day_cols if d.upper() not in col_map]
    if missing:
        raise ValueError(f"Missing weekday columns: {missing}. Available columns: {list(df.columns)}")
    df = df[[col_map[time_col.upper()]] + [col_map[d.upper()] for d in day_cols]].copy()
    df.columns = [time_col] + list(day_cols)
    df[time_col] = df[time_col].apply(_fmt_time)
    if df[time_col].duplicated().any() or not df[time_col].str.fullmatch(r"(?:[01][0-9]|2[0-3]):(?:00|30)").all():
        raise ValueError("Use unique half-hour slots in HH:MM format.")
    for c in day_cols:
        values = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if (values < 0).any():
            raise ValueError(f"Negative demand in column {c}")
        df[c] = values.round().astype(int)

    slot_min, slot_max = hhmm_to_slot(slot_min_hhmm), hhmm_to_slot(slot_max_hhmm)
    long = df.melt(id_vars=[time_col], value_vars=list(day_cols), var_name="day", value_name="required")
    long["slot_idx"] = long[time_col].apply(hhmm_to_slot)
    long["day_idx"] = long["day"].map(DAY_MAP)
    long = long[(long.slot_idx >= slot_min) & (long.slot_idx <= slot_max)]
    if long.empty:
        raise ValueError("No demand found in the selected slot range.")
    all_slots = list(range(int(long.slot_idx.min()), int(long.slot_idx.max()) + 1))
    demand: Dict[int, Dict[int, int]] = {d: {} for d in range(7)}
    for r in long.itertuples():
        demand[int(r.day_idx)][int(r.slot_idx)] = int(r.required)
    for d in SCHEDULED_DAYS:
        for t in all_slots:
            demand[d].setdefault(t, 0)
    return demand, all_slots


def parse_uploaded_excel(file, time_col: str, day_cols: List[str], slot_min_hhmm: str, slot_max_hhmm: str):
    """Read an Excel demand sheet whose header row may not be the first row."""
    raw = pd.read_excel(file, header=None)
    if raw.empty:
        raise ValueError("Provide data and valid weekday codes (LUN to DOM).")
    hdr_rows = raw.index[raw.apply(lambda r: any(str(v).strip().upper() == time_col.upper() for v in r), axis=1)]
    hdr = hdr_rows[0] if len(hdr_rows) else 0
    df = raw.iloc[hdr:].copy()
    df.columns = df.iloc[0].astype(str)
    df = df.iloc[1:].reset_index(drop=True)
    return demand_from_frame(df, time_col, day_cols, slot_min_hhmm, slot_max_hhmm)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _ProgressCallback(cp_model.CpSolverSolutionCallback):
    def __init__(self, on_progress: Callable[[dict], None]):
        super().__init__()
        self._on_progress = on_progress
        self._start = time.time()
        self._count = 0

    def on_solution_callback(self):
        self._count += 1
        self._on_progress({"solutions": self._count, "objective": self.ObjectiveValue(),
                           "bound": self.BestObjectiveBound(), "elapsed_s": time.time() - self._start})


def build_and_solve_model(demand: dict, all_slots: list, cfg: dict, log_placeholder=None,
                          on_progress: Optional[Callable[[dict], None]] = None):
    """Build and solve the CP-SAT roster model.

    Returns ``(status, solver, Y, WORKS, TEMPLATES)``. ``log_placeholder`` is kept for
    backwards compatibility: any non-None value prints progress to the console.
    """
    cfg = {**DEFAULT_CONFIG, **cfg}
    model = cp_model.CpModel()
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cfg["MAX_TIME_SECONDS"])
    solver.parameters.num_search_workers = int(cfg["NUM_WORKERS"])
    solver.parameters.random_seed = int(cfg["RANDOM_SEED"])

    FT = [f"FT{idx:02d}" for idx in range(1, int(cfg["N_FT_NORMAL"]) + 1)]
    PT = list(cfg["PT32_NAMES"])
    AGENTS = FT + PT
    TEMPLATES = build_templates(cfg)

    Y: Dict[Tuple[str, int, int, str], cp_model.IntVar] = {}
    WORKS: Dict[Tuple[str, int, int, str], List[int]] = {}
    if not all_slots:
        raise ValueError("No demand slots defined: cannot build the model.")

    lo, hi = min(all_slots), max(all_slots)
    brk_min, brk_max = int(cfg["FRAGMENTED_BREAK_MIN_SLOTS"]), int(cfg["FRAGMENTED_BREAK_MAX_SLOTS"])

    # Candidate shifts are identical for every agent and day: compute them once.
    candidates: List[Tuple[int, str, List[int]]] = []
    for tpl in TEMPLATES:
        if not tpl.is_fragmented:
            for s in range(lo, hi - tpl.span_len + 2):
                work = get_absolute_work_slots_continuous(s, tpl, all_slots)
                if work is not None:
                    candidates.append((s, tpl.name, work))
        else:
            for brk in range(brk_min, brk_max + 1):
                for s in range(lo, hi - (16 + brk) + 2):
                    work = list(range(s, s + 8)) + list(range(s + 8 + brk, s + 16 + brk))
                    candidates.append((s, f"{SPLIT_PREFIX}(brk={brk})", work))

    by_agent_day: Dict[Tuple[str, int], List] = defaultdict(list)
    by_agent: Dict[str, List] = defaultdict(list)
    by_day_slot: Dict[Tuple[int, int], List] = defaultdict(list)
    split_by_agent: Dict[str, List] = defaultdict(list)
    split_by_day: Dict[int, List] = defaultdict(list)
    for a in AGENTS:
        for d in SCHEDULED_DAYS:
            for s, tname, work in candidates:
                key = (a, d, s, tname)
                var = model.NewBoolVar(f"y_{a}_{d}_{s}_{tname}")
                Y[key], WORKS[key] = var, work
                by_agent_day[(a, d)].append(var)
                by_agent[a].append((var, len(work)))
                for t in work:
                    by_day_slot[(d, t)].append(var)
                if tname.startswith(SPLIT_PREFIX):
                    split_by_agent[a].append(var)
                    split_by_day[d].append(var)

    max_def = int(cfg["MAX_DEFICIT_PER_SLOT"])
    weights = list(cfg["DEFICIT_WEIGHTS"]) or [1]
    weights = (weights + [weights[-1]] * max_def)[:max_def]
    deficit_costs = [0]
    segments = {}
    for step, weight in enumerate(weights):
        segments.setdefault(weight, deficit_costs[-1] - step * weight)
        deficit_costs.append(deficit_costs[-1] + weight)
    convex = weights == sorted(weights)
    segments = list(segments.items())
    obj_terms = []
    surplus_vars = []
    for d in SCHEDULED_DAYS:
        for t in all_slots:
            lits = by_day_slot.get((d, t), [])
            need = int(demand[d].get(t, 0))
            if need == 0 and not lits:
                continue
            surplus = model.NewIntVar(0, len(lits), f"surplus_{d}_{t}")
            deficit = model.NewIntVar(0, max_def, f"deficit_{d}_{t}")
            model.Add(sum(lits) - need == surplus - deficit)
            surplus_vars.append(surplus)
            if max_def:
                cost = model.NewIntVar(min(deficit_costs), max(deficit_costs), f"cost_{d}_{t}")
                if convex:
                    for slope, intercept in segments:
                        model.Add(cost >= slope * deficit + intercept)
                else:
                    model.AddElement(deficit, deficit_costs, cost)
                obj_terms.append(cost)
    surplus_cost = int(round(float(cfg.get("SURPLUS_COST", 0.1)) * 100))
    if surplus_cost > 0:
        obj_terms += [surplus_cost * v for v in surplus_vars]

    for a in AGENTS:
        for d in SCHEDULED_DAYS:
            model.AddAtMostOne(by_agent_day[(a, d)])
        model.Add(sum(v for v, _ in by_agent[a]) <= int(cfg["MAX_WEEKLY_SHIFTS"]))
    weekly_slots = {}
    for group, hours in ((FT, cfg["FT_WEEKLY_HOURS_MAX"]), (PT, cfg["PT_WEEKLY_HOURS_MAX"])):
        for a in group:
            total = model.NewIntVar(0, int(hours) * 2, f"weekly_slots_{a}")
            model.Add(total == sum(v * n for v, n in by_agent[a]))
            weekly_slots[a] = total

    if cfg["PT32_REQUIRE_WEEKDAY_OFF"]:
        for a in PT:
            # At most one shift per day, so the day sum is already the "worked" flag.
            model.Add(sum(sum(by_agent_day[(a, d)]) for d in range(5)) <= 4)
    if cfg["PT32_SATURDAY_OFF"]:
        for a in PT:
            model.Add(sum(by_agent_day[(a, 5)]) == 0)

    if cfg["ALLOW_8H_FRAGMENTED"]:
        for a in AGENTS:
            if split_by_agent[a]:
                model.Add(sum(split_by_agent[a]) <= int(cfg["MAX_FRAGMENTED_PER_AGENT_WEEK"]))
        for d in SCHEDULED_DAYS:
            if split_by_day[d]:
                model.Add(sum(split_by_day[d]) <= int(cfg["MAX_FRAGMENTED_PER_DAY_GLOBAL"]))

    if cfg["REQUIRE_NON_FRAGMENTED_GUARD"]:
        guard_slot = hhmm_to_slot(cfg["GUARD_SLOT_HHMM"])
        for d in cfg["GUARD_DAYS_INDEXES"]:
            cover = [var for key, var in Y.items()
                     if key[1] == d and guard_slot in WORKS[key] and not key[3].startswith(SPLIT_PREFIX)]
            if cover:
                model.Add(sum(cover) >= 1)

    # Agents in the same contract group are interchangeable: order them by weekly load
    # to remove permutation symmetry, which dominates solve time with split shifts.
    if cfg.get("SYMMETRY_BREAKING", True):
        for group in (FT, PT):
            for a, b in zip(group, group[1:]):
                model.Add(weekly_slots[a] >= weekly_slots[b])

    model.Minimize(sum(obj_terms) if obj_terms else sum(Y.values()))

    callback = None
    if on_progress is not None:
        callback = _ProgressCallback(on_progress)
    elif log_placeholder is not None:
        callback = _ProgressCallback(lambda p: print(
            f"Solution #{p['solutions']} after {p['elapsed_s']:.1f}s, objective {p['objective']:.0f}"))
    status = solver.Solve(model, callback) if callback else solver.Solve(model)
    return status, solver, Y, WORKS, TEMPLATES


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def get_assignments(solver_result, Y, WORKS, days, final_solver, templates) -> pd.DataFrame:
    spans = {t.name: t.span_len for t in templates}
    rows = []
    if solver_result in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for key, var in Y.items():
            if final_solver.Value(var) != 1:
                continue
            a, d, s, tname = key
            work = sorted(WORKS[key])
            span = spans.get(tname)
            end_slot = s + span if span and not tname.startswith(SPLIT_PREFIX) else max(work) + 1
            rows.append({
                "Giorno": days[d], "day_idx": d, "Agente": a, "Turno": tname,
                "Inizio span (copertura)": slot_to_hhmm(s), "Fine span (uscita)": slot_to_hhmm(end_slot),
                "Ore lavorate": 0.5 * len(work), "work_slots": work,
            })
    df = pd.DataFrame(rows, columns=[
        "Giorno", "day_idx", "Agente", "Turno", "Inizio span (copertura)",
        "Fine span (uscita)", "Ore lavorate", "work_slots",
    ])
    return df if df.empty else df.sort_values(["day_idx", "Agente"]).reset_index(drop=True)


def get_coverage(roster_df: pd.DataFrame, demand: dict, all_slots: list) -> pd.DataFrame:
    covered = defaultdict(int)
    if not roster_df.empty:
        for r in roster_df.itertuples():
            for t in r.work_slots:
                covered[(r.day_idx, t)] += 1
    rows = []
    for d in SCHEDULED_DAYS:
        for t in all_slots:
            need = demand[d].get(t, 0)
            c = covered[(d, t)]
            diff = c - need
            rows.append({"Giorno": DAY_LIST[d], "Slot": slot_to_hhmm(t), "Domanda": need, "Coperti": c,
                         "Diff": diff, "Surplus": max(diff, 0), "Deficit": min(diff, 0)})
    return pd.DataFrame(rows)


def get_weekly_summary(roster_df: pd.DataFrame, coverage_df: pd.DataFrame) -> pd.DataFrame:
    if coverage_df.empty:
        return pd.DataFrame()
    days = DAY_LIST[:-1]
    s = coverage_df.groupby("Giorno").agg(
        Domanda_Totale=("Domanda", "sum"), Coperto_Totale=("Coperti", "sum"), Differenza=("Diff", "sum"),
        Surplus_Slots_Sum=("Surplus", "sum"), Deficit_Slots_Sum=("Deficit", "sum"),
        Numero_Surplus_Slots=("Surplus", lambda x: (x > 0).sum()),
        Numero_Deficit_Slots=("Deficit", lambda x: (x < 0).sum()),
        Balance_Slots=("Diff", lambda x: (x == 0).sum()),
    ).reindex(days)
    s["Domanda (Ore)"] = s["Domanda_Totale"] * 0.5
    s["Coperto (Ore)"] = s["Coperto_Totale"] * 0.5
    s["Max_Surplus"] = coverage_df.groupby("Giorno")["Surplus"].max().reindex(days).fillna(0).astype(int)
    s["Max_Deficit"] = coverage_df.groupby("Giorno")["Deficit"].min().reindex(days).fillna(0).astype(int)
    s["Rapporto_Diff_Domanda"] = (s["Differenza"] / s["Domanda_Totale"]).fillna(0).round(4)
    total = s.sum(numeric_only=True)
    total["Rapporto_Diff_Domanda"] = total["Differenza"] / total["Domanda_Totale"] if total["Domanda_Totale"] else 0
    total["Max_Surplus"] = s["Max_Surplus"].max()
    total["Max_Deficit"] = s["Max_Deficit"].min()
    total.name = "TOTALE (LUN-SAB)"
    s = pd.concat([s, pd.DataFrame(total).T])
    ints = ["Domanda_Totale", "Coperto_Totale", "Differenza", "Surplus_Slots_Sum", "Deficit_Slots_Sum",
            "Numero_Surplus_Slots", "Numero_Deficit_Slots", "Balance_Slots"]
    return s.fillna(0).astype({c: int for c in ints})


def get_operator_summary(roster_df: pd.DataFrame):
    if roster_df.empty:
        return pd.DataFrame()
    summary = pd.DataFrame()
    summary["Ore lavorate totali"] = roster_df.groupby("Agente")["Ore lavorate"].sum()
    summary["N° turni"] = roster_df.groupby("Agente")["Giorno"].count()
    for day in DAY_LIST[:-1]:
        summary[f"Ore {day}"] = roster_df[roster_df["Giorno"] == day].groupby("Agente")["Ore lavorate"].sum()
    cols = ["Ore lavorate totali", "N° turni"] + [f"Ore {day}" for day in DAY_LIST[:-1]]
    return summary.reindex(columns=cols).fillna(0)


def get_coverage_by_day(coverage_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out = {}
    for day in DAY_LIST[:-1]:
        df = coverage_df[coverage_df["Giorno"] == day]
        out[day] = df[["Slot", "Domanda", "Coperti", "Surplus", "Deficit"]].set_index("Slot")
    return out


def _split_break(ws: List[int]) -> Optional[Tuple[int, int]]:
    ws = sorted(ws)
    if len(ws) >= 16 and ws[8] - 1 >= ws[7] + 1:
        return ws[7] + 1, ws[8] - 1
    return None


def get_roster_matrices(roster_df: pd.DataFrame, all_slots: list) -> Dict[str, pd.DataFrame]:
    """Per day: agents x slots with 1 = working, P = lunch, S = split break."""
    if roster_df.empty:
        return {DAY_LIST[d]: pd.DataFrame() for d in SCHEDULED_DAYS}
    agents = sorted(roster_df["Agente"].unique().tolist())
    labels = [slot_to_hhmm(t) for t in all_slots]
    matrices = {}
    for d in SCHEDULED_DAYS:
        mat = pd.DataFrame(" ", index=agents, columns=labels)
        for _, row in roster_df[roster_df["day_idx"] == d].iterrows():
            ws = sorted(row["work_slots"])
            for t in ws:
                if slot_to_hhmm(t) in mat.columns:
                    mat.at[row["Agente"], slot_to_hhmm(t)] = 1
            turno = str(row["Turno"])
            gap = None
            mark = ""
            if turno.startswith("8h+L@"):
                l0, l1 = turno.split("@", 1)[1].split("-")
                gap, mark = (hhmm_to_slot(l0), hhmm_to_slot(l1) - 1), "P"
            elif turno.startswith(SPLIT_PREFIX):
                gap, mark = _split_break(ws), "S"
            if gap:
                for t in range(gap[0], gap[1] + 1):
                    if slot_to_hhmm(t) in mat.columns:
                        mat.at[row["Agente"], slot_to_hhmm(t)] = mark
        matrices[DAY_LIST[d]] = mat
    return matrices


def get_operator_day_detail(roster_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Agente", "Giorno", "Tipo turno", "Ore lavorate", "Ingresso", "Uscita",
            "Pausa pranzo (da)", "Pausa pranzo (a)", "Pausa spezzato (da)", "Pausa spezzato (a)"]
    if roster_df.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for a in sorted(roster_df["Agente"].unique()):
        for day in DAY_LIST[:-1]:
            hit = roster_df[(roster_df["Agente"] == a) & (roster_df["Giorno"] == day)]
            if hit.empty:
                rows.append(dict(zip(cols, [a, day, "OFF", 0, "", "", "", "", "", ""])))
                continue
            r = hit.iloc[0]
            turno, ws = str(r["Turno"]), sorted(r["work_slots"])
            lunch = turno.split("@", 1)[1].split("-") if turno.startswith("8h+L@") else ["", ""]
            gap = _split_break(ws) if turno.startswith(SPLIT_PREFIX) else None
            split = (slot_to_hhmm(gap[0]), slot_to_hhmm(gap[1] + 1)) if gap else ("", "")
            rows.append(dict(zip(cols, [a, day, turno, r["Ore lavorate"], slot_to_hhmm(min(ws)),
                                        r["Fine span (uscita)"], lunch[0].strip(), lunch[1].strip(), *split])))
    return pd.DataFrame(rows)


def export_excel(dfs: dict, base_name: str = "Report_Turnistica_Ottimale") -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as w:
        for sheet_name, df in dfs.items():
            safe = "".join(ch if ch not in '[]:*?/\\' else " " for ch in sheet_name).strip()[:31]
            if df.empty:
                df = pd.DataFrame(["Nessun dato"], columns=["Info"])
            elif df.index.name in ("Giorno", "Agente", "Slot"):
                df = df.reset_index()
            df.to_excel(w, sheet_name=safe, index=False)
    return output.getvalue()


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

@dataclass
class ScheduleResult:
    status: str
    wall_time_s: float
    objective: Optional[float]
    best_bound: Optional[float]
    roster: pd.DataFrame
    coverage: pd.DataFrame
    weekly_summary: pd.DataFrame
    operator_summary: pd.DataFrame
    operator_day_detail: pd.DataFrame
    matrices: Dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return self.status in ("OPTIMAL", "FEASIBLE")


def solve_schedule(demand: dict, all_slots: list, cfg: dict,
                   on_progress: Optional[Callable[[dict], None]] = None) -> ScheduleResult:
    status, solver, Y, WORKS, templates = build_and_solve_model(demand, all_slots, cfg, on_progress=on_progress)
    name = solver.StatusName(status)
    solved = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    roster = get_assignments(status, Y, WORKS, DAY_LIST, solver, templates)
    coverage = get_coverage(roster, demand, all_slots)
    return ScheduleResult(
        status=name, wall_time_s=solver.WallTime(),
        objective=solver.ObjectiveValue() if solved else None,
        best_bound=solver.BestObjectiveBound() if solved else None,
        roster=roster, coverage=coverage,
        weekly_summary=get_weekly_summary(roster, coverage),
        operator_summary=get_operator_summary(roster),
        operator_day_detail=get_operator_day_detail(roster),
        matrices=get_roster_matrices(roster, all_slots),
    )
