"""
Motore di calcolo per Capacity Sizing.
Gestisce:
- Lettura e preparazione dati da volumi
- Modelli: Formula Deterministica, Erlang C (SL target), Erlang C (ASA target)
- Calcolo operatori per slot
- Aggregazione FTE con shrinkage
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum


class CapacityModel(Enum):
    """Enum per i modelli di capacity disponibili."""
    DETERMINISTIC = "Formula deterministica semplice"
    ERLANG_SL = "Erlang C – target SL"
    ERLANG_ASA = "Erlang C – target ASA"


@dataclass
class QueueConfig:
    """Configurazione per singola coda."""
    name: str
    growth_factor: float  # 0.0 = 0%, 0.1 = 10%
    aht_sec: float  # Average Handling Time in seconds
    acw_sec: float  # After Call Work in seconds


@dataclass
class ErlangParams:
    """Parametri globali per Erlang C."""
    sl_target_pct: float  # es. 80
    sl_threshold_sec: float  # es. 20
    occupancy_max_pct: float  # es. 85
    asa_target_sec: Optional[float] = None  # per ASA target
    auto_search_enabled: bool = True


@dataclass
class DeterministicParams:
    """Parametri per formula deterministica."""
    occupancy_target_pct: float  # es. 80
    safety_factor_pct: float  # es. 10


@dataclass
class FTEParams:
    """Parametri FTE e produttività."""
    daily_hours_per_fte: float  # es. 8
    working_days_per_week: float  # es. 5
    shrinkage_pct: float  # es. 20 (total shrinkage in %)


# ============================================================================
# Funzioni Erlang C
# ============================================================================

def erlang_b(intensity: float, agents: int) -> float:
    """
    Calcola Erlang B (perdita di chiamate).
    
    intensity: carico offerto (Erlang) = λ * AHT / 3600
    agents: numero di agenti
    
    Returns: frazione di chiamate perse (0-1)
    """
    if not np.isfinite(intensity) or intensity < 0 or agents < 0:
        raise ValueError("Invalid traffic or staffing")
    blocking = 1.0
    for n in range(1, agents + 1):
        traffic = intensity * blocking
        blocking = traffic / (n + traffic)
    return blocking


def erlang_c(intensity: float, agents: int) -> float:
    """
    Calcola Erlang C (probabilità di attesa).
    
    intensity: carico offerto (Erlang)
    agents: numero di agenti
    
    Returns: probabilità che una chiamata debba attendere (0-1)
    """
    if intensity == 0:
        return 0.0
    if agents <= intensity:
        return 1.0
    
    erlang_b_val = erlang_b(intensity, agents)
    denom = erlang_b_val + (1 - erlang_b_val) * (1 - intensity / agents)
    
    if denom == 0:
        return 1.0
    return erlang_b_val / denom


def service_level(intensity: float, agents: int, threshold_sec: float, aht_sec: float) -> float:
    """
    Calcola Service Level: % di chiamate risposte entro threshold_sec.
    
    intensity: carico offerto (Erlang)
    agents: numero di agenti
    threshold_sec: tempo soglia SL
    aht_sec: tempo medio di gestione (AHT)
    
    Returns: SL in frazione (0-1)
    """
    pw = erlang_c(intensity, agents)
    
    if aht_sec <= 0:
        return 1.0
    
    # Fattore di exponential decay per attesa
    k = (agents - intensity) / aht_sec
    if intensity == 0:
        return 1.0
    if k <= 0:
        return 0.0
    
    sl_frac = 1 - pw * np.exp(-k * threshold_sec)
    return max(0.0, min(1.0, sl_frac))


def average_speed_answer(intensity: float, agents: int, aht_sec: float) -> float:
    """
    Calcola Average Speed to Answer (ASA).
    
    intensity: carico offerto (Erlang)
    agents: numero di agenti
    aht_sec: tempo medio di gestione
    
    Returns: ASA in secondi
    """
    pw = erlang_c(intensity, agents)
    
    if intensity == 0:
        return 0.0
    if agents <= intensity or aht_sec <= 0:
        return float('inf')
    
    # ASA = (Pw * AHT) / (N - intensity)
    asa = (pw * aht_sec) / (agents - intensity)
    return max(0.0, asa)


def find_min_agents_for_sl(
    intensity: float,
    aht_sec: float,
    sl_target_pct: float,
    threshold_sec: float,
    occupancy_max_pct: float,
    max_search: int = 500
) -> int:
    """
    Trova il numero minimo di agenti per raggiungere SL target e occupancy max.
    
    Returns: numero di agenti, raises ValueError if infeasible
    """
    sl_target_frac = sl_target_pct / 100.0
    occupancy_max_frac = occupancy_max_pct / 100.0
    
    if intensity == 0:
        return 0
    if not 0 < occupancy_max_frac <= 1 or not np.isfinite(intensity) or intensity < 0 or aht_sec <= 0:
        raise ValueError("Invalid occupancy, traffic or handling time")
    start = max(int(intensity) + 1, int(np.ceil(intensity / occupancy_max_frac)))
    for n in range(start, start + max_search):
        occupancy = intensity / n
        if occupancy > occupancy_max_frac:
            continue
        
        sl = service_level(intensity, n, threshold_sec, aht_sec)
        if sl >= sl_target_frac:
            return n
    
    raise ValueError("Staffing target not reached within search limit")


def find_min_agents_for_asa(
    intensity: float,
    aht_sec: float,
    asa_target_sec: float,
    occupancy_max_pct: float,
    max_search: int = 500
) -> int:
    """
    Trova il numero minimo di agenti per raggiungere ASA target e occupancy max.
    
    Returns: numero di agenti, raises ValueError if infeasible
    """
    occupancy_max_frac = occupancy_max_pct / 100.0
    
    if intensity == 0:
        return 0
    if not 0 < occupancy_max_frac <= 1 or not np.isfinite(intensity) or intensity < 0 or aht_sec <= 0:
        raise ValueError("Invalid occupancy, traffic or handling time")
    start = max(int(intensity) + 1, int(np.ceil(intensity / occupancy_max_frac)))
    for n in range(start, start + max_search):
        occupancy = intensity / n
        if occupancy > occupancy_max_frac:
            continue
        
        asa = average_speed_answer(intensity, n, aht_sec)
        if asa <= asa_target_sec:
            return n
    
    raise ValueError("Staffing target not reached within search limit")


# ============================================================================
# Preparazione dati e calcoli di capacity
# ============================================================================

class CapacitySizingEngine:
    """Motore centrale per calcolo capacity sizing."""
    
    def __init__(
        self,
        volumes_df: pd.DataFrame,
        queues_config: Dict[str, QueueConfig],
        model: CapacityModel,
        calc_level: str = "per_coda",  # "per_coda" o "aggregated"
    ):
        """
        Inizializza il motore.
        
        volumes_df: DataFrame con colonne [slot_time, queue_name, day, volume]
        queues_config: dict {queue_name -> QueueConfig}
        model: CapacityModel enum
        calc_level: "per_coda" o "aggregated"
        """
        self.volumes_df = volumes_df.copy()
        self.queues_config = queues_config
        self.model = model
        self.calc_level = calc_level
    
    def apply_growth(self) -> pd.DataFrame:
        """
        Applica fattore di crescita ai volumi per coda.
        
        Returns: DataFrame con volumi post-crescita
        """
        df = self.volumes_df.copy()
        
        for queue_name, config in self.queues_config.items():
            mask = df['queue_name'] == queue_name
            df.loc[mask, 'volume'] = df.loc[mask, 'volume'] * (1 + config.growth_factor)
        
        return df
    
    def calculate_arrival_rate(self, df: pd.DataFrame, slot_duration_min: float = 30) -> pd.DataFrame:
        """
        Calcola tasso di arrivo λ (chiamate/ora) per slot.
        
        slot_duration_min: durata dello slot in minuti (default 30)
        
        Returns: DataFrame con colonna 'lambda_per_hour' aggiunta
        """
        df = df.copy()
        slot_duration_hours = slot_duration_min / 60.0
        df['lambda_per_hour'] = df['volume'] / slot_duration_hours
        return df
    
    def aggregate_queues(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Se calc_level == "aggregated", aggrega volumi per slot.
        Calcola AHT pooled come media ponderata.
        
        Returns: DataFrame aggregato
        """
        if self.calc_level != "aggregated":
            return df
        
        # Aggrega per slot_time e day
        grouped = df.groupby(['slot_time', 'day']).agg({
            'volume': 'sum',
            'lambda_per_hour': 'sum'
        }).reset_index()
        
        # Calcola AHT pooled come media ponderata
        aht_weighted = (
            df.groupby(['slot_time', 'day']).apply(
                lambda x: (x['volume'] * x['aht_eff']).sum() / x['volume'].sum() if x['volume'].sum() else x['aht_eff'].mean()
            )
        ).reset_index(name='aht_eff')
        
        grouped = grouped.merge(aht_weighted, on=['slot_time', 'day'], how='left')
        grouped['queue_name'] = 'POOL'
        
        return grouped
    
    def calculate_capacity_deterministic(
        self,
        df: pd.DataFrame,
        params: DeterministicParams
    ) -> pd.DataFrame:
        """
        Calcola N agenti con formula deterministica.
        
        N = λ * AHT_eff / (3600 * occupancy_target) * (1 + safety_factor)
        """
        df = df.copy()
        occupancy_target_frac = params.occupancy_target_pct / 100.0
        safety_mult = 1 + params.safety_factor_pct / 100.0
        
        # λ in chiamate/ora, AHT in secondi
        df['intensity'] = df['lambda_per_hour'] * df['aht_eff'] / 3600.0
        df['agents_required'] = (
            df['lambda_per_hour'] * df['aht_eff'] / (3600.0 * occupancy_target_frac)
        ) * safety_mult
        df['agents_required'] = np.ceil(df['agents_required']).astype(int)
        df['occupancy'] = df['intensity'] / df['agents_required'].clip(lower=1)
        
        return df
    
    def calculate_capacity_erlang_sl(
        self,
        df: pd.DataFrame,
        params: ErlangParams
    ) -> pd.DataFrame:
        """
        Calcola N agenti con Erlang C target SL.
        """
        df = df.copy()
        df['intensity'] = df['lambda_per_hour'] * df['aht_eff'] / 3600.0
        
        agents_list = []
        for _, row in df.iterrows():
            intensity = row['intensity']
            aht = row['aht_eff']
            
            if intensity <= 0:
                agents_list.append(0)
            else:
                n = find_min_agents_for_sl(
                    intensity, aht,
                    params.sl_target_pct, params.sl_threshold_sec,
                    params.occupancy_max_pct
                )
                agents_list.append(n)
        
        df['agents_required'] = agents_list
        df['agents_required'] = df['agents_required'].astype(int)
        df['occupancy'] = df['intensity'] / df['agents_required'].clip(lower=1)
        
        # Calcola SL effettivo
        df['sl_actual'] = df.apply(
            lambda row: service_level(
                row['intensity'], row['agents_required'],
                params.sl_threshold_sec, row['aht_eff']
            ) * 100,
            axis=1
        )
        
        return df
    
    def calculate_capacity_erlang_asa(
        self,
        df: pd.DataFrame,
        params: ErlangParams
    ) -> pd.DataFrame:
        """
        Calcola N agenti con Erlang C target ASA.
        """
        if params.asa_target_sec is None:
            raise ValueError("ASA target non specificato per modello Erlang ASA")
        
        df = df.copy()
        df['intensity'] = df['lambda_per_hour'] * df['aht_eff'] / 3600.0
        
        agents_list = []
        for _, row in df.iterrows():
            intensity = row['intensity']
            aht = row['aht_eff']
            
            if intensity <= 0:
                agents_list.append(0)
            else:
                n = find_min_agents_for_asa(
                    intensity, aht,
                    params.asa_target_sec,
                    params.occupancy_max_pct
                )
                agents_list.append(n)
        
        df['agents_required'] = agents_list
        df['agents_required'] = df['agents_required'].astype(int)
        df['occupancy'] = df['intensity'] / df['agents_required'].clip(lower=1)
        
        # Calcola ASA effettivo
        df['asa_actual'] = df.apply(
            lambda row: average_speed_answer(
                row['intensity'], row['agents_required'], row['aht_eff']
            ),
            axis=1
        )
        
        return df
    
    def calculate_capacity(
        self,
        deterministic_params: Optional[DeterministicParams] = None,
        erlang_params: Optional[ErlangParams] = None,
        slot_duration_min: float = 30,
        patience_sec: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Calcola capacity sizing in base al modello selezionato.
        """
        # Applica crescita
        df = self.volumes_df.copy()
        
        # Calcola λ
        if df.empty or slot_duration_min <= 0 or not {"queue_name", "volume", "slot_time", "day"} <= set(df):
            raise ValueError("Provide non-empty queue, slot, day and volume data")
        df = self.apply_growth()
        df["aht_eff"] = df.queue_name.map({k: v.aht_sec + v.acw_sec for k, v in self.queues_config.items()})
        if not np.isfinite(df[["volume", "aht_eff"]]).all().all() or (df.volume < 0).any() or (df.aht_eff <= 0).any():
            raise ValueError("Check queue settings, handling times and volumes")
        df = self.calculate_arrival_rate(df, slot_duration_min)
        
        # Aggrega se necessario
        df = self.aggregate_queues(df)
        
        # Calcola N secondo modello
        if patience_sec is not None:
            from modules.erlang_module import ErlangCalculator
            if patience_sec <= 0 or erlang_params is None or self.model != CapacityModel.ERLANG_SL:
                raise ValueError("Erlang A requires positive patience and a service level target")
            calculator = ErlangCalculator()
            df["intensity"] = df.lambda_per_hour * df.aht_eff / 3600
            rows = [calculator.erlang_a_agents(row.lambda_per_hour, row.aht_eff, patience_sec,
                    erlang_params.sl_target_pct / 100, erlang_params.sl_threshold_sec,
                    erlang_params.occupancy_max_pct / 100) for row in df.itertuples()]
            df[["agents_required", "sl_actual", "occupancy", "asa_actual", "abandonment_pct"]] = pd.DataFrame(rows, index=df.index)
            df[["sl_actual", "abandonment_pct"]] *= 100
            return df
        if self.model == CapacityModel.DETERMINISTIC:
            if deterministic_params is None:
                raise ValueError("DeterministicParams required for DETERMINISTIC model")
            df = self.calculate_capacity_deterministic(df, deterministic_params)
        
        elif self.model == CapacityModel.ERLANG_SL:
            if erlang_params is None:
                raise ValueError("ErlangParams required for ERLANG_SL model")
            df = self.calculate_capacity_erlang_sl(df, erlang_params)
        
        elif self.model == CapacityModel.ERLANG_ASA:
            if erlang_params is None:
                raise ValueError("ErlangParams required for ERLANG_ASA model")
            df = self.calculate_capacity_erlang_asa(df, erlang_params)
        
        return df
    
    @staticmethod
    def calculate_fte(
        capacity_results: pd.DataFrame,
        fte_params: FTEParams,
        slot_duration_min: float = 30
    ) -> Dict[str, Any]:
        """
        Aggrega operatori per slot → ore totali → FTE con shrinkage.
        
        Returns: dict con totali e breakdown per coda
        """
        slot_duration_hours = slot_duration_min / 60.0
        
        # Ore totali per coda/slot
        capacity_results = capacity_results.copy()
        capacity_results['hours_per_slot'] = (
            capacity_results['agents_required'] * slot_duration_hours
        )
        
        # Ore totali per coda
        total_hours_per_queue = (
            capacity_results.groupby('queue_name')['hours_per_slot'].sum()
        )
        
        # Ore totali globali (settimana)
        total_hours_per_week = total_hours_per_queue.sum()
        
        # Ore disponibili per FTE
        fte_available_hours_per_week = (
            fte_params.daily_hours_per_fte * fte_params.working_days_per_week
        )
        
        # Shrinkage
        shrinkage_frac = fte_params.shrinkage_pct / 100.0
        fte_productive_hours_per_week = fte_available_hours_per_week * (1 - shrinkage_frac)
        
        # FTE richiesti
        total_fte_required = total_hours_per_week / fte_productive_hours_per_week if fte_productive_hours_per_week > 0 else 0
        fte_per_queue = total_hours_per_queue / fte_productive_hours_per_week if fte_productive_hours_per_week > 0 else pd.Series(0)
        
        return {
            'total_hours_per_week': total_hours_per_week,
            'total_fte_required': total_fte_required,
            'fte_per_queue': fte_per_queue.to_dict(),
            'fte_productive_hours_per_week': fte_productive_hours_per_week,
            'total_hours_per_queue': total_hours_per_queue.to_dict(),
            'shrinkage_pct': fte_params.shrinkage_pct,
        }
