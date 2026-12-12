"""
Modulo avanzato Erlang C Inbound con Auto-detection intervalli e Diagnostica Completa
=====================================================================================

FUNZIONALITÀ:
- Auto-detection intervalli temporali dal file input (5, 15, 30 min)
- Calcolo Erlang C Inbound con parametri scientificamente rigorosi
- Diagnostica completa con suggerimenti di ottimizzazione
- Analisi sensitività su AHT, Volume, Service Level
- Metriche di performance dettagliate
"""

import numpy as np
import pandas as pd
from modules.capacity_sizing_engine import erlang_c, find_min_agents_for_sl, service_level as achieved_sl
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


@dataclass
class SlotInterval:
    """Rappresenta un intervallo temporale rilevato"""
    minutes: int
    label: str
    periods_per_day: int


class TimeSlotDetector:
    """Rileva automaticamente gli intervalli temporali dal file input"""
    
    @staticmethod
    def detect_slot_interval(df: pd.DataFrame, time_column: str = 'SLOT ORARIO') -> SlotInterval:
        """
        Rileva l'intervallo temporale dagli slot orari
        
        Args:
            df: DataFrame con colonna time_column
            time_column: Nome della colonna con gli orari
            
        Returns:
            SlotInterval con intervallo rilevato, 30 minuti di default
        """
        # Valida intervalli comuni
        valid_intervals = {
            5: SlotInterval(5, "5 minuti", 288),
            15: SlotInterval(15, "15 minuti", 96),
            30: SlotInterval(30, "30 minuti", 48),
            60: SlotInterval(60, "1 ora", 24),
        }
        
        # Default: 30 minuti
        default_interval = valid_intervals[30]
        
        try:
            if time_column not in df.columns:
                return default_interval
            
            times = pd.to_datetime(df[time_column].astype(str), format='mixed', errors='coerce')
            times = times.dropna().sort_values()
            
            if len(times) < 2:
                return default_interval
            
            # Calcola le differenze tra orari consecutivi
            diffs = times.diff().dt.total_seconds() / 60
            diffs = diffs[diffs > 0]  # Rimuove i NaN e i 0
            
            if len(diffs) == 0:
                return default_interval
            
            # Prende l'intervallo più frequente
            interval_minutes = int(diffs.mode().iloc[0])
            
            # Trova l'intervallo più vicino
            closest = min(valid_intervals.keys(), key=lambda x: abs(x - interval_minutes))
            
            return valid_intervals[closest]
        
        except Exception:
            # In caso di qualsiasi errore, ritorna il default
            return default_interval


class ErlangCInboundCalculator:
    """Calcolatore Erlang C per sistemi Inbound"""
    
    def __init__(self):
        self.max_iterations = 1000
        self.tolerance = 1e-12
    
    def calculate_traffic_intensity(self, arrival_rate: float, aht_seconds: float) -> float:
        """
        Calcola l'intensità di traffico in Erlang (A)
        
        A = (λ × AHT) / 3600
        dove λ = chiamate/ora, AHT = secondi
        """
        return (arrival_rate * aht_seconds) / 3600
    
    def erlang_c_formula(self, traffic_intensity: float, agents: int) -> float:
        return erlang_c(traffic_intensity, agents)

    def calculate_agents_needed(self, 
                               arrival_rate: float,
                               aht_seconds: float,
                               service_level: float = 0.80,
                               answer_time_seconds: float = 20,
                               max_occupancy: float = 0.85,
                               shrinkage: float = 0.25) -> Dict[str, float]:
        """
        Calcola il numero di agenti necessari per raggiungere SL target
        
        Args:
            arrival_rate: Chiamate per ora
            aht_seconds: Average Handle Time in secondi
            service_level: Target SL (es. 0.80 per 80%)
            answer_time_seconds: Tempo di risposta SL (default 20s)
            max_occupancy: Occupancy massima consentita (default 85%)
            shrinkage: Shrinkage (es. 0.25 per 25% - pausa, formazione, etc.)
            
        Returns:
            Dict con agenti necessari, occupancy, SL raggiunto, etc.
        """
        A = self.calculate_traffic_intensity(arrival_rate, aht_seconds)
        
        if not 0 <= shrinkage < 1:
            raise ValueError("Shrinkage must be in [0, 1)")
        agents_base = find_min_agents_for_sl(A, aht_seconds, service_level * 100,
                                             answer_time_seconds, max_occupancy * 100)
        agents_final = int(np.ceil(agents_base / (1 - shrinkage)))
        occupancy_actual = A / agents_base if agents_base else 0
        pw = erlang_c(A, agents_base)
        sl_achieved = achieved_sl(A, agents_base, answer_time_seconds, aht_seconds)

        return {
            'agents_needed_base': agents_base,
            'agents_needed_final': agents_final,
            'traffic_intensity_erlang': A,
            'occupancy_actual': occupancy_actual,
            'pw_erlang_c': pw,
            'service_level_achieved': sl_achieved,
            'shrinkage_applied': shrinkage,
        }
    

class ErlangInboundDiagnostic:
    """Diagnostica completa per Erlang Inbound"""
    
    def __init__(self, calculator: ErlangCInboundCalculator):
        self.calc = calculator
    
    def generate_full_report(self, 
                            df: pd.DataFrame,
                            slot_column: str = 'SLOT ORARIO',
                            day_columns: List[str] = None,
                            aht_seconds: float = 300,
                            service_level: float = 0.80,
                            answer_time_seconds: float = 20,
                            max_occupancy: float = 0.85,
                            shrinkage: float = 0.25) -> Dict[str, Any]:
        """Genera report completo di diagnostica"""
        
        if df.empty or slot_column not in df or (day_columns and not set(day_columns) <= set(df)):
            return {"error": "Check slot and day columns and provide at least one row."}
        # Detect slot interval
        detector = TimeSlotDetector()
        slot_interval = detector.detect_slot_interval(df, slot_column)
        
        if not slot_interval:
            return {'error': 'Impossibile rilevare intervallo temporale'}
        
        # Processa dati per giorno
        if day_columns is None:
            day_columns = [col for col in df.columns if col not in [slot_column, '', ' ']]
        
        # Calcola per ogni giorno
        results_by_day = {}
        all_results = []
        
        for day in day_columns:
            if day not in df.columns:
                continue
            
            day_results = self._calculate_day_results(
                df, slot_column, day,
                aht_seconds, service_level, answer_time_seconds, 
                max_occupancy, shrinkage, slot_interval.minutes
            )
            
            results_by_day[day] = day_results
            all_results.extend(day_results)
        
        # Aggrega risultati
        if not all_results:
            return {"error": "No valid positive volumes found"}
        results_df = pd.DataFrame(all_results)
        
        return {
            'slot_interval': slot_interval,
            'results_by_day': results_by_day,
            'results_df': results_df,
            'summary': self._calculate_summary(results_df, day_columns),
            'diagnostics': self._generate_diagnostics(results_df, aht_seconds, service_level),
            'suggestions': self._generate_suggestions(results_df, aht_seconds)
        }
    
    def _calculate_day_results(self, df: pd.DataFrame, slot_col: str, day_col: str,
                              aht_s: float, sl: float, answer_time_s: float,
                              max_occ: float, shrinkage: float, minutes: int) -> List[Dict]:
        """Calcola risultati per un giorno specifico"""
        results = []
        
        for idx, row in df.iterrows():
            try:
                slot = str(row[slot_col]).strip()
                volume = float(row[day_col]) if pd.notna(row[day_col]) else 0
                
                if volume <= 0:
                    continue
                
                # Calcola arrival rate (volume per slot)
                arrival_rate = volume * 60 / minutes
                
                # Calcola con Erlang C
                calc_result = self.calc.calculate_agents_needed(
                    arrival_rate, aht_s, sl, answer_time_s, max_occ, shrinkage
                )
                
                results.append({
                    'Time Slot': slot,
                    'Day': day_col,
                    'Calls': volume,
                    'Agents Base': calc_result['agents_needed_base'],
                    'Agents Final': calc_result['agents_needed_final'],
                    'Traffic Erlang': calc_result['traffic_intensity_erlang'],
                    'Occupancy': calc_result['occupancy_actual'],
                    'PW (Erlang C)': calc_result['pw_erlang_c'],
                    'SL Achieved': calc_result['service_level_achieved'],
                })
            except Exception as e:
                continue
        
        return results
    
    def _calculate_summary(self, results_df: pd.DataFrame, days: List[str]) -> Dict[str, Any]:
        """Calcola riassunto aggregato"""
        # Default values se dataframe vuoto
        if results_df.empty:
            return {
                'total_calls': 0,
                'avg_calls_per_slot': 0,
                'peak_calls_slot': 0,
                'avg_agents_needed': 0,
                'max_agents_needed': 0,
                'avg_occupancy': 0,
                'avg_service_level': 0,
                'total_days': len(days),
                'total_slots': 0,
            }
        
        return {
            'total_calls': results_df['Calls'].sum(),
            'avg_calls_per_slot': results_df['Calls'].mean(),
            'peak_calls_slot': results_df['Calls'].max(),
            'avg_agents_needed': results_df['Agents Final'].mean(),
            'max_agents_needed': results_df['Agents Final'].max(),
            'avg_occupancy': results_df['Occupancy'].mean(),
            'avg_service_level': results_df['SL Achieved'].mean(),
            'total_days': len(days),
            'total_slots': len(results_df),
        }
    
    def _generate_diagnostics(self, results_df: pd.DataFrame, aht: float, sl: float) -> Dict[str, str]:
        """Genera diagnostica dettagliata"""
        diagnostics = {}
        
        if results_df.empty:
            return diagnostics
        
        # Check occupancy
        avg_occ = results_df['Occupancy'].mean()
        if avg_occ > 0.9:
            diagnostics['occupancy'] = "ALTA: Occupancy media > 90%. Rischio di decadimento SL."
        elif avg_occ > 0.80:
            diagnostics['occupancy'] = "BUONA: Occupancy al livello ottimale (80-90%)"
        else:
            diagnostics['occupancy'] = "BASSA: Occupancy < 80%. Possibilità di ottimizzare staffing"
        
        # Check Service Level
        avg_sl = results_df['SL Achieved'].mean()
        if avg_sl < 0.75:
            diagnostics['service_level'] = f"CRITICO: SL medio {avg_sl:.1%} al di sotto del target"
        elif avg_sl < 0.85:
            diagnostics['service_level'] = f"SOTTOTARGET: SL medio {avg_sl:.1%}"
        else:
            diagnostics['service_level'] = f"ON TARGET: SL medio {avg_sl:.1%}"
        
        # Check load distribution
        cv = results_df['Calls'].std() / results_df['Calls'].mean() if results_df['Calls'].mean() > 0 else 0
        if cv > 1.0:
            diagnostics['load_distribution'] = "VARIABILITÀ ALTA: Distribuzione carico molto irregolare"
        else:
            diagnostics['load_distribution'] = "DISTRIBUZIONE EQUILIBRATA"
        
        return diagnostics
    
    def _generate_suggestions(self, results_df: pd.DataFrame, aht: float) -> List[str]:
        """Genera suggerimenti per ottimizzazione"""
        suggestions = []
        
        if results_df.empty:
            return suggestions
        
        # Analizza picchi
        top_10_pct = results_df['Calls'].quantile(0.90)
        peak_slots = results_df[results_df['Calls'] > top_10_pct]
        
        if len(peak_slots) > 0:
            avg_agents_peak = peak_slots['Agents Final'].mean()
            avg_agents_all = results_df['Agents Final'].mean()
            if avg_agents_peak > avg_agents_all * 1.3:
                suggestions.append(
                    f"**Picchi significativi**: Gli slot di picco richiedono {avg_agents_peak:.0f} agenti vs media {avg_agents_all:.0f}. "
                    f"Considera scheduling flessibile o part-time per coprire i picchi."
                )
        
        # Analizza underutilization
        low_occupancy = results_df[results_df['Occupancy'] < 0.6]
        if len(low_occupancy) > len(results_df) * 0.2:
            suggestions.append(
                f"**Bassa utilization**: {len(low_occupancy)} slot ({len(low_occupancy)/len(results_df)*100:.0f}%) con occupancy < 60%. "
                f"Valuta se consolidare slot o spostare lavoro ad altre fasce."
            )
        
        # Raccomandazioni AHT
        if aht > 400:
            suggestions.append(
                f"⏱**AHT elevato ({aht/60:.1f} min)**: Analizza i driver di durata. "
                f"Una riduzione del 10% comporterebbe {results_df['Agents Final'].sum() * 0.09:.0f} meno agenti necessari."
            )
        
        # Check SL performance
        sl_fail = results_df[results_df['SL Achieved'] < 0.80]
        if len(sl_fail) > 0:
            suggestions.append(
                f"**SL sottotarget**: {len(sl_fail)} slot non raggiungono 80% SL. "
                f"Necessari {sl_fail['Agents Final'].sum() - sl_fail['Agents Base'].sum():.0f} agenti aggiuntivi per raggiungere il target."
            )
        
        return suggestions


# Funzioni di interfaccia pubblica

def detect_input_interval(df: pd.DataFrame, time_column: str = 'SLOT ORARIO') -> SlotInterval:
    """
    Rileva l'intervallo temporale dal file input, con default 30 minuti
    
    Usage:
        interval = detect_input_interval(df)
        st.info(f"Intervallo rilevato: {interval.label} ({interval.minutes} min)")
    """
    detector = TimeSlotDetector()
    return detector.detect_slot_interval(df, time_column)


def calculate_erlang_inbound_capacity(
    df: pd.DataFrame,
    slot_column: str = 'SLOT ORARIO',
    day_columns: List[str] = None,
    aht_seconds: float = 300,
    service_level: float = 0.80,
    answer_time_seconds: float = 20,
    max_occupancy: float = 0.85,
    shrinkage: float = 0.25
) -> Dict[str, Any]:
    """
    Calcolo completo Erlang C Inbound con diagnostica
    
    Args:
        df: DataFrame con slot orari e volumi per giorno
        slot_column: Nome colonna con orari
        day_columns: Liste giorni (lunedì, martedì, etc.)
        aht_seconds: Average Handle Time in secondi
        service_level: Target SL (0.80 = 80%)
        answer_time_seconds: Tempo risposta per SL
        max_occupancy: Occupancy massima consigliata
        shrinkage: Shrinkage (assenze, pause, etc.)
    
    Returns:
        Dict con risultati completi e diagnostica
    """
    calc = ErlangCInboundCalculator()
    diagnostic = ErlangInboundDiagnostic(calc)
    
    return diagnostic.generate_full_report(
        df, slot_column, day_columns,
        aht_seconds, service_level, answer_time_seconds,
        max_occupancy, shrinkage
    )
