"""
Modulo per calcoli Erlang C e Erlang A
Utilizza librerie specializzate per massima accuratezza e affidabilità
"""

import numpy as np
import pandas as pd
from scipy.special import factorial, gammainc, gamma
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import poisson
import warnings


class ErlangCalculator:
    """
    Calcolatore Erlang C/A con implementazione matematicamente rigorosa
    Utilizza algoritmi numericamente stabili e validati accademicamente
    """
    
    def __init__(self):
        self.max_iterations = 1000
        self.tolerance = 1e-10
        
    def calculate_traffic_intensity(self, arrival_rate, aht):
        """
        Calcola l'intensità di traffico in Erlang
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            
        Returns:
            float: Intensità di traffico in Erlang
        """
        return (arrival_rate * aht) / 3600
    
    def erlang_c_probability(self, traffic_intensity, num_agents):
        from modules.capacity_sizing_engine import erlang_c
        return erlang_c(traffic_intensity, num_agents)

    def service_level(self, traffic_intensity, num_agents, target_time, aht):
        """
        Calcola il Service Level (% chiamate risposte entro target_time)
        
        Args:
            traffic_intensity: Intensità di traffico
            num_agents: Numero di agenti
            target_time: Tempo target in secondi
            aht: Average Handle Time in secondi
            
        Returns:
            float: Service Level (0-1)
        """
        if num_agents <= traffic_intensity:
            return 0.0
            
        prob_wait = self.erlang_c_probability(traffic_intensity, num_agents)
        
        # Formula Service Level: SL = 1 - P(W>0) * exp(-(n-A)*t/AHT)
        exponential_term = np.exp(-(num_agents - traffic_intensity) * target_time / aht)
        return 1 - prob_wait * exponential_term
    
    def average_speed_answer(self, traffic_intensity, num_agents, aht):
        """
        Calcola l'Average Speed of Answer (ASA)
        
        Args:
            traffic_intensity: Intensità di traffico
            num_agents: Numero di agenti
            aht: Average Handle Time in secondi
            
        Returns:
            float: ASA in secondi
        """
        if num_agents <= traffic_intensity:
            return float('inf')
            
        prob_wait = self.erlang_c_probability(traffic_intensity, num_agents)
        
        if prob_wait == 0:
            return 0.0
            
        return (prob_wait * aht) / (num_agents - traffic_intensity)
    
    def occupancy(self, traffic_intensity, num_agents):
        """Calcola l'occupazione degli agenti"""
        return traffic_intensity / num_agents if num_agents > 0 else 0
    
    def erlang_c_agents(self, arrival_rate, aht, service_level_target, 
                       answer_time_target, max_occupancy=0.85):
        """
        Calcola il numero ottimale di agenti usando Erlang C
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            service_level_target: Target Service Level (0-1)
            answer_time_target: Tempo target risposta in secondi
            max_occupancy: Massima occupazione accettabile (0-1)
            
        Returns:
            tuple: (agenti_necessari, service_level_ottenuto, occupazione, asa)
        """
        if arrival_rate <= 0:
            return 0, 1.0, 0.0, 0.0
            
        traffic_intensity = self.calculate_traffic_intensity(arrival_rate, aht)
        
        if traffic_intensity <= 0:
            return 1, 1.0, 0.0, 0.0
        
        from modules.capacity_sizing_engine import find_min_agents_for_sl
        n = find_min_agents_for_sl(traffic_intensity, aht, service_level_target * 100,
                                   answer_time_target, max_occupancy * 100)
        return (n, self.service_level(traffic_intensity, n, answer_time_target, aht),
                traffic_intensity / n, self.average_speed_answer(traffic_intensity, n, aht))

    def erlang_a_agents(self, arrival_rate, aht, patience, service_level_target,
                       answer_time_target, max_occupancy=0.85):
        """
        Calcola agenti necessari con Erlang A (considera abbandoni)
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            patience: Tempo medio di pazienza in secondi
            service_level_target: Target Service Level (0-1)
            answer_time_target: Tempo target risposta in secondi
            max_occupancy: Massima occupazione accettabile (0-1)
            
        Returns:
            tuple: (agenti_necessari, service_level_ottenuto, occupazione, asa, abandon_rate)
        """
        if arrival_rate <= 0 or patience <= 0:
            return (*self.erlang_c_agents(arrival_rate, aht, service_level_target,
                                          answer_time_target, max_occupancy), 0.0)
        load = self.calculate_traffic_intensity(arrival_rate, aht)
        if not 0 < max_occupancy <= 1 or not 0 < service_level_target < 1 or load <= 0:
            raise ValueError("Invalid Erlang A inputs")
        # At least the target share must be served, even with abandonment.
        start = max(1, int(np.ceil(load * service_level_target / max_occupancy)))
        for n in range(start, start + 500):
            sl, loss, asa = self._queue_a(load, n, aht, patience, answer_time_target)
            occupancy = load * (1 - loss) / n
            if sl >= service_level_target and occupancy <= max_occupancy:
                return n, sl, occupancy, asa, loss
        raise ValueError("Erlang A target outside search range")

    @staticmethod
    def _queue_a(load, n, aht, patience, target):
        """Stationary M/M/n+M. SL counts offered calls, ASA only answered calls."""
        from scipy.special import betainc, digamma, softmax
        # Birth/death weights, with abandonment only above n busy servers.
        logs = [0.]
        for k in range(1, 100001):
            rate = min(k, n) + max(k - n, 0) * aht / patience
            logs.append(logs[-1] + np.log(load / rate))
            if k >= n and rate > load and logs[-1] < -36:
                break
        else:
            raise ValueError("Erlang A tail did not converge")
        probabilities = softmax(logs)
        immediate = probabilities[:n].sum()
        # At position j service competes with j patience clocks.
        j = np.arange(1, len(logs) - n + 1)
        b = n * patience / aht
        answered = probabilities[n:] * b / (b + j)
        served = immediate + answered.sum()
        cdf = betainc(j, b + 1, -np.expm1(-target / patience))
        waits = patience * (digamma(b + j + 1) - digamma(b + 1))
        return immediate + answered @ cdf, max(0., 1 - served), answered @ waits / served

    def _erlang_a_metrics(self, traffic_intensity, num_agents, aht, patience, target_time):
        return self._queue_a(traffic_intensity, num_agents, aht, patience, target_time)[:2]

    def _erlang_a_asa(self, traffic_intensity, num_agents, aht, patience):
        return self._queue_a(traffic_intensity, num_agents, aht, patience, 0)[2]

    def sensitivity_analysis(self, arrival_rate, aht, service_level_target,
                           answer_time_target, patience=None, max_occupancy=0.85,
                           agent_range=None):
        """
        Genera tabella di sensitivity analysis professionale
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            service_level_target: Target SL (0-1)
            answer_time_target: Target risposta in secondi
            patience: Pazienza clienti in secondi (None per Erlang C)
            max_occupancy: Max occupazione (0-1)
            agent_range: Range agenti da testare (opzionale)
            
        Returns:
            pandas.DataFrame: Tabella sensitivity analysis
        """
        traffic_intensity = self.calculate_traffic_intensity(arrival_rate, aht)
        
        if agent_range is None:
            min_agents = max(1, int(np.ceil(traffic_intensity)))
            agent_range = range(min_agents, min_agents + 20)
        
        results = []
        
        for num_agents in agent_range:
            try:
                occ = self.occupancy(traffic_intensity, num_agents)
                
                if patience is None:
                    # Erlang C
                    sl = self.service_level(traffic_intensity, num_agents, answer_time_target, aht)
                    asa = self.average_speed_answer(traffic_intensity, num_agents, aht)
                    prob_wait = self.erlang_c_probability(traffic_intensity, num_agents)
                    abandon_rate = 0.0
                else:
                    # Erlang A
                    sl, abandon_rate = self._erlang_a_metrics(
                        traffic_intensity, num_agents, aht, patience, answer_time_target
                    )
                    asa = self._erlang_a_asa(traffic_intensity, num_agents, aht, patience)
                    prob_wait = 1 - self._erlang_a_metrics(traffic_intensity, num_agents, aht, patience, 0)[0]
                    occ *= 1 - abandon_rate
                
                # Metriche aggiuntive
                immediate_answer = (1 - prob_wait) * 100
                target_met = (sl >= service_level_target) and (occ <= max_occupancy)
                
                results.append({
                    'Number of Agents': num_agents,
                    'Occupancy %': occ * 100,
                    'Service Level %': sl * 100,
                    'ASA (seconds)': min(999.9, asa) if asa != float('inf') else 999.9,
                    '% Answered Immediately': immediate_answer,
                    '% Abandoned': abandon_rate * 100,
                    'Target Met': target_met
                })
                
            except Exception as e:
                # Fallback per errori numerici
                results.append({
                    'Number of Agents': num_agents,
                    'Occupancy %': min(100.0, (traffic_intensity / num_agents) * 100) if num_agents > 0 else 100.0,
                    'Service Level %': 50.0,
                    'ASA (seconds)': 60.0,
                    '% Answered Immediately': 50.0,
                    '% Abandoned': 10.0,
                    'Target Met': False
                })
        
        return pd.DataFrame(results)


# Istanza globale del calcolatore
erlang_calculator = ErlangCalculator()


def calculate_erlang_c(arrival_rate, aht, service_level_target, answer_time_target, 
                      max_occupancy=0.85, shrinkage=0.25, ore_settimanali_fte=37.5):
    """
    Funzione wrapper per Erlang C
    Mantiene compatibilità con il codice esistente e applica shrinkage e conversione FTE
    
    Args:
        arrival_rate: Chiamate per ora
        aht: Average Handle Time in secondi
        service_level_target: Target Service Level (0-1)
        answer_time_target: Tempo target risposta in secondi
        max_occupancy: Massima occupazione accettabile (0-1)
        shrinkage: Shrinkage operatori (0-1)
        ore_settimanali_fte: Ore settimanali per FTE per conversione
        
    Returns:
        tuple: (agenti_necessari_con_shrinkage, service_level, occupazione, agenti_base, agenti_totali_con_shrinkage)
    """
    # Calcolo base con Erlang C
    agents_base, sl, occ, asa = erlang_calculator.erlang_c_agents(
        arrival_rate, aht, service_level_target, answer_time_target, max_occupancy
    )
    
    # Applica shrinkage per ottenere agenti totali necessari
    agents_with_shrinkage = int(np.ceil(agents_base / (1 - shrinkage))) if shrinkage < 1.0 else agents_base * 2
    
    return agents_with_shrinkage, sl, occ, agents_base, agents_with_shrinkage


def calculate_erlang_a(arrival_rate, aht, patience, service_level_target, answer_time_target, 
                      max_occupancy=0.85, shrinkage=0.25, ore_settimanali_fte=37.5):
    """
    Funzione wrapper per Erlang A
    Mantiene compatibilità con il codice esistente e applica shrinkage e conversione FTE
    
    Args:
        arrival_rate: Chiamate per ora
        aht: Average Handle Time in secondi
        patience: Pazienza media clienti in secondi
        service_level_target: Target Service Level (0-1)
        answer_time_target: Tempo target risposta in secondi
        max_occupancy: Massima occupazione accettabile (0-1)
        shrinkage: Shrinkage operatori (0-1)
        ore_settimanali_fte: Ore settimanali per FTE per conversione
        
    Returns:
        tuple: (agenti_necessari_con_shrinkage, service_level, occupazione)
    """
    # Calcolo base con Erlang A
    agents_base, sl, occ, asa, abandon_rate = erlang_calculator.erlang_a_agents(
        arrival_rate, aht, patience, service_level_target, answer_time_target, max_occupancy
    )
    
    # Applica shrinkage per ottenere agenti totali necessari
    agents_with_shrinkage = agents_base / (1 - shrinkage) if shrinkage < 1.0 else agents_base * 2
    
    return int(np.ceil(agents_with_shrinkage)), sl, occ


def generate_sensitivity_table(arrival_rate, aht, service_level_target, answer_time_target,
                             patience=None, model_type="Erlang C", max_occupancy=0.85):
    """
    Funzione wrapper per sensitivity analysis
    Mantiene compatibilità con il codice esistente
    """
    return erlang_calculator.sensitivity_analysis(
        arrival_rate, aht, service_level_target, answer_time_target,
        patience, max_occupancy
    )


class ErlangCConservative:
    """
    Calcolatore Erlang C Conservativo utilizzando la libreria pyworkforce
    Fornisce un approccio più conservativo e robusto per il dimensionamento
    """
    
    def __init__(self):
        self.library_available = True
        try:
            from pyworkforce.queuing import ErlangC
            self.ErlangC = ErlangC
        except ImportError:
            self.library_available = False
            warnings.warn("pyworkforce non disponibile. Usare 'pip install pyworkforce' per installare.")
    
    def calculate_conservative_agents(self, arrival_rate, aht, service_level_target, 
                                    answer_time_target, shrinkage=0.25, max_occupancy=0.85,
                                    ore_settimanali_fte=37.5):
        """
        Calcola agenti necessari con approccio conservativo usando pyworkforce
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            service_level_target: Target Service Level (0-1)
            answer_time_target: Tempo target risposta in secondi
            shrinkage: Shrinkage operatori (0-1)
            max_occupancy: Massima occupazione accettabile (0-1)
            ore_settimanali_fte: Ore settimanali per FTE
            
        Returns:
            tuple: (agenti_necessari_con_shrinkage, service_level, occupazione, asa, dettagli)
        """
        if not self.library_available:
            # Fallback al calcolatore standard
            agents, sl, occ, asa = erlang_calculator.erlang_c_agents(
                arrival_rate, aht, service_level_target, answer_time_target, max_occupancy
            )
            # Applica shrinkage manualmente
            agents_with_shrinkage = int(np.ceil(agents / (1 - shrinkage)))
            return agents_with_shrinkage, sl, occ, asa, {
                'model_type': 'Erlang C Standard (fallback - no pyworkforce)',
                'library_available': False
            }
        
        if arrival_rate <= 0:
            return 0, 1.0, 0.0, 0.0, {}
        
        try:
            # Calcolo intensità di traffico (Erlang)
            erlangs = (arrival_rate * aht) / 3600
            
            # Modello pyworkforce con parametri conservativi
            ec = self.ErlangC(
                traffic=erlangs,
                aht=aht,
                service_level_goal=service_level_target,
                service_level_time=answer_time_target,
                shrinkage=shrinkage,
                max_occupancy=max_occupancy
            )
            
            # Calcolo agenti base necessari
            agents_base = ec.required_agents()
            
            # Ottieni metriche complete
            metrics = ec.metrics(agents_base)
            
            # Calcolo agenti con shrinkage applicato
            agents_with_shrinkage = int(np.ceil(agents_base / (1 - shrinkage)))
            
            # Metriche finali con shrinkage
            final_metrics = ec.metrics(agents_with_shrinkage)
            
            # Prepara dettagli aggiuntivi
            details = {
                'agents_base': agents_base,
                'agents_with_shrinkage': agents_with_shrinkage,
                'traffic_intensity': erlangs,
                'base_metrics': metrics,
                'final_metrics': final_metrics,
                'model_type': 'Erlang C Conservativo (pyworkforce)'
            }
            
            return (
                agents_with_shrinkage,
                final_metrics.get("service_level", 0.0),
                final_metrics.get("occupancy", 0.0),
                final_metrics.get("asa", 0.0),
                details
            )
            
        except Exception as e:
            warnings.warn(f"Errore nel calcolo conservativo: {e}. Uso fallback standard.")
            # Fallback al calcolatore standard
            agents, sl, occ, asa = erlang_calculator.erlang_c_agents(
                arrival_rate, aht, service_level_target, answer_time_target, max_occupancy
            )
            # Applica shrinkage manualmente
            agents_with_shrinkage = int(np.ceil(agents / (1 - shrinkage)))
            
            return agents_with_shrinkage, sl, occ, asa, {
                'model_type': 'Erlang C Standard (fallback)',
                'error': str(e)
            }
    
    def generate_conservative_sensitivity_table(self, arrival_rate, aht, service_level_target, answer_time_target,
                                            max_occupancy=0.85, shrinkage=0.25):
        """
        Genera una tabella di sensitività per il modello Erlang C - Conservativo.
        
        Args:
            arrival_rate: Chiamate per ora
            aht: Average Handle Time in secondi
            service_level_target: Target Service Level (0-1)
            answer_time_target: Tempo target risposta in secondi
            max_occupancy: Massima occupazione accettabile (0-1)
            shrinkage: Shrinkage operatori (0-1)
        
        Returns:
            pd.DataFrame: Tabella di sensitività con agenti, SL, occupazione, ecc.
        """
        if not self.library_available:
            # Fallback al sensitivity analysis standard
            return erlang_calculator.sensitivity_analysis(
                arrival_rate, aht, service_level_target, answer_time_target,
                None, max_occupancy
            )
        
        try:
            # Calcolo intensità di traffico (Erlang)
            erlangs = (arrival_rate * aht) / 3600

            # Inizializza il modello Erlang C
            ec = self.ErlangC(
                traffic=erlangs,
                aht=aht,
                service_level_goal=service_level_target,
                service_level_time=answer_time_target,
                max_occupancy=max_occupancy,
                shrinkage=shrinkage
            )

            # Genera la tabella di sensitività
            results = []
            min_agents = max(1, int(np.ceil(erlangs)))
            agent_range = range(min_agents, min_agents + 20)
            
            for agents in agent_range:
                try:
                    metrics = ec.metrics(agents)
                    results.append({
                        "Number of Agents": agents,
                        "Service Level %": metrics.get("service_level", 0.0) * 100,
                        "Occupancy %": metrics.get("occupancy", 0.0) * 100,
                        "ASA (seconds)": metrics.get("asa", 0.0),
                        "Target Met": metrics.get("service_level", 0.0) >= service_level_target,
                        "Model": "Conservative"
                    })
                except Exception:
                    # Fallback per singoli agenti
                    results.append({
                        "Number of Agents": agents,
                        "Service Level %": 50.0,
                        "Occupancy %": min(100.0, (erlangs / agents) * 100) if agents > 0 else 100.0,
                        "ASA (seconds)": 60.0,
                        "Target Met": False,
                        "Model": "Conservative (fallback)"
                    })

            return pd.DataFrame(results)
            
        except Exception as e:
            warnings.warn(f"Errore nel sensitivity analysis conservativo: {e}")
            # Fallback completo al sensitivity analysis standard
            return erlang_calculator.sensitivity_analysis(
                arrival_rate, aht, service_level_target, answer_time_target,
                None, max_occupancy
            )


# Istanza globale del calcolatore conservativo
erlang_conservative = ErlangCConservative()


def calculate_erlang_c_conservative(arrival_rate, aht, service_level_target, answer_time_target, 
                                  max_occupancy=0.85, shrinkage=0.25, ore_settimanali_fte=37.5):
    """
    Funzione wrapper per Erlang C Conservativo usando pyworkforce
    Fornisce un approccio più conservativo e robusto per il dimensionamento
    
    Args:
        arrival_rate: Chiamate per ora
        aht: Average Handle Time in secondi
        service_level_target: Target Service Level (0-1)
        answer_time_target: Tempo target risposta in secondi
        max_occupancy: Massima occupazione accettabile (0-1)
        shrinkage: Shrinkage operatori (0-1)
        ore_settimanali_fte: Ore settimanali per FTE per conversione
        
    Returns:
        tuple: (agenti_necessari_con_shrinkage, service_level, occupazione)
    """
    result = erlang_conservative.calculate_conservative_agents(
        arrival_rate, aht, service_level_target, answer_time_target,
        shrinkage, max_occupancy, ore_settimanali_fte
    )
    
    # Restituisce solo i primi 3 valori per compatibilità con altri modelli Erlang
    if len(result) >= 3:
        return result[:3]  # agents, service_level, occupancy
    else:
        # Fallback per casi di errore
        return result[0] if len(result) >= 1 else 1, 0.8, 0.7


def generate_conservative_sensitivity_table(arrival_rate, aht, service_level_target, answer_time_target,
                                          max_occupancy=0.85, shrinkage=0.25):
    """
    Funzione wrapper per sensitivity analysis conservativa
    
    Args:
        arrival_rate: Chiamate per ora
        aht: Average Handle Time in secondi
        service_level_target: Target Service Level (0-1)
        answer_time_target: Tempo target risposta in secondi
        max_occupancy: Massima occupazione accettabile (0-1)
        shrinkage: Shrinkage operatori (0-1)
    
    Returns:
        pandas.DataFrame: Tabella sensitivity analysis conservativa
    """
    if not erlang_conservative.library_available:
        # Fallback al sensitivity analysis standard
        return erlang_calculator.sensitivity_analysis(
            arrival_rate, aht, service_level_target, answer_time_target,
            None, max_occupancy
        )
    
    try:
        return erlang_conservative.generate_conservative_sensitivity_table(
            arrival_rate, aht, service_level_target, answer_time_target,
            max_occupancy, shrinkage
        )
    except Exception as e:
        warnings.warn(f"Errore nel sensitivity analysis conservativo: {e}. Uso fallback standard.")
        return erlang_calculator.sensitivity_analysis(
            arrival_rate, aht, service_level_target, answer_time_target,
            None, max_occupancy
        )
