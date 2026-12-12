#!/usr/bin/env python3
"""
Test di validazione per Erlang Inbound Advanced
Verifica che tutti i componenti funzionino correttamente
"""

import sys
import pandas as pd
import numpy as np

print("=" * 60)
print("TEST SUITE: Erlang Inbound Advanced v2.0")
print("=" * 60)

# Test 1: Import moduli
print("\n[1/5] Testing module imports...")
try:
    from modules.erlang_inbound_advanced import (
        TimeSlotDetector,
        ErlangCInboundCalculator,
        ErlangInboundDiagnostic,
        detect_input_interval,
        calculate_erlang_inbound_capacity
    )
    print("✅ Tutti i moduli importati correttamente")
except Exception as e:
    print(f"❌ Errore import: {e}")
    sys.exit(1)

# Test 2: Auto-detection intervalli
print("\n[2/5] Testing slot interval auto-detection...")
try:
    # Crea DF di test con intervalli 30 min
    times = pd.to_datetime([
        '08:00', '08:30', '09:00', '09:30', '10:00', '10:30'
    ], format='%H:%M')
    df_test = pd.DataFrame({
        'SLOT ORARIO': times.strftime('%H:%M'),
        'VOLUME': [10, 15, 20, 18, 16, 12]
    })
    
    interval = detect_input_interval(df_test, 'SLOT ORARIO')
    
    if interval and interval.minutes == 30:
        print(f"✅ Intervallo rilevato: {interval.label} ({interval.minutes} min)")
    else:
        print(f"❌ Intervallo non rilevato correttamente")
        sys.exit(1)
except Exception as e:
    print(f"❌ Errore detection: {e}")
    sys.exit(1)

# Test 3: Calcolo Erlang C
print("\n[3/5] Testing Erlang C calculation...")
try:
    calc = ErlangCInboundCalculator()
    
    # Test case: 100 chiamate/ora, AHT 300s, target SL 80%
    result = calc.calculate_agents_needed(
        arrival_rate=100,
        aht_seconds=300,
        service_level=0.80,
        answer_time_seconds=20,
        max_occupancy=0.85,
        shrinkage=0.25
    )
    
    if result['agents_needed_final'] > 0:
        print(f"✅ Erlang C calcolato:")
        print(f"   - Agenti Base: {result['agents_needed_base']}")
        print(f"   - Agenti Final (con shrinkage): {result['agents_needed_final']}")
        print(f"   - Traffic Erlang: {result['traffic_intensity_erlang']:.2f}")
        print(f"   - Occupancy: {result['occupancy_actual']*100:.1f}%")
        print(f"   - SL Raggiunto: {result['service_level_achieved']*100:.1f}%")
    else:
        print("❌ Calcolo Erlang C non valido")
        sys.exit(1)
except Exception as e:
    print(f"❌ Errore Erlang C: {e}")
    sys.exit(1)

# Test 4: Caricamento CSV e diagnostica
print("\n[4/5] Testing full report generation...")
try:
    # Carica file di esempio
    df_input = pd.read_csv('data/capacity_sizing_example.csv')
    df_input.columns = df_input.columns.str.strip()
    
    day_columns = [col for col in df_input.columns if col != 'SLOT ORARIO']
    
    report = calculate_erlang_inbound_capacity(
        df_input,
        slot_column='SLOT ORARIO',
        day_columns=day_columns,
        aht_seconds=300,  # 5 minuti
        service_level=0.80,
        answer_time_seconds=20,
        max_occupancy=0.85,
        shrinkage=0.25
    )
    
    if 'error' not in report:
        summary = report['summary']
        print("✅ Report generato con successo:")
        print(f"   - Totale Chiamate: {summary['total_calls']:.0f}")
        print(f"   - Agenti Medi: {summary['avg_agents_needed']:.2f}")
        print(f"   - Agenti Picco: {summary['max_agents_needed']:.0f}")
        print(f"   - Occupancy Media: {summary['avg_occupancy']*100:.1f}%")
        print(f"   - SL Media: {summary['avg_service_level']*100:.1f}%")
        print(f"   - Slot Totali: {summary['total_slots']}")
    else:
        print(f"❌ Errore nel report: {report['error']}")
        sys.exit(1)
except Exception as e:
    print(f"❌ Errore report: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Diagnostica e suggerimenti
print("\n[5/5] Testing diagnostics and suggestions...")
try:
    diagnostics = report['diagnostics']
    suggestions = report['suggestions']
    
    print("✅ Diagnostica generata:")
    for key, value in diagnostics.items():
        print(f"   - {key}: {value[:50]}...")
    
    print("✅ Suggerimenti generati:")
    if suggestions:
        for i, sug in enumerate(suggestions[:3], 1):
            print(f"   {i}. {sug[:60]}...")
    else:
        print("   (Nessun problema identificato)")
    
except Exception as e:
    print(f"❌ Errore diagnostica: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ TUTTI I TEST SUPERATI!")
print("=" * 60)
print("\nIl modulo Erlang Inbound Advanced è pronto per l'uso.")
print("Avvia con: streamlit run app.py")
