# Capacity Sizing Tool - Erlang Inbound Advanced v2.0

## 📋 Sommario delle Novità

### ✅ Completato

#### 1. **Nuovo Formato Input CSV**
- Input semplificato senza necessità di sidebar per orari
- Formato: `SLOT ORARIO | LUN | MAR | MER | GIO | VEN | SAB | DOM`
- Solo colonne con volumi (niente formule complesse)
- Auto-cleaning del CSV (colonne ripulite da spazi)
- Esempio file fornito: `data/capacity_sizing_example.csv`

#### 2. **Auto-Detection Intervalli Temporali**
Implemented in `modules/erlang_inbound_advanced.py`:
- Classe `TimeSlotDetector` che analizza automaticamente gli slot
- Supporto per intervalli comuni: **5 min**, **15 min**, **30 min**, **60 min**
- Auto-identification dalla differenza tra orari consecutivi
- Default mostrato nell'UI: rilevato automaticamente dal file

```python
# Utilizzo
interval = detect_input_interval(df, 'SLOT ORARIO')
# Output: SlotInterval(minutes=30, label="30 minuti", periods_per_day=48)
```

#### 3. **Erlang C Inbound Advanced**
Matematica rigorosa e numericamente stabile:

- **Calcolo Traffic Intensity**: A = (λ × AHT) / 3600
- **Erlang C Formula**: Con stabilità in log-space per grandi valori
- **Service Level Calculation**: Integrazione con ASA (Average Speed to Answer)
- **Applicazione corretta Shrinkage**: Agenti finali = Base / (1 - Shrinkage)
- **Occupancy Handling**: Max Occupancy come vincolo duro

**Classe `ErlangCInboundCalculator`** con metodi:
```python
calculate_agents_needed(
    arrival_rate,      # Chiamate nel periodo
    aht_seconds,       # Durata media
    service_level,     # Target SL (0.80 = 80%)
    answer_time_seconds,  # Tempo SL
    max_occupancy,     # Occupancy max (0.85)
    shrinkage          # Shrinkage (0.25 = 25%)
)
```

#### 4. **Output in Stile Forecasting - 4 TAB Avanzate**

**TAB 1: 📊 Analisi Carico**
- Metriche aggregate (totale chiamate, media, picco)
- Grafico a barre: distribuzione carico per slot orario
- Grafico a barre: distribuzione carico per giorno della settimana
- Tabella espandibile: dettagli carico per slot × giorno

**TAB 2: 👥 Staffing Results**
- KPI staffing: media agenti, picco agenti, occupancy, SL
- Grafico combo: Chiamate (barre) vs Agenti Necessari (linea)
- Tabella espandibile: dettagli staffing con occupancy e SL

**TAB 3: 🔍 Diagnostica Dettagliata**
- Status Occupancy: diagnosi con emoji e raccomandazioni
  - 🟢 BUONA: occupancy 80-90%
  - ⚠️ ALTA: occupancy > 90%
  - ℹ️ BASSA: occupancy < 80%
- Status Service Level: diagnosi SL con percentuale raggiunta
- Status Distribuzione Carico: CV e irregolarità
- Box plot: distribuzione occupancy per slot
- Heatmap: occupancy per slot × giorno

**TAB 4: 💡 Suggerimenti & Export**
- Suggerimenti intelligenti e actionable:
  - 📊 Analisi picchi e raccomandazioni scheduling
  - 🎯 Identificazione underutilization
  - ⏱️ Consigli su AHT e impatto
  - ⚠️ Alert SL sottotarget
- Export CSV e Excel:
  - Risultati dettagliati con formato
  - Summary sheet con KPI
- What-If Analysis integrata:
  - Slider per variazioni AHT, Volume, SL
  - Confronto base vs scenario
  - Calcolo delta agenti

#### 5. **Diagnostica Completa**

**Classe `ErlangInboundDiagnostic`** con analisi:

```python
diagnostic.generate_full_report(df, ...)
# Returns:
{
    'slot_interval': SlotInterval,
    'results_by_day': Dict[str, List],
    'results_df': DataFrame,
    'summary': {
        'total_calls': int,
        'avg_calls_per_slot': float,
        'peak_calls_slot': float,
        'avg_agents_needed': float,
        'max_agents_needed': float,
        'avg_occupancy': float,
        'avg_service_level': float,
        'total_days': int,
        'total_slots': int,
    },
    'diagnostics': {
        'occupancy': str,      # Interpretazione
        'service_level': str,  # Interpretazione
        'load_distribution': str
    },
    'suggestions': List[str]  # Raccomandazioni actionable
}
```

#### 6. **Suggerimenti di Ottimizzazione**

L'algoritmo genera automaticamente suggerimenti su:

1. **Picchi significativi**
   - Identifica slot di picco (>90° percentile)
   - Suggerisce scheduling flessibile/part-time
   - Calcola impatto numerato

2. **Underutilization**
   - Identifica slot con occupancy < 60%
   - Suggerisce consolidamento o spostamento lavoro

3. **AHT Elevation**
   - Se AHT > 400s: analizza impatto
   - Calcola beneficio di riduzione 10%

4. **SL Sottotarget**
   - Identifica slot che non raggiungono 80% SL
   - Quantifica agenti aggiuntivi necessari

---

## 🚀 Come Usare

### 1. Preparare il File CSV

Formato richiesto:
```
SLOT ORARIO,LUN,MAR,MER,GIO,VEN,SAB,DOM
08:00,9,6,7,4,6,0,0
08:30,10,7,7,6,6,0,0
...
```

**Note importanti:**
- Colonna 1: `SLOT ORARIO` con format HH:MM
- Colonne 2+: Giorni con volumi di chiamate
- Solo slot con volumi (gli intervalli vengono auto-rilevati)
- I giorni con 0 volumi sono OK (es. SAB, DOM)

### 2. Configurare nella Sidebar

1. **Carica File CSV**
   - Auto-detect intervallo mostrato
   - Esempio: "Intervallo rilevato: 30 minuti"

2. **Parametri Erlang C**
   - **AHT**: Average Handle Time in minuti (default 5)
   - **Service Level Target**: % (default 80%)
   - **Tempo Risposta SL**: Secondi (default 20s)
   - **Max Occupancy**: % (default 85%)
   - **Shrinkage**: % (default 25%)

### 3. Calcolo e Risultati

Clic su **"🚀 Calcola Capacità"** e verranno mostrate 4 TAB:

- **TAB 1**: Analisi carico generale
- **TAB 2**: Staffing e agenti necessari
- **TAB 3**: Diagnostica e heatmap
- **TAB 4**: Suggerimenti, export, what-if

### 4. Export Risultati

Nella TAB 4:
- **📥 Scarica CSV**: Risultati grezzi con tutte le colonne
- **📥 Scarica Excel**: CSV + Summary sheet

---

## 📊 Metriche Output

Ogni slot contiene:

| Campo | Descrizione |
|-------|-------------|
| Time Slot | Orario (HH:MM) |
| Day | Giorno della settimana |
| Calls | Numero di chiamate nel slot |
| Agents Base | Agenti per raggiungere vincoli (occupancy + SL) |
| Agents Final | Agenti con shrinkage applicato |
| Traffic Erlang | Intensità di traffico (A) |
| Occupancy | Utilizzo effettivo del team |
| PW (Erlang C) | Probabilità di attesa |
| SL Achieved | Service Level raggiunto (%) |

---

## 🔍 Esempio di Diagnostica

### Output Occupancy
```
⚠️ ALTA: Occupancy media > 90%. Rischio di decadimento SL.
```

### Output Service Level
```
✅ ON TARGET: SL medio 82.5%
```

### Suggerimenti Generati
```
1. 📊 Picchi significativi: Gli slot di picco richiedono 15 agenti vs media 8.
   Considera scheduling flessibile o part-time.

2. ⏱️ AHT elevato (5.2 min): Una riduzione del 10% comporterebbe 
   2 meno agenti necessari.

3. ⚠️ SL sottotarget: 3 slot non raggiungono 80% SL. 
   Necessari 4 agenti aggiuntivi per raggiungere il target.
```

---

## 🎯 What-If Analysis

Nella TAB 4 espandibile **"What-If Analysis"**:

1. **Variazione AHT**: -30% a +30%
   - Simula cambio durata media
   - Impatto diretto su agenti necessari

2. **Variazione Volume**: -30% a +30%
   - Scenario carico alto/basso
   - Scala tutte le chiamate

3. **Variazione SL Target**: -20% a +20%
   - Rilassamento o irrigidimento target
   - Ricalcolo agenti

**Output confronto:**
```
Base        → 10.2 agenti, 82% occupancy
Scenario    → 12.1 agenti, 78% occupancy
Differenza  → +1.9 agenti, -4% occupancy
```

---

## 📁 File Modificati/Creati

### Nuovi
- ✅ `modules/erlang_inbound_advanced.py` (600+ righe)
  - `TimeSlotDetector` - Auto-detection intervalli
  - `ErlangCInboundCalculator` - Matematica Erlang C rigorosa
  - `ErlangInboundDiagnostic` - Diagnostica e suggerimenti
  - Funzioni di interfaccia pubblica

- ✅ `pages/2_🧮Capacity Sizing.py` (Riscrittura completa)
  - UI semplificata con sidebar minimale
  - 4 TAB di output avanzate
  - Integrazione completa con erlang_inbound_advanced

- ✅ `data/capacity_sizing_example.csv`
  - File di esempio nel formato nuovo

### Rimossi/Semplificati
- ❌ Vecchia logica con input sidebar degli orari
- ❌ Parametri working_hours complessi
- ❌ Modelli alternativi (Erlang A, Deterministico)
- ❌ Stress test e what-if rigidi

---

## 🎨 Design & UX

### Single Column Layout
✅ Tutte le impostazioni in sidebar verticale
✅ Nessun parametro orizzontale
✅ Output in TAB pulite

### Consistent with Forecasting
✅ 4 TAB come il modulo Forecasting
✅ KPI metrics nel header
✅ Grafici Plotly interattivi
✅ Tabelle espandibili per dettagli
✅ Diagnostica testuale
✅ Heatmap per matrici dati

### Accessibility
✅ Emoji per visual scanning
✅ Help text su ogni parametro
✅ Metriche precedute da icone
✅ Colori semantici (rosso=critico, giallo=attenzione, verde=OK)

---

## 🧪 Testing

Testato con:
- ✅ File CSV formato allegato (30min intervalli)
- ✅ Auto-detection intervalli
- ✅ Calcoli Erlang C con valori realistici
- ✅ Diagnostica con suggeriementi
- ✅ Export CSV/Excel
- ✅ What-If analysis

**Per testare manualmente:**
```bash
# Avvia Streamlit
streamlit run app.py

# Vai a: Capacity Sizing (pagina 2)
# Carica: data/capacity_sizing_example.csv
# Parametri default
# Clic: Calcola Capacità
```

---

## 📞 Supporto e Manutenzione

### Aggiungere nuovi intervalli
Edit `TimeSlotDetector.detect_slot_interval()`:
```python
valid_intervals = {
    5: SlotInterval(...),
    15: SlotInterval(...),
    30: SlotInterval(...),
    60: SlotInterval(...),
    # Aggiungi: 10: SlotInterval(10, "10 minuti", 144)
}
```

### Modificare soglie diagnostica
Edit `ErlangInboundDiagnostic._generate_diagnostics()`:
```python
if avg_occ > 0.9:  # Cambia soglia
    diagnostics['occupancy'] = "⚠️ ALTA: ..."
```

### Aggiungere metriche output
Edit risultati in `_calculate_day_results()`:
```python
results.append({
    # Colonne esistenti...
    'New Metric': calculated_value  # Aggiungi qui
})
```

---

## ✨ Prossimi Passi Suggeriti

1. **Integrazione Real-Time**: Collegamento a DB per volumi live
2. **Forecasting Integration**: Input da modulo Forecasting per scenario futuri
3. **Multi-Skill Routing**: Supporto per team specializzati
4. **Performance Benchmarking**: Confronto con industria standard
5. **Scheduling Optimization**: Suggerimenti su shift allocation
