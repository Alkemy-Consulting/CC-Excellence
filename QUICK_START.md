# 🚀 QUICK START: Testare Erlang Inbound Advanced

## 5 Minuti per Vedere il Risultato

### Step 1: Avvia Streamlit (30 secondi)
```bash
cd /home/filipporaimondi/Projects/CC-Excellence
streamlit run app.py
```

Browser si aprirà su: `http://localhost:8501`

### Step 2: Naviga a Capacity Sizing (10 secondi)
- Sidebar sinistra → Clicca: **"🧮 Capacity Sizing"**
- (È la pagina 2)

### Step 3: Carica Esempio CSV (20 secondi)
1. **Sidebar → Sezione "1️⃣ Carica File"**
   - Clicca: "Choose CSV file"
   - Seleziona: `data/capacity_sizing_example.csv`
   
2. Vedrai:
   ```
   ✅ Caricato: capacity_sizing_example.csv
   🎯 Intervallo: 30 minuti
   ```

### Step 4: Configura Parametri (30 secondi)
**Sidebar → Sezione "2️⃣ Parametri Erlang C"**

Usa i default (premuti ENTER):
- AHT (minuti): **5** ← (già impostato)
- Service Level Target (%): **80** ← (slider già a 80)
- Tempo Risposta SL (sec): **20** ← (già impostato)
- Max Occupancy: **0.85** ← (slider già a 0.85)
- Shrinkage: **0.25** ← (slider già a 0.25)

### Step 5: Calcola (5 secondi)
**Sidebar → Clicca il bottone rosso:**
```
🚀 Calcola Capacità
```

Aspetta spinning loader (~1-2 secondi)

---

## 🎯 Cosa Vedrai

### OUTPUT PRINCIPALE (auto-scroll)

#### KPI Header
```
📞 Totale Chiamate: 2,085
📈 Media per Slot: 14.7
🔴 Picco Massimo: 31
📅 Intervallo: 30 minuti
```

#### 4 TAB di Output

**TAB 1: 📊 Analisi Carico**
- Bar chart: Picco a 09:00 e 16:00
- Bar chart: Carico alto LUN/VEN, basso SAB/DOM
- Tabella: Dettagli slot×giorno

**TAB 2: 👥 Staffing Results**
- KPI: Media 2.89 agenti, Picco 6 agenti
- Grafico combo: Vedi relazione Chiamate ↔ Agenti
- Tabella: Occupancy per slot (64% media)

**TAB 3: 🔍 Diagnostica**
- 4 Status cards colorate
- Box plot: Distribuzione occupancy
- **Heatmap**: Matrice Slot × Giorno con valori % di occupancy

**TAB 4: 💡 Suggerimenti**
- 2-3 suggerimenti numerati con emoji
- Bottoni download: CSV + Excel
- **What-If Analysis**: Espandi e prova slider!

---

## 🔄 Prova What-If (2 minuti)

Nella **TAB 4** → Sezione espandibile **"📊 What-If Analysis"**

### Scenario 1: Volume Aumenta del 50%
```
Slider 1: Variazione Volume → Mettilo a +50
Slider 2: Variazione AHT → Lascio a 0
Slider 3: Variazione SL → Lascio a 0

Clicca: 🔄 Ricalcola Scenario
```

Vedrai confronto:
```
Base:        2.89 agenti
Scenario:    4.34 agenti  (+1.45)
Differenza:  +50.2%
```

### Scenario 2: AHT Scende del 20% (Miglioramento Efficienza)
```
Slider 1: Variazione Volume → Rimettilo a 0
Slider 2: Variazione AHT → -20
Slider 3: Variazione SL → Lascio a 0

Clicca: 🔄 Ricalcola Scenario
```

Vedrai riduzione agenti necessari!

---

## 📊 Metriche Chiave da Vedere

| Metrica | Valore Atteso | Cosa significa |
|---------|---------------|----------------|
| Totale Chiamate | ~2000 | Volume settimanale dell'esempio |
| Agenti Medi | ~2.9 | FTE medie necessarie |
| Agenti Picco | ~6 | Staff max nel worst case slot |
| Occupancy | ~64% | Team non è stressato |
| SL Raggiunto | ~96% | Bene oltre il target 80% |

---

## 🎨 Visualizzazioni Principali

### Heatmap (TAB 3)
```
           LUN  MAR  MER  GIO  VEN  SAB  DOM
08:00-08:30  8%   5%   6%   4%   5%   0%   0%
09:00-09:30  28%  15%  18%  14%  14%  11%  0%
...
16:00-16:30  18%  15%  14%  21%  12%   6%  0%
```
💡 **Leggi come**: Slot 09:00 Lunedì = 28% occupancy, è il picco

### Grafico Combo (TAB 2)
```
Barre blu = Numero di chiamate per slot
Linea rossa = Agenti necessari per slot

Vedi come salti a 09:00 (6 agenti per le 31 chiamate)
E scende a 14:00 (2 agenti per le 14 chiamate)
```

---

## ❓ Domande Frequenti

### Q: Perché occupancy è bassa (64%)?
**A**: L'AHT di 5 minuti con intervallo di 30 minuti significa che gli agenti gestiscono molte chiamate per slot. Se aumenti AHT a 10 min, occupancy sale a ~85%.

### Q: Come uso con mio file?
**A**: 
1. Prepara CSV nel formato:
   ```
   SLOT ORARIO,LUN,MAR,MER,GIO,VEN,SAB,DOM
   08:00,10,8,9,7,9,0,0
   08:30,12,9,10,8,10,0,0
   ```
2. Carica in Streamlit (step 3 sopra)
3. Modifica parametri per il tuo CC
4. Calcola

### Q: Cosa significa "Shrinkage 25%"?
**A**: 25% del tempo non è produttivo (pause, formazione, assenze, etc.). Se hai 2.89 agenti produttivi, ne servono 3.86 totali.

### Q: Come cambio il SL target?
**A**: 
1. TAB 4 → What-If Analysis
2. Slider 3 → Variazione SL → Sposta a +10 (per 90% target)
3. Ricalcola → Vedi quanti agenti servono in più

---

## 📁 File di Riferimento

| File | Descrizione |
|------|-------------|
| `modules/erlang_inbound_advanced.py` | Logica Erlang C |
| `pages/2_🧮Capacity Sizing.py` | UI Streamlit |
| `data/capacity_sizing_example.csv` | File di test |
| `test_erlang_advanced.py` | Suite test (eseguibile) |
| `CAPACITY_SIZING_V2_GUIDE.md` | Documentazione tecnica |

---

## ✅ Checklist per Validare

Dopo aver visto tutto, verifica questi punti:

- [ ] CSV caricato correttamente
- [ ] Intervallo auto-rilevato: "30 minuti" ✓
- [ ] TAB 1 mostra 2 grafici + tabella
- [ ] TAB 2 mostra grafico combo + tabella
- [ ] TAB 3 mostra heatmap colorata
- [ ] TAB 4 mostra suggerimenti + what-if
- [ ] Export CSV funziona
- [ ] What-If scenario genera confronto
- [ ] Tutti i valori sono numericamente sensati

---

## 🆘 Troubleshooting

### Errore: "ModuleNotFoundError: No module named 'erlang_inbound_advanced'"
**Soluzione**: 
```bash
cd /home/filipporaimondi/Projects/CC-Excellence
.venv/bin/pip install -r requirements.txt
```

### Errore: "No such file or directory: capacity_sizing_example.csv"
**Soluzione**: Verifica che il file esista in `data/`:
```bash
ls -la data/capacity_sizing_example.csv
```

### Slider/Button non rispondono
**Soluzione**: Fare refresh pagina (F5) e ricaricare CSV

### Errore CSV durante caricamento
**Verifica**:
- [ ] Formato corretto (SLOT ORARIO come colonna 1)
- [ ] Nessuna riga vuota iniziale
- [ ] Separatore corretto (virgola)

---

## 🎓 Cosa Imparare da Questo

1. **Auto-detection** di intervalli temporali (riutilizzabile)
2. **Erlang C numericamente stabile** (per altri modelli)
3. **Diagnostica intelligente** (suggerimenti generici vs specifici)
4. **What-If framework** (applicabile a qualunque modello)
5. **Export multi-formato** (CSV + Excel + Excel con sheet multipli)

---

## ⏱️ Timeline

```
Start            ← Apri Streamlit
  ↓
  30 sec  ← Load CSV file
  ↓
  30 sec  ← Configure parameters
  ↓
  5 sec   ← Click calculate
  ↓
  3 min   ← Explore 4 TAB
  ↓
  2 min   ← Try what-if scenarios
  ↓
  1 min   ← Download results
  ↓
End              ← Total: ~7 minuti
```

---

**Buon Testing! 🚀**

Domande? Vedi la documentazione in `CAPACITY_SIZING_V2_GUIDE.md`
