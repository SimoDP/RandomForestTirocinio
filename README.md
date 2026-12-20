# Random Forest sul consumo energetico di una casa

Studio del Random Forest svolto durante il tirocinio con il prof. Alessandro Farinelli (dicembre 2026). Il percorso è diviso in cinque tappe:

1. albero di regressione e pruning;
2. bootstrap;
3. bagging ed errore out-of-bag;
4. Random Forest;
5. applicazione completa su una serie temporale reale.

L'ordine segue il capitolo 8 (metodi basati sugli alberi) e il paragrafo 5.2 (bootstrap) di *An Introduction to Statistical Learning*.

Ogni tappa è uno script Python autonomo, commentato, che produce i numeri usati nella presentazione in [`ppt/`](ppt/).

**Risultato principale.** Prevediamo il consumo dei 10 minuti successivi.
- Il miglior Random Forest ottiene un MAE di **27,0 Wh** sul test.
- La persistenza ("uguale a 10 minuti prima") ottiene **26,6 Wh**.
- Il modello pareggia la baseline sul MAE e la batte sull'RMSE (60,1 contro 66,4 Wh).

Il limite non sta nell'algoritmo, ma nell'informazione contenuta nelle variabili disponibili.

---

## Contenuto del repository

```text
.
├── dataset/
│   └── energydata_complete.csv   # 19.735 misure, una ogni 10 minuti
├── ppt/
│   └── presentazione_random_forest.pptx
├── tappa1.py              # albero di regressione, profondità, cost-complexity pruning
├── tappa2_bootstrap.py    # bootstrap: campioni, 63%, errore standard, bootstrap a blocchi
├── tappa3_bagging.py      # bagging a mano e con scikit-learn, errore OOB
├── tappa4_rf.py           # effetto di m, stima di ρ e σ², importanza delle variabili
└── tappa5.py              # consumo passato, TimeSeriesSplit, griglia di iperparametri, risultati finali
```

## Dataset

*Appliances energy prediction* (Candanedo, Feldheim e Deramaix, 2017; UCI Machine Learning Repository).

Si tratta di una casa in Belgio, monitorata dall'11 gennaio al 27 maggio 2016 con un campionamento ogni 10 minuti.

| colonna | significato |
|---|---|
| `Appliances` | **risposta**: Wh consumati dagli elettrodomestici nei 10 minuti |
| `T1`–`T9`, `RH_1`–`RH_9` | temperatura e umidità di 9 ambienti |
| `T_out`, `RH_out`, `Press_mm_hg`, `Windspeed`, `Visibility`, `Tdewpoint` | meteo esterno |
| `lights` | consumo delle luci |
| `rv1`, `rv2` | variabili casuali inserite dagli autori, **escluse** dall'analisi |

Le colonne derivate sono costruite negli script:
- `ora` e `giorno_sett`, ricavate da `date`;
- in tappa 5, `prec_10min` (consumo dei 10 minuti precedenti) e `media_ultima_ora` (media dei 6 valori precedenti).

Il consumo ha una base di circa 50 Wh e picchi brevi oltre i 600 Wh. La mediana è 60 Wh e il massimo 1.080 Wh. I picchi dipendono dalle attività delle persone, che non sono osservate.

## Impostazione comune

Queste scelte valgono per tutte le tappe e rendono i risultati confrontabili.

- **Split cronologico 80/20.**
  - Il training è il primo 80% delle righe (dall'11 gennaio al 30 aprile alle 8:10).
  - Il test è l'ultimo 20% (dal 30 aprile al 27 maggio).
  - Righe a 10 minuti di distanza sono quasi identiche: uno split casuale metterebbe nel training i "vicini" di ogni riga di test e sovrastimerebbe le prestazioni (vedi tappa 3).
- **Metrica principale: MAE in Wh.** RMSE e R² sono riportati nella tappa 5.
- **Baseline:**
  - **media del training**: MAE 52,7 Wh nelle tappe 1–4, 52,6 in tappa 5, dove si perdono le prime 6 righe;
  - **persistenza**: si prevede il valore dei 10 minuti precedenti, MAE 26,6 Wh.
- **Riproducibilità:** tutti i modelli e i generatori casuali hanno un seme fisso (`random_state`, `default_rng`).

## Le tappe

### Tappa 1: albero di regressione e pruning (`tappa1.py`)

Usa 4 predittori: `ora`, `giorno_sett`, `T_out`, `RH_out`.

- **Overfitting al crescere della profondità.**
  - Con profondità 2 il MAE sul test è **47,5 Wh**.
  - Senza limiti l'albero ha 11.237 foglie: 0,4 Wh sul training, ma **66,3 Wh sul test**, peggio della media.
- **Interpretazione.** `export_text` stampa l'albero di profondità 2. Separa notte, giorno e sera usando solo `ora`.
- **Cost-complexity pruning.**
  - Gli α candidati vengono da `cost_complexity_pruning_path`.
  - α è scelto con `KFold(5)` sull'MSE.

| α | foglie | MSE in CV | MAE test |
|---|---|---|---|
| 0,1 | 1402 | 16.167 | 58,1 |
| 4,1 | 384 | 15.536 | 54,3 |
| 26,7 | 35 | 12.411 | 45,8 |
| **163,4** | **3** | **9.896** | **47,6** |

La CV sceglie un albero di 3 foglie. Il pruning elimina l'overfitting, ma un singolo albero resta poco accurato.

### Tappa 2: bootstrap (`tappa2_bootstrap.py`)

- **Campioni bootstrap** su un esempio giocattolo di 6 righe (A–F).
- **Probabilità che una riga non venga estratta:** $(1-1/n)^n \to e^{-1} \approx 0{,}368$. Su un campione del dataset reale le righe distinte sono il 63,3%.
- **Errore standard della media di `Appliances`.**
  - Con la formula $s/\sqrt{n}$: **0,73**.
  - Con il bootstrap su righe (B = 1000): **0,75**.
  - Con il **bootstrap a blocchi** (si ricampionano giorni interi): **2,57**.

Il bootstrap su righe tratta come indipendenti osservazioni che non lo sono e sottostima l'incertezza. È il primo segnale del problema che ritorna con l'errore OOB.

### Tappa 3: bagging ed errore OOB (`tappa3_bagging.py`)

- **Bagging implementato a mano:** 50 alberi profondi su campioni bootstrap, poi la media delle previsioni. MAE test **56,3 Wh**.
- **Lo stesso con `RandomForestRegressor(max_features=1.0)`** al variare di B.

| B | 1 | 10 | 50 | 100 | 300 |
|---|---|---|---|---|---|
| MAE test | 75,1 | 58,3 | 57,3 | 57,4 | 57,3 |
| MAE OOB | – | 39,7 | 35,1 | 34,6 | 34,4 |

Il bagging migliora l'albero singolo (66,3 → 57,3), ma la curva si appiattisce già da B ≈ 50.

L'errore OOB (34,4) è molto più ottimista del test (57,3). Con le righe consecutive nel training, una riga out-of-bag è circondata da righe quasi identiche usate per allenare. L'OOB misura l'interpolazione, non la previsione nel futuro.

### Tappa 4: Random Forest (`tappa4_rf.py`)

- **Effetto di m (`max_features`)** con 300 alberi, insieme alla **stima di ρ e σ²**.
  - Si allenano R = 10 foreste da B = 50 alberi su training set ricampionati.
  - La varianza delle previsioni viene scomposta in una parte *dentro* la foresta e in una parte *tra* foreste.
  - Il pavimento $\rho\sigma^2$ è il termine che non si riduce aumentando B, in $\text{Var} = \rho\sigma^2 + (1-\rho)\sigma^2/B$.

| m | ρ | σ² (Wh²) | pavimento ρσ² (Wh²) | MAE test | MAE OOB |
|---|---|---|---|---|---|
| 4 (bagging) | 0,08 | 9.012 | 725 | 57,3 | 34,4 |
| 3 | 0,05 | 9.302 | 498 | 56,2 | 34,0 |
| 2 (√p) | 0,03 | 9.421 | 296 | 53,5 | 33,7 |
| 1 | 0,02 | 8.948 | 166 | 52,5 | 34,3 |

Ridurre m decorrela gli alberi, come previsto dalla teoria. Però il MAE migliore (52,5) coincide con la baseline della media. Con queste 4 variabili l'errore è dominato da bias e rumore, non dalla varianza.

- **Importanza delle variabili** (m = 2): diminuzione media della RSS (`feature_importances_`, sul training) contro importanza per permutazione (sul test, 10 ripetizioni).

| variabile | diminuzione RSS | permutazione (Δ MAE) |
|---|---|---|
| `ora` | 0,26 | +17,1 Wh |
| `T_out` | 0,36 | +0,9 Wh |
| `RH_out` | 0,29 | +0,9 Wh |
| `giorno_sett` | 0,09 | +0,0 Wh |

La diminuzione della RSS favorisce le variabili continue con molte soglie possibili. La permutazione mostra che solo `ora` aiuta davvero a prevedere.

### Tappa 5: Random Forest sulla serie temporale (`tappa5.py`)

Tempo di esecuzione: circa 3 minuti.

1. **Variabili dal passato.** `prec_10min = shift(1)` e `media_ultima_ora = shift(1).rolling(6).mean()`.
   - Lo `shift` precede il `rolling`, così il valore da prevedere non entra mai nei predittori.
2. **Quattro gruppi di colonne:**
   - le 4 delle tappe precedenti;
   - tutte le misure;
   - tutte le misure + passato;
   - passato + ora + giorno.
3. **Scelta degli iperparametri** con `TimeSeriesSplit(n_splits=4)` sul solo training.
   - La griglia è `max_features` ∈ {1/3, √p, 1.0} × `min_samples_leaf` ∈ {1, 20, 50, 100, 200}, con 100 alberi.
   - Il ciclo è scritto esplicitamente: equivale a `GridSearchCV` con la stessa validazione.
   - Come riferimento, la persistenza sugli stessi fold ha un MAE di 29,7.
4. **Modello finale per ogni gruppo:** 500 alberi, riallenato su tutto il training e valutato una sola volta sul test.

| modello | m | foglia | MAE valid. | MAE test | RMSE test | R² | MAE OOB |
|---|---|---|---|---|---|---|---|
| media del training | – | – | – | 52,6 | 91,0 | 0,00 | – |
| persistenza | – | – | 29,7 | **26,6** | 66,4 | 0,47 | – |
| RF 4 colonne | √p | 200 | 52,4 | 46,0 | 83,5 | 0,16 | 52,2 |
| RF tutte le misure | 1.0 | 200 | 57,8 | 69,6 | 101,0 | −0,23 | 47,8 |
| RF tutte le misure + passato | 1.0 | 100 | 30,7 | 27,1 | 61,2 | 0,55 | 29,7 |
| **RF passato + ora + giorno** | √p | 20 | 30,4 | **27,0** | **60,1** | **0,56** | 29,8 |

5. **Importanza** nel modello "tutte le misure + passato".
   - `prec_10min` spiega il 96% della diminuzione della RSS.
   - Permutarla aumenta il MAE di 38,6 Wh.
   - Seguono `media_ultima_ora` (+2,7) e `ora` (+0,4). Tutte le altre variabili sono sotto 0,2 Wh.
6. **Esperimento con i default di scikit-learn** su tutte le misure (`max_features=1.0`, `min_samples_leaf=1`).
   - MAE **175,5 Wh**: il modello prevede in media 260 Wh contro una media reale di 96 Wh.
   - Con `max_features=1/3` e `min_samples_leaf=200` scende a **74,0 Wh**.

## Osservazioni principali

1. **La teoria si verifica.** Albero (66,3) → bagging (57,3) → Random Forest (52,5): la decorrelazione degli alberi si misura direttamente attraverso ρ.
2. **La varianza non è l'unico problema.** Senza informazione sul consumo recente nessuna configurazione va oltre la baseline della media. Aggiungere `prec_10min` dimezza l'errore (52,5 → 27,0), più di qualsiasi iperparametro.
3. **`min_samples_leaf` conta più di m.** Con dati così rumorosi, foglie più grandi (20–200 righe) riducono l'errore di validazione molto più che cambiare m.
4. **Gli alberi non estrapolano.** A maggio le temperature interne superano quelle del training. Il modello con tutte le misure peggiora (69,6) perché ogni foglia restituisce una media di righe già viste.
5. **La validazione deve rispettare il tempo.** Con split casuale o errore OOB le prestazioni risultano sovrastimate (OOB 34,4 contro test 57,3 nella tappa 3). La `TimeSeriesSplit` dà invece stime coerenti con il test.
6. **Attenzione ai default.** In scikit-learn `RandomForestRegressor` usa `max_features=1.0`: senza impostarlo si ottiene bagging, non un Random Forest.

## Come eseguire

Requisiti: Python 3.10 o superiore, con `numpy`, `pandas` e `scikit-learn`. Il codice è stato verificato con Python 3.13, NumPy 2.5, pandas 3.0 e scikit-learn 1.10.

```bash
git clone https://github.com/SimoDP/RandomForestTirocinio.git
cd RandomForestTirocinio

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install numpy pandas scikit-learn

python tappa1.py
python tappa2_bootstrap.py
python tappa3_bagging.py
python tappa4_rf.py
python tappa5.py                     # circa 3 minuti
```

Gli script leggono `dataset/energydata_complete.csv` con un percorso relativo: vanno eseguiti dalla cartella principale del repository.

Per salvare le versioni esatte dell'ambiente: `pip freeze > requirements.txt`. Per ricrearlo altrove: `pip install -r requirements.txt`.

## Autore

Simone Dal Prete, tirocinio con il prof. Alessandro Farinelli, dicembre 2026.
