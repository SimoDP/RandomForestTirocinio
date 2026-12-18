import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1)Dati e nuove colonne
df = pd.read_csv("dataset/energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"])
df["ora"] = df["date"].dt.hour
df["giorno_sett"] = df["date"].dt.day_of_week
df["prec_10min"] = df["Appliances"].shift(1)                         # consumo 10 minuti prima
df["media_ultima_ora"] = df["Appliances"].shift(1).rolling(6).mean()  # media dei 6 valori PRIMA
df = df.dropna().reset_index(drop=True)          # siccome le prime 6 righe non hanno passato e hanno dei NaN (tipo in media_ultima_ora), non ha senso tenerle così tolgo le righe (axis=0 che è il default)

base = ["ora", "giorno_sett", "T_out", "RH_out"]
misure = [c for c in df.columns if c not in ["date", "Appliances", "rv1", "rv2", "prec_10min", "media_ultima_ora"]] # la prima cosa è elemento da aggiungere alla lista, poi ci sono le condizioni in ordine. praticamente tutte le colonne tranne quelle elencate nella lista.
passato = ["prec_10min", "media_ultima_ora"]
gruppi = {"4 colonne (tappe 1-4)": base,
          "tutte le misure": misure,
          "tutte le misure + passato": misure + passato,
          "passato + ora + giorno": passato + ["ora", "giorno_sett"]}

# 2)Split cronologico 80/20
taglio = int(len(df) * 0.8)
train, test = df.iloc[:taglio], df.iloc[taglio:]
y_train, y_test = train["Appliances"].values, test["Appliances"].values

def riassunto(nome, prev): # funzione che chiameremo per valutare le performance di un modello
    mae = mean_absolute_error(y_test, prev)
    rmse = mean_squared_error(y_test, prev) ** 0.5
    print(f"{nome:40s} MAE {mae:5.1f}  RMSE {rmse:5.1f}  R2 {r2_score(y_test, prev):5.2f}")

# 3)Baseline
riassunto("media del training", np.full(len(y_test), y_train.mean())) # np.full(len(y_test), y_train.mean()) è array lungo tante righe quante ne ha y_test e in ogni posizione c'è la media del training
riassunto("persistenza (= 10 minuti prima)", test["prec_10min"].values)

# 4) Scelta degli iperparametri con la validazione a finestre (solo sul training)
valori_m = [1/3, "sqrt", 1.0]           # quante colonne a ogni taglio: un terzo, radice di p, tutte
valori_foglia = [1, 20, 50, 100, 200]   # quante righe minimo in ogni foglia
cv = TimeSeriesSplit(n_splits=4)        # 4 giri: alleno sul passato, misuro sul pezzo dopo

# la persistenza misurata sugli stessi 4 pezzi di validazione, per avere un confronto
errori_pers = []
for idx_tr, idx_va in cv.split(train):  # cv.split(train) fa n_splits cicli, in ogni ciclo returna un array di indici di train usato per allenare e un altro array di indici usati per validare il modello
    errori_pers.append(mean_absolute_error(y_train[idx_va], train["prec_10min"].values[idx_va])) # calcolo MAE di ogni blocco validatore temporale della TimeSeriesSplit con la previsione dei precedenti 10 minuti delle stesse righe
print("persistenza, MAE validazione", round(np.mean(errori_pers), 1))

# facciamo manualmente quello che GridSearchCV farebbe in modo automatico e semplice
migliori = {}                 # qui salvo, per ogni coppia chiave-valore dentro gruppi, la coppia (m, foglia) migliore
for nome in gruppi:
    colonne = gruppi[nome]
    X = train[colonne].values
    miglior_errore = None               # ancora nessun errore misurato
    for m in valori_m:                  # per ogni valore m possibile
        for foglia in valori_foglia:    # e per ogni valore min_samples_leaf possibile
            # provo questa coppia (m, foglia) sui 4 giri della validazione
            errori = []
            for idx_tr, idx_va in cv.split(X):
                rf = RandomForestRegressor(n_estimators=100, max_features=m, min_samples_leaf=foglia, random_state=0, n_jobs=-1)
                rf.fit(X[idx_tr], y_train[idx_tr])
                errori.append(mean_absolute_error(y_train[idx_va], rf.predict(X[idx_va])))
            errore_medio = np.mean(errori)      # usiamo la media dei n_splits MAE calcolati per valutare quale combinazione di iperparametri è il migliore
            print("  ", nome, "| m =", m, "| foglia =", foglia, "| MAE validazione", round(errore_medio, 1))
            if miglior_errore is None or errore_medio < miglior_errore:     # miglior_errore contiene 
                miglior_errore = errore_medio
                miglior_m = m       # in python for/if/while non creano un nuovo scope, quindi queste variabili non muoiono dopo la fine dell'if
                miglior_foglia = foglia
    migliori[nome] = (miglior_m, miglior_foglia)
    print("  -> migliore per", nome, "| m =", miglior_m, "| foglia =", miglior_foglia, "| MAE validazione", round(miglior_errore, 1))

# 5) Modello finale per ogni gruppo: riallenato su tutto il training con la coppia migliore, valutato sul test
for nome in gruppi:
    colonne = gruppi[nome]
    m, foglia = migliori[nome]          # la coppia scelta al punto 4
    rf = RandomForestRegressor(n_estimators=500, max_features=m, min_samples_leaf=foglia,
                               oob_score=True, random_state=0, n_jobs=-1)
    rf.fit(train[colonne].values, y_train)
    riassunto("RF " + nome, rf.predict(test[colonne].values))
    print("     MAE OOB", round(mean_absolute_error(y_train, rf.oob_prediction_), 1))

# 6) Importanza delle colonne nel modello "tutte le misure + passato"
colonne = gruppi["tutte le misure + passato"]
m, foglia = migliori["tutte le misure + passato"]
rf = RandomForestRegressor(n_estimators=500, max_features=m, min_samples_leaf=foglia,
                           random_state=0, n_jobs=-1)
rf.fit(train[colonne].values, y_train)
perm = permutation_importance(rf, test[colonne].values, y_test, n_repeats=5, random_state=0, scoring="neg_mean_absolute_error", n_jobs=-1) # misura quanto il modello dipende da ciascuna colonna.
tabella = pd.DataFrame({"colonna": colonne,
                        "permutazione_Wh": perm.importances_mean,
                        "diminuzione_RSS": rf.feature_importances_})
tabella = tabella.sort_values("permutazione_Wh", ascending=False)   # sorto dalla più importante alla meno importante
print(tabella.head(8).round(2))


# 7) Esperimento: tutte le misure con i valori di default di scikit-learn
#    (max_features=1.0 cioè bagging puro, min_samples_leaf=1 cioè foglie da una riga)
colonne = gruppi["tutte le misure"]
rf_default = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
rf_default.fit(train[colonne].values, y_train)
prev_default = rf_default.predict(test[colonne].values)
riassunto("RF tutte le misure, default", prev_default)
print("     media vera del test", round(y_test.mean(), 1), "| media delle previsioni", round(prev_default.mean(), 1))

# stesso modello cambiando solo due iperparametri
rf_regolato = RandomForestRegressor(n_estimators=300, max_features=1/3, min_samples_leaf=200, random_state=0, n_jobs=-1)
rf_regolato.fit(train[colonne].values, y_train)
riassunto("RF tutte le misure, m=1/3 foglia=200", rf_regolato.predict(test[colonne].values))