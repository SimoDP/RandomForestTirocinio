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

def riassunto(nome, prev):
    mae = mean_absolute_error(y_test, prev)
    rmse = mean_squared_error(y_test, prev) ** 0.5
    print(f"{nome:40s} MAE {mae:5.1f}  RMSE {rmse:5.1f}  R2 {r2_score(y_test, prev):5.2f}")

# 3)Baseline
riassunto("media del training", np.full(len(y_test), y_train.mean())) # np.full(len(y_test), y_train.mean()) è array lungo tante righe quante ne ha y_test e in ogni posizione c'è la media del training
riassunto("persistenza (= 10 minuti prima)", test["prec_10min"].values)

# 4)Ricerca degli iperparametri con validazione a finestre, solo sul training --- tantissimi fit e predict e salva in migliori i parametri migliori di ogni elemento in grup
griglia = [(m, foglia) for m in [1/3, "sqrt", 1.0] for foglia in [1, 20, 50, 100, 200]] # creo una lista python base di tuple con tutte le combinazioni di m=[1/3, "sqrt", 1.0] e n_alberi=[1, 20, 50, 100, 200]
cv = TimeSeriesSplit(n_splits=4) # prendo blocco e divido in n_splits+1 pezzi consecutivi e alleno pezzo 1 e prevedo 2, alleno 1,2 e prevedo 3, etc quindi ho fatto n_splits previsioni
pers = [mean_absolute_error(y_train[va], train["prec_10min"].values[va])
        for _, va in cv.split(train)]
print(f"persistenza, MAE validazione {np.mean(pers):.1f}")
migliori = {}
for nome, colonne in gruppi.items():
    X = train[colonne].values
    risultati = []
    for m, foglia in griglia:
        errori = []
        for idx_tr, idx_va in cv.split(X):
            rf = RandomForestRegressor(n_estimators=100, max_features=m, min_samples_leaf=foglia, random_state=0, n_jobs=-1)
            rf.fit(X[idx_tr], y_train[idx_tr])
            errori.append(mean_absolute_error(y_train[idx_va], rf.predict(X[idx_va])))
        risultati.append((np.mean(errori), m, foglia))
        print(f"  {nome}: m={m if isinstance(m, str) else round(m, 2)}, "
              f"min_samples_leaf={foglia}: MAE validazione {np.mean(errori):.1f}")
    migliori[nome] = min(risultati, key=lambda r: r[0])
    print(f"  -> migliore per {nome}: MAE validazione {migliori[nome][0]:.1f}")

# 5)Modello finale per ogni gruppo: riallenato su tutto il training, valutato sul test --- alleniamo su tutto il training i valori degli iperparametri migliori trovati prima e controlliamo contro il y_test quanto bene va
for nome, colonne in gruppi.items():
    _, m, foglia = migliori[nome]
    rf = RandomForestRegressor(n_estimators=500, max_features=m, min_samples_leaf=foglia,
                               oob_score=True, random_state=0, n_jobs=-1)
    rf.fit(train[colonne].values, y_train)
    riassunto(f"RF {nome} (m={m if isinstance(m, str) else round(m, 2)}, foglia={foglia})",
              rf.predict(test[colonne].values))
    print(f"{'':40s} MAE OOB {mean_absolute_error(y_train, rf.oob_prediction_):.1f}")

# 6)Importanza per permutazione del modello finale ("tutte le misure + passato") --- faccio permutazione di ogni colonna per vedere quanto ognuna incide sulla predizione finale, stampo le 8 migliori.
colonne = gruppi["tutte le misure + passato"]
_, m, foglia = migliori["tutte le misure + passato"]
rf = RandomForestRegressor(n_estimators=500, max_features=m, min_samples_leaf=foglia,
                           random_state=0, n_jobs=-1).fit(train[colonne].values, y_train)
perm = permutation_importance(rf, test[colonne].values, y_test, n_repeats=5, random_state=0,
                              scoring="neg_mean_absolute_error", n_jobs=-1)
ordine = np.argsort(perm.importances_mean)[::-1]
for i in ordine[:8]:
    print(f"{colonne[i]:18s} permutazione +{perm.importances_mean[i]:.1f} Wh   "
          f"diminuzione RSS {rf.feature_importances_[i]:.2f}")
