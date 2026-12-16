import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1) Dati, colonne e split cronologico (come nella tappa 1)
df = pd.read_csv("dataset/energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"])
df["ora"] = df["date"].dt.hour
df["giorno_sett"] = df["date"].dt.day_of_week
colonne = ["ora", "giorno_sett", "T_out", "RH_out"]
X = df[colonne].values
y = df["Appliances"].values
taglio = int(len(df) * 0.8)
X_train, X_test = X[:taglio], X[taglio:]
y_train, y_test = y[:taglio], y[taglio:]
n = len(y_train)

# 2) Bagging "a mano": B alberi profondi, ognuno su un campione bootstrap
rng = np.random.default_rng(0)
B = 50
previsioni = np.zeros((B, len(y_test))) # previsioni è una matrice con tutti zeri con B righe e len(y_test) colonne
for b in range(B):
    indici = rng.integers(0, n, size=n)
    albero = DecisionTreeRegressor(random_state=b) # random_state rende riproducibile il risultato anche se non è obbligatorio per il funzionamento
    albero.fit(X_train[indici], y_train[indici]) # questa riga + indici fa il bootstrap
    previsioni[b] = albero.predict(X_test) # ciclo le righe di previsioni e metto il predict di X_test in ogni colonna di previsioni (ne ha 3947)
media_alberi = previsioni.mean(axis=0) # calcolo la media in verticale
print("bagging a mano, MAE test:", round(mean_absolute_error(y_test, media_alberi), 1))

# 3) Lo stesso con scikit-learn, per diversi valori di B, con errore OOB
for B in [1, 10, 50, 100, 300]:
    bag = RandomForestRegressor(n_estimators=B, max_features=1.0,
                                oob_score=(B >= 10), random_state=0, n_jobs=-1)
    bag.fit(X_train, y_train)
    mae_test = mean_absolute_error(y_test, bag.predict(X_test))
    riga = f"B={B}: MAE test {mae_test:.1f}"
    if B >= 10:
        mae_oob = mean_absolute_error(y_train, bag.oob_prediction_)
        riga += f", MAE OOB {mae_oob:.1f}"
    print(riga)
