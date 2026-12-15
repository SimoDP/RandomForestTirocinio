import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# 1. Dati, colonne e split cronologico (come nelle tappe 1-3)
df = pd.read_csv("energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"])
df["ora"] = df["date"].dt.hour
df["giorno_sett"] = df["date"].dt.weekday
colonne = ["ora", "giorno_sett", "T_out", "RH_out"]
X = df[colonne].values
y = df["Appliances"].values
taglio = int(len(df) * 0.8)
X_train, X_test = X[:taglio], X[taglio:]
y_train, y_test = y[:taglio], y[taglio:]

# 2. Effetto di m (max_features) su errore test e OOB
for m in [4, 3, 2, 1]:                       # m = 4 = p  ->  bagging
    rf = RandomForestRegressor(n_estimators=300, max_features=m,
                               oob_score=True, random_state=0, n_jobs=-1)
    rf.fit(X_train, y_train)
    mae_test = mean_absolute_error(y_test, rf.predict(X_test))
    mae_oob = mean_absolute_error(y_train, rf.oob_prediction_)
    print(f"m={m}: MAE test {mae_test:.1f}, MAE OOB {mae_oob:.1f}")

# 3. Misurare rho e sigma^2: R training set diversi, una foresta per ciascuno
R, B = 10, 50
rng = np.random.default_rng(0)
n = len(y_train)
for m in [4, 3, 2, 1]:
    medie = np.zeros((R, len(y_test)))      # previsione della foresta, per giro
    varianze_dentro = np.zeros((R, len(y_test)))  # quanto differiscono i suoi alberi
    for r in range(R):
        idx = rng.integers(0, n, size=n)    # un "altro" training set
        rf = RandomForestRegressor(n_estimators=B, max_features=m,
                                   random_state=r, n_jobs=-1)
        rf.fit(X_train[idx], y_train[idx])
        prev = np.stack([t.predict(X_test) for t in rf.estimators_])
        medie[r] = prev.mean(axis=0)
        varianze_dentro[r] = prev.var(axis=0)
    dentro = varianze_dentro.mean()          # parte che la media puo' togliere
    tra = medie.var(axis=0).mean() - dentro / B  # parte comune a tutti gli alberi
    sigma2 = dentro + tra                    # varianza di un albero solo
    rho = tra / sigma2
    print(f"m={m}: sigma^2 {sigma2:,.0f}  rho {rho:.2f}  "
          f"pavimento rho*sigma^2 {rho*sigma2:,.0f}  var foresta B=50 {tra + dentro/B:,.0f}")

# 4. Importanza delle variabili per il RF con m = 2
rf = RandomForestRegressor(n_estimators=300, max_features=2,
                           random_state=0, n_jobs=-1).fit(X_train, y_train)
imp_rss = rf.feature_importances_
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=0,
                              scoring="neg_mean_absolute_error", n_jobs=-1)
for c, a, b in zip(colonne, imp_rss, perm.importances_mean):
    print(f"{c:12s} diminuzione RSS {a:.2f}   permutazione +{b:.1f} Wh di MAE")
