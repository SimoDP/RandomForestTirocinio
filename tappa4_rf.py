import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# 1. Dati, colonne e split cronologico (come nelle tappe 1,2,3)
df = pd.read_csv("dataset/energydata_complete.csv")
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
for m in [4, 3, 2, 1]:                       # p = 4, e quando m = 4 diventa m=p cioè bagging
    rf = RandomForestRegressor(n_estimators=300, max_features=m, oob_score=True, random_state=0, n_jobs=-1) # qua oob_score abilita il calcolo del oob nel fit sotto, quindi è nel fit che calcoliamo oob. tramite fit salviamo in rf un array dove in ordine, ogni posizione i c'è la previsione media della i-esima riga del training
    rf.fit(X_train, y_train)
    mae_test = mean_absolute_error(y_test, rf.predict(X_test))
    mae_oob = mean_absolute_error(y_train, rf.oob_prediction_) # rf.oob_prediction_ returna nu arrau numpy con una previsione numerica per ogni riga di X_train, siccome ogni riga non è presente in tot alberi dei 300
    print(f"m={m}: MAE test {mae_test:.1f}, MAE OOB {mae_oob:.1f}")

# 3. Misurare rho e sigma^2: R training set diversi, una foresta per ciascuno
R, B = 10, 50
rng = np.random.default_rng(0)
n = len(y_train)
for m in [4, 3, 2, 1]:
    medie = np.zeros((R, len(y_test)))        # solita matrice con R righe e len(y_test) colonne
    varianze_dentro = np.zeros((R, len(y_test)))  # altra matrice con R righe e len(y_test) colonne
    for r in range(R):  # per ogni riga in R
        idx = rng.integers(0, n, size=n)       # n valori casuali tra 0 e n
        rf = RandomForestRegressor(n_estimators=B, max_features=m, random_state=r, n_jobs=-1)
        rf.fit(X_train[idx], y_train[idx])     # fino a qua ho creato B alberi con m feature allenati sulle righe prese casualmente da idx
        prev = np.stack([t.predict(X_test) for t in rf.estimators_]) # rf.estimators_ contiene lista degli alberi decisionali della foresta. quindi questa riga crea una matrice di B righe, una per ogni albero decisionale della foresta e ogni colonna è una singola previsione di tutti questi alberi
        medie[r] = prev.mean(axis=0)     # Media le previsioni dei 50 alberi per ogni colonna di prev e la salva nella riga r di medie
        varianze_dentro[r] = prev.var(axis=0)     # qua facciamo varianza al posto della media
    dentro = varianze_dentro.mean()          # variabilità media delle previsioni tra gli alberi della stessa foresta
    tra = medie.var(axis=0).mean() - dentro / B # stima della componente comune che resta anche facendo la media degli alberi
    sigma2 = dentro + tra                    # stima della varianza di un singolo albero, sommando le due componenti
    rho = tra / sigma2                       # stima della correlazione tra gli alberi, calcolata come tra / sigma2
    print(f"m={m}: sigma^2 {sigma2:,.0f}  rho {rho:.2f} pavimento rho*sigma^2 {rho*sigma2:,.0f}  var foresta B=50 {tra + dentro/B:,.0f}")

# 4. Importanza delle variabili per il RF con m = 2
rf = RandomForestRegressor(n_estimators=300, max_features=2, random_state=0, n_jobs=-1).fit(X_train, y_train)
imp_rss = rf.feature_importances_ # importanza di ogni feature per il modello rf
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=0, scoring="neg_mean_absolute_error", n_jobs=-1) # 5.2 della tappa 4, è un tipo Bunch. Per ogni feature di X_test, permutation_importance mescola i valori di quella colonna, lasciando invariate le altre, e calcola le previsioni con la foresta già addestrata. Poi misura quanto aumenta il MAE rispetto a quello ottenuto con i dati non mescolati. Ripete questa operazione n_repeats volte per ogni feature. perm raccoglie i risultati: perm.importances contiene gli aumenti del MAE di ogni ripetizione; perm.importances_mean ne calcola la media per feature e perm.importances_std la deviazione standard.
for c, a, b in zip(colonne, imp_rss, perm.importances_mean): # zip() abbina i valori nella stessa posizione e il for scorre una coppia di valori alla volta. In ogni giro, Python li assegna a c, a e b: prima il nome della feature, poi le due importanze corrispondenti.
    print(f"{c:12s} diminuzione RSS {a:.2f}   permutazione +{b:.1f} Wh di MAE")