import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error

# 1) Carico i dati e creo le colonne di calendario
df = pd.read_csv("dataset/energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"])
df["ora"] = df["date"].dt.hour
df["giorno_sett"] = df["date"].dt.day_of_week # .dt.weekday sarà deprecato

# 2) Scelgo predittori (X) e risposta (y)
colonne = ["ora", "giorno_sett", "T_out", "RH_out"]
X = df[colonne]
y = df["Appliances"]

# 3) Split cronologico: primo 80% train, ultimo 20% test
taglio = int(len(df) * 0.8)
X_train, X_test = X.iloc[:taglio], X.iloc[taglio:]
y_train, y_test = y.iloc[:taglio], y.iloc[taglio:]

# 4)Alberi di profondita' crescente
for prof in [1, 2, 4, 6, 10, None]:
    albero = DecisionTreeRegressor(max_depth=prof, random_state=0)
    albero.fit(X_train, y_train)
    mae_train = mean_absolute_error(y_train, albero.predict(X_train))
    mae_test = mean_absolute_error(y_test, albero.predict(X_test))
    print(prof, albero.get_n_leaves(), round(mae_train, 1), round(mae_test, 1)) #get_n_leaves returna il numero di foglie di un albero

# 5)Leggo un albero piccolo
piccolo = DecisionTreeRegressor(max_depth=2).fit(X_train, y_train)
print(export_text(piccolo, feature_names=colonne)) # export_text stampa una rappresentazione grafica dei nodi intermedi con le loro soglie, e nodi foglia con valore medio della loro scatola

# 6)Cost-complexity pruning: scelgo alpha con la cross-validation
grande = DecisionTreeRegressor(min_samples_leaf=5, random_state=0) # min_samples_leaf dice che ogni nodo foglia deve avere al minimo 5 righe di training
percorso = grande.cost_complexity_pruning_path(X_train, y_train)  # calcola tutti gli alphas utilizzabili per potare questo albero, returna un oggetto di tipo Bunch che è praticamente un dizionario
alfa_candidati = np.quantile(percorso.ccp_alphas, [0.5, 0.9, 0.99, 0.999])  # prendo questi 4 valori perchè quasi tutti gli a sono piccolissimi, scikit però divide la RSS su ogni riga (non su foglia)
cv = KFold(n_splits=5) # prepara la ricetta della cross-validation a 5 fold
for a in alfa_candidati:
    potato = DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=a, random_state=0)
    mse_cv = -cross_val_score(potato, X_train, y_train, cv=cv, scoring="neg_mean_squared_error").mean() # cross_val_score prende albero non allenato e tramite cv ricava lo scoring, in questo caso per ognuna delle 5 fold diverse calcoliamo MSE. cross_val_score returna un array con 5 valori negativi che invertiamo con il meno all'inizio e poi facciamo media di questi valori
    potato.fit(X_train, y_train)
    mae_test = mean_absolute_error(y_test, potato.predict(X_test))
    print(round(a, 1), potato.get_n_leaves(), round(mse_cv), round(mae_test, 1))