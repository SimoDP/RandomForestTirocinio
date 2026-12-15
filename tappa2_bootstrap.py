import numpy as np
import pandas as pd

# 1. Tre campioni bootstrap delle 6 righe A-F
consumi = np.array([50, 60, 90, 110, 300, 200])
nomi = np.array(["A", "B", "C", "D", "E", "F"])
rng = np.random.default_rng(1)
for b in range(3):
    indici = rng.integers(0, 6, size=6)
    print("campione", b + 1, "".join(nomi[indici]), "media", round(consumi[indici].mean(), 1))

# 2. Probabilita' che una riga NON venga mai estratta: (1 - 1/n)^n
for n in [2, 6, 100, 19735]:
    print(n, round((1 - 1 / n) ** n, 3))

# 3. Il dataset vero
df = pd.read_csv("energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"])
y = df["Appliances"].values
n = len(y)

# 3a. Quante righe diverse ci sono in un campione bootstrap?
indici = rng.integers(0, n, size=n)
print("righe diverse:", round(len(np.unique(indici)) / n, 3))

# 3b. Errore standard della media: formula contro bootstrap
B = 1000
medie = np.empty(B)
for b in range(B):
    indici = rng.integers(0, n, size=n)
    medie[b] = y[indici].mean()
print("SE formula:", round(y.std(ddof=1) / np.sqrt(n), 3))
print("SE bootstrap:", round(medie.std(ddof=1), 3))
print("intervallo 95%:", np.percentile(medie, [2.5, 97.5]).round(1))

# 3c. Bootstrap a blocchi: si estraggono giorni interi, non righe
giorni = [g["Appliances"].values for _, g in df.groupby(df["date"].dt.date)]
D = len(giorni)
medie_blocchi = np.empty(B)
for b in range(B):
    scelti = rng.integers(0, D, size=D)
    campione = np.concatenate([giorni[j] for j in scelti])
    medie_blocchi[b] = campione.mean()
print("SE bootstrap a blocchi (giorni):", round(medie_blocchi.std(ddof=1), 3))
