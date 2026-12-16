import numpy as np
import pandas as pd

# 1)Tre campioni bootstrap delle 6 righe A-F
consumi = np.array([50, 60, 90, 110, 300, 200])
nomi = np.array(["A", "B", "C", "D", "E", "F"])
rng = np.random.default_rng(1) # rng è una variabile contenente un oggetto di tipo numpy.random.Generator con seme dell'oggetto =1
for b in range(3):
    indici = rng.integers(0, 6, size=6) # chiedo al generatore rng di estrarre 6 numeri (size=6) tra 0 e 6 (0 incluso e 6 escluso) 
    string = "".join(nomi[indici]) # nomi[indici] è array con dentro i caratteri di nomi presi casualmente da indici, li unisco con il join tutti attaccati in fila
    print("campione", b + 1, string, "media", round(consumi[indici].mean(), 1)) # stampo, round(...) contiene la media dei consumi delle righe scelte da indici

# 2)Probabilita' che una riga NON venga mai estratta: (1 - 1/n)^n
for n in [2, 6, 100, 19735]:
    print(n, round((1 - 1 / n) ** n, 3))

# 3)Il dataset vero
df = pd.read_csv("dataset/energydata_complete.csv")
df["date"] = pd.to_datetime(df["date"]) # praticamente pd.read_csv legge la colonna date come stringa, così la trasformiamo in un oggetto di tipo Datetime
y = df["Appliances"].values # trasformo la colonna di pandas in un array numpy
n = len(y) # lunghezza dell'array numpy, 

# 3a)Quante righe diverse ci sono in un campione bootstrap?
indici = rng.integers(0, n, size=n)
print("righe diverse:", round(len(np.unique(indici)) / n, 3)) # np.unique returna array numpy ordinato con valori unici, senza doppioni

# 3b)Errore standard della media: formula contro bootstrap
B = 1000  # B rappresenta il numero di dataset creati fittizzi
medie = np.empty(B)
for b in range(B): # ripeto 1000 volte con b da 0 a 999
    indici = rng.integers(0, n, size=n)
    medie[b] = y[indici].mean()
# alla fine del ciclo for medie conterrà in ogni posizione la media dei valori Appliances presi casualmente del dataset fittizio creato in quel ciclo
print("SE formula:", round(y.std(ddof=1) / np.sqrt(n), 3)) # SE secondo la formula delle slide del bagging
print("SE bootstrap:", round(medie.std(ddof=1), 3)) # SE calcolato tramite il puro bagging
print("intervallo 95%:", np.percentile(medie, [2.5, 97.5]).round(1))

# 3c. Bootstrap a blocchi: si estraggono giorni interi, non righe
giorni = []
for data, gruppo in df.groupby(df["date"].dt.date): # groupby qua raggruppa le righe dell'intero dataframe secondo la colonna "date", ma siccome contiene anche l'orario usiamo .dt.date per prendere solo la data (quindi raggruppo per giorno). returna oggetto Groupby con ogni data associata a un dataframe con le righe tagliate 
    giorni.append(gruppo["Appliances"].values) # appendo a giorni per ogni ciclo un array di valori appliances, quindi giorni sarà una lista di array dove ogni array rappresenta una data diversa in ordine passato->futuro
D = len(giorni) # quanti giorni ci sono
medie_blocchi = np.empty(B) # array lungo 1000, conterrà la media di ogni campione fittizio creato
for b in range(B):
    scelti = rng.integers(0, D, size=D)
    campione = np.concatenate([giorni[j] for j in scelti]) # [giorni[j] for j in scelti] crea una lista (python base) di array numpy. gli array sono stati pescati da giorni a caso secondo il random di scelti, poi con np.concatenate unisco tutti gli array in uno unico 
    medie_blocchi[b] = campione.mean() 
print("SE bootstrap a blocchi (giorni):", round(medie_blocchi.std(ddof=1), 3))

# Nel 3c creiamo 1.000 dataset finti pescando con reinserimento 137 giorni interi, ognuno con tutte le sue righe. 
# Su ogni dataset calcoliamo la media di Appliances e poi la deviazione standard delle 1.000 medie. 
# Questo SE (2,57 Wh) è circa 3,4 volte quello che si ottiene pescando righe singole (0,75 Wh), perché i giorni interi 
# conservano il legame tra righe vicine nel tempo.
