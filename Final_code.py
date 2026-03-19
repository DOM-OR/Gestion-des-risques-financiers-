import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm

##### Question 1 : Extrasion de la base de données finals 

### Télécharger les données CAC 40 (journalières)

ticker = "^FCHI"
raw = yf.download(ticker, start="2021-01-01", interval="1d", auto_adjust=False)

### ou sinon si celle-ci ne fonctionne pas alors directement mettre ce lien pour ensuite faire ceci ###
# https://finance.yahoo.com/quote/%5EFCHI/history/?utm_source=chatgpt.com&guce_referrer=aHR0cHM6Ly9jaGF0Z3B0LmNvbS8&guce_referrer_sig=AQAAAJb0nb85VZ20_NeH9bTQK4GFqymyvAwORmhYpCsEgPbpEt4Xd0_Sohx_P0Qqgr36pQT_TozQLrNcbQj-D9tLAwr_3fycQ_9AMGByj_2tzAASwMi9K6fNpZGazJ6b9TQQHec2iSpogesOL1N3OeRFQZo2USnMtEaDauh7mPF1ikJs&period1=1612796226&period2=1770562621
# # --- Charger les données depuis le CSV
# csv_path = "/.../.../CAC40_daily_yahoo.csv" => votre chemin
# df = pd.read_csv(csv_path)
#
# # Adapte selon les noms de colonnes possibles
# # On essaie d'abord Date/Close comme Yahoo, sinon Date/Price si tu l'as déjà renommé
# if "Price" not in df.columns:
#     if "Close" in df.columns:
#         df = df[["Date", "Close"]].rename(columns={"Close": "Price"})
#     else:
#         raise ValueError("Le CSV doit contenir soit 'Price', soit 'Close', et une colonne 'Date'.")
#
# # --- Nettoyage / tri
# df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
# df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
# df = df.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)
#
# print(df.head())

# --- FIX MultiIndex (yfinance peut renvoyer des colonnes multi-niveaux)
if isinstance(raw.columns, pd.MultiIndex):
    # Cas fréquent : niveau "Ticker" présent
    if ticker in raw.columns.get_level_values(-1):
        raw = raw.xs(ticker, level=-1, axis=1)
    elif ticker in raw.columns.get_level_values(0):
        raw = raw[ticker]
    # Après extraction, on garde juste les noms OHLCV
    raw.columns = raw.columns.get_level_values(0)

# Garder Date + Close (renommé Price)
dfa = raw.reset_index()[["Date", "Close"]].rename(columns={"Close": "Price"})

print(dfa.head())
print("Nombre lignes:", len(dfa))

### Nettoyage / tri

dfa["Date"] = pd.to_datetime(dfa["Date"], errors="coerce")
dfa["Price"] = pd.to_numeric(dfa["Price"], errors="coerce")

dfa = dfa.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)

print("Période disponible:", dfa["Date"].min().date(), "->", dfa["Date"].max().date())
print("Nombre d'observation", len(dfa))

print(dfa["Date"].diff().value_counts().head(10))

##### Question 2 : Calculer, pour chaque jour de la dernière année, la VaR à 99% predit pour le lendemain, en utilisant les données 
##### sur les deux années qui pr´ec`edent ce jour, par la m´ethode paramétrique normale et par la m´ethode empirique.

### Rendements log

dfa["Return"] = np.log(dfa["Price"] / dfa["Price"].shift(1))
dfa = dfa.dropna(subset=["Return"]).reset_index(drop=True)

### Dernière année (calendrier)

end_date = dfa["Date"].max()
start_last_year = end_date - pd.DateOffset(years=1)
df_last_year = dfa[dfa["Date"] >= start_last_year].copy()

print("Nb jours (dernière année):", len(df_last_year))

### VaR 99% (paramétrique normale + historique)
### Fenêtre = 2 ans calendaires avant t

alpha = 0.01
VaR_param, VaR_hist, dates_t, realized_next = [], [], [], []

# Important: on itère sur les indices dfa (car df_last_year garde les index d'origine)
for idx in df_last_year.index[:-1]:
    t_date = dfa.loc[idx, "Date"]
    start_2y = t_date - pd.DateOffset(years=2)

    sample = dfa.loc[(dfa["Date"] >= start_2y) & (dfa["Date"] <= t_date), "Return"]

    mu = sample.mean()
    sigma = sample.std(ddof=1)

    var_param = -(mu + norm.ppf(alpha) * sigma)
    var_hist  = -np.quantile(sample, alpha)

    dates_t.append(t_date)
    realized_next.append(dfa.loc[idx + 1, "Return"])
    VaR_param.append(var_param)
    VaR_hist.append(var_hist)

results = pd.DataFrame({
    "Date_t": dates_t,
    "Real-prédict": realized_next,
    "Var_paramétrique": VaR_param,
    "Var_empirique": VaR_hist
})

mean_var_param = results["Var_paramétrique"].mean()
mean_var_hist  = results["Var_empirique"].mean()

print("VaR 99% moyenne (paramétrique) :", mean_var_param)
print("VaR 99% moyenne (empirique)    :", mean_var_hist)

print(results.head())
print("Nombre de VaR calculées:", len(results))

# pour voir l'ensemble des résultats des VAR (emprique et paramétrique)
results.to_csv("VaR_CAC40_99.csv", index=False)

##### Question 3 : comparer, pour tous les jours de cette dernière année de données, la VaR prédite avec les pertes actuelles, 
##### et en tirer des conclusions sur la qualité de la prédiction. 

### Backtesting VaR : violations

# Pertes réalisées
results["Loss_t_plus_1"] = -results["Real-prédict"]

# Violations (exceptions)
results["Violation_param"] = (
    results["Loss_t_plus_1"] > results["Var_paramétrique"]
)

results["Violation_hist"] = (
    results["Loss_t_plus_1"] > results["Var_empirique"]
)

### Statistiques de backtesting

N = len(results)
alpha = 0.01
expected_violations = N * alpha

viol_param = results["Violation_param"].sum()
viol_hist  = results["Violation_hist"].sum()

print("=== Backtesting VaR 99% ===")
print(f"Nombre d'observations           : {N}")
print(f"Violations attendues (1%)       : {expected_violations:.2f}")
print(f"Violations VaR paramétrique     : {viol_param}")
print(f"Violations VaR historique       : {viol_hist}")

print(f"Taux violation paramétrique     : {viol_param / N:.4%}")
print(f"Taux violation historique       : {viol_hist / N:.4%}")

##### Question 4 : Calculer aussi, pour chaque jour, le Expected Shortfall au niveau de confiance de 97.5% 
##### et faire du backtesting de ce ES. Vous detaillerez la méthode que vous avez utiliser pour calculer le ES. ####

###  ES 97.5% (alpha = 2.5%) + backtesting

alpha_es = 0.025  # car niveau de confiance = 97.5%

ES_hist, ES_param = [], []

for idx in df_last_year.index[:-1]:
    t_date = dfa.loc[idx, "Date"]
    start_2y = t_date - pd.DateOffset(years=2)

    sample = dfa.loc[(dfa["Date"] >= start_2y) & (dfa["Date"] <= t_date), "Return"]

    # pertes historiques
    losses = -sample

    # ---- Historique : VaR puis ES = moyenne des pertes au-delà de la VaR
    var_hist_es = np.quantile(losses, 1 - (1 - 0.975))  # = quantile 0.975 des pertes = quantile 0.025 des rendements en signe opposé
    tail_losses = losses[losses > var_hist_es]

    # Sécurité si jamais tail vide (très rare si fenêtre grande)
    es_hist = tail_losses.mean() if len(tail_losses) > 0 else np.nan
    ES_hist.append(es_hist)

    # ---- Paramétrique normale (optionnel, cohérent avec ta VaR param)
    mu = sample.mean()
    sigma = sample.std(ddof=1)

    # ES pour pertes sous normalité via formule fermée sur les rendements
    # VaR sur rendement: q = mu + sigma*z_alpha
    # ES sur rendement: mu - sigma * phi(z_alpha)/alpha
    z = norm.ppf(alpha_es)
    es_return = mu - sigma * norm.pdf(z) / alpha_es
    es_param = -es_return
    ES_param.append(es_param)

# Ajouter à results (mêmes dates/indices)
results["ES_97_5_historical_for_t_plus_1"] = ES_hist
results["ES_97_5_parametric_for_t_plus_1"] = ES_param

# Backtesting ES (simple et standard)

results["Loss_t_plus_1"] = -results["Real-prédict"]

# On définit les Dépassement" selon la VaR correspondante à 97.5%

# VaR 97.5% sur la même boucle, en utilisant les pertes
VaR975_hist, VaR975_param = [], []
for idx in df_last_year.index[:-1]:
    t_date = dfa.loc[idx, "Date"]
    start_2y = t_date - pd.DateOffset(years=2)
    sample = dfa.loc[(dfa["Date"] >= start_2y) & (dfa["Date"] <= t_date), "Return"]

    mu = sample.mean()
    sigma = sample.std(ddof=1)

    # VaR 97.5% (alpha=2.5%) sur rendements => VaR = -(mu + z*sigma)
    z = norm.ppf(alpha_es)
    VaR975_param.append(-(mu + z * sigma))

    # Historique
    VaR975_hist.append(-np.quantile(sample, alpha_es))

results["VaR_97_5_param_for_t_plus_1"] = VaR975_param
results["VaR_97_5_hist_for_t_plus_1"] = VaR975_hist

# Exceedance indicators
results["Exceed_hist_97_5"] = results["Loss_t_plus_1"] > results["VaR_97_5_hist_for_t_plus_1"]
results["Exceed_param_97_5"] = results["Loss_t_plus_1"] > results["VaR_97_5_param_for_t_plus_1"]

# Backtest ES: moyenne des pertes conditionnelles vs ES (sur jours d'exceedance)
ex_hist = results[results["Exceed_hist_97_5"]].copy()
ex_param = results[results["Exceed_param_97_5"]].copy()

print("\n=== Backtesting ES 97.5% ===")
print("Nb jours total:", len(results))

print("\n-- Historique --")
print("Nb Dépassement:", len(ex_hist))
if len(ex_hist) > 0:
    print("Moyenne pertes Dépassement):", ex_hist["Loss_t_plus_1"].mean())
    print("Moyenne ES prédit Dépassement):", ex_hist["ES_97_5_historical_for_t_plus_1"].mean())

print("\n-- Paramétrique --")
print("Nb Dépassement:", len(ex_param))
if len(ex_param) > 0:
    print("Moyenne pertes Dépassement:", ex_param["Loss_t_plus_1"].mean())
    print("Moyenne ES prédit Dépassement:", ex_param["ES_97_5_parametric_for_t_plus_1"].mean())

