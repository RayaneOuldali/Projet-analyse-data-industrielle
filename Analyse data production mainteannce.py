import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

# pip install openpyxl scikit-learn (si besoin)
from sklearn.metrics import roc_auc_score

# =====================================================================
# 1. CHARGEMENT DES FICHIERS
# =====================================================================
dossier = os.path.dirname(os.path.abspath(__file__))

capteurs_prepares_df = pd.read_csv(os.path.join(dossier, "capteurs_prepares.csv"), sep=";")
ProdConnect_2026_df = pd.read_excel(
    os.path.join(dossier, "ProdConnect_2026.xlsx"), sheet_name="Interventions"
)

print(capteurs_prepares_df.columns)
print(ProdConnect_2026_df.columns)
print("fin")

# Renommage + dates au même format (sans l'heure) des deux côtés
ProdConnect_2026_df = ProdConnect_2026_df.rename(columns={"Date": "Date_panne"})
ProdConnect_2026_df["Date_panne"] = pd.to_datetime(ProdConnect_2026_df["Date_panne"]).dt.normalize()
capteurs_prepares_df["Date"] = pd.to_datetime(capteurs_prepares_df["Date"]).dt.normalize()

variables = ["Temperature_C", "Vibration_mm_s", "Pression_bar", "Courant_A", "Taux_rebut_pct"]

# =====================================================================
# 2. STATS GLOBALES DES VARIABLES
#    (calculées sur les capteurs seuls : un merge sur ID_machine répéterait
#     chaque mesure pour chaque intervention et fausserait les moyennes)
# =====================================================================
print("============================================== VARIABLES STATS ==============================================")
stat = capteurs_prepares_df.select_dtypes(include="number").agg(["mean", "min", "max", "median"]).T
print(stat)

# =====================================================================
# 3. UNE LIGNE PAR PANNE : mesures le jour de la panne
# =====================================================================
print("============================================== STATS PANNES ==============================================")
pannes = ProdConnect_2026_df[["ID_intervention", "ID_machine", "Date_panne", "Type_panne"]]

stats_panne = pannes.merge(
    capteurs_prepares_df,
    left_on=["ID_machine", "Date_panne"],
    right_on=["ID_machine", "Date"],
    how="left",
    validate="one_to_one",  # erreur si une machine a 2 mesures le même jour
).drop(columns="Date")

print("########################################## info base ##########################################")
print(stats_panne.columns)
print(stats_panne.head())
print("Nombre de pannes :", stats_panne.shape[0])
print(stats_panne["Type_panne"].value_counts())

# =====================================================================
# 4. CORRECTION DU BUG : création de lab
#    lab = TOUTES les mesures, étiquetées avec le type de la prochaine
#    panne de la même machine (dans les 3 jours), sinon "Aucune".
#    Sans lignes "Aucune", la référence est vide et tout vaut NaN.
# =====================================================================
FENETRE = "3D"  # essayer aussi "1D", "7D"

inter = ProdConnect_2026_df[["ID_machine", "Date_panne", "Type_panne"]].copy()
inter = inter[inter["Type_panne"] != "Preventive"]  # maintenance planifiée, pas une panne

lab = pd.merge_asof(
    capteurs_prepares_df.sort_values("Date"),
    inter.sort_values("Date_panne"),
    left_on="Date",
    right_on="Date_panne",
    by="ID_machine",
    direction="forward",
    tolerance=pd.Timedelta(FENETRE),
)
lab["Type_panne"] = lab["Type_panne"].fillna("Aucune")

print("============================================== MESURES ETIQUETEES (lab) ==============================================")
print(lab["Type_panne"].value_counts())

# =====================================================================
# 5. ANALYSE : variables dominantes par type de panne
# =====================================================================
print("============================================== ANALYSE CAUSES PANNES ==============================================")

# 5a. Écart à la normale, en écarts-types
ref = lab[lab["Type_panne"] == "Aucune"][variables]
moy = lab.groupby("Type_panne")[variables].mean().drop("Aucune")
ecart = (moy - ref.mean()) / ref.std()
print(ecart.round(2))

for panne, ligne in ecart.iterrows():
    classement = ligne.reindex(ligne.abs().sort_values(ascending=False).index)
    print(f"\n{panne}")
    print(classement.round(2))

# 5b. Pouvoir discriminant (AUC "une panne contre Aucune", variable par variable)
print("============================================== DOMINANCE (AUC) ==============================================")
res = {}
for t in lab["Type_panne"].unique():
    if t == "Aucune":
        continue
    sub = lab[lab["Type_panne"].isin([t, "Aucune"])]
    y = sub["Type_panne"] == t
    res[t] = {v: roc_auc_score(y, sub[v].fillna(sub[v].median())) for v in variables}

auc = pd.DataFrame(res).T
dominance = ((auc - 0.5).abs() * 2).round(2)  # 0 = aucun pouvoir, 1 = sépare parfaitement
print(dominance)

for t, ligne in dominance.iterrows():
    print(t, "->", ligne.sort_values(ascending=False).head(2).index.tolist())

# =====================================================================
# 6. GRAPHIQUES (décommenter pour afficher)
# =====================================================================
"""
# Nombre de pannes par type, avec les valeurs sur les barres
ax = stats_panne["Type_panne"].value_counts().plot(
    kind="bar", figsize=(8, 4), title="Distribution des pannes"
)
ax.set_xlabel("")
ax.set_ylabel("Nombre de pannes")
ax.bar_label(ax.containers[0])
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Heatmap des écarts à la normale (pip install seaborn)
import seaborn as sns
sns.heatmap(ecart, annot=True, cmap="coolwarm", center=0)
plt.title("Écart à la normale (en écarts-types)")
plt.tight_layout()
plt.show()
"""