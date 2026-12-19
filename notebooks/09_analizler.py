import sys
sys.path.append(".")

import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from src.config import SEED
from src.data import load_data
from src.preprocess import on_isleme_olustur

warnings.filterwarnings("ignore")

df = load_data()
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)      # 05/07 ile aynı bölme
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # 05 ile aynı katlar

with open("results/en_iyi_ayarlar.json") as f:
    ayar = json.load(f)
modeller = {
    "CART": DecisionTreeClassifier(**ayar["CART"], random_state=SEED),
    "Naive Bayes": GaussianNB(**ayar["Naive Bayes"]),
    "k-NN": KNeighborsClassifier(**ayar["k-NN"]),
    "Random Forest": RandomForestClassifier(**ayar["Random Forest"], random_state=SEED, n_jobs=-1),
}

# ===== 1) Katman bazında AUC ve eşleştirilmiş t testi (yalnızca EĞİTİM verisi) =====
fold_auc = {}
for ad, m in modeller.items():
    boru = Pipeline([("on_isleme", on_isleme_olustur(X)), ("model", m)])
    fold_auc[ad] = cross_val_score(boru, X_train, y_train, cv=cv, scoring="roc_auc")
fa = pd.DataFrame(fold_auc)
print("Kat bazında ROC-AUC:")
print(fa.round(4).to_string())
satir = []
for ad in ["CART", "Naive Bayes", "k-NN"]:
    fark = fa["Random Forest"] - fa[ad]
    t, p = stats.ttest_rel(fa["Random Forest"], fa[ad])
    satir.append({"karsilastirma": f"Random Forest - {ad}",
                  "ort_fark": round(fark.mean(), 4), "t": round(t, 2), "p": round(p, 3),
                  "RF_onde_olan_kat": int((fark > 0).sum())})
an = pd.DataFrame(satir)
print("\nEşleştirilmiş t testi (5 kat, ROC-AUC):")
print(an.to_string(index=False))
fa.to_csv("results/kat_auc.csv", index=False)
an.to_csv("results/anlamlilik.csv", index=False)

# ===== 2) Test kümesinde Random Forest hata analizi =====
rf = Pipeline([("on_isleme", on_isleme_olustur(X)), ("model", modeller["Random Forest"])])
rf.fit(X_train, y_train)
p = rf.predict_proba(X_test)[:, 1]
tahmin = (p >= 0.5).astype(int)
T = X_test.copy()
T["gercek"] = y_test.values
T["tahmin"] = tahmin
T["olasilik"] = p
T["ay_grubu"] = pd.cut(T["tenure"], [-1, 12, 24, 48, 100], labels=["0-12", "13-24", "25-48", "49+"])
print("\nKarışıklık: kaçırılan (FN) =", int(((T.gercek == 1) & (T.tahmin == 0)).sum()),
      " yanlış alarm (FP) =", int(((T.gercek == 0) & (T.tahmin == 1)).sum()))
satir = []
for kol in ["Contract", "InternetService", "ay_grubu"]:
    for deger, g in T.groupby(kol):
        ay = g[g.gercek == 1]
        satir.append({"grup": kol, "deger": str(deger), "n": len(g),
                      "ayrilan": len(ay), "kacirilan": int((ay.tahmin == 0).sum()),
                      "recall": round(recall_score(g.gercek, g.tahmin), 3) if len(ay) else np.nan})
hata = pd.DataFrame(satir)
print("\nHata analizi (grup bazında recall):")
print(hata.to_string(index=False))
hata.to_csv("results/hata_analizi.csv", index=False)

# ===== 3) Adalet: cinsiyet ve yaşlı müşteri gruplarında =====
satir = []
for kol in ["gender", "SeniorCitizen"]:
    for deger, g in T.groupby(kol):
        satir.append({"grup": kol, "deger": str(deger), "n": len(g),
                      "gercek_ayrilma_orani": round(g.gercek.mean(), 3),
                      "tahmin_pozitif_orani": round(g.tahmin.mean(), 3),
                      "recall": round(recall_score(g.gercek, g.tahmin), 3),
                      "AUC": round(roc_auc_score(g.gercek, g.olasilik), 3)})
adalet = pd.DataFrame(satir)
print("\nAdalet kontrolü (test kümesi, Random Forest):")
print(adalet.to_string(index=False))
adalet.to_csv("results/adalet.csv", index=False)
