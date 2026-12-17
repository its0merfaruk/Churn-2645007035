import sys
sys.path.append(".")

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan dosyaya çiz
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score, confusion_matrix)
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
    X, y, test_size=0.2, stratify=y, random_state=SEED)

with open("results/en_iyi_ayarlar.json") as f:        # 05'te bulunan en iyi ayarlar
    ayar = json.load(f)

modeller = {
    "CART": DecisionTreeClassifier(**ayar["CART"], random_state=SEED),
    "Naive Bayes": GaussianNB(**ayar["Naive Bayes"]),
    "k-NN": KNeighborsClassifier(**ayar["k-NN"]),
    "Random Forest": RandomForestClassifier(**ayar["Random Forest"], random_state=SEED, n_jobs=-1),
}

# ================= TEST KÜMESİ: BURADA İLK VE TEK KEZ AÇILIYOR =================
satirlar = []
tahminler = {}
for ad, model in modeller.items():
    boru = Pipeline([("on_isleme", on_isleme_olustur(X)), ("model", model)])
    boru.fit(X_train, y_train)                         # sadece eğitim kümesiyle öğren
    olasilik = boru.predict_proba(X_test)[:, 1]        # "ayrılır" olasılığı
    tahmin = boru.predict(X_test)                      # 0/1 tahmin (eşik 0,5)
    tahminler[ad] = (boru, olasilik)
    satirlar.append({
        "model": ad,
        "accuracy": round(accuracy_score(y_test, tahmin), 3),
        "F1": round(f1_score(y_test, tahmin), 3),
        "precision": round(precision_score(y_test, tahmin), 3),
        "recall": round(recall_score(y_test, tahmin), 3),
        "ROC-AUC": round(roc_auc_score(y_test, olasilik), 3),
    })
tablo = pd.DataFrame(satirlar)
print(tablo.to_string(index=False))
tablo.to_csv("results/test_sonuclari.csv", index=False)

# Ana model: Random Forest
boru_rf, p_rf = tahminler["Random Forest"]
print("\nRandom Forest karışıklık matrisi (satır: gerçek, sütun: tahmin):")
print(confusion_matrix(y_test, boru_rf.predict(X_test)))

# 08 (maliyet-fayda) bu dosyayı okuyacak
pd.DataFrame({"gercek": y_test.values, "olasilik": p_rf,
              "MonthlyCharges": X_test["MonthlyCharges"].values}
             ).to_csv("results/rf_test_olasiliklari.csv", index=False)

# ================= KÜMÜLATİF KAZANÇ VE LIFT =================
# Müşterileri "ayrılma olasılığı" yüksekten düşüğe sırala; ilk %k'sında kaç ayrılan var?
def kazanc_lift(y_gercek, olasilik):
    sira = np.argsort(-olasilik)                     # en riskliden başla
    y_sirali = np.asarray(y_gercek)[sira]
    n = len(y_sirali)
    kumulatif = np.cumsum(y_sirali) / y_sirali.sum()   # yakalanan ayrılanların oranı
    oran = np.arange(1, n + 1) / n                      # iletişime geçilen müşteri oranı
    lift = kumulatif / oran                             # rastgeleye göre kaç kat iyi
    return oran, kumulatif, lift

fig, eksen = plt.subplots(1, 2, figsize=(11, 4))
for ad, (_, p) in tahminler.items():
    oran, kazanc, lift = kazanc_lift(y_test, p)
    eksen[0].plot(oran * 100, kazanc * 100, label=ad)
    eksen[1].plot(oran * 100, lift, label=ad)
eksen[0].plot([0, 100], [0, 100], "k--", label="Rastgele")
eksen[0].set_title("Kümülatif kazanç (test kümesi)")
eksen[0].set_xlabel("İletişime geçilen müşteri (%)")
eksen[0].set_ylabel("Yakalanan ayrılan müşteri (%)")
eksen[0].legend()
eksen[1].axhline(1, color="k", linestyle="--")
eksen[1].set_title("Lift (test kümesi)")
eksen[1].set_xlabel("İletişime geçilen müşteri (%)")
eksen[1].set_ylabel("Lift (rastgeleye göre kat)")
eksen[1].set_xlim(0, 100)
plt.tight_layout()
plt.savefig("results/g6_kazanc_lift.png", dpi=150)
plt.close()

oran, kazanc, lift = kazanc_lift(y_test, p_rf)
for k in (10, 20, 30):                                 # rapor için örnek noktalar
    i = int(len(oran) * k / 100) - 1
    print(f"Random Forest: ilk %{k} müşteri -> ayrılanların %{kazanc[i]*100:.1f}'i yakalandı, lift {lift[i]:.2f}")

# ================= PERMÜTASYON ÖNEMİ =================
# Bir sütunun değerlerini karıştır; AUC ne kadar düşüyorsa o sütun o kadar önemli.
sonuc = permutation_importance(boru_rf, X_test, y_test, scoring="roc_auc",
                               n_repeats=10, random_state=SEED, n_jobs=1)
onem = pd.DataFrame({"oznitelik": X_test.columns,
                     "AUC_dusus": sonuc.importances_mean,
                     "std": sonuc.importances_std}).sort_values("AUC_dusus", ascending=False)
print("\nPermütasyon önemi (AUC düşüşü), ilk 10:")
print(onem.head(10).to_string(index=False))
onem.to_csv("results/permutasyon_onemi.csv", index=False)

ilk = onem.head(10).iloc[::-1]
plt.figure(figsize=(6, 4))
plt.barh(ilk["oznitelik"], ilk["AUC_dusus"], xerr=ilk["std"])
plt.title("Permütasyon önemi (Random Forest)")
plt.xlabel("Karıştırılınca ROC-AUC düşüşü")
plt.tight_layout()
plt.savefig("results/g7_permutasyon_onemi.png", dpi=150)
plt.close()
