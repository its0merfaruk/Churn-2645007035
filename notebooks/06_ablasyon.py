import sys
sys.path.append(".")

import json
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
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
    X, y, test_size=0.2, stratify=y, random_state=SEED)   # test kilitli

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# 05_hiperparametre.py'nin bulduğu en iyi ayarları oku
with open("results/en_iyi_ayarlar.json") as f:
    ayar = json.load(f)

def rf():
    return RandomForestClassifier(**ayar["Random Forest"], random_state=SEED, n_jobs=-1)

def knn():
    return KNeighborsClassifier(**ayar["k-NN"])

# Yeni öznitelik: müşterinin kaç hizmeti var? (türetilmiş öznitelik)
hizmetler = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def hizmet_ekle(tablo):
    t = tablo.copy()
    t["hizmet_sayisi"] = (t[hizmetler] == "Yes").sum(axis=1)   # "Yes" olanları say
    return t

def olceksiz_on_isleme(tablo):
    """Ablasyon için: StandardScaler'ı ÇIKARILMIŞ ön işleme."""
    sayisal = tablo.select_dtypes(include="number").columns.tolist()
    kategorik = [c for c in tablo.columns if c not in sayisal]
    return ColumnTransformer([
        ("sayisal", SimpleImputer(strategy="median"), sayisal),      # ölçekleme yok
        ("kategorik", Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                                ("kodla", OneHotEncoder(handle_unknown="ignore"))]), kategorik),
    ], sparse_threshold=0)

def olc(ad, tablo, model, on_isleme=None):
    """Aynı çapraz doğrulamayla bir deneyi ölçer, tek satır döndürür."""
    oi = on_isleme if on_isleme is not None else on_isleme_olustur(tablo)
    boru = Pipeline([("on_isleme", oi), ("model", model)])
    s = cross_validate(boru, tablo, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"])
    print(ad)
    return {
        "deney": ad,
        "accuracy": f"{s['test_accuracy'].mean():.3f} ± {s['test_accuracy'].std():.3f}",
        "F1": f"{s['test_f1'].mean():.3f} ± {s['test_f1'].std():.3f}",
        "ROC-AUC": f"{s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}",
    }

Xt = X_train
Xh = hizmet_ekle(X_train)

satirlar = [
    # --- Öznitelik deneyleri (Random Forest) ---
    olc("RF temel (19 öznitelik)", Xt, rf()),
    olc("RF + hizmet_sayisi", Xh, rf()),
    olc("RF - TotalCharges", Xt.drop(columns=["TotalCharges"]), rf()),
    olc("RF - tenure", Xt.drop(columns=["tenure"]), rf()),
    olc("RF - tenure ve TotalCharges", Xt.drop(columns=["tenure", "TotalCharges"]), rf()),
    # --- Ön işleme deneyi (k-NN): ölçekleme çıkarılırsa ne olur? ---
    olc("k-NN ölçekleme VAR", Xt, knn()),
    olc("k-NN ölçekleme YOK", Xt, knn(), on_isleme=olceksiz_on_isleme(Xt)),
]

tablo = pd.DataFrame(satirlar)
print(tablo.to_string(index=False))
tablo.to_csv("results/ablasyon.csv", index=False)
