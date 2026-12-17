import sys
sys.path.append(".")

import json
import warnings
import pandas as pd
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV, cross_validate)
from sklearn.pipeline import Pipeline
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

# Önceki dosyalarla AYNI bölme. Test kümesi kilitli, ona dokunmuyoruz.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Her model için: (model, aranacak ayarlar, arama türü)
# Ayar adlarındaki "model__" öneki: ayar Pipeline içindeki "model" adımına gider.
aramalar = {
    "CART": (
        DecisionTreeClassifier(random_state=SEED),
        {"model__max_depth": [3, 4, 5, 6, 8, 10],
         "model__min_samples_leaf": [1, 5, 10, 20, 50],
         "model__criterion": ["gini", "entropy"]},
        "grid"),
    "Naive Bayes": (
        GaussianNB(),
        {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0]},
        "grid"),
    "k-NN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [5, 11, 15, 21, 31, 41, 61],
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]},
        "grid"),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"model__n_estimators": [100, 200, 300],
         "model__max_depth": [3, 5, 8, 12, None],
         "model__min_samples_leaf": [1, 3, 5, 10, 20],
         "model__max_features": ["sqrt", 0.5]},
        "random"),
}

satirlar = []
en_iyi = {}
for ad, (model, ayarlar, tur) in aramalar.items():
    # Ön işleme + model tek zincirde (sızıntı yok)
    boru = Pipeline([("on_isleme", on_isleme_olustur(X)), ("model", model)])
    if tur == "grid":      # tüm kombinasyonları dene
        arama = GridSearchCV(boru, ayarlar, scoring="roc_auc", cv=cv, n_jobs=1)
    else:                  # rastgele 15 kombinasyon dene (kombinasyon çok fazla)
        arama = RandomizedSearchCV(boru, ayarlar, n_iter=15, scoring="roc_auc",
                                   cv=cv, random_state=SEED, n_jobs=1)
    arama.fit(X_train, y_train)

    # En iyi ayarlarla yeniden çapraz doğrulama: doğruluk, F1, AUC birlikte
    s = cross_validate(arama.best_estimator_, X_train, y_train, cv=cv,
                       scoring=["accuracy", "f1", "roc_auc"], return_train_score=True)
    temiz = {k.replace("model__", ""): v for k, v in arama.best_params_.items()}
    en_iyi[ad] = temiz
    satirlar.append({
        "model": ad,
        "accuracy": f"{s['test_accuracy'].mean():.3f} ± {s['test_accuracy'].std():.3f}",
        "F1": f"{s['test_f1'].mean():.3f} ± {s['test_f1'].std():.3f}",
        "ROC-AUC (doğrulama)": f"{s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}",
        "ROC-AUC (eğitim)": f"{s['train_roc_auc'].mean():.3f}",
        "en iyi ayarlar": str(temiz),
    })
    print(ad, "->", temiz)

tablo = pd.DataFrame(satirlar)
print(tablo.drop(columns=["en iyi ayarlar"]).to_string(index=False))
tablo.to_csv("results/hiperparametre.csv", index=False)        # tabloyu kaydet
with open("results/en_iyi_ayarlar.json", "w") as f:             # sonraki scriptler okuyacak
    json.dump(en_iyi, f, indent=2, default=str)
