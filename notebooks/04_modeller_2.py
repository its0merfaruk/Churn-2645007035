import sys
sys.path.append(".")

import warnings
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier      # k-NN: en yakın komşulara bakar
from sklearn.ensemble import RandomForestClassifier     # Random Forest: çok sayıda ağaç
from src.config import SEED
from src.data import load_data
from src.preprocess import on_isleme_olustur

warnings.filterwarnings("ignore")

df = load_data()
X = df.drop(columns=["Churn"])                    # ipuçları
y = df["Churn"]                                   # cevap anahtarı

# Önceki dosyalarla AYNI bölme. Test kümesi kilitli, ona dokunmuyoruz.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

modeller = {
    "k-NN (k=15)": KNeighborsClassifier(n_neighbors=15),
    "Random Forest (200 ağaç)": RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1),   # n_jobs=-1: tüm çekirdekleri kullan
}

# Önceki dosyalarla AYNI 5 katlı çapraz doğrulama
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

satirlar = []
for ad, model in modeller.items():
    # Ön işleme + model tek zincirde (sızıntı yok)
    boru = Pipeline([("on_isleme", on_isleme_olustur(X)), ("model", model)])
    s = cross_validate(boru, X_train, y_train, cv=cv,
                       scoring=["accuracy", "f1", "roc_auc"],
                       return_train_score=True)   # eğitim skoru: aşırı öğrenmeyi görmek için
    satirlar.append({
        "model": ad,
        "accuracy": f"{s['test_accuracy'].mean():.3f} ± {s['test_accuracy'].std():.3f}",
        "F1": f"{s['test_f1'].mean():.3f} ± {s['test_f1'].std():.3f}",
        "ROC-AUC (doğrulama)": f"{s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}",
        "ROC-AUC (eğitim)": f"{s['train_roc_auc'].mean():.3f}",
    })

tablo = pd.DataFrame(satirlar)
print(tablo.to_string(index=False))
tablo.to_csv("results/modeller_2.csv", index=False)   # tabloyu dosyaya kaydet