"""Tüm modellerin ortak kullandığı ön işleme (sızıntısız: Pipeline içinde)."""
from sklearn.pipeline import Pipeline            # adımları zincirleyen araç
from sklearn.compose import ColumnTransformer    # her sütun grubuna ayrı işlem uygular
from sklearn.impute import SimpleImputer         # boş hücreleri doldurur
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def on_isleme_olustur(X):
    """X tablosuna bakıp ön işleme zincirini kurar (henüz öğrenmez)."""
    sayisal = X.select_dtypes(include="number").columns.tolist()   # sayı sütunları
    kategorik = [c for c in X.columns if c not in sayisal]         # yazı sütunları

    return ColumnTransformer([
        # Sayılar: boşu medyanla doldur, sonra aynı ölçeğe getir (z-skor)
        ("sayisal", Pipeline([("doldur", SimpleImputer(strategy="median")),
                              ("olcekle", StandardScaler())]), sayisal),
        # Yazılar: boşu en sık değerle doldur, sonra 0/1 sütunlara çevir
        ("kategorik", Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                                ("kodla", OneHotEncoder(handle_unknown="ignore"))]), kategorik),
    ], sparse_threshold=0)   # çıktı her zaman düz tablo olsun.