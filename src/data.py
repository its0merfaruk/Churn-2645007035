import pandas as pd
from src.config import SEED, DATA_PATH


def load_data():
    """CSV'yi okur, %80 örnekler ve temizler."""
    df = pd.read_csv(DATA_PATH)
    df = df.sample(frac=0.8, random_state=SEED)       # ödev kuralı: %80 örnek
    df = df.drop(columns=["customerID"])              # kimlik sütununu at
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # boşluk -> NaN
    df["Churn"] = (df["Churn"] == "Yes").astype(int)  # Yes -> 1, No -> 0
    return df.reset_index(drop=True)                  # satır numaralarını baştan say