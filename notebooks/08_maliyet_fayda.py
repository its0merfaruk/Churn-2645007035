import sys
sys.path.append(".")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 07'de kaydedilen Random Forest test olasılıklarını oku (model yeniden eğitilmez)
t = pd.read_csv("results/rf_test_olasiliklari.csv")
t = t.sort_values("olasilik", ascending=False).reset_index(drop=True)   # en riskliden başla
n = len(t)

# ---------------- VARSAYIMLAR (raporda "varsayım" olarak yazılmalı) ----------------
BASARI = 0.30    # kampanyayla ayrılacak müşteriyi elde tutma başarısı (%30)
MALIYET = 20.0   # iletişime geçilen müşteri başına kampanya maliyeti ($: arama + indirim)
# Elde tutulan müşterinin değeri: bir yıllık aylık ücret geliri (MonthlyCharges x 12)
deger = (t["MonthlyCharges"] * 12).to_numpy()
ayrilan = t["gercek"].to_numpy()

def kar_egrisi(basari, maliyet):
    """İlk k müşteriye ulaşılırsa toplam kâr ne olur? (k = 0..n)"""
    kazanc = np.cumsum(ayrilan * deger * basari)     # elde tutulan müşterilerden gelir
    gider = np.arange(1, n + 1) * maliyet            # kampanya gideri
    return np.concatenate([[0.0], kazanc - gider])   # k=0: kimseye ulaşma, kâr 0

kar = kar_egrisi(BASARI, MALIYET)
k_en_iyi = int(np.argmax(kar))
print(f"Test kümesi: {n} müşteri")
print(f"Kimseye ulaşma:        kâr = 0 $")
print(f"Herkese ulaşma:        kâr = {kar[-1]:,.0f} $")
print(f"En iyi nokta: ilk %{k_en_iyi/n*100:.0f} ({k_en_iyi} müşteri) -> kâr = {kar[k_en_iyi]:,.0f} $")

# Duyarlılık: varsayımlar değişirse en iyi nokta ne olur?
satirlar = []
for b in (0.1, 0.2, 0.3, 0.5):
    for m in (10, 20, 40):
        e = kar_egrisi(b, m)
        k = int(np.argmax(e))
        satirlar.append({"basari_orani": b, "kisi_basi_maliyet": m,
                         "en_iyi_ulasilan_yuzde": round(k / n * 100),
                         "kar_$": round(e[k]),
                         "herkese_ulasinca_kar_$": round(e[-1])})
tablo = pd.DataFrame(satirlar)
print("\nDuyarlılık tablosu:")
print(tablo.to_string(index=False))
tablo.to_csv("results/maliyet_fayda.csv", index=False)

x = np.arange(0, n + 1) / n * 100
plt.figure(figsize=(6, 4))
plt.plot(x, kar, label=f"Başarı %{int(BASARI*100)}, maliyet {MALIYET:.0f} $")
plt.axhline(0, color="k", linewidth=0.8)
plt.axvline(k_en_iyi / n * 100, color="gray", linestyle="--", label="En iyi nokta")
plt.title("Kampanya kârı (test kümesi, Random Forest)")
plt.xlabel("İletişime geçilen müşteri (%)")
plt.ylabel("Toplam kâr ($)")
plt.legend()
plt.tight_layout()
plt.savefig("results/g8_maliyet_fayda.png", dpi=150)
plt.close()
