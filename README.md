# Veri Madenciliği Dönem Projesi – Müşteri Kaybı (Churn) Tahmini

BM 518 Veri Madenciliği ve Uygulamaları, Konu 2: Telco Customer Churn. Tüm rastgele işlemler `SEED = 7035` ile yapılır (`src/config.py`).

CART, Gaussian Naive Bayes, k-NN ve Random Forest modelleri sızıntısız bir düzende (Pipeline, 5 katlı tabakalı çapraz doğrulama, kilitli test kümesi) karşılaştırılır. Ayrıca hiperparametre araması, ablasyon, lift/kümülatif kazanç, permütasyon önemi, anlamlılık testi, hata/adalet analizi ve kampanya maliyet-fayda senaryosu yer alır.

## Veri seti
Telco Customer Churn (Kaggle, IBM örnek verisi). Ham veri depoda YOKTUR.
1. Kaggle'da "Telco Customer Churn" sayfasından zip'i indir (ücretsiz hesap gerekir): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. İçindeki `WA_Fn-UseC_-Telco-Customer-Churn.csv` dosyasını `data/` klasörüne koy.

Veri `src/data.py` içinde SEED ile %80 örneklenir (5634 müşteri). Eğitim/test ayrımı tabakalıdır (4507 / 1127).

## Kurulum
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Tek komutla çalıştırma (proje kök klasöründen)
```bash
bash run_all.sh                  # 01 -> 09 sırayla çalışır, results/ klasörünü üretir
```
Toplam süre bir dizüstü bilgisayarda birkaç dakikadır. Farklı işletim sistemi/kütüphane sürümlerinde metrikler ±0,01 içinde tekrar üretilmelidir.

## Betikler ve çıktıları
Her betik proje kök klasöründen `python notebooks/<dosya>.py` ile tek başına da çalıştırılabilir. Sırayla çalıştırılmaları gerekir (05, 07 ve 08 önceki çıktıları okur).

| Betik | Ne yapar | Çıktılar (`results/`) |
|---|---|---|
| `01_eda.py` | Keşifşel veri analizi | `g1`–`g5` grafikleri |
| `02_baseline.py` | Baseline modeller (hep "kalır", derinlik 3 ağaç) | `baseline_cv.csv` |
| `03_modeller.py` | CART (sınırsız) ve Gaussian NB, çapraz doğrulama | `modeller_1.csv` |
| `04_modeller_2.py` | k-NN (k=15) ve Random Forest (200 ağaç) | `modeller_2.csv` |
| `05_hiperparametre.py` | Her model için hiperparametre araması (ölçüt: ROC-AUC) | `hiperparametre.csv`, `en_iyi_ayarlar.json` |
| `06_ablasyon.py` | Öznitelik ve ön işleme ablasyonu | `ablasyon.csv` |
| `07_test_lift_onem.py` | Test kümesi (tek kez açılır), lift/kazanç, permütasyon önemi | `test_sonuclari.csv`, `permutasyon_onemi.csv`, `rf_test_olasiliklari.csv`, `g6`, `g7` |
| `08_maliyet_fayda.py` | Kampanya maliyet-fayda senaryosu (varsayımlara dayanır) | `maliyet_fayda.csv`, `g8` |
| `09_analizler.py` | Anlamlılık testi, hata analizi, adalet kontrolü | `kat_auc.csv`, `anlamlilik.csv`, `hata_analizi.csv`, `adalet.csv` |

## Ana sonuçlar (test kümesi, n = 1127)
| Model | Doğruluk | F1 | ROC-AUC |
|---|---|---|---|
| CART | 0,803 | 0,570 | 0,842 |
| Naive Bayes | 0,732 | 0,609 | 0,834 |
| k-NN | 0,804 | 0,588 | 0,837 |
| Random Forest | 0,817 | 0,573 | 0,852 |

Ayrıntılar, tüm tablolar ve yorumlar `report/` klasöründeki final raporundadır.

## Klasörler
- `src/`: ortak kod (SEED ve yollar, veri yükleme, ön işleme boru hattı)
- `notebooks/`: sırayla çalışan betikler (01–09)
- `results/`: tablolar (CSV/JSON) ve grafikler (PNG)
- `report/`: final raporu (PDF) ve EDA yorumları
- `data/`: ham veri (depoda yok, yukarıya bakın)
- `JOURNAL.md`: çalışma günlüğü
- `run_all.sh`: tüm deneyleri tek komutla çalıştırır

## Notlar
- Kampanya maliyet-fayda analizindeki başarı oranı ve kişi başı maliyet varsayımdır, gerçek bir şirketin verisi değildir.
- Veri seti IBM'in yayımladığı bir örnek veridir ve gerçek müşteri kaydı olarak ele alınmamalıdır.
