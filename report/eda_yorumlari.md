# EDA yorumları

## Grafik 1: Hedef değişken dağılımı
Grafik, hedef değişkenin iki sınıf arasında dengesiz dağıldığını gösteriyor:

* Kalan: 4.159 müşteri (%73,8)
* Ayrılan: 1.475 müşteri (%26,2)

Her ayrılan müşteriye karşılık yaklaşık 2,8 müşteri kalmış. Bu dağılım, ayrılma tahmini yapılırken önemli: Model herkesi “kalan” diye sınıflandırsa bile yaklaşık %74 doğruluk elde edebilir. Bu nedenle yalnızca doğruluk oranına bakmak yanıltıcı olabilir; ayrılanları yakalama başarısını ölçen recall, ayrıca F1 ve ROC-AUC gibi metrikleri de değerlendirmek uygun olur.
## Grafik 2: tenure ve MonthlyCharges dağılımı
...

## Grafik 3: Kutu grafikleri ve aykırı değerler
...

## Grafik 4: Sözleşme türüne göre churn oranı
...

## Grafik 5: Korelasyon matrisi
...

## Baseline sonuçları
...