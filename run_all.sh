#!/bin/bash
# Tüm deneyleri sırayla çalıştırır. Proje kök klasöründen: bash run_all.sh
set -e
for f in notebooks/01_eda.py notebooks/02_baseline.py notebooks/03_modeller.py notebooks/04_modeller_2.py \
         notebooks/05_hiperparametre.py notebooks/06_ablasyon.py notebooks/07_test_lift_onem.py \
         notebooks/08_maliyet_fayda.py notebooks/09_analizler.py; do
  echo "=== $f ==="
  python "$f"
done
