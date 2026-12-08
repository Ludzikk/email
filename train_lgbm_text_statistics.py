"""LightGBM: Word i Char TF-IDF + dlugosc, styl i wszystkie statystyki.

Wykres waznosci cech w folderze wykresy pokazuje wariant C_wszystkie.
Uruchomienie: python train_lgbm_text_statistics.py
"""
from train_lgbm_baseline import run_experiments
from train_random_forest_text_statistics import run_text_statistics


def main():
    run_text_statistics(run_experiments, "lgbm_text_statistics")


if __name__ == "__main__":
    main()
