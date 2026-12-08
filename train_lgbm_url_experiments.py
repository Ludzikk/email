"""LightGBM: 12 eksperymentow Word/Char TF-IDF z cechami z urls_json.

Wykres waznosci cech w folderze wykresy pokazuje wariant all_tekst_meta_C_url_C.
Uruchomienie: python train_lgbm_url_experiments.py
"""
from train_lgbm_baseline import run_experiments
from train_random_forest_url_experiments import run_url_experiments


def main():
    run_url_experiments(run_experiments, "lgbm_word_char_url_json")


if __name__ == "__main__":
    main()
