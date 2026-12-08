"""LightGBM: 20 eksperymentow Word/Char TF-IDF + tekst i metadane adresowe.

Wykres waznosci cech w folderze wykresy pokazuje wariant meta_C_all_tekstowe.
Uruchomienie: python train_lgbm_metadata_experiments.py
"""
from train_lgbm_baseline import run_experiments
from train_random_forest_metadata_experiments import run_metadata_experiments


def main():
    run_metadata_experiments(run_experiments, "lgbm_word_char_text_metadata_20variants")


if __name__ == "__main__":
    main()
