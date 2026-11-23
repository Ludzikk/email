"""Drzewo decyzyjne: 20 eksperymentow Word/Char TF-IDF + tekst i metadane adresowe.

Uruchomienie: python train_decision_tree_metadata_experiments.py
"""
from train_decision_tree_baseline import run_experiments
from train_random_forest_metadata_experiments import run_metadata_experiments


def main():
    run_metadata_experiments(run_experiments, "dt_word_char_text_metadata_20variants")


if __name__ == "__main__":
    main()
