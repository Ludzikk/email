"""Drzewo decyzyjne: Word i Char TF-IDF + dlugosc, styl i wszystkie statystyki.

Uruchomienie: python train_decision_tree_text_statistics.py
"""
from train_decision_tree_baseline import run_experiments
from train_random_forest_text_statistics import run_text_statistics


def main():
    run_text_statistics(run_experiments, "dt_text_statistics")


if __name__ == "__main__":
    main()
