"""Drzewo decyzyjne: 12 eksperymentow Word/Char TF-IDF z cechami z urls_json.

Uruchomienie: python train_decision_tree_url_experiments.py
"""
from train_decision_tree_baseline import run_experiments
from train_random_forest_url_experiments import run_url_experiments


def main():
    run_url_experiments(run_experiments, "dt_word_char_url_json")


if __name__ == "__main__":
    main()
