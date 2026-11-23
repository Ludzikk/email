"""Drzewo decyzyjne: Word i Char TF-IDF na temacie i tresci wiadomosci.

Uruchomienie: python train_decision_tree_baseline.py
"""
from sklearn.tree import DecisionTreeClassifier

from train_random_forest_baseline import SEED, run_experiments as run_classifier_experiments
from train_svm_baseline import load_data


def run_experiments(train, test, variants, prefix, *, feature_groups=None, diagnostics=None):
    classifier = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    run_classifier_experiments(
        train, test, variants, prefix,
        classifier=classifier,
        classifier_title="Decision Tree",
        reported_parameters=(
            "criterion", "max_depth", "min_samples_split", "min_samples_leaf", "random_state",
        ),
        feature_groups=feature_groups,
        diagnostics=diagnostics,
    )


def main():
    run_experiments(
        load_data("train"), load_data("test"),
        {"bazowy_subject_body": ()}, "dt_baseline_word_char",
    )


if __name__ == "__main__":
    main()
