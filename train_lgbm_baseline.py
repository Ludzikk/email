"""LightGBM: Word i Char TF-IDF na temacie i tresci wiadomosci.

Uruchomienie: python train_lgbm_baseline.py
Wymagany pakiet: lightgbm
"""
from lightgbm import LGBMClassifier

from train_random_forest_baseline import SEED, run_experiments as run_classifier_experiments
from train_svm_baseline import load_data

N_ESTIMATORS = 100
LEARNING_RATE = 0.1
NUM_LEAVES = 31
N_JOBS = 4


def run_experiments(train, test, variants, prefix, *, feature_groups=None, diagnostics=None):
    classifier = LGBMClassifier(
        boosting_type="gbdt", objective="binary",
        n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE, num_leaves=NUM_LEAVES,
        random_state=SEED, n_jobs=N_JOBS, deterministic=True, force_col_wise=True,
        verbosity=-1,
    )
    run_classifier_experiments(
        train, test, variants, prefix,
        classifier=classifier,
        classifier_title="LightGBM",
        reported_parameters=("n_estimators", "learning_rate", "num_leaves", "random_state"),
        feature_groups=feature_groups,
        diagnostics=diagnostics,
    )


def main():
    run_experiments(
        load_data("train"), load_data("test"),
        {"bazowy_subject_body": ()}, "lgbm_baseline_word_char",
    )


if __name__ == "__main__":
    main()
