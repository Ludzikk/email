"""Random Forest: Word i Char TF-IDF + dlugosc, styl i wszystkie statystyki.

Uruchomienie: py train_random_forest_text_statistics.py
"""
from train_random_forest_baseline import run_experiments
from train_svm_metadata_experiments import standardize
from train_svm_text_statistics import NUMERIC_WEIGHT, VARIANTS, load_data, make_numeric_features


def run_text_statistics(runner, prefix):
    train, test = load_data("train"), load_data("test")
    numeric_train, numeric_test = standardize(
        make_numeric_features(train), make_numeric_features(test),
    )
    runner(
        train, test,
        {variant: (columns,) for variant, columns in VARIANTS.items()},
        prefix,
        feature_groups={"numeric": (numeric_train, numeric_test, NUMERIC_WEIGHT)},
    )


def main():
    run_text_statistics(run_experiments, "rf_text_statistics")


if __name__ == "__main__":
    main()
