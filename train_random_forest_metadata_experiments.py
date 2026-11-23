"""Random Forest: 20 eksperymentow Word/Char TF-IDF + tekst i metadane adresowe.

Uruchomienie: py train_random_forest_metadata_experiments.py
"""
import pandas as pd

from train_random_forest_baseline import run_experiments
from train_svm_metadata_experiments import (
    METADATA_WEIGHT, TEXT_WEIGHT, VARIANTS, load_split, metadata_features,
    standardize, text_features,
)


def run_metadata_experiments(runner, prefix):
    train, test = load_split("train"), load_split("test")
    text_train, text_test = standardize(text_features(train), text_features(test))
    raw_meta_train, available_train = metadata_features(train)
    raw_meta_test, available_test = metadata_features(test)
    meta_train, meta_test = standardize(raw_meta_train, raw_meta_test)

    coverage = pd.concat([
        available_train.assign(split="train"),
        available_test.assign(split="test"),
    ], ignore_index=True).groupby(["split", "source"], as_index=False, sort=False).agg(
        messages=("source", "size"),
        sender_available=("sender_available", "sum"),
        receiver_available=("receiver_available", "sum"),
    )

    runner(
        train, test, VARIANTS, prefix,
        feature_groups={
            "text": (text_train, text_test, TEXT_WEIGHT),
            "metadata": (meta_train, meta_test, METADATA_WEIGHT),
        },
        diagnostics={"address_coverage": coverage},
    )


def main():
    run_metadata_experiments(run_experiments, "rf_word_char_text_metadata_20variants")


if __name__ == "__main__":
    main()
