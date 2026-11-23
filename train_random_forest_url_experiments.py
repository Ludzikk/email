"""Random Forest: 12 eksperymentow Word/Char TF-IDF z cechami z urls_json.

Uruchomienie: py train_random_forest_url_experiments.py
"""
import numpy as np
import pandas as pd

import train_url_experiments_json as features
from train_random_forest_baseline import run_experiments
from train_svm_url_experiments import METADATA_WEIGHT, TEXT_WEIGHT, URL_WEIGHT


def run_url_experiments(runner, prefix):
    train, test = features.load("train"), features.load("test")
    text_train, text_test = features.scale(features.text_features(train), features.text_features(test))
    meta_train, meta_test = features.scale(features.metadata_features(train), features.metadata_features(test))
    url_train_raw, audit_train = features.url_features(train)
    url_test_raw, audit_test = features.url_features(test)
    url_train, url_test = features.scale(url_train_raw, url_test_raw)

    for split, frame, audit in (("train", train, audit_train), ("test", test, audit_test)):
        audit.insert(0, "label", frame["label"].to_numpy())
        audit.insert(0, "source", frame["source"].to_numpy())
        audit.insert(0, "split", split)

    url_audit = pd.concat([
        features.build_audit("train", train, url_train_raw),
        features.build_audit("test", test, url_test_raw),
    ], ignore_index=True)
    url_features_test = url_test_raw.copy()
    url_features_test.insert(0, "label", test["label"].to_numpy())
    url_features_test.insert(0, "source", test["source"].astype(str))
    url_features_test.insert(0, "test_row", np.arange(len(test)))

    runner(
        train, test, features.VARIANTS, prefix,
        feature_groups={
            "text": (text_train, text_test, TEXT_WEIGHT),
            "metadata": (meta_train, meta_test, METADATA_WEIGHT),
            "url": (url_train, url_test, URL_WEIGHT),
        },
        diagnostics={
            "extraction_diagnostics": pd.concat([audit_train, audit_test], ignore_index=True),
            "url_coverage": features.make_coverage(url_audit),
            "url_count_audit": features.make_audit_summary(url_audit),
            "url_features_test": url_features_test,
        },
    )


def main():
    run_url_experiments(run_experiments, "rf_word_char_url_json")


if __name__ == "__main__":
    main()
