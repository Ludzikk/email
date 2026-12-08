"""Random Forest: Word i Char TF-IDF na temacie i tresci wiadomosci.

Uruchomienie: py train_random_forest_baseline.py
"""
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix, hstack
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

from train_svm_baseline import get_text, load_data, make_vectorizer

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "final_80_20"
SEED = 42
N_ESTIMATORS = 100
MAX_FEATURES = "sqrt"
N_JOBS = -1
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1"]


def combine_features(tfidf_train, tfidf_test, feature_groups, selected_columns):
    train_parts = [tfidf_train]
    test_parts = [tfidf_test]
    settings = {}
    for (name, (train, test, weight)), columns in zip(
        feature_groups.items(), selected_columns, strict=True
    ):
        settings[f"{name}_weight"] = weight if columns else 0.0
        settings[f"n_{name}_features"] = len(columns)
        if columns:
            train_parts.append(csc_matrix(train[columns].to_numpy() * weight, dtype=np.float32))
            test_parts.append(csr_matrix(test[columns].to_numpy() * weight, dtype=np.float32))

    if len(train_parts) == 1:
        return tfidf_train, tfidf_test, settings
    return (
        hstack(train_parts, format="csc", dtype=np.float32),
        hstack(test_parts, format="csr", dtype=np.float32),
        settings,
    )


def save_reports(prefix, reports):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        for name, frame in reports.items():
            target = RESULTS_DIR / f"{prefix}_{name}.csv"
            staging = RESULTS_DIR / f".{target.name}.{uuid4().hex}.tmp"
            # Staging in the same directory also preserves its inherited Windows ACL.
            with staging.open("x", encoding="utf-8-sig", newline="") as stream:
                paths.append((staging, target))
                frame.to_csv(stream, index=False)
        for staging, target in paths:
            staging.replace(target)
    finally:
        for staging, _ in paths:
            staging.unlink(missing_ok=True)


def run_experiments(
    train, test, variants, prefix, *,
    feature_groups=None, diagnostics=None, classifier=None,
    classifier_title="Random Forest",
    reported_parameters=("n_estimators", "max_features", "random_state"),
    importance_report=None, explain_model=None,
):
    if classifier is None:
        classifier = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, max_features=MAX_FEATURES,
            random_state=SEED, n_jobs=N_JOBS,
        )
    parameters = classifier.get_params()
    classifier_settings = {name: parameters[name] for name in reported_parameters}
    classifier_name = type(classifier).__name__
    feature_groups = feature_groups or {}
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
    text_train, text_test = get_text(train), get_text(test)
    source = test.get("source", pd.Series("", index=test.index))
    predictions = pd.DataFrame({
        "test_row": np.arange(len(test)),
        "source": source.astype(str).to_numpy(),
        "actual": y_test,
    })
    results = []
    errors = []
    importances = []

    print(f"{classifier_title} | Word i Char TF-IDF | {2 * len(variants)} eksperymentow")
    print(f"Train: {len(train)} | Test: {len(test)} | Tekst: subject + message")
    print(" | ".join(f"{name}={value}" for name, value in classifier_settings.items()))

    for kind in ("Word", "Char"):
        vectorizer = make_vectorizer(kind)
        tfidf_train = vectorizer.fit_transform(text_train).astype(np.float32).tocsc()
        tfidf_test = vectorizer.transform(text_test).astype(np.float32)
        print(f"\n{kind} TF-IDF: {tfidf_train.shape[1]} cech", flush=True)

        for variant, columns in variants.items():
            x_train, x_test, settings = combine_features(
                tfidf_train, tfidf_test, feature_groups, columns,
            )
            fitted = clone(classifier).fit(x_train, y_train)
            predicted = fitted.predict(x_test)
            tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
            row = {
                "model": kind, "variant": variant, "classifier": classifier_name,
                **classifier_settings,
                **settings,
                "n_features": x_train.shape[1], "n_train": len(train), "n_test": len(test),
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, zero_division=0),
                "recall": recall_score(y_test, predicted, zero_division=0),
                "f1": f1_score(y_test, predicted, zero_division=0),
                "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            }
            results.append(row)
            predictions[f"{kind}_{variant}"] = predicted
            by_source = predictions[["source", "actual"]].assign(
                FP=(y_test == 0) & (predicted == 1),
                FN=(y_test == 1) & (predicted == 0),
            ).groupby("source", as_index=False).agg(
                messages=("actual", "size"), FP=("FP", "sum"), FN=("FN", "sum"),
            )
            by_source.insert(0, "variant", variant)
            by_source.insert(0, "model", kind)
            errors.append(by_source)

            print(
                f"{kind:4s} {variant:28s} Accuracy={row['accuracy']:.2%} "
                f"Precision={row['precision']:.2%} Recall={row['recall']:.2%} "
                f"F1={row['f1']:.2%} FP={fp} FN={fn}",
                flush=True,
            )
            if importance_report is not None or explain_model is not None:
                # The feature order matches the TF-IDF and numeric blocks in combine_features.
                feature_names = list(vectorizer.get_feature_names_out())
                for group in columns:
                    feature_names.extend(group)
                if importance_report is not None:
                    importances.append(importance_report(fitted, feature_names, kind, variant))
                if explain_model is not None:
                    explain_model(fitted, x_test, feature_names, kind, variant)

    metrics = pd.DataFrame(results)
    reports = {
        **(diagnostics or {}),
        "predictions": predictions,
        "errors_by_source": pd.concat(errors, ignore_index=True),
        "metrics": metrics,
    }
    if importances:
        reports["feature_importance"] = pd.concat(importances, ignore_index=True)
    save_reports(prefix, reports)
    display = metrics[["model", "variant", *METRIC_COLUMNS, "FP", "FN"]].copy()
    display[METRIC_COLUMNS] = display[METRIC_COLUMNS] * 100
    print(f"\nPODSUMOWANIE {len(metrics)} EKSPERYMENTOW {classifier_title.upper()}")
    print(display.to_string(index=False, float_format="{:.2f}".format))
    print(f"\nRaporty: {RESULTS_DIR / prefix}_*.csv")


def main():
    run_experiments(
        load_data("train"), load_data("test"),
        {"bazowy_subject_body": ()}, "rf_baseline_word_char",
    )


if __name__ == "__main__":
    main()
