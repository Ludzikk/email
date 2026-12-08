"""LightGBM: Word i Char TF-IDF na temacie i tresci wiadomosci.

Raport waznosci cech trafia do results/final_80_20, a wykres do folderu wykresy.
Wykresy SHAP poszczegolnych wariantow trafiaja do wykresy/shap.
Uruchomienie: python train_lgbm_baseline.py
Wymagane pakiety: lightgbm, matplotlib
"""
from functools import partial
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier

import train_random_forest_baseline as experiments
from lgbm_shap import save_plot_png, save_shap_chart
from train_svm_baseline import load_data
from train_svm_metadata_experiments import META_C
from train_svm_text_statistics import ALL_FEATURES

N_ESTIMATORS = 100
LEARNING_RATE = 0.1
NUM_LEAVES = 31
N_JOBS = 4
TOP_FEATURES = 10
CHARTS_DIR = Path(__file__).resolve().parent / "wykresy"
CHART_VARIANTS = {
    "lgbm_baseline_word_char": ("bazowy_subject_body", "Temat i treść"),
    "lgbm_text_statistics": ("C_wszystkie", "Tekst + długość + styl"),
    "lgbm_word_char_text_metadata_20variants": (
        "meta_C_all_tekstowe", "Tekst + długość + styl + metadane",
    ),
    "lgbm_word_char_url_json": (
        "all_tekst_meta_C_url_C", "Tekst + długość + styl + metadane + URL",
    ),
}
CHART_DETAILS = {
    "lgbm_text_statistics": (ALL_FEATURES, "długość i styl"),
    "lgbm_word_char_text_metadata_20variants": (META_C, "metadane"),
}


def feature_importance_report(classifier, feature_names, kind, variant):
    booster = classifier.booster_
    gain = booster.feature_importance(importance_type="gain")
    total_gain = gain.sum()
    report = pd.DataFrame({
        "model": kind,
        "variant": variant,
        "feature": feature_names,
        "split_count": booster.feature_importance(importance_type="split"),
        "gain": gain,
        "gain_pct": 100 * gain / total_gain if total_gain else 0.0,
    }).sort_values(
        ["gain", "split_count", "feature"], ascending=[False, False, True], ignore_index=True,
    )
    report.insert(2, "rank", report.index + 1)

    top = report.loc[
        report["split_count"].gt(0), ["rank", "feature", "split_count", "gain_pct"]
    ].head(TOP_FEATURES)
    print(f"\n{kind} TF-IDF | {variant} | Najwazniejsze cechy wedlug gain")
    if top.empty:
        print("Brak podzialow w modelu.")
    else:
        print(top.to_string(
            index=False, formatters={"feature": repr, "gain_pct": "{:.2f}%".format},
        ))
    return report


def draw_gain_row(axes, ranking, title_suffix=""):
    for kind, color, axis in zip(("Word", "Char"), ("#2563AB", "#168277"), axes, strict=True):
        features = ranking.loc[ranking["model"].eq(kind)]
        axis.set_title(f"{kind} TF-IDF{title_suffix}", loc="left", weight="bold")
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E2E8F0")
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.tick_params(length=0)
        if features.empty:
            axis.set_yticks([])
            axis.text(0.5, 0.5, "Brak cech użytych w podziałach", ha="center",
                      va="center", transform=axis.transAxes)
        else:
            names = features["feature"].map(lambda name: repr(name) if name != name.strip() else name)
            positions = range(len(features))
            gains = features["gain_pct"]
            bars = axis.barh(positions, gains, color=color, height=0.68)
            axis.set_yticks(positions, labels=names)
            for label in axis.get_yticklabels():
                label.set_parse_math(False)
            labels = [f"{gain:.4f}%" if 0 < gain < 0.01 else f"{gain:.2f}%" for gain in gains]
            axis.bar_label(bars, labels=labels, padding=4, fontsize=9)
            axis.invert_yaxis()

    max_gain = ranking["gain_pct"].max() if not ranking.empty else 0
    axes[0].set_xlim(0, max(1, max_gain * 1.24))


def plot_feature_importance(top, title, chart_path, *, detail_features=None, detail_title=""):
    from matplotlib.figure import Figure

    has_details = detail_features is not None
    detail_rows = max(6, detail_features["feature"].nunique()) if has_details else 0
    figsize = (13, 6 + detail_rows * 3.5 / 6) if has_details else (12, 6)
    figure = Figure(figsize=figsize, layout="constrained")
    figure.suptitle(f"Najważniejsze cechy LightGBM — {title}", fontsize=16, weight="bold")
    figure.supxlabel("Udział w łącznym gain modelu (%)")
    axes = figure.subplots(
        2 if has_details else 1, 2, sharex="row", squeeze=False,
        height_ratios=(10, detail_rows) if has_details else None,
    )
    draw_gain_row(axes[0], top)
    if has_details:
        draw_gain_row(axes[1], detail_features, f" · {detail_title}")

    save_plot_png(figure, chart_path)


def save_importance_chart(report_path):
    prefix = report_path.stem.removesuffix("_feature_importance")
    if prefix not in CHART_VARIANTS:
        return
    variant, title = CHART_VARIANTS[prefix]
    report = pd.read_csv(
        report_path, usecols=["model", "variant", "rank", "feature", "split_count", "gain_pct"],
        dtype={"feature": str}, keep_default_na=False,
    )
    selected = report.loc[report["variant"].eq(variant)]
    if selected.empty:
        raise ValueError(f"Brak wariantu {variant} w raporcie {report_path.name}")
    top = selected.loc[selected["rank"].le(TOP_FEATURES) & selected["split_count"].gt(0)].sort_values("rank")
    detail_features, detail_title = None, ""
    details = CHART_DETAILS.get(prefix)
    if prefix == "lgbm_word_char_url_json":
        from train_url_experiments_json import VARIANTS as URL_VARIANTS

        details = (URL_VARIANTS[variant][2], "cechy URL")
    if details is not None:
        features, detail_title = details
        feature_order = {feature: position for position, feature in enumerate(features)}
        detail_features = selected.loc[selected["feature"].isin(features)].sort_values(
            "feature", key=lambda features: features.map(feature_order),
        )

    suffix = f"_{variant}" if report["variant"].nunique() > 1 else ""
    chart_path = CHARTS_DIR / f"{prefix}{suffix}_feature_importance.png"
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_feature_importance(top, title, chart_path, detail_features=detail_features, detail_title=detail_title)
    print(f"Wykres waznosci cech: {chart_path}")
    return chart_path


def run_experiments(
    train, test, variants, prefix, *,
    feature_groups=None, diagnostics=None, importance_report=feature_importance_report,
):
    classifier = LGBMClassifier(
        boosting_type="gbdt", objective="binary",
        n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE, num_leaves=NUM_LEAVES,
        random_state=experiments.SEED, n_jobs=N_JOBS, deterministic=True, force_col_wise=True,
        verbosity=-1,
    )
    experiments.run_experiments(
        train, test, variants, prefix,
        classifier=classifier,
        classifier_title="LightGBM",
        reported_parameters=("n_estimators", "learning_rate", "num_leaves", "random_state"),
        feature_groups=feature_groups,
        diagnostics=diagnostics,
        importance_report=importance_report,
        explain_model=partial(save_shap_chart, output_dir=CHARTS_DIR / "shap" / prefix),
    )
    if importance_report is not None:
        report_path = experiments.RESULTS_DIR / f"{prefix}_feature_importance.csv"
        save_importance_chart(report_path)


def main():
    run_experiments(
        load_data("train"), load_data("test"),
        {"bazowy_subject_body": ()}, "lgbm_baseline_word_char",
    )


if __name__ == "__main__":
    main()
