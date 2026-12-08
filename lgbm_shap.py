"""Wykresy punktowe SHAP dla binarnych modeli LightGBM."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import issparse


def save_plot_png(figure, chart_path):
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=chart_path.parent, suffix=".png", delete=False) as stream:
            temporary = Path(stream.name)
            figure.savefig(stream, format="png", dpi=180)
        temporary.replace(chart_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def dense_columns(matrix, indices):
    columns = matrix[:, indices]
    return columns.toarray() if issparse(columns) else np.asarray(columns)


def swarm_offsets(values, rng):
    """Rozsuwa kropki w poziomych przedzialach bez zmiany wartosci SHAP."""
    groups = np.zeros(len(values), dtype=int)
    span = np.ptp(values)
    if span:
        groups = np.rint(60 * (values - values.min()) / span).astype(int)

    order = np.lexsort((rng.random(len(values)), groups))
    offsets = np.zeros(len(values))
    previous_group, level = -1, 0
    for index in order:
        if groups[index] != previous_group:
            previous_group, level = groups[index], 0
        offsets[index] = (level + 1) // 2 * (-1 if level % 2 else 1)
        level += 1
    return 0.36 * offsets / max(1, np.abs(offsets).max())


def normalized_colors(values):
    low, high = np.percentile(values, [5, 95])
    if low == high:
        low, high = values.min(), values.max()
    if low == high:
        return np.full(values.shape, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def save_shap_chart(classifier, matrix, feature_names, kind, variant, *, output_dir):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure

    booster = classifier.booster_
    # LightGBM returns sparse contributions with the input precision.
    contributions = booster.predict(matrix.astype(np.float64, copy=False), pred_contrib=True)
    expected_shape = (matrix.shape[0], len(feature_names) + 1)
    if isinstance(contributions, list) or contributions.shape != expected_shape:
        raise ValueError("Nieoczekiwany rozmiar wartosci SHAP dla klasyfikatora binarnego")
    raw_score = booster.predict(matrix, raw_score=True)
    reconstructed = np.asarray(contributions.sum(axis=1)).ravel()
    if not np.allclose(reconstructed, raw_score, rtol=1e-6, atol=1e-7):
        raise ValueError("Suma wartosci SHAP i wartosci bazowej nie odtwarza wyniku LightGBM")

    # Ostatnia kolumna to wartosc bazowa modelu. Ranking obejmuje pozostale kolumny.
    values = contributions[:, :-1]
    mean_abs = np.asarray(abs(values).mean(axis=0)).ravel()
    order = np.argsort(-mean_abs, kind="stable")
    top = order[mean_abs[order] > 0][:10]
    shap_values = dense_columns(values, top)
    input_values = dense_columns(matrix, top)

    figure = Figure(figsize=(11, 6), layout="constrained")
    figure.suptitle("Wartości SHAP dla klasy phishing", fontsize=17, weight="bold")
    axis = figure.subplots()
    axis.set_title(f"LightGBM · {kind} TF-IDF · {variant} · test: {matrix.shape[0]} wiadomości", loc="left")
    axis.set_xlabel("Wartość SHAP (zmiana log-odds klasy 1)")
    axis.axvline(0, color="#64748B", linewidth=1)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E2E8F0")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)

    if len(top):
        colors = LinearSegmentedColormap.from_list("shap", ["#2563AB", "#CF2756"])
        norm = Normalize(0, 1)
        rng = np.random.default_rng(42)
        labels = []
        for row, index in enumerate(top):
            name = feature_names[index]
            labels.append(repr(name) if name != name.strip() else name)
            x = shap_values[:, row]
            axis.scatter(
                x, row + swarm_offsets(x, rng), c=normalized_colors(input_values[:, row]),
                cmap=colors, norm=norm, s=12, alpha=0.7, linewidths=0,
            )
        axis.set_yticks(range(len(labels)), labels=labels)
        for label in axis.get_yticklabels():
            label.set_parse_math(False)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        colorbar = figure.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=axis, pad=0.02)
        colorbar.set_ticks([0, 1], labels=["Niska", "Wysoka"])
        colorbar.set_label("Wartość cechy")
    else:
        axis.set_yticks([])
        axis.text(0.5, 0.5, "Wszystkie wartości SHAP wynoszą 0", ha="center",
                  va="center", transform=axis.transAxes)

    chart_path = output_dir / f"{kind}_{variant}_shap.png"
    save_plot_png(figure, chart_path)
    print(f"Wykres SHAP: {chart_path}", flush=True)
    return chart_path
