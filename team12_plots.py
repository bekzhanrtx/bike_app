"""Team 12 — a clean SHAP waterfall plot (used by the notebook and the app).

shap.plots.waterfall draws the f(x) label on top of its own value in some versions,
so we draw the same waterfall directly with matplotlib from the SHAP values.
"""
import numpy as np
import matplotlib.pyplot as plt

RED, BLUE = "#ff0d57", "#1e88e5"


def shap_waterfall(values, base, labels, max_display=10, title=None, ax=None):
    """values: SHAP values for one row; base: expected value; labels: text for each feature."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(-np.abs(values))
    shown = list(order[:max_display - 1])
    rest = order[max_display - 1:]
    items = [(labels[i], values[i]) for i in shown]
    if len(rest):
        items.append((f"{len(rest)} other features", values[rest].sum()))
    items = items[::-1]                          # smallest at the bottom, like shap
    # cumulative start points: the plot is read from the bottom (base) to the top (prediction)
    starts, x = [], base
    for _, v in items:
        starts.append(x); x += v
    pred = x

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1.6))
    for y, ((lab, v), s) in enumerate(zip(items, starts)):
        color = RED if v >= 0 else BLUE
        ax.barh(y, v, left=s, color=color, height=0.62)
        end = s + v
        txt = f"{v:+.1f}"
        inside = abs(v) > 0.14 * (max(abs(pred - base), 1) + 60)
        if inside:
            ax.text(s + v / 2, y, txt, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        else:
            ax.text(max(s, end) + 3, y, txt, ha="left", va="center", color=color, fontsize=9)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for lab, _ in items], fontsize=9)
    ax.axvline(base, color="grey", ls="--", lw=0.8)
    ax.axvline(pred, color="black", ls=":", lw=0.8)
    lo = min(min(starts), pred, base); hi = max(max(s + v for s, (_, v) in zip(starts, items)), pred, base)
    pad = 0.12 * (hi - lo + 1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.9, len(items) - 0.2)
    ax.text(base, -0.85, f"base value = {base:.0f}", ha="center", va="bottom", fontsize=8, color="grey",
            bbox=dict(fc="white", ec="none", pad=1))
    ax.text(pred, len(items) - 0.35, f"prediction = {pred:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xlabel("predicted bikes per hour")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, pad=16)
    plt.tight_layout()
    return ax.figure
